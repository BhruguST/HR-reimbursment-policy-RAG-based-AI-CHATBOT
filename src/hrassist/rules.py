"""Step 6 + W6 Policy Update: Tier 0 Deterministic Rules Engine + PDF/Markdown LLM rule compiler.
- Works on ANY uploaded reimbursement .pdf or .md (optional sections, flexible grades).
- Gracefully falls back to Tier 1/2/3 RAG if a version has no rules file yet or lacks a category.
- Per Gate 01, the Answer Ladder always verifies source_clause via top-1 pgvector retrieval before releasing.
"""
import json
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import config, llm
from .meter import llm_cost
from .state import SessionState, load_policy_city_catalog


class _BaseRule(BaseModel):
    model_config = ConfigDict(extra="ignore")


class HotelLimitRule(_BaseRule):
    rule_id: str = "R-H"
    grade: str
    city_tier: Literal["metro", "tier2", "other"]
    limit_per_night: int = Field(gt=0)
    source_clause: str


class MealLimitRule(_BaseRule):
    rule_id: str = "R-M"
    grade: str
    metro_daily: int = Field(gt=0)
    non_metro_pct: int = Field(default=100, gt=0, le=100)
    source_clause: str

    @field_validator("non_metro_pct", mode="before")
    @classmethod
    def _default_pct(cls, v):
        return 100 if v is None else int(v)


class AirTravelRule(_BaseRule):
    rule_id: str = "R-AIR"
    by_grade: dict[str, str] = Field(default_factory=dict)
    advance_booking_days: int | None = None
    dept_head_threshold_inr: int | None = None
    source_clause: str

    @field_validator("by_grade", mode="before")
    @classmethod
    def _none_to_dict(cls, v):
        return {} if v is None else v


class TrainCarRule(_BaseRule):
    rule_id: str = "R-TRN"
    train_by_grade: dict[str, str] = Field(default_factory=dict)
    personal_car_per_km: int | None = None
    source_clause: str

    @field_validator("train_by_grade", mode="before")
    @classmethod
    def _none_to_dict(cls, v):
        return {} if v is None else v


class ConveyanceRule(_BaseRule):
    rule_id: str = "R-CNV"
    cab_manager_approval_above: int | None = None
    receipt_required_above: int | None = None
    source_clause: str


class EntertainmentRule(_BaseRule):
    rule_id: str = "R-ENT"
    eligible_grades: list[str] = Field(default_factory=list)
    ineligible_grades: list[str] = Field(default_factory=list)
    cap_per_person: int | None = None
    approver: str = "department head"
    source_clause: str

    @field_validator("eligible_grades", "ineligible_grades", mode="before")
    @classmethod
    def _none_to_list(cls, v):
        return [] if v is None else v


class DeadlineRule(_BaseRule):
    rule_id: str = "R-DLN"
    standard_days: int
    extended_max_days: int | None = None
    extended_approver: str = "department head"
    source_clause: str


class AdvanceRule(_BaseRule):
    rule_id: str = "R-ADV"
    max_percent: int | None = None
    request_working_days_before: int | None = None
    settlement_days_after_return: int | None = None
    source_clause: str


class ApprovalBand(_BaseRule):
    rule_id: str = "R-APR"
    min_inr: float = 0.0
    max_inr: float = 1_000_000_000.0
    approvers: str
    source_clause: str

    @field_validator("min_inr", mode="before")
    @classmethod
    def _min_default(cls, v):
        return 0.0 if v is None else float(v)

    @field_validator("max_inr", mode="before")
    @classmethod
    def _max_default(cls, v):
        return 1_000_000_000.0 if v is None else float(v)


class PaymentRule(_BaseRule):
    rule_id: str = "R-PAY"
    working_days: int
    source_clause: str


class LongStayRule(_BaseRule):
    rule_id: str = "R-LONGSTAY"
    max_consecutive_nights_without_approval: int = Field(gt=0)
    approver: str = "department head"
    prior_approval: bool = False
    source_clause: str = "3.1"


class ReimbursementRuleSet(BaseModel):
    model_config = ConfigDict(extra="ignore")
    domain: str = "reimbursement"
    policy_version: str = "1.0"
    reviewed_by: str = "unreviewed"
    currency: str = "INR"
    hotel_limits: list[HotelLimitRule] = Field(default_factory=list)
    meal_limits_metro: list[MealLimitRule] = Field(default_factory=list)
    air_travel: AirTravelRule | None = None
    train_and_car: TrainCarRule | None = None
    conveyance: ConveyanceRule | None = None
    entertainment: EntertainmentRule | None = None
    deadlines: DeadlineRule | None = None
    advance: AdvanceRule | None = None
    approval_chain: list[ApprovalBand] = Field(default_factory=list)
    payment: PaymentRule | None = None
    long_stay: LongStayRule | None = None

    @field_validator("hotel_limits", "meal_limits_metro", "approval_chain", mode="before")
    @classmethod
    def _none_to_list(cls, v):
        return [] if v is None else v


LONG_STAY_RE = re.compile(
    r"(?:hotel\s+)?stays?\s+(?:longer\s+than|exceeding|over|more\s+than)\s+(\d+)\s+"
    r"consecutive\s+nights?\s+(?:need|require)s?\s+(prior\s+)?([^.\n]+?)\s+approval",
    re.I,
)


def extract_long_stay_rule_from_policy(domain: str, version: str) -> LongStayRule | None:
    """Parse the consecutive-nights long-stay approval rule dynamically from the active policy file."""
    ddir = config.ROOT / "domains" / domain
    for ext in (".md", ".pdf"):
        p = ddir / f"policy_v{version}{ext}"
        if not p.exists():
            continue
        try:
            if ext == ".pdf":
                try:
                    import pymupdf
                    doc = pymupdf.open(p)
                    full_text = "\n".join(page.get_text("text") for page in doc)
                    doc.close()
                except ImportError:
                    from pypdf import PdfReader
                    reader = PdfReader(str(p))
                    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
                clause_re = re.compile(r"(?m)^(?:Section\s+|Clause\s+)?(\d+\.\d+)\s+([^\n]{2,120})$")
            else:
                full_text = p.read_text(encoding="utf-8")
                clause_re = re.compile(r"^##\s+(\d+(?:\.\d+)*)\s+(.+)$", re.M)
            hits = list(clause_re.finditer(full_text))
            chunks = []
            for i, h in enumerate(hits):
                end = hits[i + 1].start() if i + 1 < len(hits) else len(full_text)
                chunks.append({"clause": h.group(1), "text": full_text[h.end():end].strip()})
            for ch in chunks:
                m = LONG_STAY_RE.search(ch.get("text", ""))
                if m:
                    return LongStayRule(
                        max_consecutive_nights_without_approval=int(m.group(1)),
                        prior_approval=bool(m.group(2)),
                        approver=re.sub(r"\s+", " ", m.group(3)).strip(),
                        source_clause=str(ch["clause"]),
                    )
        except Exception:
            continue
    return None


class RuleMatch(BaseModel):
    rule_id: str
    source_clause: str
    answer: str


class RulesEngine:
    def __init__(self, domain: str = "reimbursement", version: str = "1.0", rules_path: Path | None = None):
        self.domain = domain
        self.version = str(version)
        self.rules: ReimbursementRuleSet | None = None
        self._hotel: dict[tuple[str, str], HotelLimitRule] = {}
        self._meals: dict[str, MealLimitRule] = {}
        self._long_stay: LongStayRule | None = None
        self.reload(version, rules_path=rules_path)

    def reload(self, version: str, rules_path: Path | None = None):
        self.version = str(version)
        path = rules_path or (config.ROOT / "domains" / self.domain / f"rules_v{self.version}.json")
        if not path.exists():
            self.rules = None
            self._hotel = {}
            self._meals = {}
            self._long_stay = extract_long_stay_rule_from_policy(self.domain, self.version)
            return
        self.rules = ReimbursementRuleSet.model_validate_json(path.read_text(encoding="utf-8"))
        self._hotel = {(r.grade.upper(), r.city_tier): r for r in self.rules.hotel_limits}
        self._meals = {r.grade.upper(): r for r in self.rules.meal_limits_metro}
        self._long_stay = self.rules.long_stay or extract_long_stay_rule_from_policy(self.domain, self.version)

    def _long_stay_phrase(self, ls: LongStayRule) -> str:
        prefix = "prior " if ls.prior_approval else ""
        return f"{prefix}{ls.approver} approval"

    def _evaluate_multi_segment_hotel(self, message: str, state: SessionState) -> RuleMatch | None:
        """Evaluate every segment of a multi-city / multi-duration itinerary using the active policy.
        Never collapses to one city, never invents spend amounts, and explicitly handles
        consecutive-night long-stay approval rules from the active policy.
        """
        low = message.lower()
        if any(w in low for w in ("invoice", "gstin", "document", "minibar", "laundry", "spa")):
            return None
        # If the user asks an either/or choice/comparison or multi-day (hotel+meals) trip question,
        # escalate to RAG LLM so it covers all allowances and conversational follow-up nuances.
        if re.search(r"\b(?:either|choose|chose|between|bw|instead\s+of|only\s+one)\b", low):
            return None
        if any(seg.duration_unit == "days" for seg in state.itinerary):
            return None
        # If any stop is an unrecognized / potentially international destination (e.g. USA, London),
        # never guess a domestic tier in Tier 0 — escalate cleanly to RAG LLM.
        if any(seg.city_tier is None and seg.raw_city for seg in state.itinerary):
            return None
        if not self._hotel and self._long_stay is None:
            return None

        grade = state.grade.upper() if state.grade else None
        ls = self._long_stay
        hotel_clause = (
            self.rules.hotel_limits[0].source_clause
            if (self.rules and self.rules.hotel_limits)
            else (ls.source_clause if ls else "3.1")
        )
        city_clause = load_policy_city_catalog(self.domain, self.version).get("clause", "1.2")

        tier_labels = {"metro": "Metro", "tier2": "Tier-2", "other": "Other"}
        lines: list[str] = []
        if grade:
            lines.append(f"**Hotel caps for {grade}** (Clause {city_clause}, Clause {hotel_clause}):")
        else:
            lines.append(f"**Hotel stay check** (Clause {city_clause}, Clause {hotel_clause}):")

        all_have_nights = all(seg.nights is not None for seg in state.itinerary)
        all_have_caps = bool(grade)
        combined_cap_ceiling = 0
        total_nights = 0
        exceeds_single: list[str] = []

        for idx, seg in enumerate(state.itinerary, 1):
            t_lbl = tier_labels.get(seg.city_tier or "", "Unspecified tier")
            if seg.city_name:
                if seg.raw_city and seg.raw_city.lower() != seg.city_name.lower():
                    place = f"**{seg.city_name}** ({seg.raw_city}, {t_lbl})"
                else:
                    place = f"**{seg.city_name}** ({t_lbl})"
            else:
                place = f"**{t_lbl} city**"

            dur_str = f"{seg.nights} {'night' if seg.nights == 1 else 'nights'}" if seg.nights is not None else "duration unspecified"
            notes: list[str] = []

            if grade and seg.city_tier:
                rule = self._hotel.get((grade, seg.city_tier))
                if rule:
                    cap = rule.limit_per_night
                    if seg.nights is not None:
                        seg_cap_total = cap * seg.nights
                        combined_cap_ceiling += seg_cap_total
                        notes.append(f"Rs {cap:,}/night (up to Rs {seg_cap_total:,})")
                    else:
                        notes.append(f"Rs {cap:,}/night")
                else:
                    all_have_caps = False
            else:
                all_have_caps = False

            if seg.nights is not None:
                total_nights += seg.nights
                if ls is not None and seg.nights > ls.max_consecutive_nights_without_approval:
                    exceeds_single.append(seg.city_name or f"Stop {idx}")
                    notes.append(f"needs {self._long_stay_phrase(ls)} if consecutive")

            detail = f": {'; '.join(notes)}" if notes else ""
            lines.append(f"{idx}. {place} — {dur_str}{detail}.")

        # Compact long-stay & consecutive-nights rule summary
        if ls is not None:
            thresh = ls.max_consecutive_nights_without_approval
            req = self._long_stay_phrase(ls)
            lines.append("")
            if state.consecutive_stays is True:
                if all_have_nights and total_nights > thresh:
                    lines.append(
                        f"**Approval (Clause {ls.source_clause}):** {total_nights} consecutive nights exceeds {thresh} consecutive nights — requires **{req}**."
                    )
                else:
                    lines.append(
                        f"**Approval (Clause {ls.source_clause}):** Stays over {thresh} consecutive nights require **{req}**."
                    )
            elif state.consecutive_stays is False:
                if exceeds_single:
                    lines.append(
                        f"**Approval (Clause {ls.source_clause}):** For **separate non-consecutive trips**, only {', '.join(exceeds_single)} exceeds {thresh} consecutive nights and needs **{req}**."
                    )
                else:
                    lines.append(
                        f"**Approval (Clause {ls.source_clause}):** For **separate non-consecutive trips**, no stop exceeds {thresh} consecutive nights."
                    )
            elif all_have_nights and total_nights <= thresh:
                lines.append(
                    f"**Approval (Clause {ls.source_clause}):** {total_nights} nights total is within the {thresh}-consecutive-night limit — no long-stay approval needed."
                )
            else:
                total_note = f" ({total_nights} nights total)" if all_have_nights else ""
                lines.append(
                    f"**Approval (Clause {ls.source_clause}):** Stays over **{thresh} consecutive nights** require **{req}** — are these stops{total_note} consecutive or separate non-consecutive trips?"
                )

        # Crisp totals or grade ask (never inventing spend amounts)
        if grade and all_have_nights and all_have_caps:
            lines.append(
                f"**Combined max cap ({grade}):** up to **Rs {combined_cap_ceiling:,}** for {total_nights} nights (no hotel spend amount was provided; excess above cap is borne by the employee)."
            )
        elif not grade:
            lines.append(
                f"Share your grade (**L1–L5**) for exact per-night hotel caps (Clause {hotel_clause})."
            )

        return RuleMatch(rule_id="R-MULTI-HOTEL", source_clause=hotel_clause, answer="\n".join(lines))

    def evaluate(self, message: str, state: SessionState) -> RuleMatch | None:
        if self.rules is None or state.is_oos or not state.category:
            return None

        low = message.lower()
        cat = state.category
        grade = state.grade.upper() if state.grade else None

        # Multi-city / multi-segment itinerary: NEVER fall through to a single-city shortcut!
        if state.is_multi_segment:
            if cat == "hotel":
                return self._evaluate_multi_segment_hotel(message, state)
            return None

        # 0. Combined hotel + meals total (e.g., "total food and stay")
        has_stay_word = bool(re.search(r"\b(?:hotel|stay|lodging|accommodation)\b", low))
        has_food_word = bool(re.search(r"\b(?:food|meals?|dining|breakfast|lunch|dinner)\b", low))
        if (
            has_stay_word
            and has_food_word
            and not any(w in low for w in ("invoice", "gstin", "document", "minibar", "laundry", "spa", "alcohol", "receipt", "client"))
            and grade
            and state.city_tier
            and self._hotel
            and self._meals
        ):
            hr = self._hotel.get((grade, state.city_tier))
            mr = self._meals.get(grade)
            if hr and mr:
                tier = state.city_tier
                tier_label = {"metro": "Metro", "tier2": "Tier-2", "other": "Other"}[tier]
                city_str = f"{state.city_name} ({tier_label})" if state.city_name else f"{tier_label} city"
                hotel_daily = hr.limit_per_night
                meal_daily = mr.metro_daily if tier == "metro" else int(round(mr.metro_daily * mr.non_metro_pct / 100.0))
                dur = state.nights or state.days
                if dur:
                    hotel_tot = hotel_daily * dur
                    meal_tot = meal_daily * dur
                    combined = hotel_tot + meal_tot
                    long_note = ""
                    if self._long_stay is not None and dur > self._long_stay.max_consecutive_nights_without_approval:
                        thresh = self._long_stay.max_consecutive_nights_without_approval
                        long_note = f"\n- **Approval:** Over {thresh} consecutive nights requires {self._long_stay_phrase(self._long_stay)} (Clause {self._long_stay.source_clause})."
                    ans = (
                        f"For **{grade}** in **{city_str}** ({dur} {'night' if dur == 1 else 'nights'}/days):\n"
                        f"- **Hotel:** Rs {hotel_daily:,}/night × {dur} = **Rs {hotel_tot:,}** (Clause {hr.source_clause})\n"
                        f"- **Meals:** Rs {meal_daily:,}/day × {dur} = **Rs {meal_tot:,}** (Clause {mr.source_clause})\n"
                        f"- **Combined max cap:** **Rs {combined:,}** (actuals up to cap){long_note}"
                    )
                else:
                    ans = (
                        f"For **{grade}** in **{city_str}**: Hotel cap is **Rs {hotel_daily:,}/night** (Clause {hr.source_clause}) "
                        f"and meal allowance is **Rs {meal_daily:,}/day** (Clause {mr.source_clause}). "
                        "Share the number of nights/days if you'd like the combined total."
                    )
                return RuleMatch(rule_id="R-COMBO-STAY-MEALS", source_clause=hr.source_clause, answer=ans)

        # 1. Hotel limits & multi-night / out-of-pocket calculations (single-city)
        if cat == "hotel" and self._hotel:
            if any(w in low for w in ("invoice", "gstin", "document", "minibar", "laundry", "spa", "10 consecutive")):
                return None
            if grade and state.city_tier:
                r = self._hotel.get((grade, state.city_tier))
                if not r:
                    return None
                cap = r.limit_per_night
                tier_label = {"metro": "Metro", "tier2": "Tier-2", "other": "Other"}[state.city_tier]
                city_str = f"{state.city_name} ({tier_label})" if state.city_name else f"{tier_label} city"
                long_stay_note = ""
                if (
                    state.nights
                    and self._long_stay is not None
                    and state.nights > self._long_stay.max_consecutive_nights_without_approval
                ):
                    thresh = self._long_stay.max_consecutive_nights_without_approval
                    req = self._long_stay_phrase(self._long_stay)
                    if state.consecutive_stays is True:
                        long_stay_note = (
                            f" Because this stay is {state.nights} consecutive nights (exceeding {thresh} consecutive nights), "
                            f"it requires {req} (Clause {self._long_stay.source_clause})."
                        )
                    elif state.consecutive_stays is False:
                        long_stay_note = (
                            f" Note: stays exceeding {thresh} consecutive nights require {req} if any continuous stretch exceeds {thresh} nights (Clause {self._long_stay.source_clause})."
                        )
                    else:
                        long_stay_note = (
                            f" If those {state.nights} nights are consecutive (exceeding {thresh} consecutive nights), "
                            f"you will need {req} — please confirm whether the stay is consecutive (Clause {self._long_stay.source_clause})."
                        )
                if state.nights and state.amount:
                    total_spent = state.amount * state.nights
                    total_cap = cap * state.nights
                    reimb = min(total_spent, total_cap)
                    employee_bears = max(0.0, total_spent - total_cap)
                    ans = (
                        f"For {grade} in {city_str}, the hotel cap is Rs {cap:,} per night. "
                        f"For {state.nights} nights at Rs {state.amount:,.0f}/night (total Rs {total_spent:,.0f}), "
                        f"you will be reimbursed Rs {reimb:,.0f} and you bear Rs {employee_bears:,.0f} "
                        f"(Clause {r.source_clause}).{long_stay_note}"
                    )
                    return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)
                if state.nights and any(w in low for w in ("total", "maximum", "max", "stay", "how much")):
                    total_cap = cap * state.nights
                    ans = (
                        f"For {grade} in {city_str}, the hotel limit is Rs {cap:,} per night. "
                        f"For {state.nights} nights, the maximum hotel reimbursement is Rs {total_cap:,} "
                        f"(Clause {r.source_clause}).{long_stay_note}"
                    )
                    return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)
                ans = (
                    f"The hotel reimbursement limit for {grade} in {city_str} is Rs {cap:,} per night, "
                    f"including taxes (Clause {r.source_clause}).{long_stay_note}"
                )
                return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        # 2. Meals daily allowance & multi-day calculation
        if cat == "meals" and self._meals:
            if any(
                w in low
                for w in (
                    "alcohol",
                    "receipt",
                    "self-declar",
                    "complimentary",
                    "provided by",
                    "hotel meal",
                    "client meal",
                    "client dinner",
                    "client entertainment",
                )
            ):
                return None
            if grade:
                r = self._meals.get(grade)
                if not r:
                    return None
                tier = state.city_tier or "metro"
                if tier == "metro":
                    daily = r.metro_daily
                    if state.days:
                        total = daily * state.days
                        ans = (
                            f"For {grade} in a Metro city, the daily meal allowance is Rs {daily:,}. "
                            f"For {state.days} days, the total meal allowance is Rs {total:,} "
                            f"(Clause {r.source_clause})."
                        )
                    else:
                        ans = (
                            f"The daily meal allowance for {grade} in a Metro city is Rs {daily:,} "
                            f"(Clause {r.source_clause})."
                        )
                else:
                    daily = int(round(r.metro_daily * r.non_metro_pct / 100.0))
                    tier_label = "Tier-2" if tier == "tier2" else "Other"
                    if state.days:
                        total = daily * state.days
                        ans = (
                            f"In {tier_label} cities, the meal allowance is {r.non_metro_pct} percent of the Metro amount "
                            f"(Rs {daily:,}/day for {grade}). For {state.days} days, total is Rs {total:,} "
                            f"(Clause {r.source_clause})."
                        )
                    else:
                        ans = (
                            f"In {tier_label} cities, the daily meal allowance is {r.non_metro_pct} percent of the Metro "
                            f"amount — Rs {daily:,} per day for {grade} (Clause {r.source_clause})."
                        )
                return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        # 3. Personal car per-km rate & calculation
        if cat == "car" and self.rules.train_and_car and self.rules.train_and_car.personal_car_per_km:
            if re.search(r"\b(?:ev|electric)\b", low):
                return None
            r = self.rules.train_and_car
            rate = r.personal_car_per_km
            if state.km is not None:
                total = state.km * rate
                ans = (
                    f"Personal car use is reimbursed at Rs {rate} per km with a trip log. "
                    f"For {state.km:g} km, the reimbursement is Rs {total:,.0f} (Clause {r.source_clause})."
                )
            else:
                ans = f"Personal car use is reimbursed at Rs {rate} per km with a trip log (Clause {r.source_clause})."
            return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        # 4. Air travel class & advance booking
        if cat == "air" and self.rules.air_travel:
            if state.amount and state.amount >= 10000:
                return None
            r = self.rules.air_travel
            if r.advance_booking_days and any(w in low for w in ("advance", "how many days", "before", "book")):
                if not any(w in low for w in ("class", "economy")):
                    ans = (
                        f"Flights must be booked at least {r.advance_booking_days} days in advance unless the manager "
                        f"approves an exception in writing (Clause {r.source_clause})."
                    )
                    return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)
            if grade and grade in r.by_grade:
                cls = r.by_grade[grade]
                ans = f"For {grade}, domestic air travel is eligible for {cls} (Clause {r.source_clause})."
                return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        # 5. Train class by grade
        if cat == "train" and self.rules.train_and_car and grade and grade in self.rules.train_and_car.train_by_grade:
            r = self.rules.train_and_car
            cls = r.train_by_grade[grade]
            ans = f"Train travel for {grade} is reimbursed at {cls} (Clause {r.source_clause})."
            return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        # 6. Local conveyance cab threshold
        if cat == "conveyance" and self.rules.conveyance and self.rules.conveyance.cab_manager_approval_above:
            if any(w in low for w in ("cab", "taxi", "auto", "uber", "ola", "metro", "conveyance", "approv", "above", "limit", "receipt")):
                r = self.rules.conveyance
                receipt_part = (
                    f", and receipts are required for every ride above Rs {r.receipt_required_above:,}"
                    if r.receipt_required_above
                    else ""
                )
                ans = (
                    f"Cab rides above Rs {r.cab_manager_approval_above:,} per day need manager approval"
                    f"{receipt_part} (Clause {r.source_clause})."
                )
                return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        # 7. Client entertainment eligibility & cap
        if cat == "entertainment" and self.rules.entertainment:
            r = self.rules.entertainment
            if grade and grade in [g.upper() for g in r.ineligible_grades]:
                ans = (
                    f"{grade} employees cannot claim client entertainment; it is allowed only for "
                    f"{', '.join(r.eligible_grades)} (Clause {r.source_clause})."
                )
                return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)
            if r.cap_per_person and any(w in low for w in ("cap", "limit", "per person", "how much")):
                ans = (
                    f"Client entertainment is capped at Rs {r.cap_per_person:,} per person per event, "
                    f"with prior {r.approver} approval and an attached guest list (Clause {r.source_clause})."
                )
                return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        # 8. Claim submission deadlines
        if cat == "deadline" and self.rules.deadlines:
            r = self.rules.deadlines
            if state.days_late is not None:
                d = state.days_late
                strict_after = bool(re.search(r"\b(?:after|past|beyond|over)\s+\d+\s*days?\b", low))
                if d < r.standard_days or (d == r.standard_days and not strict_after):
                    ans = f"A claim submitted at {d} days is within the {r.standard_days}-day submission deadline (Clause {r.source_clause})."
                elif r.extended_max_days and (d < r.extended_max_days or (d == r.extended_max_days and not strict_after)):
                    ans = (
                        f"Claims submitted after {r.standard_days} days and up to {r.extended_max_days} days "
                        f"require {r.extended_approver} approval with a reason (Clause {r.source_clause})."
                    )
                else:
                    cutoff = r.extended_max_days or r.standard_days
                    ans = f"Claims submitted after {cutoff} days are not reimbursed (Clause {r.source_clause})."
                return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)
            ext_txt = (
                f" Claims between {r.standard_days} and {r.extended_max_days} days need {r.extended_approver} approval; "
                f"claims after {r.extended_max_days} days are not reimbursed."
                if r.extended_max_days
                else ""
            )
            ans = (
                f"All claims must be submitted within {r.standard_days} calendar days of the end of the trip or expense date."
                f"{ext_txt} (Clause {r.source_clause})."
            )
            return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        # 9. Travel advance & settlement
        if cat == "advance" and self.rules.advance:
            r = self.rules.advance
            if "settle" in low and r.settlement_days_after_return:
                ans = (
                    f"A travel advance must be settled within {r.settlement_days_after_return} days of returning "
                    f"(Clause {r.source_clause})."
                )
                return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)
            if r.max_percent and r.request_working_days_before:
                settle_txt = (
                    f", and must be settled within {r.settlement_days_after_return} days of returning"
                    if r.settlement_days_after_return
                    else ""
                )
                ans = (
                    f"Travel advances up to {r.max_percent} percent of the estimated trip cost can be requested "
                    f"{r.request_working_days_before} working days before travel{settle_txt} (Clause {r.source_clause})."
                )
                return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        # 10. Approval chain by amount
        if cat == "approval" and self.rules.approval_chain and state.amount is not None:
            for band in self.rules.approval_chain:
                if band.min_inr <= state.amount <= band.max_inr:
                    ans = (
                        f"A claim of Rs {state.amount:,.0f} requires approval from the {band.approvers} "
                        f"(Clause {band.source_clause})."
                    )
                    return RuleMatch(rule_id=band.rule_id, source_clause=band.source_clause, answer=ans)

        # 11. Payment timeline
        if cat == "payment" and self.rules.payment:
            r = self.rules.payment
            ans = (
                f"Approved claims are paid within {r.working_days} working days of final approval, "
                f"through payroll in the next cycle or by direct transfer (Clause {r.source_clause})."
            )
            return RuleMatch(rule_id=r.rule_id, source_clause=r.source_clause, answer=ans)

        return None


def compile_rules_from_chunks(
    chunks: list[dict],
    domain: str,
    version: str,
    con=None,
    out_dir: Path | None = None,
    use_db: bool = True,
) -> dict:
    """Pay-once ingestion compiler (W1 / W6): compiles parsed policy chunks (from ANY .pdf or .md)
    into Pydantic-validated JSON rules using the large model once, logs the one-time cost to cost_log
    (when DB is available), and writes rules_v<version>.json.
    """
    st = None
    if use_db:
        try:
            from . import store as st
            con = con or st.connect()
        except Exception:
            st = None
            con = None
    valid_clauses = {c["clause"] for c in chunks}
    formatted_policy = "\n\n".join(f"## {c['clause']} {c['title']}\n{c['text']}" for c in chunks)
    compact_shape = (
        '{"domain":"reimbursement","policy_version":"1.0","currency":"INR",'
        '"hotel_limits":[{"rule_id":"R-01","grade":"L3","city_tier":"metro|tier2|other","limit_per_night":5500,"source_clause":"3.1"}],'
        '"meal_limits_metro":[{"rule_id":"R-16","grade":"L3","metro_daily":1200,"non_metro_pct":75,"source_clause":"4.1"}],'
        '"air_travel":{"rule_id":"R-21","by_grade":{"L1":"economy"},"advance_booking_days":7,"dept_head_threshold_inr":15000,"source_clause":"2.1"}|null,'
        '"train_and_car":{"rule_id":"R-22","train_by_grade":{"L5":"AC 1st class"},"personal_car_per_km":12,"source_clause":"2.2"}|null,'
        '"conveyance":{"rule_id":"R-23","cab_manager_approval_above":1500,"receipt_required_above":200,"source_clause":"5.1"}|null,'
        '"entertainment":{"rule_id":"R-24","eligible_grades":["L3"],"ineligible_grades":["L1"],"cap_per_person":2000,"approver":"department head","source_clause":"6.1"}|null,'
        '"deadlines":{"rule_id":"R-25","standard_days":30,"extended_max_days":60,"extended_approver":"department head","source_clause":"7.1"}|null,'
        '"advance":{"rule_id":"R-26","max_percent":50,"request_working_days_before":5,"settlement_days_after_return":7,"source_clause":"7.2"}|null,'
        '"approval_chain":[{"rule_id":"R-27","min_inr":0,"max_inr":5000,"approvers":"reporting manager","source_clause":"8.1"}],'
        '"payment":{"rule_id":"R-30","working_days":10,"source_clause":"8.2"}|null,'
        '"long_stay":{"rule_id":"R-LONGSTAY","max_consecutive_nights_without_approval":10,"approver":"department head","prior_approval":false,"source_clause":"3.1"}|null}'
    )

    system = (
        "Compile the HR reimbursement policy into strict JSON matching this compact shape:\n"
        f"{compact_shape}\n"
        "RULES: Use ONLY exact numbers, grades, deadlines, and exact clause IDs from the policy. "
        "Set any absent section to null (or [] for lists). Return ONLY valid JSON."
    )
    user = f"DOMAIN: {domain} | VERSION: {version} | CLAUSES: {sorted(valid_clauses)}\n\n{formatted_policy}"

    model = config.resolve_model("large")
    raw, itok, otok, dt_ms = "", 0, 0, 0.0
    parsed = None
    last_err = "Compiler did not return JSON"
    for _attempt in range(2):
        t0 = time.perf_counter()
        raw, a_itok, a_otok = llm.complete(model, system, user, max_tokens=4096, temperature=0.0)
        dt_ms += (time.perf_counter() - t0) * 1000
        itok += a_itok
        otok += a_otok
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            last_err = f"No JSON object in output: {raw[:200]}"
            continue
        try:
            parsed = ReimbursementRuleSet.model_validate_json(m.group(0))
            break
        except Exception as e:
            last_err = str(e)

    cost = llm_cost(model, itok, otok)
    if con is not None and st is not None:
        st.log_cost(
            con,
            session_id="ingest",
            turn=0,
            stage="ingest_rules",
            tier=None,
            model=model,
            in_tokens=itok,
            out_tokens=otok,
            cost_inr=cost,
            latency_ms=dt_ms,
            cache_hit=0,
            domain=domain,
            policy_version=str(version),
            config_id="ingest",
        )

    if parsed is None:
        return {"compiled": False, "error": last_err, "cost_inr": cost}

    try:
        parsed.domain = domain
        parsed.policy_version = str(version)
        parsed.reviewed_by = "auto-compiled (pending admin review)"

        # Strip any rule whose source_clause does not exist in the actual parsed PDF/MD chunks
        parsed.hotel_limits = [r for r in parsed.hotel_limits if r.source_clause in valid_clauses]
        parsed.meal_limits_metro = [r for r in parsed.meal_limits_metro if r.source_clause in valid_clauses]
        parsed.approval_chain = [r for r in parsed.approval_chain if r.source_clause in valid_clauses]
        for attr in ("air_travel", "train_and_car", "conveyance", "entertainment", "deadlines", "advance", "payment", "long_stay"):
            obj = getattr(parsed, attr)
            if obj is not None and obj.source_clause not in valid_clauses:
                setattr(parsed, attr, None)

        ddir = out_dir or (config.ROOT / "domains" / domain)
        ddir.mkdir(parents=True, exist_ok=True)
        out_path = ddir / f"rules_v{version}.json"
        out_path.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")

        rule_count = (
            len(parsed.hotel_limits)
            + len(parsed.meal_limits_metro)
            + len(parsed.approval_chain)
            + sum(
                1
                for a in ("air_travel", "train_and_car", "conveyance", "entertainment", "deadlines", "advance", "payment")
                if getattr(parsed, a) is not None
            )
        )
        return {
            "compiled": True,
            "path": str(out_path),
            "rules_count": rule_count,
            "in_tokens": itok,
            "out_tokens": otok,
            "cost_inr": cost,
        }
    except Exception as e:
        return {"compiled": False, "error": str(e), "cost_inr": cost}
