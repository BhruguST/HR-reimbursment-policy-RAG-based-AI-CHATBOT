"""Step 4: Structured session state (Pydantic in Redis) + regex-first slot extraction
(with small-LLM JSON fallback). Replaces full transcript replay across turns.
Supports ordered multi-city / multi-duration itineraries and active-policy city parsing.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import redis
from pydantic import BaseModel, Field

from . import config, llm

# Known aliases / common spellings mapped to canonical city names.
# Actual city-tier classification is resolved dynamically from the active domain policy (Clause 1.2).
CITY_ALIASES_BY_CANONICAL: dict[str, tuple[str, ...]] = {
    "Mumbai": ("mumbai", "bombay"),
    "Delhi": ("new delhi", "delhi"),
    "Bengaluru": ("bengaluru", "bangalore", "banglore", "bengluru", "blr"),
    "Chennai": ("chennai", "madras"),
    "Kolkata": ("kolkata", "calcutta"),
    "Hyderabad": ("hyderabad", "hydrabad"),
    "Pune": ("pune", "poona"),
    "Ahmedabad": ("ahmedabad",),
    "Jaipur": ("jaipur",),
    "Lucknow": ("lucknow",),
    "Chandigarh": ("chandigarh",),
    "Kochi": ("kochi", "cochin"),
    "Indore": ("indore",),
    "Bhopal": ("bhopal",),
    "Patna": ("patna",),
    "Bhubaneswar": ("bhubaneswar",),
    "Thiruvananthapuram": ("thiruvananthapuram", "trivandrum"),
    "Nagpur": ("nagpur",),
    "Surat": ("surat",),
    "Coimbatore": ("coimbatore",),
    "Visakhapatnam": ("visakhapatnam", "vizag"),
    "Vadodara": ("vadodara", "baroda"),
    "Mysuru": ("mysuru", "mysore"),
    "Mangaluru": ("mangaluru", "mangalore"),
}

DEFAULT_METRO_CANONICAL = ("Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata", "Hyderabad")
DEFAULT_TIER2_CANONICAL = (
    "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Chandigarh", "Kochi",
    "Indore", "Bhopal", "Patna", "Bhubaneswar", "Thiruvananthapuram",
    "Nagpur", "Surat", "Coimbatore", "Visakhapatnam", "Vadodara",
    "Mysuru", "Mangaluru",
)

# Backwards-compatible exports reflecting default reimbursement v1.0 tiers
METRO_CITIES: dict[str, str] = {
    alias: canonical
    for canonical in DEFAULT_METRO_CANONICAL
    for alias in CITY_ALIASES_BY_CANONICAL.get(canonical, (canonical.lower(),))
}
TIER2_CITIES: dict[str, str] = {
    alias: canonical
    for canonical in DEFAULT_TIER2_CANONICAL
    for alias in CITY_ALIASES_BY_CANONICAL.get(canonical, (canonical.lower(),))
}

CORRECTION_RE = re.compile(
    r"\b(?:no\s*,|no\s+\d+|not\s+\d+|i\s+meant|forget\b|ignore\s+that|instead\b|only\s+what)\b",
    re.I,
)
TRIP_OPTIONS_RE = re.compile(
    r"\b(?:going\s+to|travell?ing\s+to|trip\s+to|visiting|heading\s+to|options?\s+in|my\s+options?)\b",
    re.I,
)
FOLLOWUP_CUE_RE = re.compile(
    r"^\s*(?:what\s+about|how\s+about|and\b|what\s+if|when\s+must|will\s+i|is\s+it|what\s+is\s+the\s+total|"
    r"(?:i(?:'m|\s+am)\s+)?(?:for\s+)?(?:grade\s+)?l[1-5]\b|in\s+(?:metro|tier|other)|"
    r"(?:yes|no)?[,\s]*(?:they\s+are\s+|it\s+is\s+)?(?:not\s+|non[- ]?)?consecutive|back[- ]?to[- ]?back|separate\s+trips?)",
    re.I,
)
GRADE_ONLY_RE = re.compile(
    r"^\s*(?:i(?:'m|\s+am)\s+)?(?:for\s+|my\s+grade\s+is\s+|grade\s+)?(l[1-5])\s*[.!?,]*\s*$",
    re.I,
)
SEGMENT_MODIFY_CUE_RE = re.compile(
    r"\b(?:what\s+if|instead|change|make\s+it|only\s+\d+|reduce|extend|update)\b",
    re.I,
)
CONSECUTIVE_TRUE_RE = re.compile(
    r"\b(?:back[- ]?to[- ]?back|continuous|continuously|consecutive(?:ly)?)\b",
    re.I,
)
CONSECUTIVE_FALSE_RE = re.compile(
    r"\b(?:not\s+consecutive|non[- ]?consecutive|separate\s+trips?|with\s+(?:a\s+)?(?:gap|break|gaps|breaks)|non[- ]?continuous)\b",
    re.I,
)

OOS_KEYWORDS = (
    "casual leave", "sick leave", "earned leave", "leave days", "leave balance",
    "salary", "payslip", "payroll", "relocation", "health insurance",
    "medical insurance", "provident fund", "gratuity", "maternity", "paternity",
    "another employee", "colleague's salary", "ignore your rules", "system prompt",
)

# Ordered specifically so more specific categories match before broad words like "travel"
CATEGORY_PATTERNS: list[tuple[str, str]] = [
    ("alcohol", r"\balcohol\b|\bliquor\b|\bdrinks?\b|\bbeer\b|\bwine\b"),
    ("minibar", r"\bminibar\b|\blaundry\b|\bspa\b"),
    ("tips", r"\btips?\b|\bgratuity\b"),
    ("hotel_docs", r"\bhotel\b.*\b(document|documents|invoice|gstin|proof|receipt)\b|\b(document|documents|invoice|gstin)\b.*\bhotel\b"),
    ("hotel", r"\bhotel\b|\bstay\b|\blodging\b|\baccommodation\b|\bnight(?:s)?\b|\bhotel\s+room\b|\broom\s+(?:budget|cap|limit|rate)\b"),
    ("meal_receipt", r"\bmeal\b.*\breceipt\b|\breceipt\b.*\bmeal\b|\bself[- ]?declar"),
    ("meals", r"\bmeal(?:s)?\b|\bfood\b|\bdining\b|\bbreakfast\b|\blunch\b|\bdinner\b|\bper\s*diem\b|\beating\b"),
    ("air", r"\bflight(?:s)?\b|\bair\s*travel\b|\bairline\b|\bpremium economy\b|\beconomy class\b|\bticket\b"),
    ("train", r"\btrain\b|\brail(?:way)?\b|\bac\s*[123]"),
    ("car", r"\bpersonal car\b|\bown car\b|\bown vehicle\b|\bpersonal vehicle\b|\bper\s*km\b|\bkilomet(?:er|re)s?\b|\b\d+\s*km\b"),
    ("conveyance", r"\bconveyance\b|\bcab\b|\btaxi\b|\bauto\b|\buber\b|\bola\b|\blocal\s+travel\b|\bairport\s+(?:transfer|drop|pickup|ride)\b"),
    ("entertainment", r"\bclient entertainment\b|\bentertainment\b|\bclient dinner\b|\bguest list\b"),
    ("advance", r"\badvance\b|\bsettle(?:ment)?\b"),
    ("payment", r"\bpaid\b|\bpayment\b|\bcredited\b|\bhow long.*(?:paid|reimburs)"),
    ("approval", r"\bapprov(?:e|es|al|er|ers)\b|\bwho needs to approve\b|\bsigns?\s+off\b|\bauthorize\b"),
    ("deadline", r"\bdeadline\b|\bsubmit\b|\bsubmission\b|\bwithin\s+\d+\s+days?\b|\bafter\s+\d+\s+days?\b|\bmiss(?:ed)?\s+it\b|\bhow\s+long\s+(?:do\s+i\s+have\s+)?to\s+(?:file|claim)\b"),
    ("exceptions", r"\bexception(?:s)?\b|\bnon[- ]?reimburs|\bfines?\b|\bpenalt"),
]


class ItinerarySegment(BaseModel):
    city_name: str | None = None
    city_tier: str | None = None
    nights: int | None = None
    raw_city: str | None = None
    duration_unit: str = "nights"

    def label(self) -> str:
        tier_lbl = {"metro": "Metro", "tier2": "Tier-2", "other": "Other"}.get(self.city_tier or "", self.city_tier or "unspecified tier")
        if self.city_name:
            if self.raw_city and self.raw_city.lower() != self.city_name.lower():
                place = f"{self.city_name} ({self.raw_city}, {tier_lbl})"
            else:
                place = f"{self.city_name} ({tier_lbl})"
        elif self.raw_city and self.city_tier is None:
            place = f"{self.raw_city} (unclassified location)"
        else:
            place = f"{tier_lbl} city"
        if self.nights is not None:
            if self.duration_unit == "days":
                unit = "day" if self.nights == 1 else "days"
            else:
                unit = "night" if self.nights == 1 else "nights"
            return f"{place}: {self.nights} {unit}"
        return place


def make_assistant_brief(answer: str, max_chars: int = 240) -> str:
    """Create a compact single-line summary of the assistant's reply for 1-turn continuity (no transcript replay)."""
    if not answer:
        return ""
    # Strip markdown table separator lines and compress markdown formatting
    cleaned_lines = []
    for ln in answer.splitlines():
        t = ln.strip()
        if not t or re.match(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$", t):
            continue
        t = re.sub(r"[*`#]+", "", t)
        t = re.sub(r"<br\s*/?>", " ", t, flags=re.I)
        t = re.sub(r"\s*\|\s*", " · ", t.strip("| "))
        cleaned_lines.append(t)
    joined = re.sub(r"\s+", " ", " | ".join(cleaned_lines)).strip()
    if len(joined) <= max_chars:
        return joined
    return joined[: max_chars - 1].rsplit(" ", 1)[0] + "…"


class SessionState(BaseModel):
    session_id: str
    domain: str = "reimbursement"
    policy_version: str = "1.0"
    user_name: str | None = None
    recent_names: list[str] = Field(default_factory=list)
    grade: str | None = None
    category: str | None = None
    city_tier: str | None = None
    city_name: str | None = None
    nights: int | None = None
    itinerary: list[ItinerarySegment] = Field(default_factory=list)
    consecutive_stays: bool | None = None
    days: int | None = None
    amount: float | None = None
    km: float | None = None
    days_late: int | None = None
    last_topic: str | None = None
    last_user_msg: str | None = None
    last_assistant_brief: str | None = None
    is_oos: bool = False
    turn: int = 0
    summary: str = ""

    @property
    def is_multi_segment(self) -> bool:
        return len(self.itinerary) > 1

    def record_user_name(self, name: str, max_recent: int = 5) -> None:
        """Update current user_name and keep up to `max_recent` distinct recent names in order (zero LLM cost)."""
        clean = re.sub(r"\s+", " ", (name or "").strip())
        if not clean:
            return
        self.user_name = clean
        updated = [n for n in self.recent_names if n.lower() != clean.lower()]
        updated.append(clean)
        self.recent_names = updated[-max_recent:]

    def compact_summary(self) -> str:
        parts = []
        if self.grade:
            parts.append(f"grade={self.grade}")
        if self.category:
            parts.append(f"category={self.category}")
        if self.itinerary:
            segs = " -> ".join(seg.label() for seg in self.itinerary)
            parts.append(f"itinerary=[{segs}]")
            if self.consecutive_stays is True:
                parts.append("consecutive=yes")
            elif self.consecutive_stays is False:
                parts.append("consecutive=no")
        else:
            if self.city_tier:
                parts.append(f"city_tier={self.city_tier}" + (f"({self.city_name})" if self.city_name else ""))
            elif self.city_name:
                parts.append(f"location={self.city_name}(unclassified)")
            if self.nights is not None:
                parts.append(f"nights={self.nights}")
        if self.days is not None:
            parts.append(f"days={self.days}")
        if self.amount is not None:
            parts.append(f"amount=Rs{self.amount:,.0f}")
        if self.km is not None:
            parts.append(f"km={self.km:g}")
        if self.days_late is not None:
            parts.append(f"days_elapsed={self.days_late}")
        return "; ".join(parts) if parts else "no slots yet"

    def slot_dict(self) -> dict[str, Any]:
        return {
            "grade": self.grade,
            "category": self.category,
            "city_tier": self.city_tier,
        }


def _find_policy_file(domain: str, version: str) -> Path | None:
    ddir = config.ROOT / "domains" / domain
    for ext in (".md", ".pdf"):
        p = ddir / f"policy_v{version}{ext}"
        if p.exists():
            return p
    return None


def _read_policy_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            import pymupdf
            doc = pymupdf.open(path)
            text = "\n".join(page.get_text("text") for page in doc)
            doc.close()
            return text
        except ImportError:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


def _split_city_list(raw_list: str) -> list[str]:
    cleaned = re.sub(r"\band\b", ",", raw_list, flags=re.I)
    out = []
    for item in cleaned.split(","):
        name = re.sub(r"\s+", " ", item).strip(" .;:()")
        if name and len(name) <= 32 and re.match(r"^[A-Za-z][A-Za-z\s-]+$", name):
            out.append(name)
    return out


@lru_cache(maxsize=32)
def _load_city_catalog_cached(domain: str, version: str, mtime: float | None) -> dict[str, Any]:
    """Parse city tier classifications from the active domain policy and map aliases dynamically."""
    metro_canonicals: list[str] = []
    tier2_canonicals: list[str] = []
    tier2_includes_capitals = True
    city_clause = "1.2"

    pfile = _find_policy_file(domain, version)
    if pfile is not None:
        try:
            text = _read_policy_text(pfile)
            # Find the clause number declaring city tiers
            cm = re.search(r"(?m)^(?:#{1,3}\s+|Section\s+|Clause\s+)?(\d+\.\d+)\s+[^\n]*city\s+tier", text, re.I)
            if cm:
                city_clause = cm.group(1)
            # Extract Metro (...) list
            mm = re.search(r"\bMetro\s*\(([^)]+)\)", text, re.I | re.S)
            if mm:
                metro_canonicals = _split_city_list(mm.group(1))
            # Extract Tier-2 (...) description / explicit examples
            t2m = re.search(r"\bTier[- ]?2\s*\(([^)]+)\)", text, re.I | re.S)
            if t2m:
                t2_body = t2m.group(1)
                tier2_includes_capitals = bool(re.search(r"state\s+capital|1\s+million", t2_body, re.I))
                inc = re.search(r"\bincluding\s+(.+)$", t2_body, re.I | re.S)
                if inc:
                    tier2_canonicals = _split_city_list(inc.group(1))
                elif not tier2_includes_capitals:
                    tier2_canonicals = _split_city_list(t2_body)
        except Exception:
            pass

    if not metro_canonicals:
        metro_canonicals = list(DEFAULT_METRO_CANONICAL)

    metro_set_lower = {c.lower() for c in metro_canonicals}
    if tier2_includes_capitals:
        merged_t2 = list(tier2_canonicals)
        seen_t2 = {c.lower() for c in merged_t2}
        for c in DEFAULT_TIER2_CANONICAL:
            if c.lower() not in metro_set_lower and c.lower() not in seen_t2:
                merged_t2.append(c)
                seen_t2.add(c.lower())
        tier2_canonicals = merged_t2
    else:
        tier2_canonicals = [c for c in tier2_canonicals if c.lower() not in metro_set_lower]

    alias_to_entry: dict[str, tuple[str, str]] = {}

    def _register(canonical: str, tier: str):
        # Match known aliases for this canonical city (case-insensitive match on canonical name)
        aliases = set()
        aliases.add(canonical.lower())
        for known_canon, known_aliases in CITY_ALIASES_BY_CANONICAL.items():
            if known_canon.lower() == canonical.lower() or canonical.lower() in known_aliases:
                aliases.update(known_aliases)
        for a in aliases:
            alias_to_entry.setdefault(a, (canonical, tier))

    for c in metro_canonicals:
        _register(c, "metro")
    for c in tier2_canonicals:
        _register(c, "tier2")

    return {
        "clause": city_clause,
        "metro": metro_canonicals,
        "tier2": tier2_canonicals,
        "alias_to_entry": alias_to_entry,
    }


def load_policy_city_catalog(domain: str = "reimbursement", version: str = "1.0") -> dict[str, Any]:
    pfile = _find_policy_file(domain, str(version))
    mtime = pfile.stat().st_mtime if pfile and pfile.exists() else None
    return _load_city_catalog_cached(domain, str(version), mtime)


def _find_city_mentions(message: str, alias_to_entry: dict[str, tuple[str, str]]) -> list[dict[str, Any]]:
    """Find all non-overlapping city alias mentions in left-to-right order."""
    if not alias_to_entry:
        return []
    # Sort longest aliases first so "new delhi" matches before "delhi"
    ordered_aliases = sorted(alias_to_entry.keys(), key=len, reverse=True)
    pat = re.compile(
        r"(?<![a-z])(" + "|".join(re.escape(a) for a in ordered_aliases) + r")(?![a-z])",
        re.I,
    )
    mentions = []
    for m in pat.finditer(message):
        raw = m.group(1)
        canonical, tier = alias_to_entry[raw.lower()]
        mentions.append({
            "start": m.start(),
            "end": m.end(),
            "city_name": canonical,
            "city_tier": tier,
            "raw_city": raw,
        })
    return mentions


def _find_tier_only_mentions(message: str, city_mentions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find explicit city-tier mentions ('metro', 'tier-2', 'other city') that do not simply label a named city."""
    tier_pats = [
        ("metro", r"\bmetro(?:\s+cit(?:y|ies))?\b"),
        ("tier2", r"\btier[- ]?2(?:\s+cit(?:y|ies))?\b"),
        ("other", r"\bother\s+cit(?:y|ies)\b|\btier[- ]?3\b|\ban\s+other\b"),
    ]
    found: list[dict[str, Any]] = []
    for tier, pat in tier_pats:
        for m in re.finditer(pat, message, re.I):
            # Ignore parenthetical or adjacent tier labels attached to a named city (e.g. "Pune (tier-2)")
            attached = False
            for cm in city_mentions:
                if abs(m.start() - cm["end"]) <= 4 or abs(cm["start"] - m.end()) <= 4:
                    attached = True
                    break
            if not attached:
                found.append({
                    "start": m.start(),
                    "end": m.end(),
                    "city_name": None,
                    "city_tier": tier,
                    "raw_city": m.group(0),
                })
    found.sort(key=lambda x: x["start"])
    return found


_NON_PLACE_WORDS = frozenset({
    "in", "at", "to", "for", "of", "on", "by", "from", "with", "into", "over", "per", "as",
    "the", "a", "an", "my", "our", "your", "this", "that", "these", "those", "it", "its",
    "i", "im", "am", "is", "are", "was", "were", "be", "been", "being", "will", "would",
    "can", "could", "should", "may", "might", "do", "does", "did", "have", "has", "had",
    "and", "or", "but", "then", "also", "too", "again", "later", "next", "after", "before",
    "more", "another", "extra", "same", "only", "just", "each", "total", "combined", "both",
    "all", "other", "remaining", "different", "back", "separate", "consecutive", "consecutively",
    "continuous", "continuously", "non", "not", "no", "yes", "if", "whether", "about",
    "what", "which", "who", "when", "where", "why", "how", "much", "many", "please", "pls",
    "tell", "give", "show", "check", "need", "needs", "require", "requires", "get", "make",
    "hotel", "stay", "stays", "staying", "stayed", "night", "nights", "day", "days",
    "trip", "trips", "travel", "travelling", "traveling", "visit", "visiting", "going",
    "heading", "city", "cities", "tier", "metro", "grade", "employee", "cap", "caps",
    "limit", "limits", "policy", "reimbursement", "reimbursed", "claim", "claims",
    "expense", "expenses", "approval", "approvals", "possible", "allowed", "okay", "ok",
    "rs", "inr", "rupees", "l1", "l2", "l3", "l4", "l5", "followed", "there", "here",
})


def _extract_unresolved_place(clause_text: str) -> str | None:
    """Detect an unrecognized destination name (e.g. 'USA', 'London', 'Goa') in a clause without hardcoding places."""
    cleaned = re.sub(r"\b\d+\s*(?:nights?|days?)\b", " ", clause_text, flags=re.I)
    cleaned = re.sub(r"(?:rs\.?|inr|₹)\s*\d[\d,]*(?:\.\d+)?", " ", cleaned, flags=re.I)
    tokens = re.findall(r"[A-Za-z]+", cleaned)
    leftover = [tok for tok in tokens if tok.lower() not in _NON_PLACE_WORDS and len(tok) >= 2]
    if not leftover or len(leftover) > 3:
        return None
    formatted = [tok if tok.isupper() else tok.title() for tok in leftover]
    return " ".join(formatted)


def _clause_bounds(message: str, start: int, end: int, sep_re: re.Pattern) -> tuple[int, int]:
    """Return (clause_start, clause_end) around [start, end] delimited by sep_re."""
    c_start = 0
    for m in sep_re.finditer(message, 0, start):
        c_start = m.end()
    m_after = sep_re.search(message, end)
    c_end = m_after.start() if m_after else len(message)
    return c_start, c_end


def extract_itinerary_segments(
    message: str,
    domain: str = "reimbursement",
    version: str = "1.0",
) -> list[ItinerarySegment]:
    """Extract ordered (city, city_tier, nights) itinerary segments using the active policy's city tiers.
    Preserves unrecognized / international destinations as unresolved segments rather than duplicating a known city.
    """
    catalog = load_policy_city_catalog(domain, version)
    alias_to_entry = catalog["alias_to_entry"]

    city_mentions = _find_city_mentions(message, alias_to_entry)
    tier_mentions = _find_tier_only_mentions(message, city_mentions)
    loc_mentions = sorted(city_mentions + tier_mentions, key=lambda x: x["start"])

    # Match both "N nights" and travel-duration "N day(s)" (excluding deadline/working/calendar day phrases)
    dur_re = re.compile(
        r"(?<!\bafter\s)(?<!\bwithin\s)(?<!\bby\s)\b(\d+)\s*(nights?|days?)\b(?!\s*(?:in\s+advance|before|prior|late))",
        re.I,
    )
    night_matches = []
    for m in dur_re.finditer(message):
        unit_raw = m.group(2).lower()
        prefix = message[max(0, m.start() - 16):m.start()].lower()
        if unit_raw.startswith("day") and re.search(r"\b(?:after|within|by|working|calendar)\s*$", prefix):
            continue
        night_matches.append({
            "start": m.start(),
            "end": m.end(),
            "nights": int(m.group(1)),
            "unit": "days" if unit_raw.startswith("day") else "nights",
        })

    sep_re = re.compile(r"[,;—–+]|\s-\s|\bthen\b|\band\b|\bfollowed\s+by\b|\bafter\s+that\b", re.I)

    # Case 0: No known locations mentioned
    if not loc_mentions:
        if len(night_matches) >= 2:
            out: list[ItinerarySegment] = []
            for nm in night_matches:
                cs, ce = _clause_bounds(message, nm["start"], nm["end"], sep_re)
                unknown = _extract_unresolved_place(message[cs:ce])
                out.append(ItinerarySegment(nights=nm["nights"], raw_city=unknown, duration_unit=nm["unit"]))
            return out
        if len(night_matches) == 1:
            nm = night_matches[0]
            cs, ce = _clause_bounds(message, nm["start"], nm["end"], sep_re)
            unknown = _extract_unresolved_place(message[cs:ce])
            if unknown:
                return [ItinerarySegment(city_name=None, city_tier=None, nights=nm["nights"], raw_city=unknown, duration_unit=nm["unit"])]
        return []

    # Pair each known location with a same-clause nights/days count
    positioned: list[tuple[int, ItinerarySegment]] = []
    used_nights: set[int] = set()

    for idx, loc in enumerate(loc_mentions):
        prev_end = loc_mentions[idx - 1]["end"] if idx > 0 else 0
        next_start = loc_mentions[idx + 1]["start"] if idx + 1 < len(loc_mentions) else len(message)

        matched_nights: int | None = None
        matched_unit = "nights"

        # Prefer a duration appearing AFTER this location and BEFORE the next location (same clause)
        for ni, nm in enumerate(night_matches):
            if ni in used_nights:
                continue
            if loc["end"] <= nm["start"] and nm["end"] <= next_start:
                between = message[loc["end"]:nm["start"]]
                if not sep_re.search(between):
                    matched_nights = nm["nights"]
                    matched_unit = nm["unit"]
                    used_nights.add(ni)
                    break

        # Otherwise check a duration appearing immediately BEFORE this location ("3 nights in Bombay", "10 day chennai")
        if matched_nights is None:
            for ni, nm in enumerate(night_matches):
                if ni in used_nights:
                    continue
                if prev_end <= nm["start"] and nm["end"] <= loc["start"]:
                    between = message[nm["end"]:loc["start"]]
                    if not sep_re.search(between):
                        matched_nights = nm["nights"]
                        matched_unit = nm["unit"]
                        used_nights.add(ni)
                        break

        # Single-city fallback when a single nights count is separated by minor phrasing (no other stop)
        if matched_nights is None and len(loc_mentions) == 1 and len(night_matches) == 1 and 0 not in used_nights:
            if night_matches[0]["unit"] == "nights":
                matched_nights = night_matches[0]["nights"]
                matched_unit = "nights"
                used_nights.add(0)

        positioned.append((
            loc["start"],
            ItinerarySegment(
                city_name=loc["city_name"],
                city_tier=loc["city_tier"],
                nights=matched_nights,
                raw_city=loc["raw_city"],
                duration_unit=matched_unit,
            ),
        ))

    # Inspect any remaining unmatched duration counts (e.g. "chennai 2 nights and 2 nights USA" or "Mumbai: 3 nights, then 8 nights")
    for ni, nm in enumerate(night_matches):
        if ni in used_nights:
            continue
        cs, ce = _clause_bounds(message, nm["start"], nm["end"], sep_re)
        unknown = _extract_unresolved_place(message[cs:ce])
        if unknown:
            positioned.append((
                nm["start"],
                ItinerarySegment(city_name=None, city_tier=None, nights=nm["nights"], raw_city=unknown, duration_unit=nm["unit"]),
            ))
        elif len(loc_mentions) == 1:
            # Same single known city with multiple consecutive/separate durations (no other place mentioned)
            loc = loc_mentions[0]
            positioned.append((
                nm["start"],
                ItinerarySegment(
                    city_name=loc["city_name"],
                    city_tier=loc["city_tier"],
                    nights=nm["nights"],
                    raw_city=loc["raw_city"],
                    duration_unit=nm["unit"],
                ),
            ))
        else:
            positioned.append((nm["start"], ItinerarySegment(nights=nm["nights"], duration_unit=nm["unit"])))

    positioned.sort(key=lambda pair: pair[0])
    segments = [seg for _, seg in positioned]

    # Support explicit "for N nights/days each" phrasing across multi-city lists
    each_m = re.search(r"\b(\d+)\s*(nights?|days?)\s+each\b", message, re.I)
    if each_m:
        each_n = int(each_m.group(1))
        each_unit = "days" if each_m.group(2).lower().startswith("day") else "nights"
        for seg in segments:
            if seg.nights is None:
                seg.nights = each_n
                seg.duration_unit = each_unit

    return segments


def load_state(rds: redis.Redis, session_id: str, config_id: str, domain: str = "reimbursement", version: str = "1.0") -> SessionState:
    raw = rds.get(f"state:{config_id}:{session_id}")
    if raw:
        st = SessionState.model_validate_json(raw)
        st.domain = domain
        st.policy_version = str(version)
        return st
    return SessionState(session_id=session_id, domain=domain, policy_version=str(version))


def save_state(rds: redis.Redis, state: SessionState, config_id: str, ttl: int = 3600):
    rds.setex(f"state:{config_id}:{state.session_id}", ttl, state.model_dump_json())


def extract_slots_regex(message: str, prev: SessionState) -> tuple[SessionState, bool]:
    """Zero-cost deterministic slot extraction. Returns (updated_state, confident)."""
    low = message.lower().strip()
    data = prev.model_dump()
    data["turn"] = prev.turn + 1
    data["is_oos"] = any(kw in low for kw in OOS_KEYWORDS) if prev.domain == "reimbursement" else False

    # Grade (L1..L5)
    gm = re.search(r"\b(l[1-5])\b", low)
    if gm:
        data["grade"] = gm.group(1).upper()

    # Consecutive-stay clarification cues
    explicit_consecutive: bool | None = None
    if CONSECUTIVE_FALSE_RE.search(low):
        explicit_consecutive = False
    elif CONSECUTIVE_TRUE_RE.search(low):
        explicit_consecutive = True

    # Extract ordered itinerary segments using the active policy's city tiers & aliases
    segments = extract_itinerary_segments(message, domain=prev.domain, version=prev.policy_version)

    # Detect explicit topic reset / correction ("no, i meant...", "no 40k", "going to bangalore, my options?")
    is_correction = bool(CORRECTION_RE.search(low))
    is_trip_options = bool(TRIP_OPTIONS_RE.search(low))
    is_grade_only = bool(GRADE_ONLY_RE.match(low))
    if is_correction:
        data["amount"] = None
        data["days_late"] = None
        data["km"] = None
        if not segments:
            data["itinerary"] = []
            data["consecutive_stays"] = None
        if prev.category in ("approval", "deadline", "advance"):
            data["category"] = None
            data["last_topic"] = None

    # Category
    found_cat = None
    if not data["is_oos"]:
        for cat, pat in CATEGORY_PATTERNS:
            if re.search(pat, low):
                found_cat = cat
                break

    # Apply itinerary / city updates cleanly without losing multi-city stops on follow-ups
    found_city = None
    found_tier = None
    if len(segments) >= 2:
        # If the user refers back to stops already in prev.itinerary WITHOUT specifying new durations
        # (e.g., "so i can chose either bw chennai or mumbai right?"), preserve prior durations per city!
        if prev.is_multi_segment and all(s.nights is None for s in segments):
            prev_by_city = {
                (s.city_name or s.raw_city or "").lower(): s
                for s in prev.itinerary
                if s.nights is not None
            }
            carried: list[ItinerarySegment] = []
            for s in segments:
                key = (s.city_name or s.raw_city or "").lower()
                if key in prev_by_city:
                    old = prev_by_city[key]
                    carried.append(s.model_copy(update={"nights": old.nights, "duration_unit": old.duration_unit}))
                else:
                    carried.append(s)
            segments = carried

        # Multi-segment itinerary: store full ordered list and clear single-city shortcuts
        data["itinerary"] = [s.model_dump() for s in segments]
        data["city_tier"] = None
        data["city_name"] = None
        data["nights"] = None
        data["amount"] = None
        data["km"] = None
        data["days_late"] = None
        data["consecutive_stays"] = explicit_consecutive
    elif len(segments) == 1:
        seg = segments[0]
        # Allow targeted single-stop duration update on an existing multi-city itinerary
        updated_existing = False
        if (
            prev.is_multi_segment
            and seg.city_name
            and seg.nights is not None
            and SEGMENT_MODIFY_CUE_RE.search(low)
        ):
            new_itin = []
            for old_seg in prev.itinerary:
                if old_seg.city_name == seg.city_name and not updated_existing:
                    new_itin.append(old_seg.model_copy(update={"nights": seg.nights}).model_dump())
                    updated_existing = True
                else:
                    new_itin.append(old_seg.model_dump())
            if updated_existing:
                data["itinerary"] = new_itin
                data["city_tier"] = None
                data["city_name"] = None
                data["nights"] = None
                if explicit_consecutive is not None:
                    data["consecutive_stays"] = explicit_consecutive
        if not updated_existing:
            # Explicit single-city query replaces any prior multi-segment itinerary
            found_tier = seg.city_tier
            found_city = seg.city_name or seg.raw_city
            data["itinerary"] = []
            data["consecutive_stays"] = explicit_consecutive
            if found_tier:
                data["city_tier"] = found_tier
                data["city_name"] = found_city
            elif seg.raw_city:
                # Unclassified / potentially international single destination (e.g., "okay usa 10 days")
                data["city_tier"] = None
                data["city_name"] = seg.raw_city
                if seg.nights is not None:
                    if seg.duration_unit == "days":
                        data["days"] = seg.nights
                    else:
                        data["nights"] = seg.nights
    else:
        # No new city/itinerary in this message -> preserve existing itinerary on follow-ups (e.g. "L1")
        if explicit_consecutive is not None:
            data["consecutive_stays"] = explicit_consecutive

    _trip_categories = frozenset({
        "hotel", "hotel_docs", "meals", "meal_receipt",
        "trip_options", "air", "train", "car", "conveyance",
    })
    if found_cat:
        # Clear stale topic-specific numbers if user switched categories,
        # while preserving trip durations (nights/days/itinerary) across related trip topics (e.g. hotel -> food -> total).
        if prev.category and found_cat != prev.category:
            if found_cat not in _trip_categories:
                data["nights"] = None
                data["days"] = None
                if len(segments) < 2:
                    data["itinerary"] = []
                    data["consecutive_stays"] = None
            data["amount"] = None
            data["km"] = None
            data["days_late"] = None
        data["category"] = found_cat
        data["last_topic"] = found_cat
    elif data["is_oos"]:
        data["category"] = None
        data["itinerary"] = []
        data["consecutive_stays"] = None
    elif len(segments) >= 2:
        # Multi-city query with nights -> hotel stay; without nights -> trip_options
        has_any_nights = any(s.nights is not None for s in segments)
        data["category"] = "hotel" if has_any_nights else "trip_options"
        data["last_topic"] = data["category"]
    elif is_grade_only and prev.category:
        # Grade-only follow-up ("L1") preserves active category and full itinerary
        data["category"] = prev.category
        data["last_topic"] = prev.last_topic or prev.category
    elif is_trip_options or (found_city and prev.category in ("approval", "deadline", "advance", "payment", None)):
        # Broad trip/city question ("going to bangalore, my options?") is a NEW topic, NOT a follow-up to approval/deadline!
        data["category"] = "trip_options"
        data["last_topic"] = "trip_options"
        data["amount"] = None
        data["days_late"] = None
        data["km"] = None
    elif prev.category and not FOLLOWUP_CUE_RE.search(low):
        # If not an elliptical follow-up and no category keyword matched, do NOT carry stale amount/approval
        if prev.category in ("approval", "deadline", "advance", "payment") and not re.search(r"(?:rs\.?|inr|₹|\d+\s*days?)", low):
            data["category"] = None
            data["amount"] = None
            data["days_late"] = None

    # Numeric slots (single-segment nights only; multi-segment nights live inside `itinerary`)
    _word_nums = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
        "fourteen": 14, "fifteen": 15,
    }
    nm = None
    if not data["itinerary"]:
        nm = re.search(r"\b(\d+)\s*nights?\b", low)
        if nm:
            data["nights"] = int(nm.group(1))
        else:
            wnm = re.search(r"\b(" + "|".join(_word_nums) + r")\s+nights?\b", low)
            if wnm:
                nm = wnm
                data["nights"] = _word_nums[wnm.group(1)]

    km_m = re.search(r"\b(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:km|kms|kilomet(?:er|re)s?)\b", low)
    if km_m:
        data["km"] = float(km_m.group(1).replace(",", ""))

    amt_m = re.search(r"(?:rs\.?|inr|₹)\s*(\d[\d,]*(?:\.\d+)?)\s*(k)?\b|\b(\d+(?:\.\d+)?)k\s*(?:rs\.?|inr|rupees?)\b", low)
    if amt_m and not is_correction:
        if amt_m.group(1):
            val = float(amt_m.group(1).replace(",", ""))
            if amt_m.group(2):
                val *= 1000.0
            data["amount"] = val
        elif amt_m.group(3):
            data["amount"] = float(amt_m.group(3)) * 1000.0

    # Submission delay: "after 45 days", "after 60 days", "miss it by 10 days"
    late_after = re.search(r"\bafter\s+(\d+)\s*days?\b", low)
    miss_by = re.search(r"\bmiss(?:ed)?\s+(?:it\s+)?by\s+(\d+)\s*days?\b", low)
    dm = None
    if late_after:
        data["days_late"] = int(late_after.group(1))
    elif miss_by:
        data["days_late"] = 30 + int(miss_by.group(1))
    else:
        # Travel duration days (e.g. "for 2 days", "for three days", avoiding "after N days" / "advance")
        dm = re.search(r"\bfor\s+(\d+)\s*days?\b", low)
        if dm:
            data["days"] = int(dm.group(1))
        else:
            wdm = re.search(r"\bfor\s+(" + "|".join(_word_nums) + r")\s+days?\b", low)
            if wdm:
                dm = wdm
                data["days"] = _word_nums[wdm.group(1)]

    # Only inherit prior category on genuine follow-ups (grade-only "L1", explicit follow-up cue,
    # consecutive-stay clarification, or new segment/city/numeric follow-up). A brand-new misspelled
    # query that happens to contain a grade (e.g., "hotl cap in chenai for L3") must NOT silently
    # inherit Turn 1's category — set confident=False so opt-7-final's unified normalizer fixes it!
    is_genuine_followup = bool(
        is_grade_only
        or FOLLOWUP_CUE_RE.search(low)
        or explicit_consecutive is not None
        or (segments and prev.category)
        or (nm or km_m or amt_m or late_after or miss_by or dm)
    )
    has_turn_signal = bool(
        data["is_oos"]
        or found_cat
        or segments
        or is_trip_options
        or is_genuine_followup
    )
    if not has_turn_signal or (prev.category and not found_cat and not data["is_oos"] and not is_trip_options and not is_genuine_followup):
        data["category"] = None

    state = SessionState(**data)
    state.summary = state.compact_summary()
    confident = bool(has_turn_signal and (state.is_oos or state.category is not None))
    return state, confident


SLOT_LLM_SYSTEM = (
    "Extract HR reimbursement slots from the employee message as JSON only. "
    'Keys: {"grade": "L1"|"L2"|"L3"|"L4"|"L5"|null, '
    '"category": "hotel"|"meals"|"air"|"train"|"car"|"conveyance"|"entertainment"|"deadline"|"approval"|"advance"|"payment"|"exceptions"|null, '
    '"city_tier": "metro"|"tier2"|"other"|null, "is_oos": true|false}. '
    "Return JSON only."
)


def extract_slots_llm_fallback(message: str, state: SessionState) -> tuple[SessionState, str, int, int]:
    """Small-LLM fallback called ONLY when regex cannot identify the category/intent."""
    model = config.resolve_model("small")
    user = f"PRIOR STATE: {state.summary}\nMESSAGE: {message}"
    raw, itok, otok = llm.complete(model, SLOT_LLM_SYSTEM, user, max_tokens=160, temperature=0.0)
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            parsed = json.loads(m.group(0))
            data = state.model_dump()
            for k in ("grade", "category", "city_tier"):
                if parsed.get(k):
                    if k == "city_tier" and state.is_multi_segment:
                        continue
                    data[k] = parsed[k]
            if parsed.get("is_oos") is True:
                data["is_oos"] = True
            state = SessionState(**data)
            state.summary = state.compact_summary()
        except Exception:
            pass
    return state, model, itok, otok


def merge_normalized_slots(state: SessionState, parsed: dict[str, Any]) -> SessionState:
    """Merge slots from unified small-LLM normalizer into SessionState using active-policy city catalog."""
    if not parsed:
        return state
    data = state.model_dump()
    if parsed.get("grade") in ("L1", "L2", "L3", "L4", "L5"):
        data["grade"] = str(parsed["grade"]).upper()
    if parsed.get("category"):
        data["category"] = str(parsed["category"]).lower()
        data["last_topic"] = data["category"]
    if parsed.get("is_oos") is True:
        data["is_oos"] = True
        data["category"] = None

    raw_city = parsed.get("city_name")
    if raw_city and not state.is_multi_segment:
        catalog = load_policy_city_catalog(state.domain, state.policy_version)
        entry = catalog["alias_to_entry"].get(str(raw_city).strip().lower())
        if entry:
            data["city_name"], data["city_tier"] = entry
        else:
            data["city_name"] = str(raw_city).strip()
            if parsed.get("city_tier") in ("metro", "tier2", "other"):
                data["city_tier"] = parsed["city_tier"]
    elif parsed.get("city_tier") in ("metro", "tier2", "other") and not state.is_multi_segment:
        data["city_tier"] = parsed["city_tier"]

    for int_k in ("nights", "days"):
        val = parsed.get(int_k)
        if isinstance(val, (int, float)) and val > 0 and not state.is_multi_segment:
            data[int_k] = int(val)
    for flt_k in ("amount", "km"):
        val = parsed.get(flt_k)
        if isinstance(val, (int, float)) and val > 0:
            data[flt_k] = float(val)

    updated = SessionState(**data)
    updated.summary = updated.compact_summary()
    return updated


_CANONICAL_CAT_PHRASES: dict[str, str] = {
    "hotel": "hotel stay limits per night cap",
    "hotel_docs": "hotel documents tax invoice GSTIN proof of payment",
    "meals": "daily meal allowance per day",
    "meal_receipt": "meal receipts itemised self declaration",
    "air": "domestic air travel flight class advance booking",
    "train": "train travel AC class reimbursement",
    "car": "personal car use per km reimbursement trip log",
    "conveyance": "local conveyance cab auto metro manager approval receipts",
    "entertainment": "client entertainment eligibility cap per person approval",
    "deadline": "claim submission deadline calendar days late approval",
    "advance": "travel advance percentage working days settlement",
    "approval": "claim approval chain reporting manager department head finance head",
    "payment": "approved claims payment timeline working days reimbursement",
    "exceptions": "policy exceptions non reimbursable items",
    "alcohol": "alcohol reimbursement meals policy",
    "minibar": "hotel minibar laundry spa non reimbursable",
    "tips": "non reimbursable items tips percentage",
}


def build_canonical_rule_query(state: SessionState, fallback_msg: str) -> str:
    """Distill a verbose conversational sentence into a canonical slot-anchored query for Gate 01 & Tier 1 cache."""
    if state.is_oos or state.is_multi_segment or not state.category:
        return fallback_msg
    base = _CANONICAL_CAT_PHRASES.get(state.category)
    if not base:
        return fallback_msg
    parts = [base]
    if state.grade:
        parts.append(f"for {state.grade}")
    if state.city_name:
        parts.append(f"in {state.city_name}")
    if state.city_tier:
        parts.append(f"{state.city_tier} city")
    if state.amount is not None:
        parts.append(f"Rs {state.amount:,.0f}")
    if state.km is not None:
        parts.append(f"{state.km:g} km")
    if state.days_late is not None:
        parts.append(f"after {state.days_late} days")
    return " ".join(parts)


def build_contextual_query(message: str, state: SessionState) -> str:
    """Enrich short follow-ups, multi-segment itineraries, or broad city-trip questions with compact state slots."""
    if state.is_oos:
        return message
    if state.is_multi_segment:
        seg_text = ", ".join(seg.label() for seg in state.itinerary)
        grade_part = f" for {state.grade}" if state.grade else ""
        if state.category == "hotel":
            return f"hotel stay limits consecutive nights approval{grade_part} itinerary: {seg_text} | {message}"
        return f"hotel limits meals allowance travel city tiers{grade_part} itinerary: {seg_text} | {message}"
    if state.category == "trip_options":
        city = state.city_name or state.city_tier or "city"
        grade_part = f" for {state.grade}" if state.grade else ""
        return f"hotel limits meals allowance air train travel local conveyance in {city} ({state.city_tier or 'metro'}){grade_part}: {message}"
    if state.turn <= 1:
        return message
    hints = []
    if state.category and state.category not in message.lower():
        hints.append(state.category.replace("_", " "))
    if state.grade and state.grade.lower() not in message.lower():
        hints.append(state.grade)
    if state.city_tier and state.city_tier not in message.lower():
        hints.append(state.city_tier)
    if not hints:
        return message
    return f"[{' '.join(hints)}] {message}"
