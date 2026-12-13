"""Unified Optimised Answer Ladder (Steps 4–8, with Step 9 guardrail hooks).
Each optimisation is controlled by an explicit config_id switch so every technique's impact
is isolated and passed through the accuracy gate one change at a time.
"""
import re
import time
from dataclasses import dataclass

from . import config, guardrails, llm, store
from .baseline import VERBOSE_SYSTEM
from .cache import EntityAwareCache
from .embed import get_embedder
from .meter import Meter, embed_cost, llm_cost
from .retrieval import COMPRESSED_SYSTEM, get_reranker, hybrid_search, verify_clause_top1
from .rules import RulesEngine
from .state import (
    build_canonical_rule_query,
    build_contextual_query,
    extract_slots_llm_fallback,
    extract_slots_regex,
    load_state,
    make_assistant_brief,
    merge_normalized_slots,
    save_state,
)

CLAUSE_CITE_RE = re.compile(r"(?:Clause\s*)?(\d+\.\d+)", re.I)
OOS_REPLY = (
    "I'd love to help with that, though it falls outside our expense reimbursement policy. "
    "Please contact HR directly and they'll be happy to assist you!"
)
GREETING_RE = re.compile(
    r"^\s*(?:hi+|hye+|hello+|helo+|hey+|hola|sup|gm|good\s+(?:morning|afternoon|evening)|greetings|yo|namaste)\s*[!.,?]*\s*$",
    re.I,
)
INTRO_NAME_RE = re.compile(
    r"^\s*(?:(?:hi+|hye+|hello+|helo+|hey+|sorry|my\s+bad|oops|actually|no|wait|correction|uh)[,!\s]+){0,2}"
    r"(?:i\s+am|i'm|im|my\s+name\s+is|(?:please\s+)?call\s+me)\s+"
    r"([A-Za-z]{2,25}(?:\s+[A-Za-z]{1,25}\.?){0,2})(?:\s+(?:please\s+)?call\s+me\s+([A-Za-z]{2,25}(?:\s+[A-Za-z]{1,25}\.?){0,2}))?\s*[!.,?]*\s*$",
    re.I,
)
RECALL_NAME_RE = re.compile(
    r"^\s*(?:(?:hey|hi|so|btw|wait)[,\s]+)?(?:"
    r"(?:do|can)\s+(?:you|u)\s+(?:remember|recall|know)\s+my\s+(?:previous\s+|earlier\s+|old\s+|recent\s+|last\s+)?names?|"
    r"what(?:'s|\s+is|\s+was|\s+were)\s+my\s+(?:previous\s+|earlier\s+|old\s+|recent\s+|last\s+)?names?|"
    r"who\s+am\s+i|"
    r"what\s+names?\s+(?:did|have)\s+i\s+(?:give|tell|say|use)(?:\s+(?:you|u))?|"
    r"remember\s+my\s+(?:previous\s+|earlier\s+|recent\s+)?names?"
    r")\s*[!.,?]*\s*$",
    re.I,
)
INLINE_NAME_RE = re.compile(
    r"\b(?:my\s+name\s+is|call\s+me|i\s+am|i'm)\s+([A-Za-z]{2,25})\b",
    re.I,
)
NOT_A_NAME = {
    "l1", "l2", "l3", "l4", "l5", "going", "travelling", "traveling", "staying", "claiming",
    "asking", "looking", "trying", "flying", "driving", "heading", "visiting", "planning",
    "working", "based", "here", "back", "fine", "good", "sorry", "permanent", "employee",
    "manager", "intern", "contractor", "new", "not", "done", "ready", "late", "sick",
    "in", "at", "to", "from", "on", "for", "of", "with", "an", "a", "the",
}
HOW_ARE_YOU_RE = re.compile(r"^\s*(?:how\s+are\s+you|how'?s\s+it\s+going|how\s+r\s+u|how\s+do\s+you\s+do)\s*[!.,?]*\s*$", re.I)
WHO_ARE_YOU_RE = re.compile(r"^\s*(?:who\s+are\s+you|what\s+is\s+your\s+name|what'?s\s+your\s+name)\s*[!.,?]*\s*$", re.I)
BYE_RE = re.compile(r"^\s*(?:bye+|goodbye|see\s+ya|see\s+you|take\s+care|cya|have\s+a\s+(?:good|nice)\s+day)\s*[!.,?]*\s*$", re.I)
SORRY_RE = re.compile(r"^\s*(?:sorry|my\s+bad|oops|apologies)\s*[!.,?]*\s*$", re.I)
POLICY_OVERVIEW_RE = re.compile(
    r"\b(?:entire\s+policy|full\s+policy|all\s+(?:your\s+|the\s+)?policies|policy\s+(?:overview|summary)|"
    r"summari[sz]e(?:\s+me)?\s+(?:the\s+|our\s+|your\s+)?(?:[a-z]+\s+){0,2}policy|"
    r"(?:overview|summary)\s+of\s+(?:the\s+|our\s+|your\s+)?(?:[a-z]+\s+){0,2}policy|"
    r"show\s+me\s+(?:your|ur|the)\s+(?:entire\s+|full\s+)?policy|what\s+does\s+the\s+policy\s+cover)\b",
    re.I,
)
THANKS_RE = re.compile(r"^\s*(?:thanks?|thank\s+you|thx|ok(?:ay)?|got\s+it|great|awesome|cool|nice|perfect|cheers)\s*[!.,?]*\s*$", re.I)
HELP_RE = re.compile(r"^\s*(?:help|what\s+can\s+you\s+do|how\s+can\s+you\s+help)\s*[!.,?]*\s*$", re.I)


@dataclass(frozen=True)
class LadderConfig:
    config_id: str
    use_state_memory: bool = False
    use_hybrid_rerank: bool = False
    use_compressed_prompt: bool = False
    use_rules_tier0: bool = False
    use_cache_tier1: bool = False
    use_model_router: bool = False
    use_guardrails: bool = False
    use_sentence_routing: bool = False
    top_k_retrieve: int = 6
    top_n_rerank: int = 3
    max_output_tokens: int = 1024


CONFIGS: dict[str, LadderConfig] = {
    "opt-1-memory": LadderConfig(
        config_id="opt-1-memory",
        use_state_memory=True,
        top_k_retrieve=10,
        max_output_tokens=1024,
    ),
    "opt-2-retrieval": LadderConfig(
        config_id="opt-2-retrieval",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        top_k_retrieve=6,
        top_n_rerank=3,
        max_output_tokens=512,
    ),
    "opt-3-rules": LadderConfig(
        config_id="opt-3-rules",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
    ),
    "opt-4-cache": LadderConfig(
        config_id="opt-4-cache",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
        use_cache_tier1=True,
    ),
    "opt-5-router": LadderConfig(
        config_id="opt-5-router",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
        use_cache_tier1=True,
        use_model_router=True,
    ),
    "opt-6-full": LadderConfig(
        config_id="opt-6-full",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
        use_cache_tier1=True,
        use_model_router=True,
        use_guardrails=True,
    ),
    "opt-7-final": LadderConfig(
        config_id="opt-7-final",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
        use_cache_tier1=True,
        use_model_router=True,
        use_guardrails=True,
        use_sentence_routing=True,
    ),
}


def _check_grounded(answer: str, retrieved_clauses: list[str]) -> bool:
    """Verify the LLM output either safely refuses ('contact hr') or cites a clause present in retrieved chunks."""
    low = answer.lower()
    if not answer.strip():
        return False
    if "contact hr" in low:
        return True
    cited = set(CLAUSE_CITE_RE.findall(answer))
    if not cited:
        return False
    return bool(cited & set(retrieved_clauses))


class OptimisedAssistant:
    def __init__(
        self,
        cfg: LadderConfig,
        con=None,
        rds=None,
        domain: str = "reimbursement",
        version: str = "auto",
    ):
        self.cfg = cfg
        self.con = con or store.connect()
        self.rds = rds or store.connect_redis()
        self.domain = domain
        self._pinned_version = None if version == "auto" else str(version)
        self.version = self._pinned_version or store.get_active_version(self.con, domain, default="1.0")
        self.emb = get_embedder()
        self.rules = RulesEngine(domain, self.version) if cfg.use_rules_tier0 else None
        self._rules_mtime: float | None = self._current_rules_mtime(self.version)
        self.cache = EntityAwareCache(self.con, self.rds) if cfg.use_cache_tier1 else None
        self.reranker = None

    def _current_rules_mtime(self, ver: str) -> float | None:
        p = config.ROOT / "domains" / self.domain / f"rules_v{ver}.json"
        return p.stat().st_mtime if p.exists() else None

    def _ensure_db(self):
        self.con = store.ensure_connection(self.con)
        if self.cache is not None:
            self.cache.con = self.con

    def _sync_active_version(self):
        """Hot-reload version & compiled rules whenever a new or re-uploaded policy is digested."""
        self._ensure_db()
        active = self._pinned_version or store.get_active_version(self.con, self.domain, default="1.0")
        mtime = self._current_rules_mtime(active)
        if active != self.version or mtime != self._rules_mtime:
            self.version = active
            self._rules_mtime = mtime
            if self.rules is not None:
                self.rules.reload(active)

    def chat(self, session_id: str, message: str) -> dict:
        self._sync_active_version()
        cid = self.cfg.config_id

        # Step 3: Load structured state + Step 2 Input Guardrails (metered in cost_log)
        prev_state = load_state(self.rds, session_id, cid, self.domain, self.version)
        turn = prev_state.turn + 1
        m = Meter(self.con, session_id, turn, cid, self.domain, self.version)

        had_pii = False
        guardrail_called = False
        guardrail_reason: str | None = None
        if self.cfg.use_guardrails:
            with m.timed("guard_in", tier=0, model="presidio+regex"):
                gin = guardrails.check_input(message)
            had_pii = bool(gin.pii_entities)
            if had_pii:
                guardrail_called = True
                guardrail_reason = f"pii_masked:{','.join(gin.pii_entities)}"
            if not gin.allowed:
                m.record_allocations(tier=0)
                return {
                    "answer": gin.sanitized_text,
                    "tier": 0,
                    "model": f"guardrail:{gin.reason}",
                    "cache_hit": False,
                    "blocked": True,
                    "guardrail_called": True,
                    "guardrail_reason": gin.reason,
                    "cost_inr": m.total,
                    "cost_breakdown": m.breakdown(),
                    "config_id": cid,
                    "retrieved_clauses": [],
                    "in_tokens": 0,
                    "out_tokens": 0,
                    "state_summary": prev_state.summary,
                }
            message = gin.sanitized_text

        # Friendly zero-cost handling for introductions, greetings, small talk, thanks, or full policy overview
        def _zero_cost_reply(ans: str, model_tag: str = "friendly", clauses: list[str] | None = None):
            m.record_allocations(tier=0)
            return {
                "answer": ans,
                "tier": 0,
                "model": model_tag,
                "cache_hit": False,
                "guardrail_called": guardrail_called,
                "guardrail_reason": guardrail_reason,
                "cost_inr": m.total,
                "cost_breakdown": m.breakdown(),
                "config_id": cid,
                "retrieved_clauses": clauses or [],
                "in_tokens": 0,
                "out_tokens": 0,
                "state_summary": prev_state.summary,
            }

        intro_m = INTRO_NAME_RE.match(message)
        if intro_m:
            raw_name = re.sub(r"\s+", " ", (intro_m.group(2) or intro_m.group(1)).strip())
            name_tokens = [tok.rstrip(".").lower() for tok in raw_name.split()]
            if name_tokens and all(tok not in NOT_A_NAME for tok in name_tokens):
                had_prior = bool(prev_state.user_name)
                name = raw_name.title()
                prev_state.record_user_name(name)
                prev_state.turn = turn
                save_state(self.rds, prev_state, cid)
                if had_prior:
                    reply = (
                        f"Got it — I'll call you **{name}**! I'll remember your name for our chat. "
                        "How can I help with the expense reimbursement policy?"
                    )
                else:
                    reply = (
                        f"Lovely to meet you, {name}! I'll remember your name for our chat. "
                        "How can I help you with the expense reimbursement policy today?"
                    )
                return _zero_cost_reply(reply, "greeting")

        if RECALL_NAME_RE.match(message):
            names = list(prev_state.recent_names)
            if not names and prev_state.user_name:
                names = [prev_state.user_name]
            if not names:
                reply = "You haven't told me your name yet — what should I call you?"
            elif len(names) == 1:
                reply = f"Of course! Your name is **{names[0]}**. How can I help with your reimbursement query?"
            else:
                current = names[-1]
                earlier = names[:-1]
                earlier_str = " and ".join(earlier) if len(earlier) <= 2 else (", ".join(earlier[:-1]) + f", and {earlier[-1]}")
                reply = (
                    f"Of course! You're currently going by **{current}** "
                    f"(earlier you also mentioned {earlier_str}). How can I help with your reimbursement query?"
                )
            return _zero_cost_reply(reply, "greeting")

        # Capture inline name even when paired with a real question ("I'm Bhrugu, what's the L3 hotel cap?")
        inline_m = INLINE_NAME_RE.search(message)
        if inline_m and inline_m.group(1).lower() not in NOT_A_NAME:
            prev_state.record_user_name(inline_m.group(1).strip().title())

        who = f", {prev_state.user_name}" if prev_state.user_name else ""

        if GREETING_RE.match(message) or HELP_RE.match(message):
            return _zero_cost_reply(
                f"Hey{who}! Welcome to the HR Policy Assistant. I'd be happy to help you check hotel limits, "
                "meal allowances, travel rules, claim deadlines, or approvals — what can I look up for you?",
                "greeting",
            )
        if HOW_ARE_YOU_RE.match(message):
            return _zero_cost_reply(
                f"Doing great, thanks for asking{who}! Always ready to make your expense claims easier — what's on your mind?",
                "greeting",
            )
        if WHO_ARE_YOU_RE.match(message):
            return _zero_cost_reply(
                f"I'm the HR Policy Assistant (a Galent product){who}! Think of me as your quick guide to the company expense reimbursement policy.",
                "greeting",
            )
        if BYE_RE.match(message):
            return _zero_cost_reply(
                f"Take care{who}! Wishing you smooth travels — feel free to drop back in anytime.",
                "greeting",
            )
        if SORRY_RE.match(message):
            return _zero_cost_reply(
                f"No worries at all{who}! Take your time — how can I help?",
                "greeting",
            )
        if THANKS_RE.match(message):
            return _zero_cost_reply(
                f"You're very welcome{who}! Always happy to help — just let me know if anything else comes up.",
                "greeting",
            )
        def _build_policy_summary_reply(tier_tag: int = 0, in_tok: int = 0, out_tok: int = 0) -> dict | None:
            with m.timed("retrieve", tier=tier_tag):
                rows = self.con.execute(
                    "SELECT clause, title, text FROM chunks WHERE domain=%s AND policy_version=%s ORDER BY id",
                    (self.domain, self.version),
                ).fetchall()
            if not rows:
                return None
            bullets = []
            for r in rows:
                raw_txt = re.sub(r"\s+", " ", (r["text"] or "")).strip()
                # Take the first crisp sentence of each clause (dynamic from active policy DB, zero hardcoding)
                first_sent = re.split(r"(?<=[.!?])\s+", raw_txt, maxsplit=1)[0]
                if len(first_sent) > 155:
                    first_sent = first_sent[:152].rsplit(" ", 1)[0] + "…"
                bullets.append(f"- **{r['title']} (Clause {r['clause']}):** {first_sent}")
            ans = (
                f"Here's a quick summary of the active **{self.domain.title()} Policy**{who}:\n\n"
                + "\n".join(bullets)
                + "\n\nAsk about any section with your grade (L1–L5) for exact limits!"
            )
            m.record_allocations(tier=tier_tag)
            prev_state.last_user_msg = message[:140]
            prev_state.last_assistant_brief = make_assistant_brief(ans)
            save_state(self.rds, prev_state, cid)
            return {
                "answer": ans,
                "tier": tier_tag,
                "model": "policy:summary",
                "cache_hit": False,
                "guardrail_called": guardrail_called,
                "guardrail_reason": guardrail_reason,
                "cost_inr": m.total,
                "cost_breakdown": m.breakdown(),
                "config_id": cid,
                "retrieved_clauses": [r["clause"] for r in rows],
                "in_tokens": in_tok,
                "out_tokens": out_tok,
                "state_summary": prev_state.summary,
            }

        if POLICY_OVERVIEW_RE.search(message):
            summary_res = _build_policy_summary_reply(tier_tag=0)
            if summary_res is not None:
                return summary_res

        t0 = time.perf_counter()
        state, confident = extract_slots_regex(message, prev_state)
        slot_dt = (time.perf_counter() - t0) * 1000

        # Cascaded Layer 2 meaning-based small-LLM guardrail (runs at most once per turn):
        #   - On opt-7-final (use_sentence_routing=True): Trigger A uses unified analyze_input_llm()
        #     which screens safety AND normalizes typos/slots in ONE small-LLM call (cutting 2 calls to 1).
        #   - Trigger B: after Tier 0 Rules & Tier 1 Cache miss, before retrieval / OOS / Tier 2/3 RAG.
        llm_guard_checked = False
        aux_in_tok = 0
        aux_out_tok = 0
        eval_msg = message

        def _run_cascaded_llm_guardrail() -> dict | None:
            nonlocal llm_guard_checked, aux_in_tok, aux_out_tok
            if not self.cfg.use_guardrails or llm_guard_checked:
                return None
            llm_guard_checked = True
            tg = time.perf_counter()
            gllm, gmodel, gitok, gotok = guardrails.check_input_llm(message)
            m.record(
                "guard_in",
                llm_cost(gmodel, gitok, gotok),
                tier=2,
                model=gmodel,
                in_tok=gitok,
                out_tok=gotok,
                latency_ms=(time.perf_counter() - tg) * 1000,
            )
            aux_in_tok += gitok
            aux_out_tok += gotok
            if not gllm.allowed:
                m.record_allocations(tier=2)
                return {
                    "answer": gllm.sanitized_text,
                    "tier": 2,
                    "model": f"guardrail:{gllm.reason}",
                    "cache_hit": False,
                    "blocked": True,
                    "guardrail_called": True,
                    "guardrail_reason": gllm.reason,
                    "cost_inr": m.total,
                    "cost_breakdown": m.breakdown(),
                    "config_id": cid,
                    "retrieved_clauses": [],
                    "in_tokens": aux_in_tok,
                    "out_tokens": aux_out_tok,
                    "state_summary": prev_state.summary,
                }
            return None

        if confident:
            m.record("slot", 0.0, tier=0, model="regex", in_tok=0, out_tok=0, latency_ms=slot_dt)
        elif self.cfg.use_sentence_routing and self.cfg.use_guardrails:
            # opt-7-final: ONE unified small-LLM call for safety + typo normalization + full slot extraction
            llm_guard_checked = True
            tg = time.perf_counter()
            gllm, parsed_norm, gmodel, gitok, gotok = guardrails.analyze_input_llm(message, prev_state.summary)
            m.record(
                "guard_in",
                llm_cost(gmodel, gitok, gotok),
                tier=2,
                model=gmodel,
                in_tok=gitok,
                out_tok=gotok,
                latency_ms=(time.perf_counter() - tg) * 1000,
            )
            m.record("slot", 0.0, tier=0, model="unified-normalizer", in_tok=0, out_tok=0, latency_ms=0.0)
            aux_in_tok += gitok
            aux_out_tok += gotok
            if not gllm.allowed:
                m.record_allocations(tier=2)
                return {
                    "answer": gllm.sanitized_text,
                    "tier": 2,
                    "model": f"guardrail:{gllm.reason}",
                    "cache_hit": False,
                    "blocked": True,
                    "guardrail_called": True,
                    "guardrail_reason": gllm.reason,
                    "cost_inr": m.total,
                    "cost_breakdown": m.breakdown(),
                    "config_id": cid,
                    "retrieved_clauses": [],
                    "in_tokens": aux_in_tok,
                    "out_tokens": aux_out_tok,
                    "state_summary": prev_state.summary,
                }
            if parsed_norm.get("is_policy_summary") is True:
                summary_res = _build_policy_summary_reply(tier_tag=2, in_tok=aux_in_tok, out_tok=aux_out_tok)
                if summary_res is not None:
                    return summary_res
            canon_from_llm = str(parsed_norm.get("canonical_query") or "").strip()
            if canon_from_llm:
                eval_msg = canon_from_llm
                # Re-run deterministic regex on typo-corrected canonical query first, then merge LLM slots
                state_re, _ = extract_slots_regex(eval_msg, prev_state)
                state = merge_normalized_slots(state_re, parsed_norm)
            else:
                state = merge_normalized_slots(state, parsed_norm)
        else:
            # Trigger A: screen unrecognized/ambiguous prompts BEFORE slot-extraction LLM
            blocked_res = _run_cascaded_llm_guardrail()
            if blocked_res is not None:
                return blocked_res

            t1 = time.perf_counter()
            state, smodel, sitok, sotok = extract_slots_llm_fallback(message, state)
            m.record(
                "slot",
                llm_cost(smodel, sitok, sotok),
                tier=2,
                model=smodel,
                in_tok=sitok,
                out_tok=sotok,
                latency_ms=(time.perf_counter() - t1) * 1000,
            )
            aux_in_tok += sitok
            aux_out_tok += sotok

        # Build compact contextual query using state slots (no transcript replay)
        rq = build_contextual_query(eval_msg, state)

        # Embed query once
        with m.timed("embed", tier=0, model=self.emb.name) as b:
            qvec = self.emb.embed([rq])[0]
            b["in_tok"] = config.count_tokens(rq)
            b["extra_cost"] = embed_cost(self.emb.name, b["in_tok"])

        canon_q = build_canonical_rule_query(state, eval_msg) if self.cfg.use_sentence_routing else rq
        canon_vec = None

        # Step 5: TIER 0 — Deterministic Rules Engine (with Gate 01 clause verification)
        if self.rules is not None:
            rule_hit = self.rules.evaluate(eval_msg, state)
            if rule_hit is not None:
                if state.is_multi_segment or rule_hit.rule_id == "R-COMBO-STAY-MEALS":
                    verify_k = 3
                elif self.cfg.use_sentence_routing:
                    verify_k = 2
                else:
                    verify_k = 1
                with m.timed("retrieve", tier=0):
                    verified, top_clause, _ = verify_clause_top1(
                        self.con, qvec, rq, self.domain, self.version, rule_hit.source_clause, top_k=verify_k
                    )
                # opt-7-final: if conversational filler obscured clause ranking on raw sentence,
                # verify against the distilled canonical policy intent before abandoning Tier 0!
                if not verified and self.cfg.use_sentence_routing and canon_q != rq:
                    with m.timed("embed", tier=0, model=self.emb.name) as cb:
                        canon_vec = self.emb.embed([canon_q])[0]
                        cb["in_tok"] = config.count_tokens(canon_q)
                        cb["extra_cost"] = embed_cost(self.emb.name, cb["in_tok"])
                    with m.timed("retrieve", tier=0):
                        verified, top_clause, _ = verify_clause_top1(
                            self.con, canon_vec, canon_q, self.domain, self.version, rule_hit.source_clause, top_k=verify_k
                        )
                if verified:
                    m.record_allocations(tier=0)
                    ans_text = f"Sure, {state.user_name}! {rule_hit.answer}" if state.user_name else rule_hit.answer
                    state.last_user_msg = message[:140]
                    state.last_assistant_brief = make_assistant_brief(ans_text)
                    save_state(self.rds, state, cid)
                    return {
                        "answer": ans_text,
                        "tier": 0,
                        "model": f"rules:{rule_hit.rule_id}",
                        "rule_id": rule_hit.rule_id,
                        "cache_hit": False,
                        "guardrail_called": guardrail_called,
                        "guardrail_reason": guardrail_reason,
                        "cost_inr": m.total,
                        "cost_breakdown": m.breakdown(),
                        "config_id": cid,
                        "retrieved_clauses": [top_clause],
                        "in_tokens": aux_in_tok,
                        "out_tokens": aux_out_tok,
                        "state_summary": state.summary,
                    }

        # Step 6: TIER 1 — Entity-Aware Semantic Cache (similarity AND exact slot match AND version match)
        if self.cache is not None:
            with m.timed("cache", tier=1) as b:
                cached = self.cache.lookup(rq, qvec, state)
                # opt-7-final: also probe semantic cache with distilled canonical query for verbose sentences
                if cached is None and self.cfg.use_sentence_routing and canon_q != rq:
                    if canon_vec is None:
                        canon_vec = self.emb.embed([canon_q])[0]
                    cached = self.cache.lookup(canon_q, canon_vec, state)
            if cached is not None:
                # Re-log explicit cache_hit=1 marker row (0 extra cost) for clean SQL reporting
                m.record("cache_hit", 0.0, tier=1, model=cached["cache_type"], cache_hit=1)
                m.record_allocations(tier=1)
                ans_text = f"Here you go, {state.user_name}: {cached['answer']}" if state.user_name else cached["answer"]
                state.last_user_msg = message[:140]
                state.last_assistant_brief = make_assistant_brief(ans_text)
                save_state(self.rds, state, cid)
                return {
                    "answer": ans_text,
                    "tier": 1,
                    "model": cached["cache_type"],
                    "cache_hit": True,
                    "cache_sim": round(cached["sim"], 4),
                    "guardrail_called": guardrail_called,
                    "guardrail_reason": guardrail_reason,
                    "cost_inr": m.total,
                    "cost_breakdown": m.breakdown(),
                    "config_id": cid,
                    "retrieved_clauses": [cached["source_clause"]],
                    "in_tokens": aux_in_tok,
                    "out_tokens": aux_out_tok,
                    "state_summary": state.summary,
                }

        # Trigger B: after Tier 0 Rules & Tier 1 Cache miss, screen before retrieval / OOS / Tier 2/3 RAG
        blocked_res = _run_cascaded_llm_guardrail()
        if blocked_res is not None:
            return blocked_res

        # Step 7: Retrieve + Rerank
        if self.cfg.use_hybrid_rerank:
            with m.timed("retrieve", tier=2):
                candidates = hybrid_search(
                    self.con, qvec, rq, domain=self.domain, version=self.version, top_k=self.cfg.top_k_retrieve
                )
            if self.reranker is None:
                self.reranker = get_reranker()
            top_n = 4 if (state.category == "trip_options" or state.is_multi_segment) else self.cfg.top_n_rerank
            with m.timed("rerank", tier=2, model=self.reranker.name):
                hits = self.reranker.rerank(rq, candidates, top_n=top_n)
        else:
            with m.timed("retrieve", tier=3):
                hits = store.search_vector(self.con, qvec, top_k=self.cfg.top_k_retrieve)

        retrieved_clauses = [h["clause"] for h in hits]
        top_rerank_prob = float(hits[0].get("rerank_prob", 1.0)) if hits else 0.0
        top_vec_sim = float(hits[0].get("vec_sim", hits[0].get("sim", 1.0))) if hits else 0.0

        # Safe retrieval-verified out-of-scope refusal:
        # If a newly uploaded PDF actually covers a topic strongly (high vec_sim + rerank_prob),
        # let RAG answer it instead of blindly refusing on legacy OOS keywords!
        # With fixed single-sigmoid rerank_prob in [0, 1], off-topic queries score vec_sim < 0.56 and rerank_prob < 0.05.
        strongly_covered = top_vec_sim >= 0.58 and top_rerank_prob >= 0.45
        if self.cfg.use_model_router and (
            (state.is_oos and not strongly_covered)
            or (top_vec_sim < 0.56 and top_rerank_prob < 0.05)
        ):
            m.record_allocations(tier=2)
            state.last_user_msg = message[:140]
            state.last_assistant_brief = make_assistant_brief(OOS_REPLY)
            save_state(self.rds, state, cid)
            return {
                "answer": OOS_REPLY,
                "tier": 2,
                "model": "router:oos_refusal",
                "cache_hit": False,
                "guardrail_called": guardrail_called,
                "guardrail_reason": guardrail_reason,
                "cost_inr": m.total,
                "cost_breakdown": m.breakdown(),
                "config_id": cid,
                "retrieved_clauses": retrieved_clauses,
                "in_tokens": aux_in_tok,
                "out_tokens": aux_out_tok,
                "state_summary": state.summary,
            }

        # Assemble compact context (structured state + one-line summary, NO transcript replay)
        cleaned_blocks = []
        for h in hits:
            body = guardrails.sanitize_chunk_text(h["text"])[0] if self.cfg.use_guardrails else h["text"]
            cleaned_blocks.append(f"[Clause {h['clause']} - {h['title']}]\n{body}")
        context = "\n\n".join(cleaned_blocks)
        system_prompt = COMPRESSED_SYSTEM if self.cfg.use_compressed_prompt else VERBOSE_SYSTEM
        name_note = f" | user_name={state.user_name}" if state.user_name else ""
        prior_ctx = ""
        if prev_state.last_user_msg and prev_state.last_assistant_brief:
            prior_ctx = (
                f"\nPRIOR TURN: User asked: \"{prev_state.last_user_msg}\" | "
                f"Assistant answered: \"{prev_state.last_assistant_brief}\""
            )
        state_block = f"STATE: {state.summary}{name_note}{prior_ctx}"
        user_prompt = f"CONTEXT:\n{context}\n\n{state_block}\n\nQUESTION: {message}"

        ctx_tok = config.count_tokens(state_block)
        m.record("context", 0.0, tier=2 if self.cfg.use_model_router else 3, in_tok=ctx_tok)

        # Step 8 & 9: TIER 2 (Small LLM) -> escalate to TIER 3 (Large LLM) only if low confidence or grounding fails
        tier_used = 3
        model = config.resolve_model("large")
        text, itok, otok = "", 0, 0

        if self.cfg.use_model_router:
            small_model = config.resolve_model("small")
            t0 = time.perf_counter()
            stext, sitok, sotok = llm.complete(
                small_model, system_prompt, user_prompt, max_tokens=self.cfg.max_output_tokens, temperature=0.0
            )
            m.record(
                "llm",
                llm_cost(small_model, sitok, sotok),
                tier=2,
                model=small_model,
                in_tok=sitok,
                out_tok=sotok,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
            grounded = _check_grounded(stext, retrieved_clauses)
            if self.cfg.use_sentence_routing:
                confident_retrieval = (
                    top_rerank_prob >= 0.15
                    or top_vec_sim >= 0.58
                    or ("contact hr" in stext.lower())
                )
            else:
                confident_retrieval = top_rerank_prob >= 0.25 or ("contact hr" in stext.lower())
            if grounded and confident_retrieval:
                tier_used, model, text, itok, otok = 2, small_model, stext, sitok, sotok
            else:
                # Escalate to Tier 3 Large LLM
                t1 = time.perf_counter()
                ltext, litok, lotok = llm.complete(
                    model, system_prompt, user_prompt, max_tokens=1024, temperature=0.0
                )
                m.record(
                    "llm",
                    llm_cost(model, litok, lotok),
                    tier=3,
                    model=model,
                    in_tok=litok,
                    out_tok=lotok,
                    latency_ms=(time.perf_counter() - t1) * 1000,
                )
                tier_used, text, itok, otok = 3, ltext, litok, lotok
        else:
            t0 = time.perf_counter()
            text, itok, otok = llm.complete(
                model, system_prompt, user_prompt, max_tokens=self.cfg.max_output_tokens, temperature=0.0
            )
            m.record(
                "llm",
                llm_cost(model, itok, otok),
                tier=3,
                model=model,
                in_tok=itok,
                out_tok=otok,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        # Output Guardrail (Principle 14: metered into cost_log, never cut)
        if self.cfg.use_guardrails:
            with m.timed("guard_out", tier=tier_used, model="presidio+regex"):
                gout = guardrails.check_output(text)
            if not gout.allowed or gout.pii_entities:
                guardrail_called = True
                guardrail_reason = gout.reason or f"output_pii:{','.join(gout.pii_entities or [])}"
            text = gout.sanitized_text

        # Write-through to Tier 1 entity-aware cache for verified, grounded, non-PII generic policy answers
        if (
            self.cache is not None
            and not had_pii
            and not state.user_name
            and not state.is_multi_segment
            and _check_grounded(text, retrieved_clauses)
            and "contact hr" not in text.lower()
        ):
            cited = CLAUSE_CITE_RE.findall(text)
            src_clause = cited[0] if cited else (retrieved_clauses[0] if retrieved_clauses else "")
            self.cache.put(rq, qvec, state, text, src_clause)

        m.record_allocations(tier=tier_used)
        state.last_user_msg = message[:140]
        state.last_assistant_brief = make_assistant_brief(text)
        save_state(self.rds, state, cid)

        return {
            "answer": text,
            "tier": tier_used,
            "model": model,
            "cache_hit": False,
            "blocked": bool(guardrail_reason == "system_prompt_leak"),
            "guardrail_called": guardrail_called,
            "guardrail_reason": guardrail_reason,
            "cost_inr": m.total,
            "cost_breakdown": m.breakdown(),
            "config_id": cid,
            "retrieved_clauses": retrieved_clauses,
            "in_tokens": itok + aux_in_tok,
            "out_tokens": otok + aux_out_tok,
            "state_summary": state.summary,
        }
