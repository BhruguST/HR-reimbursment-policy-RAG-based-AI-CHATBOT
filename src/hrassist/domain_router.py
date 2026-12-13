"""Lightweight Domain Classifier (Section 4.2 Step 4 & Section 11):
Routes queries to the right HR domain pack using keyword hits + bge-small description similarity,
and flags low-confidence / cross-domain queries for multi-domain retrieval & Tier 3 escalation.
"""
from dataclasses import dataclass

import numpy as np
import yaml

from . import config
from .embed import get_embedder


@dataclass
class DomainRoute:
    domain: str
    confidence: float
    multi_domain: bool = False
    candidate_domains: list[str] | None = None


class DomainClassifier:
    def __init__(self):
        self.domains: list[dict] = []
        ddir = config.ROOT / "domains"
        for sub in sorted(ddir.iterdir()):
            cfg_path = sub / "domain.yaml"
            if sub.is_dir() and cfg_path.exists():
                d = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                self.domains.append({
                    "name": d["name"],
                    "description": d.get("description", d["name"]),
                    "keywords": [k.lower() for k in d.get("keywords", [])],
                    "model_pin": d.get("model", "any"),
                })
        emb = get_embedder()
        descs = [f"{d['name']}: {d['description']} ({', '.join(d['keywords'])})" for d in self.domains]
        self.mat = emb.embed(descs) if descs else np.zeros((0, 384), dtype=np.float32)

    def classify(self, message: str, qvec: np.ndarray | None = None) -> DomainRoute:
        if not self.domains:
            return DomainRoute(domain="reimbursement", confidence=1.0)
        low = message.lower()
        if qvec is None:
            qvec = get_embedder().embed([message])[0]

        sims = self.mat @ qvec.astype(np.float32)
        scores = []
        for idx, d in enumerate(self.domains):
            kw_hits = sum(1 for kw in d["keywords"] if kw in low)
            kw_bonus = min(0.35, kw_hits * 0.18)
            scores.append((float(sims[idx]) + kw_bonus, d["name"], kw_hits))

        scores.sort(reverse=True)
        top_score, top_domain, _ = scores[0]
        if len(scores) >= 2:
            second_score, second_domain, second_hits = scores[1]
            # Cross-domain question (e.g. "I travelled during approved leave, can I claim the hotel?")
            if second_hits > 0 and (top_score - second_score) < 0.14:
                return DomainRoute(
                    domain=top_domain,
                    confidence=round(top_score, 4),
                    multi_domain=True,
                    candidate_domains=[top_domain, second_domain],
                )
        return DomainRoute(domain=top_domain, confidence=round(top_score, 4), candidate_domains=[top_domain])
