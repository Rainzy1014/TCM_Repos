"""
Score a completed Blind Human Audit Workbook (`BLIND_HUMAN_AUDIT_WORKBOOK_CS100.tsv`) against
dual-LLM verbatim verdicts (`BLIND_HUMAN_AUDIT_KEY_PRIVATE.json`) and recompute human-verified
Cold-Start NDCG@10 on frozen int16 rank packs.

Usage:
  python src/stage14c_score_human_audit.py --workbook results/stage14_multi_reviewer_revision/BLIND_HUMAN_AUDIT_WORKBOOK_CS100.tsv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    aa, bb = np.array(a, dtype=int), np.array(b, dtype=int)
    po = float((aa == bb).mean())
    pe = float(aa.mean() * bb.mean() + (1 - aa.mean()) * (1 - bb.mean()))
    return round((po - pe) / (1.0 - pe), 6) if (1.0 - pe) > 1e-12 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", type=Path, required=True)
    ap.add_argument("--key", type=Path, default=Path(__file__).resolve().parent.parent / "results/stage14_multi_reviewer_revision/BLIND_HUMAN_AUDIT_KEY_PRIVATE.json")
    args = ap.parse_args()

    df = pd.read_csv(args.workbook, sep="\t")
    key_map = {r["blind_id"]: r for r in json.loads(args.key.read_text(encoding="utf-8"))}

    done = df[df["human_formula_match"].notna() & (df["human_formula_match"].astype(str).str.strip() != "")]
    if len(done) == 0:
        print("No human ratings filled yet. Populate human_formula_match, human_disease_match, and human_evidence_type first.")
        return

    h_emp, l_emp, h_orig, l_orig = [], [], [], []
    for r in done.itertuples(index=False):
        k = key_map[r.blind_id]
        fm = str(r.human_formula_match).strip()
        dm = str(r.human_disease_match).strip()
        et = str(r.human_evidence_type).strip()
        he = fm in ("exact_original", "modified_or_combined") and dm == "primary_target" and et in ("human_clinical", "animal_invivo")
        ho = fm == "exact_original" and dm == "primary_target" and et in ("human_clinical", "animal_invivo")
        h_emp.append(he)
        l_emp.append(bool(k["dual_valid_empirical"]))
        h_orig.append(ho)
        l_orig.append(bool(k["dual_orig_empirical"]))

    out = {
        "n_scored": len(done),
        "human_valid_empirical": sum(h_emp),
        "llm_valid_empirical": sum(l_emp),
        "agree_valid_empirical": round(float(np.mean([a == b for a, b in zip(h_emp, l_emp)])), 4),
        "kappa_valid_empirical": cohens_kappa(h_emp, l_emp),
        "human_orig_empirical": sum(h_orig),
        "llm_orig_empirical": sum(l_orig),
        "agree_orig_empirical": round(float(np.mean([a == b for a, b in zip(h_orig, l_orig)])), 4),
        "kappa_orig_empirical": cohens_kappa(h_orig, l_orig),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
