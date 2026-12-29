"""
Export copyright-safe, model-blinded human-audit workbooks for the public GitHub release:
  1. BLIND_HUMAN_AUDIT_WORKBOOK_CS100_PUBLIC.tsv:
     Strips copyrighted abstract excerpts from CS100 while preserving blind_id, formula_cn,
     disease_name, first_year, evidence_ids, direct PubMed/CT.gov URLs, and empty human
     adjudication columns (private mapping kept outside the public release).
  2. BLIND_HUMAN_AUDIT_PRIORITY_37DISC_77EXT_PUBLIC.tsv:
     Shuffled, model-blinded priority workbook covering the 37 Stage-8 vs. Stage-14C
     discordant Cold-Start pairs plus the 77 Gen-1 external original hits (no model arm,
     no LLM scores, no copyrighted abstracts; direct PubMed/CT.gov/CNKI titles/IDs only).
"""

import csv
import json
import os
import random
from pathlib import Path

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
R14 = ROOT / "results/stage14_multi_reviewer_revision"
R15 = ROOT / "results/stage15_v12_revision"
R15.mkdir(parents=True, exist_ok=True)


def export_cs100_public():
    src = R14 / "BLIND_HUMAN_AUDIT_WORKBOOK_CS100.tsv"
    dst = R15 / "BLIND_HUMAN_AUDIT_WORKBOOK_CS100_PUBLIC.tsv"
    keep_cols = [
        "blind_id", "cohort", "formula_cn", "disease_name", "first_year",
        "evidence_ids", "direct_urls",
        "human_formula_match", "human_disease_match", "human_evidence_type", "human_notes",
    ]
    rows = list(csv.DictReader(src.open(encoding="utf-8-sig"), delimiter="\t"))
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keep_cols, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keep_cols})
    print(f"Exported {len(rows)} copyright-safe blinded rows -> {dst.name}")


def export_priority_37_plus_77():
    # 1. 37 discordant CS pairs between Stage 8 twin audit and Stage 14C cs466 audit
    tw = {(int(r["p_idx"]), int(r["d_idx"])): r
          for r in csv.DictReader((ROOT / "results/stage8_holistic_proof/verified_twin_audit_all896.tsv").open(encoding="utf-8-sig"), delimiter="\t")
          if "cold_start" in r["splits"]}
    cs = {(int(r["p_idx"]), int(r["d_idx"])): r
          for r in csv.DictReader((R14 / "cs466_full_verbatim_audit.tsv").open(encoding="utf-8-sig"), delimiter="\t")}
    items = []
    for k in sorted(set(tw) & set(cs)):
        r8, r14 = tw[k], cs[k]
        s8_orig = (r8["consensus_valid_orig_only"] == "True" and r8["consensus_valid_all"] == "True"
                   and r8["qwen_evidence"] == "has_results" and r8["deepseek_evidence"] == "has_results")
        s14_orig = (r14["dual_orig_empirical"] == "True")
        if s8_orig != s14_orig:
            evs = [e for e in r14["evidence_ids"].split("|") if e]
            urls = [f"https://pubmed.ncbi.nlm.nih.gov/{e.split(':')[1]}/" if e.startswith("PMID:")
                    else f"https://clinicaltrials.gov/study/{e}" for e in evs]
            items.append({
                "cohort": "CS_37_CrossAudit_Discordant",
                "formula_cn": r14["prescription_cn"],
                "disease_name": r14["disease_name"],
                "evidence_ids": "|".join(evs),
                "direct_urls": " | ".join(urls),
                "_private_key": {"source": "cs_37_discordant", "p_idx": k[0], "d_idx": k[1]},
            })

    # 2. 77 Gen-1 WF vs kNN original hits (blinded: no arm/side revealed!)
    pa = list(csv.DictReader((ROOT / "results/stage11_code_audit_revision/stage11c_pair_level_reconciled.tsv").open(encoding="utf-8-sig"), delimiter="\t"))
    st = list(csv.DictReader((ROOT / "results/stage11_code_audit_revision/stage11c_study_level_ledger.tsv").open(encoding="utf-8-sig"), delimiter="\t"))
    pair_evs = {}
    for r in st:
        if r["dual_orig_any"] == "True":
            pk = (int(r["p_idx"]), int(r["d_idx"]))
            pair_evs.setdefault(pk, []).append(r["study_id"])
    ext_cnt = 0
    for r in pa:
        if r["comparison"] == "WF_vs_kNN_316" and r["study_orig_any"] == "True":
            pk = (int(r["p_idx"]), int(r["d_idx"]))
            evs = sorted(set(pair_evs.get(pk, [])))
            urls = [f"https://pubmed.ncbi.nlm.nih.gov/{e.split(':')[1]}/" if e.startswith("PMID:")
                    else (f"https://clinicaltrials.gov/study/{e}" if e.startswith("NCT") else e) for e in evs]
            items.append({
                "cohort": "Ext30_77_Original_Hits",
                "formula_cn": r.get("formula_cn", r.get("prescription_cn", "")),
                "disease_name": r["disease_name"],
                "evidence_ids": "|".join(evs),
                "direct_urls": " | ".join(urls),
                "_private_key": {"source": "ext_77_orig", "p_idx": pk[0], "d_idx": pk[1], "side": r["side"]},
            })
            ext_cnt += 1

    assert len(items) == 37 + 77, f"Expected 114 items (37+77), got {len(items)} (ext={ext_cnt})"
    rng = random.Random(20261229)
    rng.shuffle(items)

    pub_path = R15 / "BLIND_HUMAN_AUDIT_PRIORITY_114_PUBLIC.tsv"
    priv_path = R15 / "BLIND_HUMAN_AUDIT_PRIORITY_114_KEY_PRIVATE.json"
    cols = [
        "blind_id", "cohort", "formula_cn", "disease_name", "evidence_ids", "direct_urls",
        "human_formula_match", "human_disease_match", "human_evidence_type", "human_notes",
    ]
    priv_map = {}
    with pub_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for idx, it in enumerate(items, 1):
            bid = f"PRI_{idx:03d}"
            priv_map[bid] = it["_private_key"]
            w.writerow({
                "blind_id": bid,
                "cohort": it["cohort"],
                "formula_cn": it["formula_cn"],
                "disease_name": it["disease_name"],
                "evidence_ids": it["evidence_ids"],
                "direct_urls": it["direct_urls"],
                "human_formula_match": "",
                "human_disease_match": "",
                "human_evidence_type": "",
                "human_notes": "",
            })
    priv_path.write_text(json.dumps(priv_map, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported 114 (37 discordant + 77 external orig) copyright-safe blinded rows -> {pub_path.name}")


if __name__ == "__main__":
    export_cs100_public()
    export_priority_37_plus_77()
