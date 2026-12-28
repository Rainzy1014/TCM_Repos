"""
Stage 14A (Part 1): Complete Paginated PubMed Retrieval for ALL 26 Truncated Formulas (pubmed_total > 80)
and Exact Before-vs-After Uncapped Temporal Split Audit.

Directly addresses the multi-reviewer P0 finding that pipeline/03_harvest_clinical_pd_labels.py used
`max_pmids=80` sorted by reverse publication date, affecting 26 formulas (334/907 Temporal test pairs).
Also removes the fallback `not bool(art_uis & INSILICO_MESH_UIS)` branch, requiring affirmative clinical
or experimental MeSH/PublicationType evidence, and records both print PubDate year and electronic ArticleDate year.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
# Import exact query builder & disease matcher from Step 3 (no modifications to original matcher)
import importlib.util

spec = importlib.util.spec_from_file_location("step3", ROOT / "pipeline/03_harvest_clinical_pd_labels.py")
step3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step3)

CACHE_ORIG = ROOT / "data/raw/clinical_cache/formula_clinical_cache.jsonl"
CACHE_26 = ROOT / "data/raw/clinical_cache/formula_clinical_cache_uncapped_26.jsonl"
OUT_DIR = ROOT / "results/stage14_multi_reviewer_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GROUNDED_MESH_UIS = {
    "D006801",  # Humans
    "D000818",  # Animals
    "D051381",  # Rats
    "D051379",  # Mice
    "D004195",  # Disease Models, Animal
    "D016032",  # Randomized Controlled Trials as Topic
    "D016896",  # Treatment Outcome
}


def http_get(url: str, timeout: int = 30, retries: int = 4) -> bytes:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TCM-Bioinfo-Research/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            if attempt == retries:
                raise
            time.sleep(1.2 * (attempt + 1))
    return b""


def fetch_all_pmids_paginated(pm_query: str) -> tuple[int, list[str]]:
    all_pmids: list[str] = []
    retstart = 0
    page_size = 500
    total_count = 0
    while True:
        step3.ncbi_throttle(0.36)
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            f"db=pubmed&term={urllib.parse.quote(pm_query)}&retstart={retstart}&retmax={page_size}&sort=pub+date&retmode=json"
        )
        data = json.loads(http_get(url))
        res = data.get("esearchresult", {})
        total_count = int(res.get("count", 0))
        batch = res.get("idlist", [])
        if not batch:
            break
        all_pmids.extend(batch)
        retstart += len(batch)
        if retstart >= total_count:
            break
    # Deduplicate preserving order
    seen = set()
    uniq = []
    for p in all_pmids:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return total_count, uniq


def fetch_pubmed_articles_batched(pmids: list[str], batch_size: int = 150) -> list[dict]:
    articles: list[dict] = []
    for i in range(0, len(pmids), batch_size):
        chunk = pmids[i : i + batch_size]
        step3.ncbi_throttle(0.38)
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
            f"db=pubmed&id={','.join(chunk)}&retmode=xml"
        )
        xml_bytes = http_get(url, timeout=45)
        root = ET.fromstring(xml_bytes)
        for art in root.findall(".//PubmedArticle"):
            pmid_el = art.find(".//MedlineCitation/PMID")
            pmid = pmid_el.text.strip() if pmid_el is not None and pmid_el.text else ""
            pub_year = None
            for yp in [
                ".//Article/Journal/JournalIssue/PubDate/Year",
                ".//Article/ArticleDate/Year",
                ".//MedlineCitation/DateCompleted/Year",
            ]:
                el = art.find(yp)
                if el is not None and el.text and el.text.isdigit():
                    pub_year = int(el.text)
                    break
            if pub_year is None:
                md = art.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
                if md is not None and md.text:
                    m = re.search(r"(19|20)\d{2}", md.text)
                    if m:
                        pub_year = int(m.group(0))

            # Also record electronic ArticleDate year when present
            elec_year = None
            for ad in art.findall(".//Article/ArticleDate"):
                y_el = ad.find("Year")
                if y_el is not None and y_el.text and y_el.text.isdigit():
                    ey = int(y_el.text)
                    elec_year = ey if elec_year is None else min(elec_year, ey)

            earliest_year = pub_year
            if elec_year is not None and (earliest_year is None or elec_year < earliest_year):
                earliest_year = elec_year

            pub_types = [
                pt.text.strip()
                for pt in art.findall(".//PublicationTypeList/PublicationType")
                if pt.text
            ]
            meshes = []
            for mh in art.findall(".//MeshHeadingList/MeshHeading/DescriptorName"):
                ui = mh.attrib.get("UI", "").strip()
                term = (mh.text or "").strip()
                if ui and term:
                    meshes.append((ui, term))
            if pmid and pub_year and meshes:
                articles.append({
                    "pmid": pmid,
                    "year": pub_year,
                    "elec_year": elec_year,
                    "earliest_year": earliest_year,
                    "pub_types": pub_types,
                    "meshes": meshes,
                })
    return articles


def main():
    t0 = time.time()
    orig_recs = {}
    for line in CACHE_ORIG.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            orig_recs[r["prescription_id"]] = r

    capped_pids = sorted(
        [pid for pid, r in orig_recs.items() if r.get("pubmed_total", 0) > 80],
        key=lambda pid: -orig_recs[pid]["pubmed_total"],
    )
    print(f"Original cached formulas: {len(orig_recs)} | Capped (>80): {len(capped_pids)}")

    # Load resumable uncapped cache for the 26 formulas
    uncapped_26 = {}
    if CACHE_26.exists():
        for line in CACHE_26.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                uncapped_26[r["prescription_id"]] = r
        print(f"Resumed {len(uncapped_26)}/26 uncapped formulas from {CACHE_26.name}")

    df_p = pd.read_csv(ROOT / "data/processed/prescriptions.tsv", sep="\t")
    pid_to_cn = dict(zip(df_p["prescription_id"], df_p["name_cn"]))
    pid_to_py = dict(zip(df_p["prescription_id"], df_p["name_pinyin"]))

    with open(CACHE_26, "a", encoding="utf-8") as cf:
        for idx, pid in enumerate(capped_pids, 1):
            if pid in uncapped_26:
                continue
            cn = pid_to_cn[pid]
            pm_q, ct_q = step3.build_formula_queries(cn)
            total_pm, pmids = fetch_all_pmids_paginated(pm_q)
            articles = fetch_pubmed_articles_batched(pmids, batch_size=150)
            rec = {
                "prescription_id": pid,
                "name_cn": cn,
                "name_pinyin": pid_to_py.get(pid, ""),
                "pubmed_total_orig": orig_recs[pid]["pubmed_total"],
                "pubmed_total_uncapped": total_pm,
                "pmids_fetched_count": len(pmids),
                "articles": articles,
                "trials": orig_recs[pid].get("trials", []),
            }
            uncapped_26[pid] = rec
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cf.flush()
            yrs = [a["year"] for a in articles]
            print(
                f"  [{idx:2d}/26] {cn:8s} ({pid}) | orig={len(orig_recs[pid]['articles']):2d} -> "
                f"uncapped={len(articles):3d} (pmids={len(pmids)}/{total_pm}) | yrs={min(yrs) if yrs else None}-{max(yrs) if yrs else None}",
                flush=True,
            )

    # Merge uncapped 26 + already-uncapped 1,231
    merged = {}
    for pid, r in orig_recs.items():
        if pid in uncapped_26:
            merged[pid] = uncapped_26[pid]
        else:
            merged[pid] = r

    # Rebuild full uncapped label table using STRICT AFFIRMATIVE grounded filter (NO fallback branch!)
    match_disease, idx_to_name = step3.build_disease_matcher()
    edge_agg = defaultdict(
        lambda: {
            "pub_years": [],
            "earliest_years": [],
            "pmids": [],
            "ncts": [],
            "clinical_pmids": 0,
            "affirmative_pmids": 0,
            "mesh_terms": set(),
        }
    )

    for pid, rec in merged.items():
        for art in rec.get("articles", []):
            yr = art["year"]
            eyr = art.get("earliest_year", yr)
            pmid = art["pmid"]
            art_uis = {ui for ui, _ in art.get("meshes", [])}
            is_clin = any(
                any(k in pt.lower() for k in ["clinical trial", "randomized", "meta-analysis", "observational"])
                for pt in art.get("pub_types", [])
            )
            # STRICT AFFIRMATIVE ONLY (removed fallback `not bool(art_uis & INSILICO_MESH_UIS)`)
            is_affirmative = is_clin or bool(art_uis & GROUNDED_MESH_UIS)
            if not is_affirmative:
                continue

            matched_d = set()
            for ui, term in art.get("meshes", []):
                d_idx = match_disease(ui, term)
                if d_idx is not None and d_idx not in matched_d:
                    matched_d.add(d_idx)
                    st = edge_agg[(pid, d_idx)]
                    st["pub_years"].append(yr)
                    st["earliest_years"].append(eyr)
                    st["pmids"].append(f"PMID:{pmid}")
                    if is_clin:
                        st["clinical_pmids"] += 1
                    st["affirmative_pmids"] += 1
                    st["mesh_terms"].add(term)

        for tr in rec.get("trials", []):
            yr = tr["year"]
            nct = tr["nct_id"]
            matched_d = set()
            for ui, term in tr.get("meshes", []):
                d_idx = match_disease(ui, term)
                if d_idx is not None and d_idx not in matched_d:
                    matched_d.add(d_idx)
                    st = edge_agg[(pid, d_idx)]
                    st["pub_years"].append(yr)
                    st["earliest_years"].append(yr)
                    st["ncts"].append(nct)
                    st["mesh_terms"].add(term)

    rows = []
    for (pid, d_idx), st in edge_agg.items():
        n_pm = len(set(st["pmids"]))
        n_ct = len(set(st["ncts"]))
        first_pub = min(st["pub_years"])
        first_earl = min(st["earliest_years"])
        last_pub = max(st["pub_years"])
        tier = (
            "clinical_trial"
            if n_ct > 0
            else ("pubmed_clinical" if st["clinical_pmids"] > 0 else "pubmed_experimental_or_obs")
        )
        ev_ids = sorted(set(st["ncts"]))[:5] + sorted(set(st["pmids"]))[:5]
        rows.append({
            "prescription_id": pid,
            "prescription_cn": pid_to_cn.get(pid, ""),
            "disease_idx": int(d_idx),
            "disease_name": idx_to_name.get(d_idx, ""),
            "first_year": first_pub,
            "first_year_earliest": first_earl,
            "last_year": last_pub,
            "num_pubmed": n_pm,
            "num_grounded_pubmed": st["affirmative_pmids"],
            "num_trials": n_ct,
            "num_clinical_pubmed": st["clinical_pmids"],
            "evidence_tier": tier,
            "matched_mesh": "|".join(sorted(st["mesh_terms"])[:3]),
            "evidence_ids": "|".join(ev_ids),
            "was_capped_26": pid in uncapped_26,
        })

    df_unc = pd.DataFrame(rows).sort_values(
        ["prescription_id", "first_year", "num_trials", "num_pubmed"],
        ascending=[True, True, False, False],
    )
    unc_tsv = OUT_DIR / "labels_prescription_disease_uncapped.tsv"
    df_unc.to_csv(unc_tsv, sep="\t", index=False)

    # Exact before-vs-after diff against original 1,744 pairs
    df_orig = pd.read_csv(ROOT / "data/processed/labels_prescription_disease_clinical.tsv", sep="\t")
    df_d = pd.read_csv(ROOT / "data/processed/diseases.tsv", sep="\t")
    p_map = {pid: i for i, pid in enumerate(df_p["prescription_id"])}
    d_map = {int(did): i for i, did in enumerate(df_d["disease_idx"])}

    orig_map = {(r.prescription_id, int(r.disease_idx)): int(r.first_year) for r in df_orig.itertuples(index=False)}
    unc_pub_map = {(r.prescription_id, int(r.disease_idx)): int(r.first_year) for r in df_unc.itertuples(index=False)}
    unc_earl_map = {(r.prescription_id, int(r.disease_idx)): int(r.first_year_earliest) for r in df_unc.itertuples(index=False)}

    orig_keys = set(orig_map.keys())
    unc_keys = set(unc_pub_map.keys())
    shared_keys = orig_keys & unc_keys
    new_keys = unc_keys - orig_keys
    lost_keys = orig_keys - unc_keys

    shifted_any_pub = [k for k in shared_keys if unc_pub_map[k] < orig_map[k]]
    orig_temp_test = [k for k in orig_keys if orig_map[k] >= 2023]
    orig_temp_test_capped = [k for k in orig_temp_test if k[0] in uncapped_26]
    temp_shifted_to_le2022_pub = [k for k in orig_temp_test if k in unc_pub_map and unc_pub_map[k] <= 2022]
    temp_shifted_to_le2021_pub = [k for k in orig_temp_test if k in unc_pub_map and unc_pub_map[k] <= 2021]
    temp_shifted_to_le2022_earl = [k for k in orig_temp_test if k in unc_earl_map and unc_earl_map[k] <= 2022]

    # Build rebuilt uncapped Temporal split (mapped to graph integer p, d indices)
    def build_temporal_split(year_col: str) -> dict:
        tr, va, te = defaultdict(list), defaultdict(list), defaultdict(list)
        seen = set()
        for r in df_unc.itertuples(index=False):
            if r.prescription_id not in p_map or int(r.disease_idx) not in d_map:
                continue
            p_i, d_i = p_map[r.prescription_id], d_map[int(r.disease_idx)]
            if (p_i, d_i) in seen:
                continue
            seen.add((p_i, d_i))
            yr = int(getattr(r, year_col))
            if yr <= 2021:
                tr[str(p_i)].append(d_i)
            elif yr == 2022:
                va[str(p_i)].append(d_i)
            else:
                te[str(p_i)].append(d_i)
        return {"train": dict(tr), "val": dict(va), "test": dict(te)}

    split_pub = build_temporal_split("first_year")
    split_earl = build_temporal_split("first_year_earliest")
    (OUT_DIR / "temporal_uncapped_pubyear_split.json").write_text(json.dumps(split_pub, indent=2), encoding="utf-8")
    (OUT_DIR / "temporal_uncapped_earliest_split.json").write_text(json.dumps(split_earl, indent=2), encoding="utf-8")

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "capped_formulas_count": len(capped_pids),
        "orig_total_pairs": len(orig_keys),
        "uncapped_total_pairs": len(unc_keys),
        "shared_pairs": len(shared_keys),
        "newly_recovered_historical_pairs": len(new_keys),
        "new_pairs_le2022": sum(1 for k in new_keys if unc_pub_map[k] <= 2022),
        "new_pairs_ge2023": sum(1 for k in new_keys if unc_pub_map[k] >= 2023),
        "lost_pairs_after_removing_fallback": len(lost_keys),
        "shared_pairs_with_earlier_pub_year": len(shifted_any_pub),
        "orig_temporal_test_total": len(orig_temp_test),
        "orig_temporal_test_from_26_capped": len(orig_temp_test_capped),
        "orig_temporal_test_shifted_to_le2022_pub": len(temp_shifted_to_le2022_pub),
        "orig_temporal_test_shifted_to_le2021_pub": len(temp_shifted_to_le2021_pub),
        "orig_temporal_test_shifted_to_le2022_earliest": len(temp_shifted_to_le2022_earl),
        "rebuilt_temporal_pubyear": {
            "train_pairs": sum(len(v) for v in split_pub["train"].values()),
            "val_pairs": sum(len(v) for v in split_pub["val"].values()),
            "test_pairs": sum(len(v) for v in split_pub["test"].values()),
            "test_formulas": len(split_pub["test"]),
        },
        "rebuilt_temporal_earliest": {
            "train_pairs": sum(len(v) for v in split_earl["train"].values()),
            "val_pairs": sum(len(v) for v in split_earl["val"].values()),
            "test_pairs": sum(len(v) for v in split_earl["test"].values()),
            "test_formulas": len(split_earl["test"]),
        },
    }
    (OUT_DIR / "stage14a_uncapped_pubmed_diff.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 14A UNCAPPED PUBMED DIFF SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
