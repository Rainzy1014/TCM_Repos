"""
Stage 18C (v1.5):
  1. Pre-Specified Disjoint Stratified 30-Formula 4-Arm External Retrospective Audit (Gen-3):
     - Disjoint from Gen-1/Gen-2 dev-30 (0/30 overlap); 30 distinct Herb-Jaccard <0.50 families;
       stratified 15 Top-1 Unrecognized + 15 Top-1 Recognized across degree strata (seed=2026).
     - All 4 arms (Ridge+B2, Ridge+A1-untrunc, 1L-Linear HGT+B2, Herb-IDF kNN) trained on the
       IDENTICAL rebuilt 1,911-pair Temporal training set (949 pairs, <=2021), masking ALL <=2022
       labels under the updated 1,911-pair DB + DOID relatives within 1,162 eligible DOIDs.
     - Audits the COMPLETE deduplicated union of ALL 4 arms' Top-10 nominations (all 1,200 slots),
       enabling both true absolute verified hit rates (Hits/300) and exact pairwise contrasts.
     - Uniform 3-source retrieval (PubMed + EuropePMC + ClinicalTrials.gov v2), deterministic
       pinyin alias rules, zero silent channel errors, deterministic preprint exclusion, and
       blinded dual-LLM adjudication (qwen4-max + deepseek-v3, T=0.0) with literal quote grounding.
  2. Fresh Seed=2026 Random-30 Provenance Audit of the Rebuilt 833-Pair Uncapped Temporal Split.
"""

import csv
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import requests
import torch

ROOT = Path(os.environ.get("TCM_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_real_tcm_benchmark
from stage2_llm_extract import load_api_config
from stage7a_label_and_disagreement_audit import cohens_kappa
from stage9a_freeze_repositioning_lists import get_related_doids, load_doid_hierarchy
from stage11c_study_level_bilingual_audit import (
    bh_fdr,
    call_study_judge,
    check_verbatim_grounding_detailed,
    holm_bonferroni,
    is_api_error_verdict,
    is_preprint_record,
    norm_title_key,
    paired_stats,
    parse_year,
)
from stage16_v13_master_experiments import fit_ridge_scores, l2_norm_rows
from stage17_v14_p0_fixes import compute_herb_knn_scores

PROC_DIR = ROOT / "data/processed"
R12_DIR = ROOT / "results/stage12_round2_revision"
R14_DIR = ROOT / "results/stage14_multi_reviewer_revision"
OUT_DIR = ROOT / "results/stage18_v15_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEARCH_CACHE = OUT_DIR / "stage18c_gen3_search_cache.jsonl"
JUDGE_CACHE = OUT_DIR / "stage18c_gen3_judge_cache.jsonl"
S8_833_CACHE = OUT_DIR / "stage18c_s8_rebuilt833_cache.jsonl"

SUFFIX_ENG = {
    "tang": "decoction",
    "wan": "pill",
    "san": "powder",
    "yin": "decoction",
    "dan": "pill",
    "jian": "decoction",
    "fang": "formula",
    "gao": "paste",
    "pian": "tablet",
}


def build_deterministic_pinyin_aliases(name_pinyin: str) -> List[str]:
    """Deterministic, formula-agnostic TCM romanization aliases for PubMed/EuropePMC/CT.gov."""
    toks = [t.strip() for t in str(name_pinyin or "").split() if t.strip()]
    if not toks:
        return []
    last_low = toks[-1].lower()
    if len(toks) >= 2 and last_low in SUFFIX_ENG:
        stem = toks[:-1]
        suf = toks[-1]
        eng = SUFFIX_ENG[last_low].capitalize()
    else:
        stem = toks
        suf = ""
        eng = ""

    if len(stem) == 4:
        stem_std = f"{stem[0]}{stem[1].lower()} {stem[2]}{stem[3].lower()}"
    else:
        stem_std = stem[0] + "".join(s.lower() for s in stem[1:])

    aliases = []
    if suf:
        aliases.append(f"{stem_std} {suf}")
        aliases.append(f"{stem_std} {eng}")
        aliases.append(f"{stem_std.replace(' ', '-')}-{suf}")
        if len(stem) == 4:
            aliases.append(f"{stem[0]}{''.join(s.lower() for s in stem[1:])} {suf}")
        aliases.append(" ".join(toks))
    else:
        aliases.append(stem_std)
        aliases.append(" ".join(toks))
    # Deduplicate preserving order, min length 4
    out = []
    seen = set()
    for a in aliases:
        k = a.lower().strip()
        if len(k) >= 4 and k not in seen:
            seen.add(k)
            out.append(a.strip())
    return out[:5]


def get_with_retry(sess: requests.Session, url: str, params: dict, timeout: int = 22, retries: int = 4) -> Tuple[bool, requests.Response | str]:
    last_err = ""
    for attempt in range(retries):
        try:
            r = sess.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return True, r
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP_{r.status_code}"
                time.sleep(1.3 * (attempt + 1))
                continue
            return False, f"HTTP_{r.status_code}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{str(exc)[:80]}"
            time.sleep(1.1 * (attempt + 1))
    return False, last_err


import threading

NCBI_LOCK = threading.Lock()
LAST_NCBI_TS = [0.0]


def ncbi_throttle(min_gap: float = 0.36):
    with NCBI_LOCK:
        now = time.time()
        wait = min_gap - (now - LAST_NCBI_TS[0])
        if wait > 0:
            time.sleep(wait)
        LAST_NCBI_TS[0] = time.time()


def fetch_pubmed_pair(sess: requests.Session, f_q: str, d_q: str) -> Tuple[List[dict], str]:
    pmids: List[str] = []
    statuses = []
    ncbi_throttle()
    ok, resp = get_with_retry(
        sess,
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "pubmed", "term": f"({f_q}) AND ({d_q})", "retmode": "json", "retmax": 8, "sort": "relevance"},
    )
    if not ok:
        return [], f"esearch_err:{resp}"
    try:
        js = resp.json().get("esearchresult", {})
        ids = js.get("idlist", [])
        tot_cnt = int(js.get("count", len(ids)))
        pmids.extend(ids)
        statuses.append("ok")
    except Exception as exc:
        return [], f"json_err:{type(exc).__name__}"

    if tot_cnt >= 6:
        ncbi_throttle()
        ok2, resp2 = get_with_retry(
            sess,
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            {"db": "pubmed", "term": f"({f_q}) AND ({d_q}) AND 1950:2022[dp]", "retmode": "json", "retmax": 5, "sort": "relevance"},
        )
        if not ok2:
            statuses.append(f"esearch2_err:{resp2}")
        else:
            try:
                for pid in resp2.json().get("esearchresult", {}).get("idlist", []):
                    if pid not in pmids:
                        pmids.append(pid)
                statuses.append("ok")
            except Exception as exc:
                statuses.append(f"json2_err:{type(exc).__name__}")

    if not pmids:
        return [], "ok" if all(s == "ok" for s in statuses) else "|".join(statuses)

    ncbi_throttle()
    ok_ef, resp_ef = get_with_retry(
        sess,
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        {"db": "pubmed", "id": ",".join(pmids[:12]), "retmode": "xml"},
        timeout=30,
    )
    if not ok_ef:
        return [], f"efetch_err:{resp_ef}"

    recs = []
    try:
        root = ET.fromstring(resp_ef.text)
        for art in root.findall(".//PubmedArticle"):
            pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
            title = "".join(art.find(".//ArticleTitle").itertext()).strip() if art.find(".//ArticleTitle") is not None else ""
            abs_parts = ["".join(el.itertext()).strip() for el in art.findall(".//Abstract/AbstractText")]
            abstract = " ".join(p for p in abs_parts if p).strip()
            journal = (art.findtext(".//Journal/Title") or art.findtext(".//Journal/ISOAbbreviation") or "PubMed").strip()
            yr = (
                art.findtext(".//Journal/JournalIssue/PubDate/Year")
                or art.findtext(".//Journal/JournalIssue/PubDate/MedlineDate")
                or art.findtext(".//ArticleDate/Year")
                or ""
            )
            ptypes = [pt.text.strip() for pt in art.findall(".//PublicationTypeList/PublicationType") if pt.text]
            if pmid and title:
                recs.append({
                    "study_id": f"PMID:{pmid}",
                    "lang": "EN",
                    "source_channel": "PubMed",
                    "title": title[:400],
                    "abstract": abstract[:2000],
                    "journal": journal,
                    "pub_types": str(ptypes[:6]),
                    "year": parse_year(yr),
                })
    except Exception as exc:
        return [], f"xml_err:{type(exc).__name__}"
    return recs, "ok" if all(s == "ok" for s in statuses) else "|".join(statuses)


def fetch_epmc_pair(sess: requests.Session, f_q: str, d_q: str) -> Tuple[List[dict], str]:
    recs, seen, statuses = [], set(), []
    ok, resp = get_with_retry(
        sess,
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        {"query": f"({f_q}) AND ({d_q})", "format": "json", "resultType": "core", "pageSize": 8},
    )
    if not ok:
        return [], f"epmc_err:{resp}"
    try:
        js = resp.json()
        hit_cnt = int(js.get("hitCount", 0))
        res_list = js.get("resultList", {}).get("result", [])
        statuses.append("ok")
    except Exception as exc:
        return [], f"json_err:{type(exc).__name__}"

    if hit_cnt >= 6:
        ok2, resp2 = get_with_retry(
            sess,
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            {"query": f"({f_q}) AND ({d_q}) AND PUB_YEAR:[1950 TO 2022]", "format": "json", "resultType": "core", "pageSize": 5},
        )
        if not ok2:
            statuses.append(f"epmc2_err:{resp2}")
        else:
            try:
                res_list = res_list + resp2.json().get("resultList", {}).get("result", [])
                statuses.append("ok")
            except Exception as exc:
                statuses.append(f"json2_err:{type(exc).__name__}")

    for res in res_list:
        title = str(res.get("title", "")).strip()
        abs_txt = re.sub(r"<[^>]+>", "", str(res.get("abstractText", "")).strip())
        if not title:
            continue
        rid = f"PMID:{res['pmid']}" if res.get("pmid") else (res.get("pmcid") or res.get("doi") or f"EPMC:{res.get('id', '')}")
        if rid in seen:
            continue
        seen.add(rid)
        ptypes = res.get("pubTypeList", {}).get("pubType", [])
        recs.append({
            "study_id": rid,
            "lang": "EN",
            "source_channel": "EuropePMC",
            "title": title[:400],
            "abstract": abs_txt[:2000],
            "journal": str(res.get("journalTitle") or "EuropePMC"),
            "pub_types": str(ptypes[:6]),
            "year": parse_year(res.get("pubYear")),
        })
    return recs, "ok" if all(s == "ok" for s in statuses) else "|".join(statuses)


def fetch_ctgov_pair(sess: requests.Session, primary_alias: str, disease_name: str) -> Tuple[List[dict], str]:
    if not primary_alias:
        return [], "ok"
    ok, resp = get_with_retry(
        sess,
        "https://clinicaltrials.gov/api/v2/studies",
        {"query.intr": primary_alias, "query.cond": disease_name, "pageSize": 4},
    )
    if not ok:
        return [], f"ctgov_err:{resp}"
    recs = []
    try:
        for st in resp.json().get("studies", [])[:4]:
            ps = st.get("protocolSection", {})
            nid = ps.get("identificationModule", {}).get("nctId", "")
            if not nid:
                continue
            title = ps.get("identificationModule", {}).get("officialTitle") or ps.get("identificationModule", {}).get("briefTitle") or ""
            desc = ps.get("descriptionModule", {}).get("briefSummary", "")
            recs.append({
                "study_id": nid,
                "lang": "EN",
                "source_channel": "ClinicalTrials.gov",
                "title": title[:400],
                "abstract": desc[:2000],
                "journal": "ClinicalTrials.gov",
                "pub_types": "['ClinicalTrialRegistration']",
                "year": parse_year(ps.get("statusModule", {}).get("startDateStruct", {}).get("date", "")),
            })
        return recs, "ok"
    except Exception as exc:
        return [], f"json_err:{type(exc).__name__}"


def fetch_pair_3source(formula_pinyin: str, disease_name: str, syns: str) -> dict:
    aliases = build_deterministic_pinyin_aliases(formula_pinyin)
    d_terms = [disease_name] + [s.strip() for s in str(syns or "").split("|") if s.strip() and len(s.strip()) >= 4][:3]
    d_terms = list(dict.fromkeys(d_terms))
    f_q = " OR ".join(f'"{a}"' for a in aliases)
    d_q = " OR ".join(f'"{d}"' for d in d_terms)

    s_pm = requests.Session(); s_pm.headers.update({"User-Agent": "CommTCM-Gen3Audit/1.5"})
    s_ep = requests.Session(); s_ep.headers.update({"User-Agent": "CommTCM-Gen3Audit/1.5"})
    s_ct = requests.Session(); s_ct.headers.update({"User-Agent": "CommTCM-Gen3Audit/1.5"})

    # Query the 3 distinct hosts in parallel (PubMed keeps 0.36s internal spacing)
    with ThreadPoolExecutor(max_workers=3) as ex:
        f1 = ex.submit(fetch_pubmed_pair, s_pm, f_q, d_q)
        f2 = ex.submit(fetch_epmc_pair, s_ep, f_q, d_q)
        f3 = ex.submit(fetch_ctgov_pair, s_ct, aliases[0] if aliases else "", disease_name)
        pm_recs, pm_st = f1.result()
        ep_recs, ep_st = f2.result()
        ct_recs, ct_st = f3.result()

    merged: Dict[str, dict] = {}
    for rec in pm_recs + ep_recs + ct_recs:
        sid = rec["study_id"]
        if sid not in merged:
            merged[sid] = rec
        else:
            if len(rec.get("abstract", "")) > len(merged[sid].get("abstract", "")):
                merged[sid]["abstract"] = rec["abstract"]
            if rec["source_channel"] not in merged[sid]["source_channel"]:
                merged[sid]["source_channel"] += "+" + rec["source_channel"]

    return {
        "aliases": aliases,
        "channel_status": {"pubmed": pm_st, "europepmc": ep_st, "ctgov": ct_st},
        "any_channel_error": any(s != "ok" for s in (pm_st, ep_st, ct_st)),
        "records": list(merged.values()),
    }


def main():
    t0 = time.time()
    base, headers = load_api_config()
    data = load_real_tcm_benchmark()
    p_rows = list(csv.DictReader(open(PROC_DIR / "prescriptions.tsv", encoding="utf-8-sig"), delimiter="\t"))
    d_rows = list(csv.DictReader(open(PROC_DIR / "diseases.tsv", encoding="utf-8-sig"), delimiter="\t"))
    pid2i = {r["prescription_id"]: i for i, r in enumerate(p_rows)}
    didx2row = {int(r["disease_idx"]): r for r in d_rows}

    parents, children, depth = load_doid_hierarchy()
    elig_d = sorted([
        int(r["disease_idx"]) for r in d_rows
        if r["doid"].startswith("DOID:") and depth.get(r["doid"], 0) >= 2 and r["disease_name"] != r["doid"]
    ])
    didx2doid = {int(r["disease_idx"]): r["doid"] for r in d_rows}
    doid2didx = {r["doid"]: int(r["disease_idx"]) for r in d_rows if r["doid"].startswith("DOID:")}

    recog = {int(r["p_idx"]): r for r in map(json.loads, (OUT_DIR / "stage18b_recog297_qwen4max.jsonl").read_text().splitlines())}
    dev30 = set(int(x) for x in json.loads((R12_DIR / "frozen_4arm_top10_and_243_status.json").read_text())["cohort_p_idx"])
    unc = list(csv.DictReader(open(R14_DIR / "labels_prescription_disease_uncapped.tsv", encoding="utf-8-sig"), delimiter="\t"))
    anon = {r["node_idx"]: r for r in map(json.loads, (PROC_DIR / "anonymized_formulas_for_llm.jsonl").read_text().splitlines())}
    p_herbs = {i: {h["herb_cn"] for h in anon[i]["herbs"]} for i in range(len(p_rows))}

    le22_by_p = defaultdict(set)
    for r in unc:
        p = pid2i[r["prescription_id"]]
        if int(float(r["first_year"])) <= 2022:
            le22_by_p[p].add(int(r["disease_idx"]))

    # Herb-Jaccard >= 0.50 family components
    all297 = sorted(recog.keys())
    fam_adj = defaultdict(set)
    for i in range(len(all297)):
        for j in range(i + 1, len(all297)):
            a, b = all297[i], all297[j]
            if len(p_herbs[a] & p_herbs[b]) / max(1, len(p_herbs[a] | p_herbs[b])) >= 0.50:
                fam_adj[a].add(b); fam_adj[b].add(a)
    comp_id = {}
    cid = 0
    for u in all297:
        if u in comp_id:
            continue
        q = [u]; comp_id[u] = cid
        while q:
            x = q.pop()
            for y in fam_adj[x]:
                if y not in comp_id:
                    comp_id[y] = cid; q.append(y)
        cid += 1

    # ── 1. Deterministic Disjoint Stratified Cohort (N=30, seed=2026) ──
    rng = np.random.default_rng(2026)
    pool_unr = [p for p in all297 if p not in dev30 and len(le22_by_p[p]) >= 2 and not recog[p]["top1"] and len((p_rows[p]["name_pinyin"] or "").strip()) >= 4]
    pool_rec = [p for p in all297 if p not in dev30 and len(le22_by_p[p]) >= 2 and recog[p]["top1"] and len((p_rows[p]["name_pinyin"] or "").strip()) >= 4]

    def pick_distinct_fam(pool, n_target):
        order = list(pool); rng.shuffle(order)
        chosen, used_fam = [], set()
        for p in order:
            if comp_id[p] not in used_fam:
                chosen.append(p); used_fam.add(comp_id[p])
                if len(chosen) == n_target:
                    break
        return sorted(chosen)

    c_unr = pick_distinct_fam(pool_unr, 15)
    rec_hi = [p for p in pool_rec if len(le22_by_p[p]) >= 6]
    rec_mi = [p for p in pool_rec if 3 <= len(le22_by_p[p]) <= 5]
    rec_lo = [p for p in pool_rec if len(le22_by_p[p]) == 2]
    used_f = {comp_id[p] for p in c_unr}
    c_rec = []
    for bucket, k in [(rec_hi, 5), (rec_mi, 5), (rec_lo, 5)]:
        b_ord = list(bucket); rng.shuffle(b_ord)
        got = 0
        for p in b_ord:
            if comp_id[p] not in used_f:
                c_rec.append(p); used_f.add(comp_id[p]); got += 1
                if got == k:
                    break
    cohort = sorted(c_unr + c_rec)
    assert len(cohort) == 30 and len(set(cohort) & dev30) == 0 and len({comp_id[p] for p in cohort}) == 30
    print(f"=== PART 18C-1: Gen-3 Disjoint Stratified 30-Formula 4-Arm Audit (15 Unrec / 15 Rec, 30 distinct families) ===", flush=True)

    # ── 2. Freeze Top-10 Nominations for ALL 4 Arms Under Identical Rebuilt-1,911 Training & Masking ──
    temp_sp = json.loads((R14_DIR / "temporal_uncapped_pubyear_split.json").read_text())
    tr_ids = [int(k) for k in temp_sp["train"]]
    Y_tr = np.zeros((len(tr_ids), 1749), dtype=np.float64)
    for j, p in enumerate(tr_ids):
        Y_tr[j, temp_sp["train"][str(p)]] = 1.0

    priors_b2 = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11 = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    X_b2 = l2_norm_rows(priors_b2["macro_p"].numpy())
    X_a1u = l2_norm_rows(s11["macro_p_a1_untrunc"].numpy())

    sc_rb2 = fit_ridge_scores(X_b2, tr_ids, cohort, Y_tr, lam=1.0)
    sc_ra1u = fit_ridge_scores(X_a1u, tr_ids, cohort, Y_tr, lam=1.0)
    sc_knn_all = compute_herb_knn_scores(data, temp_sp, mode="idf_cosine")
    zt = np.load(R14_DIR / "stage14b_uncapped_temporal_ranks_int16.npz")
    p2r = {int(p): i for i, p in enumerate(zt["labeled_p_indices"])}
    hgt_rk_b2 = zt["uncapped_pubyear__B2_WholeFull"]

    arms = ["Ridge_B2", "Ridge_A1u", "HGT_B2", "Herb_kNN"]
    arms_top10 = {a: {} for a in arms}
    for ci, p in enumerate(cohort):
        masked = set(le22_by_p[p])
        for d in list(masked):
            doid = didx2doid.get(d, "")
            if doid:
                for rel in get_related_doids(doid, parents, children, depth):
                    if rel in doid2didx:
                        masked.add(doid2didx[rel])
        cands = [d for d in elig_d if d not in masked]
        arms_top10["Ridge_B2"][p] = sorted(cands, key=lambda d: (-sc_rb2[ci, d], d))[:10]
        arms_top10["Ridge_A1u"][p] = sorted(cands, key=lambda d: (-sc_ra1u[ci, d], d))[:10]
        arms_top10["Herb_kNN"][p] = sorted(cands, key=lambda d: (-sc_knn_all[p, d], d))[:10]
        h_mean_r = hgt_rk_b2[:, p2r[p], :].mean(axis=0)
        arms_top10["HGT_B2"][p] = sorted(cands, key=lambda d: (h_mean_r[d], d))[:10]
        # Hard assert zero <=2022 violation under updated 1,911 DB!
        for a in arms:
            assert not (set(arms_top10[a][p]) & le22_by_p[p]), f"Cutoff violation on {a} p={p}"

    union_pairs = sorted({(p, d) for a in arms for p in cohort for d in arms_top10[a][p]})
    print(f"  Frozen 4-arm union: {len(union_pairs)} unique pairs covering ALL 1,200 Top-10 slots (0 <=2022 DB violations)", flush=True)

    # Save frozen nominations before retrieval (strict pre-retrieval freezing!)
    frozen_meta = {
        "protocol": "Gen-3 Disjoint Stratified 4-Arm Uniform 3-Source External Audit",
        "seed": 2026,
        "cutoff_db": "rebuilt_uncapped_1911_pairs_le2022_plus_doid_relatives",
        "train_split": "rebuilt_temporal_train_949_pairs_le2021",
        "n_eligible_doids": len(elig_d),
        "cohort_p_idx": cohort,
        "cohort_unrec_p_idx": c_unr,
        "cohort_rec_p_idx": c_rec,
        "arms_top10": {a: {str(p): arms_top10[a][p] for p in cohort} for a in arms},
        "n_union_pairs": len(union_pairs),
    }
    (OUT_DIR / "stage18c_gen3_frozen_4arm_nominations.json").write_text(json.dumps(frozen_meta, indent=2), encoding="utf-8")

    # ── 3. Uniform 3-Source Retrieval (Crash-Safe Cached) ──
    search_cache: Dict[str, dict] = {}
    if SEARCH_CACHE.exists():
        for line in SEARCH_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("any_channel_error", False):
                    search_cache[r["pair_key"]] = r

    todo_search = [(p, d) for (p, d) in union_pairs if f"{p}_{d}" not in search_cache]
    print(f"  3-Source Retrieval: {len(search_cache)} cached ok, {len(todo_search)} to fetch live...", flush=True)
    if todo_search:
        def fetch_one_pair(pd_tup):
            p, d = pd_tup
            res = fetch_pair_3source(
                p_rows[p]["name_pinyin"],
                didx2row[d]["disease_name"],
                didx2row[d].get("synonyms", ""),
            )
            return {
                "pair_key": f"{p}_{d}",
                "p_idx": p,
                "d_idx": d,
                "formula_cn": p_rows[p]["name_cn"],
                "formula_pinyin": p_rows[p]["name_pinyin"],
                "disease_name": didx2row[d]["disease_name"],
                **res,
            }

        with SEARCH_CACHE.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(fetch_one_pair, pd_t) for pd_t in todo_search]
                for idx, fut in enumerate(as_completed(futs), 1):
                    entry = fut.result()
                    fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    fout.flush()
                    search_cache[entry["pair_key"]] = entry
                    if idx % 50 == 0 or idx == len(todo_search):
                        errs = sum(1 for v in search_cache.values() if v.get("any_channel_error"))
                        n_recs = sum(len(v["records"]) for v in search_cache.values())
                        print(f"    Fetched {idx}/{len(todo_search)} ({time.time()-t0:.0f}s) | total_recs={n_recs} | errs={errs}", flush=True)

    # Retry any errored pairs once cleanly
    err_keys = [k for k, v in search_cache.items() if v.get("any_channel_error")]
    if err_keys:
        print(f"  Retrying {len(err_keys)} errored search pairs...", flush=True)
        with SEARCH_CACHE.open("a", encoding="utf-8") as fout:
            for k in err_keys:
                p, d = map(int, k.split("_"))
                time.sleep(1.0)
                res = fetch_pair_3source(p_rows[p]["name_pinyin"], didx2row[d]["disease_name"], didx2row[d].get("synonyms", ""))
                entry = {
                    "pair_key": k, "p_idx": p, "d_idx": d,
                    "formula_cn": p_rows[p]["name_cn"], "formula_pinyin": p_rows[p]["name_pinyin"],
                    "disease_name": didx2row[d]["disease_name"], **res,
                }
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                search_cache[k] = entry

    n_search_errs = sum(1 for k in [f"{p}_{d}" for p, d in union_pairs] if search_cache[k].get("any_channel_error"))
    print(f"  Search complete: {len(union_pairs)} pairs | channel_errors={n_search_errs}", flush=True)

    # ── 4. Deterministic Preprint Exclusion & Blinded Dual-LLM Study Adjudication ──
    judge_cache: Dict[str, dict] = {}
    if JUDGE_CACHE.exists():
        for line in JUDGE_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not is_api_error_verdict(r.get("qwen", {})) and not is_api_error_verdict(r.get("deepseek", {})):
                    judge_cache[r["rec_key"]] = r

    n_preprints_excl = 0
    to_judge = []
    all_non_ppr_recs = []
    for p, d in union_pairs:
        pk = f"{p}_{d}"
        entry = search_cache[pk]
        for rec in entry["records"]:
            if is_preprint_record(rec):
                n_preprints_excl += 1
                continue
            rk = f"{pk}||{rec['study_id']}"
            item = {
                "rec_key": rk, "pair_key": pk, "p_idx": p, "d_idx": d,
                "formula_cn": entry["formula_cn"], "formula_pinyin": entry["formula_pinyin"],
                "disease_name": entry["disease_name"], "rec": rec,
            }
            all_non_ppr_recs.append(item)
            if rk not in judge_cache:
                to_judge.append(item)

    print(f"  Non-preprint studies: {len(all_non_ppr_recs)} (preprints excluded={n_preprints_excl}) | cached={len(all_non_ppr_recs)-len(to_judge)} | to_judge={len(to_judge)}", flush=True)

    def judge_one(item: dict) -> dict:
        rec = item["rec"]
        with ThreadPoolExecutor(max_workers=2) as pair_ex:
            fq = pair_ex.submit(call_study_judge, base, headers, "qwen4-max", item["formula_cn"], item["disease_name"], rec)
            fd = pair_ex.submit(call_study_judge, base, headers, "deepseek-v3", item["formula_cn"], item["disease_name"], rec)
            vq, vd = fq.result(), fd.result()
        return {
            "rec_key": item["rec_key"], "pair_key": item["pair_key"],
            "p_idx": item["p_idx"], "d_idx": item["d_idx"],
            "formula_cn": item["formula_cn"], "disease_name": item["disease_name"],
            "study_id": rec["study_id"], "source_channel": rec["source_channel"],
            "year": rec.get("year"), "title": rec.get("title", ""),
            "journal": rec.get("journal", ""),
            "qwen": vq, "deepseek": vd,
        }

    if to_judge:
        with JUDGE_CACHE.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=20) as ex:
                futs = [ex.submit(judge_one, it) for it in to_judge]
                done_cnt = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    judge_cache[res["rec_key"]] = res
                    done_cnt += 1
                    if done_cnt % 150 == 0 or done_cnt == len(to_judge):
                        print(f"    Adjudicated {done_cnt}/{len(to_judge)} studies ({time.time()-t0:.0f}s)", flush=True)

    # ── 5. Aggregate Study Ledger & Compute True Absolute + Paired Endpoints ──
    q_quals, d_quals, q_origs, d_origs = [], [], [], []
    n_api_errs = 0
    n_dual_qual_recs = 0
    n_grounded = 0
    pair_status: Dict[Tuple[int, int], dict] = {
        (p, d): {"qual": False, "orig": False, "human_orig": False, "animal_orig": False, "earliest_orig_yr": 9999, "earliest_qual_yr": 9999, "n_recs": 0, "studies": []}
        for p, d in union_pairs
    }
    ledger_rows = []
    for it in all_non_ppr_recs:
        pk = (it["p_idx"], it["d_idx"])
        pair_status[pk]["n_recs"] += 1
        jr = judge_cache[it["rec_key"]]
        vq, vd = jr["qwen"], jr["deepseek"]
        if is_api_error_verdict(vq) or is_api_error_verdict(vd):
            n_api_errs += 1
        qq = bool(vq.get("qualifying"))
        dq = bool(vd.get("qualifying"))
        orig_regs = ("original_monotherapy", "original_addon_comb")
        emp_lvls = ("human_clinical", "animal_invivo")
        qo = qq and (vq.get("formula_regimen") in orig_regs) and (vq.get("evidence_level") in emp_lvls)
        do = dq and (vd.get("formula_regimen") in orig_regs) and (vd.get("evidence_level") in emp_lvls)
        q_quals.append(qq); d_quals.append(dq)
        if qq and dq:
            n_dual_qual_recs += 1
            q_origs.append(qo); d_origs.append(do)
            ok_gq, g_q, _ = check_verbatim_grounding_detailed(vq.get("verbatim_quote", ""), it["rec"]["title"], it["rec"].get("abstract", ""))
            ok_gd, g_d, _ = check_verbatim_grounding_detailed(vd.get("verbatim_quote", ""), it["rec"]["title"], it["rec"].get("abstract", ""))
            if ok_gq and ok_gd:
                n_grounded += 1
            yr = it["rec"].get("year") or 9999
            ps = pair_status[pk]
            ps["qual"] = True
            ps["earliest_qual_yr"] = min(ps["earliest_qual_yr"], yr)
            mod_q = vq.get("evidence_level", "")
            mod_d = vd.get("evidence_level", "")
            if qo and do:
                ps["orig"] = True
                ps["earliest_orig_yr"] = min(ps["earliest_orig_yr"], yr)
                if mod_q == "human_clinical" and mod_d == "human_clinical":
                    ps["human_orig"] = True
                else:
                    ps["animal_orig"] = True
            ps["studies"].append(it["rec"]["study_id"])
            ledger_rows.append({
                "p_idx": it["p_idx"], "d_idx": it["d_idx"],
                "formula_cn": it["formula_cn"], "disease_name": it["disease_name"],
                "study_id": it["rec"]["study_id"], "source_channel": it["rec"]["source_channel"],
                "year": yr if yr < 9999 else "",
                "dual_orig": bool(qo and do),
                "qwen_modality": mod_q, "deepseek_modality": mod_d,
                "qwen_ground": g_q, "deepseek_ground": g_d,
                "title": it["rec"]["title"][:220],
            })

    assert n_api_errs == 0, f"API errors detected: {n_api_errs}"
    k_qual = cohens_kappa(q_quals, d_quals)
    k_orig = cohens_kappa(q_origs, d_origs) if q_origs else 1.0

    # Save Gen-3 ledger TSV
    if ledger_rows:
        with (OUT_DIR / "stage18c_gen3_study_ledger.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ledger_rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(ledger_rows)

    # Compute true absolute Precision@10 (Hits/300) AND pairwise contrasts!
    arm_totals = {}
    arm_pf = {a: {"all": [], "orig": [], "human_orig": [], "animal_orig": [], "pre23_orig": [], "post22_orig": []} for a in arms}
    for a in arms:
        for p in cohort:
            cands = arms_top10[a][p]
            arm_pf[a]["all"].append(sum(1 for d in cands if pair_status[(p, d)]["qual"]))
            arm_pf[a]["orig"].append(sum(1 for d in cands if pair_status[(p, d)]["orig"]))
            arm_pf[a]["human_orig"].append(sum(1 for d in cands if pair_status[(p, d)]["human_orig"]))
            arm_pf[a]["animal_orig"].append(sum(1 for d in cands if pair_status[(p, d)]["orig"] and not pair_status[(p, d)]["human_orig"]))
            arm_pf[a]["pre23_orig"].append(sum(1 for d in cands if pair_status[(p, d)]["orig"] and pair_status[(p, d)]["earliest_orig_yr"] <= 2022))
            arm_pf[a]["post22_orig"].append(sum(1 for d in cands if pair_status[(p, d)]["orig"] and 2023 <= pair_status[(p, d)]["earliest_orig_yr"] < 9999))
        arm_totals[a] = {k: int(sum(v)) for k, v in arm_pf[a].items()}
        print(f"  [ABS /300] {a:10s}: Orig={arm_totals[a]['orig']:2d}/300 (H={arm_totals[a]['human_orig']:2d}, A={arm_totals[a]['animal_orig']:2d} | <=2022={arm_totals[a]['pre23_orig']:2d}, >=2023={arm_totals[a]['post22_orig']:2d}) | AllQual={arm_totals[a]['all']:2d}/300", flush=True)

    contrasts = {}
    contrast_specs = [
        ("Ridge_B2_vs_Ridge_A1u", "Ridge_B2", "Ridge_A1u"),
        ("Ridge_B2_vs_HGT_B2", "Ridge_B2", "HGT_B2"),
        ("Ridge_B2_vs_Herb_kNN", "Ridge_B2", "Herb_kNN"),
        ("HGT_B2_vs_Herb_kNN", "HGT_B2", "Herb_kNN"),
    ]
    unr_idx = [i for i, p in enumerate(cohort) if p in c_unr]
    rec_idx = [i for i, p in enumerate(cohort) if p in c_rec]
    p_orig_raw = []
    for cnm, a1, a2 in contrast_specs:
        contrasts[cnm] = {}
        for ep in ("orig", "all", "human_orig", "animal_orig", "pre23_orig", "post22_orig"):
            va = [int(x) for x in arm_pf[a1][ep]]
            vb = [int(x) for x in arm_pf[a2][ep]]
            st = paired_stats([x - y for x, y in zip(va, vb)])
            st["a_total"] = int(sum(va))
            st["b_total"] = int(sum(vb))
            contrasts[cnm][ep] = st
        # Stratify primary orig endpoint by Unrec (n=15) vs Rec (n=15)
        va_o = [int(x) for x in arm_pf[a1]["orig"]]
        vb_o = [int(x) for x in arm_pf[a2]["orig"]]
        du = [va_o[i] - vb_o[i] for i in unr_idx]
        dr = [va_o[i] - vb_o[i] for i in rec_idx]
        contrasts[cnm]["orig_unrec15"] = {**paired_stats(du), "a_total": int(sum(va_o[i] for i in unr_idx)), "b_total": int(sum(vb_o[i] for i in unr_idx))}
        contrasts[cnm]["orig_rec15"] = {**paired_stats(dr), "a_total": int(sum(va_o[i] for i in rec_idx)), "b_total": int(sum(vb_o[i] for i in rec_idx))}
        p_orig_raw.append(contrasts[cnm]["orig"]["exact_sign_flip_p"])
    holm_p = holm_bonferroni(p_orig_raw)
    bh_q = bh_fdr(p_orig_raw)
    for (cnm, _, _), hp, bq in zip(contrast_specs, holm_p, bh_q):
        contrasts[cnm]["orig"]["holm_p_4test"] = round(float(hp), 6)
        contrasts[cnm]["orig"]["bh_q_4test"] = round(float(bq), 6)
        st = contrasts[cnm]["orig"]
        su = contrasts[cnm]["orig_unrec15"]
        sr = contrasts[cnm]["orig_rec15"]
        print(
            f"  [CONTRAST] {cnm:22s}: Orig {st['a_total']:2d} vs {st['b_total']:2d} (d={st['mean_delta_per10']:+.2f}/10 CI={st['ci95']} "
            f"wilc={st['wilcoxon_p']:.4f} flip={st['exact_sign_flip_p']:.4f} holm={hp:.4f}) | "
            f"Unrec15: {su['a_total']}v{su['b_total']} | Rec15: {sr['a_total']}v{sr['b_total']}",
            flush=True,
        )

    # ── PART 18C-2: Fresh Seed=2026 Random-30 Provenance Audit of Rebuilt 833-Pair Temporal Split ──
    print("\n=== PART 18C-2: Fresh Seed=2026 Random-30 Provenance Audit on Rebuilt 833-Pair Temporal ===", flush=True)
    test833_pairs = sorted((int(p), int(d)) for p, ds in temp_sp["test"].items() for d in ds)
    assert len(test833_pairs) == 833
    rng833 = np.random.default_rng(2026)
    draw_idx = rng833.choice(len(test833_pairs), size=30, replace=False)
    sample30_833 = [test833_pairs[int(i)] for i in sorted(draw_idx)]

    s8_cache: Dict[str, dict] = {}
    if S8_833_CACHE.exists():
        for line in S8_833_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                s8_cache[r["pair_key"]] = r

    s_pm2 = requests.Session(); s_pm2.headers.update({"User-Agent": "CommTCM-S8Audit/1.5"})
    s_ep2 = requests.Session(); s_ep2.headers.update({"User-Agent": "CommTCM-S8Audit/1.5"})
    with S8_833_CACHE.open("a", encoding="utf-8") as fout:
        for p, d in sample30_833:
            pk = f"{p}_{d}"
            if pk in s8_cache:
                continue
            aliases = build_deterministic_pinyin_aliases(p_rows[p]["name_pinyin"])
            d_name = didx2row[d]["disease_name"]
            d_terms = [d_name] + [s.strip() for s in str(didx2row[d].get("synonyms", "")).split("|") if s.strip() and len(s.strip()) >= 4][:3]
            f_q = " OR ".join(f'"{a}"' for a in aliases)
            d_q = " OR ".join(f'"{dt}"' for dt in list(dict.fromkeys(d_terms)))
            # Strictly pre-2023 search (1950-2022) on PubMed & EuropePMC
            ok_p, rp = get_with_retry(
                s_pm2, "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                {"db": "pubmed", "term": f"({f_q}) AND ({d_q}) AND 1950:2022[dp]", "retmode": "json", "retmax": 5, "sort": "relevance"},
            )
            time.sleep(0.36)
            pm_ids = rp.json().get("esearchresult", {}).get("idlist", []) if ok_p else []
            recs_pre = []
            if pm_ids:
                ok_ef, r_ef = get_with_retry(
                    s_pm2, "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                    {"db": "pubmed", "id": ",".join(pm_ids), "retmode": "xml"},
                )
                time.sleep(0.36)
                if ok_ef:
                    root = ET.fromstring(r_ef.text)
                    for art in root.findall(".//PubmedArticle"):
                        pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
                        title = "".join(art.find(".//ArticleTitle").itertext()).strip() if art.find(".//ArticleTitle") is not None else ""
                        abstract = " ".join("".join(el.itertext()).strip() for el in art.findall(".//Abstract/AbstractText"))
                        yr = parse_year(art.findtext(".//Journal/JournalIssue/PubDate/Year") or art.findtext(".//ArticleDate/Year") or "")
                        if pmid and title and (yr is None or yr <= 2022):
                            recs_pre.append({"study_id": f"PMID:{pmid}", "lang": "EN", "source_channel": "PubMed", "title": title[:400], "abstract": abstract[:1800], "year": yr, "journal": "", "pub_types": "[]"})
            # Also check EuropePMC <=2022
            ok_e, re_ep = get_with_retry(
                s_ep2, "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                {"query": f"({f_q}) AND ({d_q}) AND PUB_YEAR:[1950 TO 2022]", "format": "json", "resultType": "core", "pageSize": 5},
            )
            if ok_e:
                seen_s = {x["study_id"] for x in recs_pre}
                for res in re_ep.json().get("resultList", {}).get("result", []):
                    rid = f"PMID:{res['pmid']}" if res.get("pmid") else (res.get("pmcid") or res.get("doi") or "")
                    if not rid or rid in seen_s:
                        continue
                    rec_e = {"study_id": rid, "lang": "EN", "source_channel": "EuropePMC", "title": str(res.get("title", ""))[:400], "abstract": re.sub(r"<[^>]+>", "", str(res.get("abstractText", "")))[:1800], "year": parse_year(res.get("pubYear")), "journal": str(res.get("journalTitle", "")), "pub_types": str(res.get("pubTypeList", {}).get("pubType", []))}
                    if not is_preprint_record(rec_e):
                        seen_s.add(rid)
                        recs_pre.append(rec_e)
            # Judge all pre-2023 leads
            best_class = "no_pre2023_lead"
            best_id, best_yr = "", None
            for rec in recs_pre:
                vq = call_study_judge(base, headers, "qwen4-max", p_rows[p]["name_cn"], d_name, rec)
                vd = call_study_judge(base, headers, "deepseek-v3", p_rows[p]["name_cn"], d_name, rec)
                qq, dq = bool(vq.get("qualifying")), bool(vd.get("qualifying"))
                orig_regs = ("original_monotherapy", "original_addon_comb")
                emp_lvls = ("human_clinical", "animal_invivo")
                qo = qq and (vq.get("formula_regimen") in orig_regs) and (vq.get("evidence_level") in emp_lvls)
                do = dq and (vd.get("formula_regimen") in orig_regs) and (vd.get("evidence_level") in emp_lvls)
                if qo and do:
                    best_class = "prior_orig_empirical_pre2023"
                    best_id, best_yr = rec["study_id"], rec.get("year")
                    break
                elif qq and dq and best_class != "prior_orig_empirical_pre2023":
                    best_class = "prior_modified_or_combo_pre2023"
                    best_id, best_yr = rec["study_id"], rec.get("year")
                elif best_class == "no_pre2023_lead":
                    best_class = "non_qualifying_or_substring_pre2023"
                    best_id, best_yr = rec["study_id"], rec.get("year")
            row_s8 = {
                "pair_key": pk, "p_idx": p, "d_idx": d,
                "formula_cn": p_rows[p]["name_cn"], "disease_name": d_name,
                "n_pre2023_recs": len(recs_pre), "classification": best_class,
                "rep_study_id": best_id, "rep_year": best_yr,
            }
            fout.write(json.dumps(row_s8, ensure_ascii=False) + "\n")
            fout.flush()
            s8_cache[pk] = row_s8

    s8_counts = Counter(s8_cache[f"{p}_{d}"]["classification"] for p, d in sample30_833)
    print(f"  Rebuilt 833-Pair Temporal Seed=2026 Random-30 Provenance: {dict(s8_counts)}", flush=True)

    out = {
        "runtime_sec": round(time.time() - t0, 1),
        "gen3_disjoint_4arm_audit": {
            "cohort_size": 30,
            "n_unrec": 15, "n_rec": 15, "n_distinct_families": 30,
            "overlap_with_dev30": 0,
            "n_union_pairs": len(union_pairs),
            "n_channel_errors": n_search_errs,
            "n_preprints_excluded": n_preprints_excl,
            "n_non_preprint_records": len(all_non_ppr_recs),
            "n_api_errors": n_api_errs,
            "n_dual_qual_records": n_dual_qual_recs,
            "n_grounded_records": n_grounded,
            "kappa_qual": k_qual,
            "kappa_orig_given_qual": k_orig,
            "arm_totals_of_300": arm_totals,
            "contrasts": contrasts,
        },
        "s8_rebuilt_833_random30": {
            "seed": 2026, "n_sample": 30, "population": 833,
            "counts": dict(s8_counts),
            "rows": [s8_cache[f"{p}_{d}"] for p, d in sample30_833],
        },
    }
    (OUT_DIR / "stage18c_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nStage 18C COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
