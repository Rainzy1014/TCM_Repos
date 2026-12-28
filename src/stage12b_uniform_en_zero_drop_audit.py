"""
Stage 12B: Uniform 3-Source English Equal-Budget External Audit (Zero Legacy-Cache Mixing!)
============================================================================================
Directly addresses Round 2 Peer Review Section 3.1:
  - Separates zero-drop per-herb controls (`A1_cov_full`, `A1_untrunc`, `A2_AttnPool`) cleanly
    from legacy truncated `PH-1L`.
  - Runs an IDENTICAL, fresh, uniform 3-source English retrieval protocol on EVERY exclusive
    disagreement pair across `B2 vs A1_cov_full` (116 pairs), `B2 vs A1_untrunc` (106 pairs),
    and `B2 vs A2_AttnPool` (162 pairs) — union = 243 unique pairs:
      1. PubMed E-utilities (esearch + efetch XML, relevance + pre-2023 query)
      2. Europe PMC core REST (relevance + pre-2023 query)
      3. ClinicalTrials.gov API v2
  - ZERO legacy cache mixing (every pair gets the exact same retrieval protocol & opportunity!).
  - ZERO silent exception swallowing: explicit retry (up to 3 attempts) and per-channel status
    tracking (`ok` vs `error`), distinguishing retrieval errors, zero retrieved records,
    found-nonqualifying records, and dual-qualifying hits.
  - NO arbitrary 8-record cap: adjudicates ALL retrieved candidate-study records (deduped by study_id)
    blinded to model arm using the exact Stage 11C `qwen4-max` + `deepseek-v3` (T=0.0) rubric
    with literal verbatim substring quote-grounding.
"""

import csv
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import requests
import torch

from stage2_llm_extract import load_api_config
from stage5a_benchmark_and_ablations import split_dict_to_pairs
from stage9a_freeze_repositioning_lists import get_related_doids, load_doid_hierarchy
from stage9c_cutoff2022_equal_budget_audit import EXTRA_ALIASES
from stage7a_label_and_disagreement_audit import cohens_kappa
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

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data/processed"
S9C_DIR = ROOT / "results/stage9_cutoff2022_blinded"
MAT_DIR = ROOT / "results/stage11_code_audit_revision/score_mats_3seed"
OUT_DIR = ROOT / "results/stage12_round2_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UNIFORM_SEARCH_CACHE = OUT_DIR / "stage12b_uniform_en_search_cache.jsonl"
UNIFORM_JUDGE_CACHE = OUT_DIR / "stage12b_uniform_en_judge_cache.jsonl"

HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "CommTCM-LLM-UniformAudit/2.0"})


def get_with_retry(url: str, params: dict, timeout: int = 20, retries: int = 3) -> Tuple[bool, requests.Response | str]:
    last_err = ""
    for attempt in range(retries):
        try:
            r = HTTP.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return True, r
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP_{r.status_code}"
                time.sleep(1.2 * (attempt + 1))
                continue
            return False, f"HTTP_{r.status_code}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{str(exc)[:80]}"
            time.sleep(1.0 * (attempt + 1))
    return False, last_err


def fetch_pubmed(f_q: str, d_q: str) -> Tuple[List[dict], str]:
    pmids: List[str] = []
    statuses = []
    for q_str in [f"({f_q}) AND ({d_q})", f"({f_q}) AND ({d_q}) AND 1950:2022[dp]"]:
        ok, resp = get_with_retry(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            {"db": "pubmed", "term": q_str, "retmode": "json", "retmax": 6, "sort": "relevance"},
        )
        time.sleep(0.36)  # Respect NCBI 3 req/sec guideline
        if not ok:
            statuses.append(f"esearch_err:{resp}")
            continue
        try:
            ids = resp.json().get("esearchresult", {}).get("idlist", [])
            for pid in ids:
                if pid not in pmids:
                    pmids.append(pid)
            statuses.append("ok")
        except Exception as exc:
            statuses.append(f"json_err:{type(exc).__name__}")

    if not pmids:
        st = "ok" if all(s == "ok" for s in statuses) else "|".join(statuses)
        return [], st

    ok, resp = get_with_retry(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        {"db": "pubmed", "id": ",".join(pmids[:12]), "retmode": "xml"},
    )
    time.sleep(0.36)
    if not ok:
        return [], f"efetch_err:{resp}"

    recs = []
    try:
        root = ET.fromstring(resp.text)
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

    st = "ok" if all(s == "ok" for s in statuses) else "|".join(statuses)
    return recs, st


def fetch_europepmc(f_q: str, d_q: str) -> Tuple[List[dict], str]:
    recs = []
    seen = set()
    statuses = []
    for q_str in [f"({f_q}) AND ({d_q})", f"({f_q}) AND ({d_q}) AND PUB_YEAR:[1950 TO 2022]"]:
        ok, resp = get_with_retry(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            {"query": q_str, "format": "json", "resultType": "core", "pageSize": 6},
        )
        if not ok:
            statuses.append(f"epmc_err:{resp}")
            continue
        try:
            for res in resp.json().get("resultList", {}).get("result", []):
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
            statuses.append("ok")
        except Exception as exc:
            statuses.append(f"json_err:{type(exc).__name__}")
    st = "ok" if all(s == "ok" for s in statuses) else "|".join(statuses)
    return recs, st


def fetch_ctgov(primary_alias: str, disease_name: str) -> Tuple[List[dict], str]:
    if not primary_alias:
        return [], "ok"
    ok, resp = get_with_retry(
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


def fetch_uniform_3source(formula_cn: str, formula_pinyin: str, disease_name: str, syns: str) -> dict:
    aliases = [a for a in (EXTRA_ALIASES.get(formula_cn, []) + [formula_pinyin]) if a and len(a) >= 4]
    aliases = list(dict.fromkeys(aliases))[:5]
    d_terms = [disease_name] + [s.strip() for s in str(syns or "").split("|") if s.strip() and len(s.strip()) >= 4][:3]
    d_terms = list(dict.fromkeys(d_terms))
    f_q = " OR ".join(f'"{a}"' for a in aliases)
    d_q = " OR ".join(f'"{d}"' for d in d_terms)

    pm_recs, pm_st = fetch_pubmed(f_q, d_q)
    ep_recs, ep_st = fetch_europepmc(f_q, d_q)
    ct_recs, ct_st = fetch_ctgov(aliases[0] if aliases else "", disease_name)

    # Merge & deduplicate by study_id, keeping richer abstract if both PubMed & EuropePMC returned same PMID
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
        "channel_status": {"pubmed": pm_st, "europepmc": ep_st, "ctgov": ct_st},
        "any_channel_error": any(s != "ok" for s in (pm_st, ep_st, ct_st)),
        "records": list(merged.values()),
    }


def main():
    t0 = time.time()
    base, headers = load_api_config()
    frozen = json.loads((S9C_DIR / "frozen_cutoff2022_top10.json").read_text(encoding="utf-8"))
    cohort = frozen["cohort"]
    cohort_ps = [int(c["p_idx"]) for c in cohort]
    cohort_meta = {int(c["p_idx"]): c for c in cohort}

    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    d_names = g["d_names"]
    df_d = pd.read_csv(PROC_DIR / "diseases.tsv", sep="\t").fillna("")
    d_idx_to_doid = dict(zip(df_d["disease_idx"].astype(int), df_d["doid"].astype(str)))
    doid_to_d_idx = {v: k for k, v in d_idx_to_doid.items()}
    d_idx_to_syns = dict(zip(df_d["disease_idx"].astype(int), df_d["synonyms"].astype(str)))

    parents, children, depth = load_doid_hierarchy()
    generic_umbrellas = {
        "disease", "syndrome", "disease of anatomical entity", "disease of cellular proliferation",
        "disease of mental health", "disease of metabolism", "genetic disease", "physical disorder",
        "disease by infectious agent", "cancer", "organ system cancer", "cell type cancer",
        "benign neoplasm", "gastrointestinal system disease", "cardiovascular system disease",
        "nervous system disease", "respiratory system disease", "immune system disease",
        "urinary system disease", "reproductive system disease", "musculoskeletal system disease",
        "endocrine system disease", "integumentary system disease", "hematopoietic system disease",
        "monogenic disease", "autosomal recessive disease", "autosomal dominant disease",
    }
    elig = np.array([
        d_idx_to_doid.get(i, "").startswith("DOID:") and depth.get(d_idx_to_doid.get(i, ""), 99) >= 2 and str(d_names[i]).strip().lower() not in generic_umbrellas
        for i in range(len(d_names))
    ], dtype=bool)

    sp_t = json.load(open(PROC_DIR / "splits/temporal.json"))
    pre22 = defaultdict(set)
    for p, d in split_dict_to_pairs(sp_t["train"]) + split_dict_to_pairs(sp_t["val"]):
        pre22[p].add(d)
    excl_masks = {}
    for p in cohort_ps:
        ex = set(pre22[p])
        for dk in list(pre22[p]):
            doid = d_idx_to_doid.get(dk, "")
            if doid.startswith("DOID:"):
                for rd in get_related_doids(doid, parents, children, depth):
                    if rd in doid_to_d_idx:
                        ex.add(doid_to_d_idx[rd])
        excl_masks[p] = ex

    def top10_set(name: str) -> Set[Tuple[int, int]]:
        sc = np.load(MAT_DIR / f"linear1l_temporal__{name}.npy").mean(axis=0)
        s = set()
        for p in cohort_ps:
            row = sc[p].astype(np.float64).copy()
            row[~elig] = -1e9
            for d in excl_masks[p]:
                row[d] = -1e9
            for d in np.argsort(-row)[:10]:
                s.add((p, int(d)))
        return s

    wf_nom = top10_set("B2_WholeFull")
    cov_nom = top10_set("A1_cov_full")
    unt_nom = top10_set("A1_untrunc")
    att_nom = top10_set("A2_AttnPool")

    all_excl = sorted((wf_nom ^ cov_nom) | (wf_nom ^ unt_nom) | (wf_nom ^ att_nom))
    print(
        f"[Stage 12B] Fresh UNIFORM 3-source EN audit (PubMed+EuropePMC+CT.gov, ZERO legacy cache mixing): "
        f"WF^A1cov={len(wf_nom^cov_nom)}, WF^A1untrunc={len(wf_nom^unt_nom)}, WF^A2Attn={len(wf_nom^att_nom)}, union={len(all_excl)}",
        flush=True,
    )

    search_cache: Dict[Tuple[int, int], dict] = {}
    if UNIFORM_SEARCH_CACHE.exists():
        for line in UNIFORM_SEARCH_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                # Re-fetch if previous run had any channel error
                if not o.get("any_channel_error", False):
                    search_cache[(int(o["p_idx"]), int(o["d_idx"]))] = o

    todo_search = [pair for pair in all_excl if pair not in search_cache]
    print(f"[Stage 12B] Search cache: {len(search_cache)} clean cached, {len(todo_search)} to fetch fresh...", flush=True)
    if todo_search:
        with open(UNIFORM_SEARCH_CACHE, "a", encoding="utf-8") as fout:
            for idx, pair in enumerate(todo_search, 1):
                cm = cohort_meta[pair[0]]
                res = fetch_uniform_3source(cm["formula_cn"], cm["formula_pinyin"], str(d_names[pair[1]]), d_idx_to_syns.get(pair[1], ""))
                entry = {"p_idx": pair[0], "d_idx": pair[1], **res}
                search_cache[pair] = entry
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fout.flush()
                if idx % 25 == 0 or idx == len(todo_search):
                    n_err = sum(1 for p in all_excl if p in search_cache and search_cache[p]["any_channel_error"])
                    print(f"  [Search] {idx}/{len(todo_search)} done ({time.time()-t0:.1f}s, channel_errors={n_err})", flush=True)

    # Judge ALL non-preprint retrieved records with ZERO legacy judge-cache reuse!
    # Load ONLY fresh Gen-2 UNIFORM_JUDGE_CACHE; never import Stage 11C/11E judgments!
    judge_cache: Dict[str, dict] = {}
    if UNIFORM_JUDGE_CACHE.exists():
        for line in UNIFORM_JUDGE_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                judge_cache[o["study_key"]] = o

    items = []
    n_preprints_excluded = 0
    for pair in all_excl:
        cm = cohort_meta[pair[0]]
        for st in search_cache[pair]["records"]:
            skey = f"{pair[0]}_{pair[1]}__{st['study_id']}"
            is_ppr = is_preprint_record(st)
            if is_ppr:
                n_preprints_excluded += 1
            txt_hash = hashlib.sha256(f"{st.get('title','')}\n{st.get('abstract','')[:1400]}".encode("utf-8")).hexdigest()[:16]
            items.append({
                "study_key": skey,
                "p_idx": pair[0], "d_idx": pair[1],
                "formula_cn": cm["formula_cn"], "disease_name": str(d_names[pair[1]]),
                "is_preprint": is_ppr,
                "text_sha256": txt_hash,
                **st,
            })

    todo_judge = []
    for it in items:
        if it["is_preprint"]:
            continue
        prev = judge_cache.get(it["study_key"])
        if prev is None or is_api_error_verdict(prev.get("qwen")) or is_api_error_verdict(prev.get("deepseek")):
            todo_judge.append(it)

    n_non_ppr = sum(1 for it in items if not it["is_preprint"])
    print(
        f"[Stage 12B] Adjudicating ALL {n_non_ppr} non-preprint uniform-EN records "
        f"(excluded_preprints={n_preprints_excluded}, fresh_cached={n_non_ppr - len(todo_judge)}, "
        f"fresh_todo={len(todo_judge)}, ZERO legacy cache reuse)...",
        flush=True,
    )
    if todo_judge:
        def _j(it):
            prev = judge_cache.get(it["study_key"], {})
            qv = prev.get("qwen")
            dv = prev.get("deepseek")
            if is_api_error_verdict(qv):
                qv = call_study_judge(base, headers, "qwen4-max", it["formula_cn"], it["disease_name"], it)
            if is_api_error_verdict(dv):
                dv = call_study_judge(base, headers, "deepseek-v3", it["formula_cn"], it["disease_name"], it)
            return {"study_key": it["study_key"], "text_sha256": it["text_sha256"], "qwen": qv, "deepseek": dv}

        with open(UNIFORM_JUDGE_CACHE, "a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=10) as ex:
                futs = [ex.submit(_j, it) for it in todo_judge]
                n_done = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    judge_cache[res["study_key"]] = res
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_done += 1
                    if n_done % 40 == 0 or n_done == len(todo_judge):
                        print(f"  [Judge] {n_done}/{len(todo_judge)} done ({time.time()-t0:.1f}s)", flush=True)

    # Strict hard gate: ZERO API errors allowed!
    n_api_err = sum(
        1 for it in items if (not it["is_preprint"]) and (
            is_api_error_verdict(judge_cache.get(it["study_key"], {}).get("qwen"))
            or is_api_error_verdict(judge_cache.get(it["study_key"], {}).get("deepseek"))
        )
    )
    assert n_api_err == 0, f"FATAL: {n_api_err} Gen-2 API errors remain!"

    # Compile study-level ledger & pair-level metrics
    orig_regs = {"original_monotherapy", "original_addon_comb"}
    mode_prio = {"exact_literal": 4, "exact_literal_ci": 3, "whitespace_norm": 2, "alnum_cjk_norm": 1, "unmatched": 0}
    study_rows = []
    pair_verdict = {}
    q_qual_vec, d_qual_vec, q_orig_vec, d_orig_vec = [], [], [], []
    quote_mode_counts = Counter()

    for pair in all_excl:
        sc = search_cache[pair]
        recs = sc["records"]
        qual_en, orig_en = False, False
        qual_ids = []
        n_pair_ppr = 0
        for st in recs:
            skey = f"{pair[0]}_{pair[1]}__{st['study_id']}"
            is_ppr = is_preprint_record(st)
            if is_ppr:
                n_pair_ppr += 1
                study_rows.append({
                    "p_idx": pair[0], "d_idx": pair[1],
                    "formula_cn": cohort_meta[pair[0]]["formula_cn"],
                    "disease_name": str(d_names[pair[1]]),
                    "study_id": st["study_id"],
                    "source_channel": st["source_channel"],
                    "journal": st.get("journal", ""),
                    "pub_types": st.get("pub_types", ""),
                    "year": st["year"] or "",
                    "raw_title": str(st.get("title", "")).replace("\t", " ").replace("\n", " "),
                    "is_preprint": True,
                    "dual_qualifying": False,
                    "dual_orig_any": False,
                    "qwen_regimen": "excluded_preprint",
                    "deepseek_regimen": "excluded_preprint",
                    "quote_verbatim_grounded": False,
                    "judge_quote_match_mode": "excluded_preprint",
                    "raw_judge_quote": "",
                    "verified_quote": "",
                })
                continue

            jd = judge_cache[skey]
            qv, dv = jd["qwen"], jd["deepseek"]
            q_ok = bool(qv.get("qualifying")) and qv.get("disease_match") == "primary_target" and qv.get("evidence_level") in ("human_clinical", "animal_invivo", "trial_reg_only") and qv.get("formula_regimen") != "wrong_formula_or_absent"
            d_ok = bool(dv.get("qualifying")) and dv.get("disease_match") == "primary_target" and dv.get("evidence_level") in ("human_clinical", "animal_invivo", "trial_reg_only") and dv.get("formula_regimen") != "wrong_formula_or_absent"
            q_qual_vec.append(int(q_ok))
            d_qual_vec.append(int(d_ok))
            dual_q = q_ok and d_ok
            if dual_q:
                q_orig_vec.append(int(qv.get("formula_regimen") in orig_regs))
                d_orig_vec.append(int(dv.get("formula_regimen") in orig_regs))
            dual_o = dual_q and (qv.get("formula_regimen") in orig_regs) and (dv.get("formula_regimen") in orig_regs)
            qq, dq = str(qv.get("verbatim_quote", "") or "").strip(), str(dv.get("verbatim_quote", "") or "").strip()
            g_q, m_q, s_q = check_verbatim_grounding_detailed(qq, st["title"], st["abstract"])
            g_d, m_d, s_d = check_verbatim_grounding_detailed(dq, st["title"], st["abstract"])
            if g_q and (not g_d or mode_prio[m_q] >= mode_prio[m_d]):
                grounded, mode, raw_jq, vq = True, m_q, qq, s_q
            elif g_d:
                grounded, mode, raw_jq, vq = True, m_d, dq, s_d
            else:
                grounded, mode, raw_jq, vq = False, "unmatched", qq or dq, st["title"]
            if dual_q:
                qual_en = True
                qual_ids.append(st["study_id"])
                quote_mode_counts[mode] += 1
            if dual_o:
                orig_en = True
            study_rows.append({
                "p_idx": pair[0], "d_idx": pair[1],
                "formula_cn": cohort_meta[pair[0]]["formula_cn"],
                "disease_name": str(d_names[pair[1]]),
                "study_id": st["study_id"],
                "source_channel": st["source_channel"],
                "journal": st.get("journal", ""),
                "pub_types": st.get("pub_types", ""),
                "year": st["year"] or "",
                "raw_title": str(st.get("title", "")).replace("\t", " ").replace("\n", " "),
                "is_preprint": False,
                "dual_qualifying": dual_q,
                "dual_orig_any": dual_o,
                "qwen_regimen": qv.get("formula_regimen", ""),
                "deepseek_regimen": dv.get("formula_regimen", ""),
                "quote_verbatim_grounded": grounded,
                "judge_quote_match_mode": mode,
                "raw_judge_quote": raw_jq.replace("\t", " ").replace("\n", " ")[:220],
                "verified_quote": vq.replace("\t", " ").replace("\n", " ")[:220],
            })
        if qual_en:
            status = "qualifying_hit"
        elif sc["any_channel_error"]:
            status = "retrieval_error_partial"
        elif len(recs) == 0:
            status = "zero_records_retrieved"
        elif len(recs) == n_pair_ppr:
            status = "preprint_only_excluded"
        else:
            status = "found_nonqualifying"
        pair_verdict[pair] = {
            "en_qual": qual_en, "en_orig": orig_en, "status": status,
            "n_recs": len(recs), "n_preprints": n_pair_ppr,
            "channel_status": sc["channel_status"],
            "any_error": sc["any_channel_error"],
            "qual_ids": "|".join(qual_ids),
        }

    pd.DataFrame(study_rows).to_csv(OUT_DIR / "stage12b_uniform_en_study_ledger.tsv", sep="\t", index=False)

    def eval_arm(other_nom: Set[Tuple[int, int]], label: str) -> dict:
        wf_only = wf_nom - other_nom
        oth_only = other_nom - wf_nom
        st_wf = Counter(pair_verdict[p]["status"] for p in wf_only)
        st_oth = Counter(pair_verdict[p]["status"] for p in oth_only)
        res = {
            "shared": len(wf_nom & other_nom),
            "excl_each": len(wf_only),
            "status_wf": dict(st_wf),
            "status_other": dict(st_oth),
        }
        for key in ("en_qual", "en_orig"):
            dmap = {p: 0 for p in cohort_ps}
            wf_c, oth_c = 0, 0
            for pair in wf_only:
                if pair_verdict[pair][key]:
                    wf_c += 1
                    dmap[pair[0]] += 1
            for pair in oth_only:
                if pair_verdict[pair][key]:
                    oth_c += 1
                    dmap[pair[0]] -= 1
            vec = [dmap[p] for p in cohort_ps]
            res[key] = {"wf": wf_c, "other": oth_c, "diff": wf_c - oth_c, **paired_stats(vec)}
        print(
            f"  [{label:26s}] shared={res['shared']}/300 excl={res['excl_each']} | "
            f"EN_All: {res['en_qual']['wf']} vs {res['en_qual']['other']} (p_w={res['en_qual']['wilcoxon_p']:.4f}, flip={res['en_qual']['exact_sign_flip_p']:.4f}) | "
            f"EN_Orig: {res['en_orig']['wf']} vs {res['en_orig']['other']} (p_w={res['en_orig']['wilcoxon_p']:.4f}, flip={res['en_orig']['exact_sign_flip_p']:.4f})",
            flush=True,
        )
        return res

    r_cov = eval_arm(cov_nom, "WF_1L vs A1_cov_full")
    r_unt = eval_arm(unt_nom, "WF_1L vs A1_untrunc")
    r_att = eval_arm(att_nom, "WF_1L vs A2_AttnPool")

    # Holm-Bonferroni over the 3 exploratory zero-drop EN original-formula contrasts
    raw_ps = [r_cov["en_orig"]["wilcoxon_p"], r_unt["en_orig"]["wilcoxon_p"], r_att["en_orig"]["wilcoxon_p"]]
    holms = holm_bonferroni(raw_ps)
    bhs = bh_fdr(raw_ps)

    non_ppr_rows = [r for r in study_rows if not r["is_preprint"]]
    n_qual_tot = sum(1 for r in non_ppr_rows if r["dual_qualifying"])
    n_grd_tot = sum(1 for r in non_ppr_rows if r["dual_qualifying"] and r["quote_verbatim_grounded"])
    n_err_pairs = sum(1 for p in all_excl if search_cache[p]["any_channel_error"])
    kappa_qual = cohens_kappa(q_qual_vec, d_qual_vec) if q_qual_vec else 0.0
    kappa_orig = cohens_kappa(q_orig_vec, d_orig_vec) if q_orig_vec else 0.0

    # Export complete frozen 4-arm Top-10 nominations + all 243 pair retrieval statuses (including zero-record pairs!)
    def top10_ordered(name: str) -> Dict[str, List[int]]:
        sc = np.load(MAT_DIR / f"linear1l_temporal__{name}.npy").mean(axis=0)
        res_ord = {}
        for p in cohort_ps:
            row = sc[p].astype(np.float64).copy()
            row[~elig] = -1e9
            for d in excl_masks[p]:
                row[d] = -1e9
            res_ord[str(p)] = [int(d) for d in np.argsort(-row)[:10]]
        return res_ord

    frozen_4arm = {
        "cohort_p_idx": cohort_ps,
        "arms": {
            "B2_WholeFull": top10_ordered("B2_WholeFull"),
            "A1_cov_full": top10_ordered("A1_cov_full"),
            "A1_untrunc": top10_ordered("A1_untrunc"),
            "A2_AttnPool": top10_ordered("A2_AttnPool"),
        },
        "exclusive_243_pair_status": [
            {
                "p_idx": pair[0], "d_idx": pair[1],
                "formula_cn": cohort_meta[pair[0]]["formula_cn"],
                "disease_name": str(d_names[pair[1]]),
                "doid": d_idx_to_doid.get(pair[1], ""),
                "in_B2": pair in wf_nom,
                "in_A1_cov_full": pair in cov_nom,
                "in_A1_untrunc": pair in unt_nom,
                "in_A2_AttnPool": pair in att_nom,
                **pair_verdict[pair],
            }
            for pair in all_excl
        ],
    }
    (OUT_DIR / "frozen_4arm_top10_and_243_status.json").write_text(
        json.dumps(frozen_4arm, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    out = {
        "protocol": "Uniform fresh 3-source English search (PubMed E-utilities max 6/query x2, Europe PMC max 6/query x2, ClinicalTrials.gov v2 max 4), uncapped adjudication of all deduplicated non-preprint records, ZERO legacy judge-cache reuse, deterministic preprint exclusion, explicit retry & status tracking",
        "union_exclusive_pairs": len(all_excl),
        "n_pairs_with_any_channel_error": n_err_pairs,
        "n_pairs_zero_records": sum(1 for p in all_excl if pair_verdict[p]["n_recs"] == 0),
        "n_total_records_retrieved": len(study_rows),
        "n_preprints_excluded": n_preprints_excluded,
        "n_studies_adjudicated": len(non_ppr_rows),
        "n_api_errors": n_api_err,
        "n_unique_study_ids": len({r["study_id"] for r in non_ppr_rows}),
        "n_unique_norm_titles": len({norm_title_key(r["raw_title"]) for r in non_ppr_rows if r["raw_title"]}),
        "kappa_study_qualifying": round(kappa_qual, 4),
        "kappa_study_orig_given_qual": round(kappa_orig, 4),
        "n_dual_qualifying_studies": n_qual_tot,
        "n_verbatim_quote_grounded": n_grd_tot,
        "quote_match_mode_breakdown": dict(quote_mode_counts),
        "WF_1L_vs_A1_cov_full": r_cov,
        "WF_1L_vs_A1_untrunc": r_unt,
        "WF_1L_vs_A2_AttnPool": r_att,
        "exploratory_orig_holm_bh": [
            {"comparator": name, "raw_p": round(raw_ps[i], 6), "holm_p": round(holms[i], 6), "bh_q": round(bhs[i], 6)}
            for i, name in enumerate(["A1_cov_full", "A1_untrunc", "A2_AttnPool"])
        ],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "stage12b_uniform_en_zero_drop.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Stage 12B DONE in {out['elapsed_sec']}s | errors={n_err_pairs}/{len(all_excl)} | "
        f"ppr_excl={n_preprints_excluded} | api_err=0 | kappa_qual={kappa_qual:.4f} | "
        f"grounded={n_grd_tot}/{n_qual_tot} {dict(quote_mode_counts)}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
