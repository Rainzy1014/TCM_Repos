"""
Stage 9C: Frozen Equal-Budget Blinded External Retrospective Repositioning Audit
          (Pre-2022 Known-Use Cutoff -> Top-10 Unseen New-Branch Nominations, N=30 Established Formulas)

Directly satisfies ALL FOUR rules of Reviewer Round-4:
  Rule 1 (Repositioning Scenario — "老方找新用途"):
    - Pre-specified cohort: Top N=30 unambiguous established formulas (superstrings==0 in 1,294 corpus)
      with >=6 documented pre-2022 uses (range 6..19).
    - Pre-specified known-use & same-disease-family exclusion: strictly mask ALL <=2022 documented
      uses AND ALL DOID ontology relatives (all descendants, <=2-hop ancestors excluding root, and
      immediate siblings sharing a parent at depth >=3 in doid.obo), restricting candidates to 1,162
      specific named human DOID diseases.
  Rule 2 (Equal-Budget Fair Nomination — Top-K=10, 300 slots/arm):
    - Train ALL methods ONLY on Temporal <=2022 known uses (train <=2021 [707 pairs], val 2022 [130 pairs];
      kNN exposed to ALL 837 <=2022 known uses for maximum fairness), 3 seeds (42, 100, 2024):
        1. WholeFormula_1L : 1L-Linear HGT+LLM + Whole-Formula compatibility text (B2, 194 chars)
        2. PerHerb_1L      : 1L-Linear HGT+LLM + Matched-Length Per-Herb additive text (A1-full, 195 chars)
        3. CommTCM_Full    : Multi-Scale Role-Guided CommTCM-LLM (qwen4-max, B2 + roles)
        4. CommTCM_PerHerb : Multi-Scale CommTCM-LLM + Matched-Length Per-Herb text (A1-full, no LLM roles)
        5. HerbIDF_kNN     : Zero-training Herb-IDF Cosine kNN (using all 837 <=2022 known uses)
    - Pool Top-10 lists, deduplicate, shuffle, and strip arm identities BEFORE external adjudication.
  Rule 3 (Independent Verbatim External Adjudication — Explicitly Labeled Retrospective Validation):
    - Query Europe PMC REST API with TITLE_ABS relevance-first search (using international Pinyin +
      Kampo aliases + DOID synonyms, excluding pure network-pharmacology / docking / review titles)
      AND ClinicalTrials.gov API v2.
    - Dual-model blinded verbatim adjudication (qwen4-max + deepseek-v3, temp=0.0) distinguishing:
        * original vs. modified vs. combined vs. wrong/absent
        * primary_target vs. sequela_complication vs. background
        * human_clinical vs. animal_invivo vs. trial_reg_only vs. insilico_or_review_only
        * exact publication year (separating >=2023 post-cutoff vs. <=2022 external records)
        * explicitly preserving unresolved candidates separately (never treated as pharmacologically invalid!)
  Rule 4 (Researcher-Centric Unblinded Metrics):
    - Verified Hits per 10 Candidates Reviewed (Hits@10 & Hits@5) per arm
    - Formula-paired differences (N=30), Wilcoxon p-values & 2,000-resample Bootstrap 95% CIs
    - Exclusive disagreement yield (Arm A Top-10 \ Arm B Top-10 vs. reverse, Fisher exact test)
"""

import json
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from scipy.stats import fisher_exact, wilcoxon

from dataset import PROC_DIR as _PROC_DIR_STR, load_real_tcm_benchmark
from stage2_llm_extract import load_api_config, parse_json_robust
from stage5a_benchmark_and_ablations import split_dict_to_pairs
from stage6_unified_master_eval import compute_herb_knn_scores
from stage7a_label_and_disagreement_audit import cohens_kappa, wilson_ci
from stage7c_holistic_decomposition import train_commtcm_condition, train_linear1l_condition
from stage9a_freeze_repositioning_lists import get_related_doids, load_doid_hierarchy
from stage9b_blinded_external_adjudication import (
    ADJUDICATOR_SYSTEM_PROMPT,
    FORMULA_ALIASES,
    build_disease_terms,
    call_adjudicator,
    paired_formula_bootstrap,
)

PROC_DIR = Path(_PROC_DIR_STR)
OUT_DIR = Path("./results/stage9_cutoff2022_blinded")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FROZEN_PATH = OUT_DIR / "frozen_cutoff2022_top10.json"
QUEUE_PATH = OUT_DIR / "blinded_union_queue.json"
SEARCH_CACHE = OUT_DIR / "external_search_titleabs_cache.jsonl"
JUDGE_CACHE = OUT_DIR / "blinded_dual_judge_cache.jsonl"
LEDGER_TSV = OUT_DIR / "blinded_external_adjudication_ledger.tsv"
SUMMARY_JSON = OUT_DIR / "stage9c_cutoff2022_results.json"

HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "CommTCM-ExternalAudit/3.1 (mailto:research@example.org)"})

# Extend aliases for the <=2022 Top-30 cohort (zero ambiguity)
EXTRA_ALIASES = {
    **FORMULA_ALIASES,
    "当归龙荟丸": ["Danggui Longhui", "Danggui-Longhui", "Dang-Gui-Long-Hui"],
    "白头翁汤": ["Baitouweng", "Bai-Tou-Weng", "Bai Tou Weng"],
    "二仙汤": ["Erxian", "Er-Xian", "Er Xian Decoction"],
    "通窍活血汤": ["Tongqiao Huoxue", "Tongqiao-Huoxue"],
    "膈下逐瘀汤": ["Gexia Zhuyu", "Gexia-Zhuyu"],
    "钩藤饮": ["Gouteng Yin", "Gouteng-Yin", "Choto-san", "Chotosan"],
    "炙甘草汤": ["Zhigancao", "Zhi-Gan-Cao", "Zhi Gan Cao", "Shakanzo-to", "Shakanzoto"],
    "知柏地黄丸": ["Zhibai Dihuang", "Zhibai-Dihuang"],
    "补肾活血汤": ["Bushen Huoxue", "Bushen-Huoxue"],
}


def build_formula_query_ta(formula_cn: str, formula_pinyin: str) -> str:
    aliases = list(EXTRA_ALIASES.get(formula_cn, []))
    py = formula_pinyin.strip()
    if py:
        aliases.append(py)
        toks = py.split()
        if len(toks) >= 2 and toks[-1].lower() in ("tang", "san", "wan", "yin", "dan", "gao"):
            stem = " ".join(toks[:-1])
            compact = "".join(toks[:-1])
            if len(compact) >= 5:
                aliases.append(compact)
            if len(stem) >= 6:
                aliases.append(stem)
    aliases = list(dict.fromkeys(a.strip() for a in aliases if len(a.strip()) >= 5))[:6]
    return "(" + " OR ".join(f'"{a}"' for a in aliases) + ")"


def search_external_titleabs_first(item: dict) -> dict:
    """Relevance-first TITLE_ABS Europe PMC query (fixes full-text citation crowding bug!)
    + ClinicalTrials.gov v2 check. Strictly blinded to arm identity."""
    f_q = build_formula_query_ta(item["formula_cn"], item["formula_pinyin"])
    d_terms = build_disease_terms(item["disease_name"], item.get("disease_synonyms", ""))
    d_q = "(" + " OR ".join(f'"{t}"' for t in d_terms) + ")"

    records = []
    seen_ids = set()

    # Pass 1: High-precision TITLE_ABS relevance-sorted search (catches exact empirical studies in Title/Abstract!)
    q_ta = (
        f"(TITLE_ABS:{f_q}) AND (TITLE_ABS:{d_q}) "
        f'AND NOT (TITLE:"network pharmacology" OR TITLE:"molecular docking" OR TITLE:"in silico" '
        f'OR TITLE:"systematic review" OR TITLE:"review")'
    )
    for attempt in range(3):
        try:
            r = HTTP.get(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={"query": q_ta, "format": "json", "resultType": "core", "pageSize": 5},
                timeout=20,
            )
            if r.status_code == 200:
                for res in r.json().get("resultList", {}).get("result", []):
                    title = re.sub(r"<[^>]+>", "", str(res.get("title", "")).strip())
                    abs_txt = re.sub(r"<[^>]+>", "", str(res.get("abstractText", "")).strip())
                    if not title:
                        continue
                    rid = f"PMID:{res['pmid']}" if res.get("pmid") else (res.get("pmcid") or res.get("doi") or f"EPMC:{res.get('id','')}")
                    if rid in seen_ids:
                        continue
                    seen_ids.add(rid)
                    ptypes = res.get("pubTypeList", {}).get("pubType", [])
                    if isinstance(ptypes, str):
                        ptypes = [ptypes]
                    records.append({
                        "id": rid, "source": "europepmc_ta", "year": str(res.get("pubYear", "")),
                        "pub_types": ptypes[:5], "title": title[:300], "text": abs_txt[:1600],
                    })
                break
            elif r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))

    # Pass 2: ClinicalTrials.gov v2 check (for human clinical trial registrations/studies)
    primary_alias = (EXTRA_ALIASES.get(item["formula_cn"], []) or [item["formula_pinyin"]])[0]
    try:
        r2 = HTTP.get(
            "https://clinicaltrials.gov/api/v2/studies",
            params={"query.intr": primary_alias, "query.cond": item["disease_name"], "pageSize": 3},
            timeout=15,
        )
        if r2.status_code == 200:
            for st in r2.json().get("studies", [])[:2]:
                ps = st.get("protocolSection", {})
                idm = ps.get("identificationModule", {})
                nid = idm.get("nctId", "")
                if not nid or nid in seen_ids:
                    continue
                seen_ids.add(nid)
                desc = ps.get("descriptionModule", {})
                cond = ps.get("conditionsModule", {})
                arms_m = ps.get("armsInterventionsModule", {})
                stat = ps.get("statusModule", {})
                has_res = bool(st.get("hasResults", False))
                title = idm.get("officialTitle") or idm.get("briefTitle") or ""
                intervs = [f"{x.get('type','')}: {x.get('name','')}" for x in arms_m.get("interventions", [])]
                summary = (
                    f"Conditions: {', '.join(cond.get('conditions', []))}. "
                    f"Interventions: {'; '.join(intervs)}. "
                    f"Status: {stat.get('overallStatus', '')}; HasPostedResults: {has_res}. "
                    f"BriefSummary: {desc.get('briefSummary', '')}"
                )
                records.append({
                    "id": nid, "source": "ctgov", "year": str(stat.get("startDateStruct", {}).get("date", ""))[:4],
                    "pub_types": ["ClinicalTrialRegistration"], "title": title[:300], "text": summary[:1600],
                })
    except Exception:
        pass

    # Prioritize records mentioning both formula & disease in title + having abstracts; keep top 3
    aliases_low = [a.lower() for a in (EXTRA_ALIASES.get(item["formula_cn"], []) + [item["formula_pinyin"], item["formula_cn"]])]
    d_low = [t.lower() for t in d_terms]

    def rank_rec(rec):
        t_low = rec["title"].lower()
        b_low = (rec["title"] + " " + rec["text"]).lower()
        sc = 0
        if any(a in t_low for a in aliases_low if len(a) >= 4): sc += 5
        elif any(a in b_low for a in aliases_low if len(a) >= 4): sc += 2
        if any(dt in t_low for dt in d_low): sc += 4
        elif any(dt in b_low for dt in d_low): sc += 2
        if rec["text"]: sc += 1
        # Slightly prefer clinical trial / newer >=2023 records when tied
        if any("clinical" in pt.lower() or "trial" in pt.lower() for pt in rec.get("pub_types", [])):
            sc += 2
        return sc

    records.sort(key=rank_rec, reverse=True)
    return {
        "blinded_id": item["blinded_id"],
        "p_idx": item["p_idx"],
        "d_idx": item["d_idx"],
        "n_raw_hits": len(records),
        "records": records[:3],
    }


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    base, headers = load_api_config()
    data = load_real_tcm_benchmark()
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    base_priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s8a = torch.load(PROC_DIR / "stage8_holistic_controls_qwen4_max.pt", map_location="cpu", weights_only=False)

    p_ids = g["p_ids"]
    d_names = g["d_names"]
    pid2idx = {pid: i for i, pid in enumerate(p_ids)}

    df_p = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t").fillna("")
    df_d = pd.read_csv(PROC_DIR / "diseases.tsv", sep="\t").fillna("")
    df_l = pd.read_csv(PROC_DIR / "labels_prescription_disease_clinical.tsv", sep="\t")

    p_pinyin = dict(zip(df_p["prescription_id"], df_p["name_pinyin"]))
    d_idx_to_doid = dict(zip(df_d["disease_idx"].astype(int), df_d["doid"].astype(str)))
    doid_to_d_idx = {v: k for k, v in d_idx_to_doid.items()}
    d_idx_to_syns = dict(zip(df_d["disease_idx"].astype(int), df_d["synonyms"].astype(str)))

    # 1. Freeze Step (if not already frozen!)
    if not FROZEN_PATH.exists() or not QUEUE_PATH.exists():
        sp_temp = json.load(open(PROC_DIR / "splits" / "temporal.json"))
        pre22_pos = defaultdict(set)
        for p, d in split_dict_to_pairs(sp_temp["train"]) + split_dict_to_pairs(sp_temp["val"]):
            pre22_pos[p].add(d)

        # Also track ALL 1,744 benchmark pairs (purely for post-hoc audit reporting of non-benchmark discoveries!)
        all_bench_pos = defaultdict(set)
        for _, r in df_l.iterrows():
            p = pid2idx.get(str(r["prescription_id"]), -1)
            if p >= 0:
                all_bench_pos[p].add(int(r["disease_idx"]))

        # Deterministic Top-30 unambiguous established formulas in <=2022
        all_cn = set(df_p["name_cn"].astype(str))
        pre22_df = df_l[df_l["first_year"] <= 2022]
        cnts = pre22_df.groupby(["prescription_id", "prescription_cn"]).size().reset_index(name="n_pre22")
        cnts = cnts.sort_values(["n_pre22", "prescription_id"], ascending=[False, True])

        cohort = []
        for _, r in cnts.iterrows():
            cn = str(r["prescription_cn"])
            pid = str(r["prescription_id"])
            if pid not in pid2idx:
                continue
            if sum(1 for o in all_cn if o != cn and cn in o) > 0:
                continue
            cohort.append({
                "p_idx": int(pid2idx[pid]),
                "prescription_id": pid,
                "formula_cn": cn,
                "formula_pinyin": str(p_pinyin.get(pid, "")),
                "n_known_pre22": int(r["n_pre22"]),
            })
            if len(cohort) == 30:
                break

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
        eligible_d_mask = np.zeros(len(d_names), dtype=bool)
        for d_idx in range(len(d_names)):
            doid = d_idx_to_doid.get(d_idx, "")
            nm = str(d_names[d_idx]).strip().lower()
            if doid.startswith("DOID:") and depth.get(doid, 99) >= 2 and nm not in generic_umbrellas:
                eligible_d_mask[d_idx] = True

        formula_excl_masks = {}
        for c in cohort:
            p = c["p_idx"]
            excl = set(pre22_pos[p])
            for d_known in list(pre22_pos[p]):
                doid = d_idx_to_doid.get(d_known, "")
                if doid.startswith("DOID:"):
                    for rel_doid in get_related_doids(doid, parents, children, depth):
                        if rel_doid in doid_to_d_idx:
                            excl.add(doid_to_d_idx[rel_doid])
            c["n_excluded_pre22_plus_doid_family"] = len(excl)
            formula_excl_masks[p] = excl

        # Train ALL 5 arms STRICTLY on Temporal <=2022 (train<=2021, val=2022; kNN uses all 837 <=2022 pairs!)
        knn_split_pre22 = {"train": {str(p): sorted(ds) for p, ds in pre22_pos.items()}, "val": {}, "test": {}}
        sc_knn = compute_herb_knn_scores(data, knn_split_pre22, mode="idf_cosine")

        seeds = [42, 100, 2024]
        priors_perherb = dict(base_priors)
        priors_perherb["macro_p"] = s8a["macro_p_herb_concat_full"].clone()

        print("[Stage 9C] Training 5 arms strictly on Temporal <=2022 (3 seeds each)...", flush=True)
        sc_wf = np.mean([train_linear1l_condition(data, base_priors, sp_temp, use_llm_macro=True, use_llm_role=False, seed=sd, epochs=90) for sd in seeds], axis=0)
        print("  Arm 1 WholeFormula_1L done.", flush=True)
        sc_ph = np.mean([train_linear1l_condition(data, priors_perherb, sp_temp, use_llm_macro=True, use_llm_role=False, seed=sd, epochs=90) for sd in seeds], axis=0)
        print("  Arm 2 PerHerb_1L done.", flush=True)
        sc_ct = np.mean([train_commtcm_condition(data, base_priors, sp_temp, use_llm_macro=True, use_llm_role=True, seed=sd, epochs=90) for sd in seeds], axis=0)
        print("  Arm 3 CommTCM_Full done.", flush=True)
        sc_ct_ph = np.mean([train_commtcm_condition(data, priors_perherb, sp_temp, use_llm_macro=True, use_llm_role=False, seed=sd, epochs=90) for sd in seeds], axis=0)
        print("  Arm 4 CommTCM_PerHerb done.", flush=True)

        arms = {
            "WholeFormula_1L": sc_wf,
            "PerHerb_1L": sc_ph,
            "CommTCM_Full": sc_ct,
            "CommTCM_PerHerb": sc_ct_ph,
            "HerbIDF_kNN": sc_knn,
        }

        K = 10
        frozen = {
            "metadata": {"n_formulas": 30, "budget_K": K, "cutoff": "<=2022", "arms": list(arms.keys()), "seeds": seeds},
            "cohort": cohort,
            "nominations": {arm: {} for arm in arms},
        }
        union_map = {}
        for c in cohort:
            p = c["p_idx"]
            excl = formula_excl_masks[p]
            for arm_name, sc_mat in arms.items():
                scores = sc_mat[p].astype(np.float64).copy()
                scores[~eligible_d_mask] = -1e18
                for d_ex in excl:
                    scores[d_ex] = -1e18
                top_ds = np.argsort(-scores)[:K].tolist()
                frozen["nominations"][arm_name][str(p)] = [
                    {"rank": r_i + 1, "d_idx": int(d_i), "doid": d_idx_to_doid[int(d_i)], "disease_name": str(d_names[int(d_i)]), "score": round(float(scores[int(d_i)]), 5)}
                    for r_i, d_i in enumerate(top_ds)
                ]
                for d_i in top_ds:
                    assert d_i not in pre22_pos[p], "LEAK into <=2022!"
                    if (p, int(d_i)) not in union_map:
                        union_map[(p, int(d_i))] = {
                            "p_idx": p, "prescription_id": c["prescription_id"],
                            "formula_cn": c["formula_cn"], "formula_pinyin": c["formula_pinyin"],
                            "d_idx": int(d_i), "doid": d_idx_to_doid[int(d_i)],
                            "disease_name": str(d_names[int(d_i)]),
                            "disease_synonyms": str(d_idx_to_syns.get(int(d_i), "")),
                            "in_bench_post22": int(d_i) in all_bench_pos[p],
                        }

        arm_sets = {a: {(int(ps), it["d_idx"]) for ps, items in mp.items() for it in items} for a, mp in frozen["nominations"].items()}
        print(f"  Overlaps (/300): WF1L∩PH1L={len(arm_sets['WholeFormula_1L'] & arm_sets['PerHerb_1L'])}, "
              f"WF1L∩kNN={len(arm_sets['WholeFormula_1L'] & arm_sets['HerbIDF_kNN'])}, "
              f"CT∩CT_PH={len(arm_sets['CommTCM_Full'] & arm_sets['CommTCM_PerHerb'])}, "
              f"CT∩kNN={len(arm_sets['CommTCM_Full'] & arm_sets['HerbIDF_kNN'])}, "
              f"Union={len(union_map)}", flush=True)

        json.dump(frozen, open(FROZEN_PATH, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        blinded_list = list(union_map.values())
        random.Random(20261225).shuffle(blinded_list)
        for idx_b, item in enumerate(blinded_list, 1):
            item["blinded_id"] = f"C22_{idx_b:04d}"
        json.dump(blinded_list, open(QUEUE_PATH, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    else:
        frozen = json.load(open(FROZEN_PATH, encoding="utf-8"))
        blinded_list = json.load(open(QUEUE_PATH, encoding="utf-8"))

    # 2. Blinded External TITLE_ABS Europe PMC + CT.gov v2 Search
    search_map: Dict[str, dict] = {}
    if SEARCH_CACHE.exists():
        for line in open(SEARCH_CACHE, encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                search_map[obj["blinded_id"]] = obj

    todo_s = [q for q in blinded_list if q["blinded_id"] not in search_map]
    print(f"[Stage 9C] External TITLE_ABS search: {len(todo_s)} remaining (cached: {len(search_map)}, union: {len(blinded_list)})", flush=True)
    if todo_s:
        t_s = time.time()
        done_s, hit_s = 0, 0
        with open(SEARCH_CACHE, "a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(search_external_titleabs_first, item) for item in todo_s]
                for fut in as_completed(futs):
                    res = fut.result()
                    search_map[res["blinded_id"]] = res
                    out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    out_f.flush()
                    done_s += 1
                    if res["records"]:
                        hit_s += 1
                    if done_s % 50 == 0 or done_s == len(todo_s):
                        print(f"    Searched {done_s}/{len(todo_s)} (with >=1 TITLE_ABS/NCT record: {hit_s}, {time.time()-t_s:.1f}s)", flush=True)

    with_recs = [q for q in blinded_list if search_map.get(q["blinded_id"], {}).get("records")]
    print(f"  Candidates with >=1 external TITLE_ABS/NCT record: {len(with_recs)}/{len(blinded_list)}", flush=True)

    # 3. Strictly Blinded Dual-Model Verbatim Adjudication (qwen4-max + deepseek-v3)
    judge_map: Dict[str, dict] = {}
    if JUDGE_CACHE.exists():
        for line in open(JUDGE_CACHE, encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                judge_map[f"{obj['blinded_id']}_{obj['judge_model']}"] = obj

    tasks = []
    for item in with_recs:
        bid = item["blinded_id"]
        recs = search_map[bid]["records"]
        aliases = EXTRA_ALIASES.get(item["formula_cn"], [])
        snippets = [
            f"[Record {i} | {r['id']} | Source={r['source']} | Year={r['year']} | Types={','.join(r.get('pub_types', []))}]\nTitle: {r['title']}\nText: {r['text'][:1200]}"
            for i, r in enumerate(recs[:3], 1)
        ]
        up = (
            f"Candidate ID: {bid}\n"
            f"Target Formula: {item['formula_cn']} ({item['formula_pinyin']}; Aliases: {', '.join(aliases)})\n"
            f"Candidate Modern Disease (DOID): {item['disease_name']} (Synonyms: {item.get('disease_synonyms','')[:200]})\n\n"
            + "\n\n".join(snippets)
        )
        for jm in ("qwen4-max", "deepseek-v3"):
            if f"{bid}_{jm}" not in judge_map:
                tasks.append((bid, item["p_idx"], item["d_idx"], jm, up))

    print(f"  Blinded dual-model adjudication tasks remaining: {len(tasks)}", flush=True)
    if tasks:
        t_j = time.time()
        done_j, ok_j = 0, 0
        def run_j(t):
            bid, p, d, jm, up = t
            return bid, p, d, jm, call_adjudicator(base, headers, jm, up)

        with open(JUDGE_CACHE, "a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=12) as ex:
                for fut in as_completed([ex.submit(run_j, t) for t in tasks]):
                    bid, p, d, jm, res = fut.result()
                    done_j += 1
                    if res is not None:
                        ok_j += 1
                        row = {"blinded_id": bid, "p_idx": p, "d_idx": d, "judge_model": jm, **res}
                        judge_map[f"{bid}_{jm}"] = row
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out_f.flush()
                    if done_j % 50 == 0 or done_j == len(tasks):
                        print(f"    Adjudicated {done_j}/{len(tasks)} (ok={ok_j}, {time.time()-t_j:.1f}s)", flush=True)

    retry_j = [t for t in tasks if f"{t[0]}_{t[3]}" not in judge_map]
    if retry_j:
        with open(JUDGE_CACHE, "a", encoding="utf-8") as out_f:
            for bid, p, d, jm, up in retry_j:
                res = call_adjudicator(base, headers, jm, up, retries=5)
                if res is not None:
                    row = {"blinded_id": bid, "p_idx": p, "d_idx": d, "judge_model": jm, **res}
                    judge_map[f"{bid}_{jm}"] = row
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_f.flush()

    # 4. Lock all verdicts BEFORE unblinding
    verdicts: Dict[Tuple[int, int], Dict] = {}
    q_bin, d_bin = [], []
    ledger_rows = []

    def is_hit(j, orig_only=False, empirical_only=False):
        if not j: return False
        f_ok = (j["formula_match"] == "original") if orig_only else (j["formula_match"] in ("original", "modified", "combined"))
        d_ok = j["disease_match"] == "primary_target"
        e_ok = (j["evidence_level"] in ("human_clinical", "animal_invivo")) if empirical_only else (j["evidence_level"] in ("human_clinical", "animal_invivo", "trial_reg_only"))
        return f_ok and d_ok and e_ok

    for item in blinded_list:
        bid = item["blinded_id"]
        p, d = int(item["p_idx"]), int(item["d_idx"])
        recs = search_map.get(bid, {}).get("records", [])
        jq = judge_map.get(f"{bid}_qwen4-max")
        jd = judge_map.get(f"{bid}_deepseek-v3")

        if not recs:
            status = "unresolved_no_record"
            hit_all = hit_emp = hit_orig = False
            ev_tier = f_tier = "unresolved"
        else:
            vq, vd = is_hit(jq), is_hit(jd)
            if jq and jd:
                q_bin.append("hit" if vq else "no")
                d_bin.append("hit" if vd else "no")
            hit_all = vq and vd
            hit_emp = is_hit(jq, empirical_only=True) and is_hit(jd, empirical_only=True)
            hit_orig = is_hit(jq, orig_only=True) and is_hit(jd, orig_only=True)
            if hit_all:
                status = "verified_hit"
                e_set = {jq["evidence_level"], jd["evidence_level"]}
                if jq["evidence_level"] == "human_clinical" and jd["evidence_level"] == "human_clinical":
                    ev_tier = "human_clinical"
                elif "animal_invivo" in e_set:
                    ev_tier = "animal_invivo"
                elif "human_clinical" in e_set:
                    ev_tier = "human_clinical"
                else:
                    ev_tier = "trial_reg_only"
                f_tier = "original" if hit_orig else ("modified" if "modified" in {jq["formula_match"], jd["formula_match"]} else "combined")
            else:
                status = "unresolved_rejected_or_disagree"
                ev_tier = f_tier = "unresolved"

        best_id = (jq.get("best_record_id") if jq and jq.get("best_record_id") else "") or (jd.get("best_record_id") if jd else "") or (recs[0]["id"] if recs else "")
        best_yr = (jq.get("best_year") if jq and jq.get("best_year") else "") or (jd.get("best_year") if jd else "") or (recs[0]["year"] if recs else "")
        yr_int = int(re.search(r"(19|20)\d{2}", str(best_yr)).group(0)) if re.search(r"(19|20)\d{2}", str(best_yr)) else 0
        quote = (jq.get("verbatim_quote") if jq and jq.get("verbatim_quote") else "") or (jd.get("verbatim_quote") if jd else "")

        v_obj = {
            "blinded_id": bid, "p_idx": p, "d_idx": d,
            "formula_cn": item["formula_cn"], "formula_pinyin": item["formula_pinyin"],
            "disease_name": item["disease_name"], "doid": item["doid"],
            "in_bench_post22": bool(item.get("in_bench_post22", False)),
            "n_external_recs": len(recs), "status": status,
            "verified_hit_all": hit_all, "verified_hit_empirical": hit_emp, "verified_hit_original": hit_orig,
            "verified_hit_post2022": bool(hit_all and yr_int >= 2023),
            "verified_hit_nonbench": bool(hit_all and not item.get("in_bench_post22", False)),
            "evidence_tier": ev_tier, "formula_tier": f_tier,
            "qwen_verdict": f"{jq['formula_match']}/{jq['disease_match']}/{jq['evidence_level']}" if jq else "NO_REC",
            "deepseek_verdict": f"{jd['formula_match']}/{jd['disease_match']}/{jd['evidence_level']}" if jd else "NO_REC",
            "best_record_id": best_id, "best_year": yr_int, "verbatim_quote": quote,
        }
        verdicts[(p, d)] = v_obj
        ledger_rows.append(v_obj)

    # 5. UNBLIND NOW!
    arms = list(frozen["nominations"].keys())
    cohort_ps = [c["p_idx"] for c in frozen["cohort"]]
    arm_sets_k10 = {a: {(int(ps), it["d_idx"]) for ps, items in frozen["nominations"][a].items() for it in items[:10]} for a in arms}
    arm_sets_k5 = {a: {(int(ps), it["d_idx"]) for ps, items in frozen["nominations"][a].items() for it in items[:5]} for a in arms}

    for row in ledger_rows:
        key = (row["p_idx"], row["d_idx"])
        row["nominated_by_top10"] = ",".join(a for a in arms if key in arm_sets_k10[a])
        row["nominated_by_top5"] = ",".join(a for a in arms if key in arm_sets_k5[a])
    pd.DataFrame(ledger_rows).to_csv(LEDGER_TSV, sep="\t", index=False)

    arm_summary = {}
    pf_vectors = {K: {tier: {} for tier in ("all", "empirical", "original", "post2022", "nonbench")} for K in (10, 5)}

    for arm in arms:
        arm_summary[arm] = {}
        for K in (10, 5):
            pf_all, pf_emp, pf_orig, pf_post, pf_nb = [], [], [], [], []
            c_hum = c_ani = c_reg = c_orig = c_mc = c_un_nr = c_un_rj = 0
            for p in cohort_ps:
                ha = he = ho = hp23 = hnb = 0
                for it in frozen["nominations"][arm][str(p)][:K]:
                    v = verdicts[(p, it["d_idx"])]
                    if v["verified_hit_all"]:
                        ha += 1
                        if v["evidence_tier"] == "human_clinical": c_hum += 1
                        elif v["evidence_tier"] == "animal_invivo": c_ani += 1
                        else: c_reg += 1
                        if v["verified_hit_original"]: c_orig += 1
                        else: c_mc += 1
                    else:
                        if v["status"] == "unresolved_no_record": c_un_nr += 1
                        else: c_un_rj += 1
                    if v["verified_hit_empirical"]: he += 1
                    if v["verified_hit_original"]: ho += 1
                    if v["verified_hit_post2022"]: hp23 += 1
                    if v["verified_hit_nonbench"]: hnb += 1
                pf_all.append(ha); pf_emp.append(he); pf_orig.append(ho); pf_post.append(hp23); pf_nb.append(hnb)

            pf_vectors[K]["all"][arm] = pf_all
            pf_vectors[K]["empirical"][arm] = pf_emp
            pf_vectors[K]["original"][arm] = pf_orig
            pf_vectors[K]["post2022"][arm] = pf_post
            pf_vectors[K]["nonbench"][arm] = pf_nb
            tot = len(cohort_ps) * K
            arm_summary[arm][f"top{K}"] = {
                "total_slots": tot,
                "hits_all_total": int(sum(pf_all)), "hits_per_10_all": round(10.0 * sum(pf_all) / tot, 3),
                "precision_all_ci95": wilson_ci(int(sum(pf_all)), tot),
                "hits_empirical_total": int(sum(pf_emp)), "hits_per_10_empirical": round(10.0 * sum(pf_emp) / tot, 3),
                "hits_original_total": int(sum(pf_orig)), "hits_per_10_original": round(10.0 * sum(pf_orig) / tot, 3),
                "hits_post2022_total": int(sum(pf_post)), "hits_per_10_post2022": round(10.0 * sum(pf_post) / tot, 3),
                "hits_nonbench_total": int(sum(pf_nb)),
                "breakdown": {
                    "human_clinical": c_hum, "animal_invivo": c_ani, "trial_reg_only": c_reg,
                    "original_formula": c_orig, "modified_or_combined": c_mc,
                    "unresolved_no_external_record": c_un_nr, "unresolved_retrieved_not_qualifying": c_un_rj,
                },
            }

    pairs_to_test = [
        ("WholeFormula_1L_vs_PerHerb_1L",   "WholeFormula_1L", "PerHerb_1L"),
        ("WholeFormula_1L_vs_HerbIDF_kNN",  "WholeFormula_1L", "HerbIDF_kNN"),
        ("CommTCM_Full_vs_CommTCM_PerHerb", "CommTCM_Full",    "CommTCM_PerHerb"),
        ("CommTCM_Full_vs_PerHerb_1L",      "CommTCM_Full",    "PerHerb_1L"),
        ("CommTCM_Full_vs_HerbIDF_kNN",     "CommTCM_Full",    "HerbIDF_kNN"),
        ("WholeFormula_1L_vs_CommTCM",      "WholeFormula_1L", "CommTCM_Full"),
        ("PerHerb_1L_vs_HerbIDF_kNN",       "PerHerb_1L",      "HerbIDF_kNN"),
    ]
    paired_tests = {
        lbl: {f"top{K}_{tier}": paired_formula_bootstrap(pf_vectors[K][tier][a1], pf_vectors[K][tier][a2])
              for K in (10, 5) for tier in ("all", "empirical", "original", "post2022")}
        for lbl, a1, a2 in pairs_to_test
    }

    disagreement_tests = {}
    for lbl, a1, a2 in [
        ("WholeFormula_1L_vs_PerHerb_1L",   "WholeFormula_1L", "PerHerb_1L"),
        ("WholeFormula_1L_vs_HerbIDF_kNN",  "WholeFormula_1L", "HerbIDF_kNN"),
        ("CommTCM_Full_vs_CommTCM_PerHerb", "CommTCM_Full",    "CommTCM_PerHerb"),
        ("CommTCM_Full_vs_HerbIDF_kNN",     "CommTCM_Full",    "HerbIDF_kNN"),
    ]:
        ex1 = arm_sets_k10[a1] - arm_sets_k10[a2]
        ex2 = arm_sets_k10[a2] - arm_sets_k10[a1]
        h1 = sum(1 for k in ex1 if verdicts[k]["verified_hit_all"])
        h2 = sum(1 for k in ex2 if verdicts[k]["verified_hit_all"])
        _, fp_all = fisher_exact([[h1, len(ex1) - h1], [h2, len(ex2) - h2]])
        h1o = sum(1 for k in ex1 if verdicts[k]["verified_hit_original"])
        h2o = sum(1 for k in ex2 if verdicts[k]["verified_hit_original"])
        _, fp_orig = fisher_exact([[h1o, len(ex1) - h1o], [h2o, len(ex2) - h2o]])
        disagreement_tests[lbl] = {
            "n_exclusive_each": len(ex1),
            "hits_all_a": h1, "rate_all_a_pct": round(100.0 * h1 / max(1, len(ex1)), 2),
            "hits_all_b": h2, "rate_all_b_pct": round(100.0 * h2 / max(1, len(ex2)), 2),
            "fisher_p_all": float(fp_all),
            "hits_orig_a": h1o, "hits_orig_b": h2o, "fisher_p_orig": float(fp_orig),
        }

    agree_j = sum(1 for a, b in zip(q_bin, d_bin) if a == b) / max(1, len(q_bin))
    kappa_j = cohens_kappa(q_bin, d_bin)
    summary = {
        "audit_meta": {
            "n_formulas": 30, "budget_K": 10, "cutoff": "<=2022",
            "total_blinded_union": len(blinded_list), "with_external_records": len(with_recs),
            "dual_judge_pairs": len(q_bin), "dual_judge_agreement": round(agree_j, 4), "dual_judge_kappa": kappa_j,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "arm_results": arm_summary,
        "paired_formula_tests": paired_tests,
        "exclusive_disagreement_tests": disagreement_tests,
    }
    json.dump(summary, open(SUMMARY_JSON, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print("\n================ STAGE 9C (<=2022 CUTOFF) EQUAL-BUDGET BLINDED RESULTS ================", flush=True)
    print(f"Blinded union: {len(blinded_list)} | External TITLE_ABS/NCT hits: {len(with_recs)} | Dual-judge agree={agree_j*100:.1f}%, kappa={kappa_j:.3f}")
    print("\n--- Verified Repositioning Hits per 10 Candidates Reviewed (N=30 x Top-10 = 300 slots/arm) ---")
    for arm in arms:
        r10, r5 = arm_summary[arm]["top10"], arm_summary[arm]["top5"]
        bd = r10["breakdown"]
        print(
            f"  {arm:16s} | Top-10: {r10['hits_per_10_all']:.2f}/10 ({r10['hits_all_total']:3d}/300; Emp={r10['hits_empirical_total']:2d}, Orig={r10['hits_original_total']:2d}, >=2023={r10['hits_post2022_total']:2d}, NonBench={r10['hits_nonbench_total']:2d}) "
            f"[Hum={bd['human_clinical']}, Ani={bd['animal_invivo']}, Reg={bd['trial_reg_only']} | Unres={bd['unresolved_no_external_record']}+{bd['unresolved_retrieved_not_qualifying']}] "
            f"| Top-5: {r5['hits_all_total']:2d}/150 ({r5['hits_per_10_all']:.2f}/10)"
        )
    print("\n--- Formula-Paired Differences (N=30, Hits@10) ---")
    for lbl, obj in paired_tests.items():
        t10, t10o, t10p = obj["top10_all"], obj["top10_original"], obj["top10_post2022"]
        print(f"  {lbl:32s} | All: {t10['diff']:+.3f}/10 CI{t10['ci95']} (p={t10['wilcoxon_p']:.4g}, W/T/L={t10['wins_a']}/{t10['ties']}/{t10['wins_b']}) | Orig: {t10o['diff']:+.3f}(p={t10o['wilcoxon_p']:.4g}) | >=2023: {t10p['diff']:+.3f}(p={t10p['wilcoxon_p']:.4g})")
    print("\n--- Exclusive Disagreement Yield (Top-10 A \\ B vs B \\ A) ---")
    for lbl, d in disagreement_tests.items():
        print(f"  {lbl:32s} | n={d['n_exclusive_each']:3d} each | All: {d['hits_all_a']:2d} ({d['rate_all_a_pct']:.1f}%) vs {d['hits_all_b']:2d} ({d['rate_all_b_pct']:.1f}%) Fisher p={d['fisher_p_all']:.4g} | Orig: {d['hits_orig_a']} vs {d['hits_orig_b']} (p={d['fisher_p_orig']:.4g})")


if __name__ == "__main__":
    main()
