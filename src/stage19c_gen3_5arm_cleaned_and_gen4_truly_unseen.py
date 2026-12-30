"""
Stage 19C (v1.6 JBHI Submission):
  1. Gen-3 Disjoint Cohort Re-Audited Across ALL 5 Arms (Ridge+B2, Ridge+A1u, 1L-Linear HGT+B2,
     1L-Linear HGT+A1u, Herb-IDF kNN) with Composition-Aware, Superstring-Rejecting Dual-LLM
     Adjudication + Deterministic Superstring Safety Gate (completely fixing p=1066 Buxue Tang
     vs. Danggui Buxue Tang and any other substring collisions), reporting exact 4-bucket accounting,
     distinct study IDs vs. pair-record judgments, in-1911 vs. outside-1911, and train-seen vs. unseen.
  2. NEW Gen-4 Truly Train-Unseen Cold-Start 30-Formula 5-Arm External Audit:
     - 30 formulas with ZERO training labels (<=2021), ZERO validation labels (2022), ZERO overlap
       with dev-30 or Gen-3, ZERO substring-risk short names (flag26 excluded), and 30 distinct
       Herb-Jaccard <0.50 families (seed=2026).
     - All 5 arms trained identically on entity-cleaned Temporal <=2021 labels, ranked over the
       unified specific named DOID universe (exact intersection: depth>=2, non-umbrella, named DOIDs).
     - Audits the COMPLETE deduplicated union of all 5 arms' Top-10 nominations (all 1,500 slots) via
       uniform 3-source EN retrieval (PubMed + EuropePMC + ClinicalTrials.gov v2, 0 channel errors,
       deterministic preprint exclusion) and composition-aware superstring-rejecting dual-LLM judging
       (qwen4-max + deepseek-v3, T=0.0, assert 0 API errors, verbatim quote grounding).
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import requests
import torch

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parent.parent)))
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_real_tcm_benchmark
from stage2_llm_extract import load_api_config, parse_json_robust
from stage7a_label_and_disagreement_audit import cohens_kappa
from stage9a_freeze_repositioning_lists import get_related_doids, load_doid_hierarchy
from stage11c_study_level_bilingual_audit import (
    bh_fdr,
    check_verbatim_grounding_detailed,
    holm_bonferroni,
    is_preprint_record,
    norm_title_key,
    paired_stats,
    parse_year,
)
from stage16_v13_master_experiments import fit_ridge_scores, l2_norm_rows
from stage17_v14_p0_fixes import (
    compute_herb_idf_prior,
    compute_herb_knn_scores,
    scores_to_int16_ranks,
    train_linear1l_mps,
)
from stage18c_unified_4arm_external_and_s8_833 import (
    build_deterministic_pinyin_aliases,
    fetch_pair_3source,
)
from stage19a_entity_disambiguation_and_clean_retrain import build_herb_components

PROC_DIR = ROOT / "data/processed"
R12_DIR = ROOT / "results/stage12_round2_revision"
R14_DIR = ROOT / "results/stage14_multi_reviewer_revision"
R18_DIR = ROOT / "results/stage18_v15_revision"
OUT_DIR = ROOT / "results/stage19_v16_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 100, 2024]

GENERIC_UMBRELLAS = {
    "disease", "syndrome", "disease of anatomical entity", "disease of cellular proliferation",
    "disease of mental health", "disease of metabolism", "genetic disease", "physical disorder",
    "disease by infectious agent", "cancer", "organ system cancer", "cell type cancer",
    "benign neoplasm", "gastrointestinal system disease", "cardiovascular system disease",
    "nervous system disease", "respiratory system disease", "immune system disease",
    "urinary system disease", "reproductive system disease", "musculoskeletal system disease",
    "endocrine system disease", "integumentary system disease", "hematopoietic system disease",
    "monogenic disease", "autosomal recessive disease", "autosomal dominant disease",
}


def get_unified_eligible_doids(d_rows: List[dict]) -> Tuple[np.ndarray, dict, dict, dict]:
    """Unified specific named DOID universe: DOID:*, depth>=2 in doid.obo, non-umbrella, disease_name != doid."""
    parents, children, depth = load_doid_hierarchy()
    n_d = len(d_rows)
    mask = np.zeros(n_d, dtype=bool)
    for r in d_rows:
        d_idx = int(r["disease_idx"])
        doid = r["doid"]
        nm = r["disease_name"].strip()
        if doid.startswith("DOID:") and depth.get(doid, 99) >= 2 and nm.lower() not in GENERIC_UMBRELLAS and nm != doid:
            mask[d_idx] = True
    return mask, parents, children, depth


def build_superstring_map(p_names_cn: List[str], p_pinyin: Dict[int, str]) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
    """For each formula p, collect all longer proper superstring Chinese names and lowercase pinyin stems across all 1,294 formulas."""
    sup_cn = defaultdict(list)
    sup_py = defaultdict(list)
    for p in range(len(p_names_cn)):
        nc = p_names_cn[p]
        if len(nc) < 2:
            continue
        for q in range(len(p_names_cn)):
            if p == q:
                continue
            nq = p_names_cn[q]
            if nc in nq and nq != nc:
                sup_cn[p].append(nq)
                # Extract pinyin stems for deterministic superstring detection
                for a in build_deterministic_pinyin_aliases(p_pinyin[q]):
                    stem = re.sub(r"\b(tang|wan|san|yin|dan|jian|fang|decoction|pill|powder|formula)\b", "", a.lower()).strip()
                    stem = re.sub(r"\s+", " ", stem)
                    if len(stem) >= 6:
                        sup_py[p].append(stem)
    return {k: sorted(set(v)) for k, v in sup_cn.items()}, {k: sorted(set(v)) for k, v in sup_py.items()}


def deterministic_superstring_hit(p: int, title: str, text: str, p_names_cn: List[str], p_pinyin: Dict[int, str], sup_cn: dict, sup_py: dict) -> Tuple[bool, str]:
    """Return (True, matched_superstring) if title/text mentions a competing longer formula stem and NO standalone mention."""
    if p not in sup_py and p not in sup_cn:
        return False, ""
    hay = f"{title} {text}".lower()
    # Find target formula's own pinyin stems
    own_stems = set()
    for a in build_deterministic_pinyin_aliases(p_pinyin[p]):
        s = re.sub(r"\b(tang|wan|san|yin|dan|jian|fang|decoction|pill|powder|formula)\b", "", a.lower()).strip()
        s = re.sub(r"\s+", " ", s)
        if len(s) >= 4:
            own_stems.add(s)

    matched_sup = []
    for sp in sup_py.get(p, []):
        if sp in hay:
            matched_sup.append(sp)
    for sc in sup_cn.get(p, []):
        if sc.lower() in hay:
            matched_sup.append(sc)
    if not matched_sup:
        return False, ""

    # Check if target appears standalone OUTSIDE any matched superstring!
    stripped = hay
    for ms in sorted(matched_sup, key=len, reverse=True):
        stripped = stripped.replace(ms, " ")
    # Also strip common modifier prefixes immediately preceding own stem (e.g. jiawei/modified/guilu/danggui/longdan/taohong/huanglian/fangji)
    has_standalone = any(re.search(rf"(?<![a-z]){re.escape(st)}(?![a-z])", stripped) for st in own_stems)
    if p_names_cn[p].lower() in stripped:
        has_standalone = True
    if not has_standalone:
        return True, matched_sup[0]
    return False, ""


def call_comp_aware_study_judge(
    base: str,
    headers: dict,
    model: str,
    formula_cn: str,
    formula_pinyin: str,
    herbs_cn: List[str],
    competing_cn: List[str],
    disease_name: str,
    study_id: str,
    year: int,
    title: str,
    text: str,
    retries: int = 5,
) -> dict:
    """Blinded composition-aware, superstring-rejecting study-level adjudicator (T=0.0, assert 0 API errors)."""
    comp_note = ", ".join(competing_cn[:6]) if competing_cn else "none"
    sys_prompt = (
        "You are an expert Traditional Chinese Medicine (TCM) pharmacologist performing a STRICT, BLINDED "
        "study-level literature audit.\n"
        "You receive the TARGET formula name, its EXACT canonical herb composition, competing longer-name formulas "
        "that share its name as a substring, the candidate disease, and ONE study title + abstract.\n"
        "CRITICAL ENTITY-MATCHING RULES:\n"
        "1. formula_regimen MUST be 'different_or_substring' if the study actually evaluates a competing longer/prefixed "
        "formula (e.g., Danggui Buxue Tang [Astragalus+Angelica] when target is Buxue Tang [8 herbs: Salvia+Angelica+...]; "
        "Longdan Xiegan Tang when target is Xiegan Tang; Taohong Siwu Tang when target is Siwu Tang; Fangji Huangqi Tang "
        "when target is Huangqi Tang; Chaihu Jia Longgu Muli Tang when target is Muli Tang; Guilu Erxian Jiao when target is Erxian Tang), "
        "OR if the herbs explicitly listed in the abstract contradict the target formula's canonical herb composition.\n"
        "2. formula_regimen = 'original_monotherapy' ONLY if the study tests the unmodified standalone TARGET formula alone.\n"
        "3. formula_regimen = 'original_addon' ONLY if the study tests the unmodified TARGET formula added to standard Western therapy.\n"
        "4. formula_regimen = 'modified_or_combined' if the study uses Jiawei/modified/subtracted or multi-formula combination.\n"
        "5. formula_regimen = 'unrelated' if the formula is not evaluated.\n"
        "6. evidence_level MUST be one of: 'human_rct_or_clinical', 'human_registered_trial', 'animal_invivo', "
        "'review_or_meta', 'invitro_or_insilico', 'adverse_or_toxicity', 'unrelated'.\n"
        "7. disease_match = true ONLY if the target disease (or a direct subtype/established animal model of it) is a primary therapeutic target.\n"
        "8. Provide an exact verbatim quote (15-160 chars) copied LITERALLY from the Title or Abstract supporting your judgment.\n"
        'Return STRICT JSON ONLY: {"formula_regimen": "...", "disease_match": true|false, "evidence_level": "...", '
        '"quote": "exact literal substring", "reason": "brief <=20 words"}'
    )
    user_msg = (
        f"TARGET FORMULA: {formula_cn} ({formula_pinyin})\n"
        f"TARGET CANONICAL HERBS ({len(herbs_cn)}): {', '.join(herbs_cn)}\n"
        f"COMPETING LONGER SUBSTRING FORMULAS TO REJECT: {comp_note}\n"
        f"CANDIDATE DISEASE: {disease_name}\n"
        f"STUDY ID: {study_id} | YEAR: {year}\n"
        f"TITLE: {title}\n"
        f"ABSTRACT/TEXT: {text[:1800]}"
    )
    valid_reg = {"original_monotherapy", "original_addon", "modified_or_combined", "different_or_substring", "unrelated"}
    valid_ev = {"human_rct_or_clinical", "human_registered_trial", "animal_invivo", "review_or_meta", "invitro_or_insilico", "adverse_or_toxicity", "unrelated"}
    last_err = ""
    for attempt in range(1, retries + 3):
        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
                "max_tokens": 280,
            }
            if attempt <= 3:
                payload["response_format"] = {"type": "json_object"}
            r = requests.post(
                f"{base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"].strip()
            js = parse_json_robust(txt) or {}
            reg = str(js.get("formula_regimen", "")).strip().lower()
            ev = str(js.get("evidence_level", "")).strip().lower()
            dm = bool(js.get("disease_match", False))
            q = str(js.get("quote", "")).strip()[:200]
            if reg in valid_reg and ev in valid_ev:
                return {
                    "formula_regimen": reg,
                    "disease_match": dm,
                    "evidence_level": ev,
                    "quote": q,
                    "reason": str(js.get("reason", "")).strip()[:160],
                }
            last_err = f"bad_schema:{txt[:80]}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{str(exc)[:80]}"
        time.sleep(0.8 * attempt)
    return {
        "formula_regimen": "api_error",
        "disease_match": False,
        "evidence_level": "api_error",
        "quote": "",
        "reason": last_err,
    }


def search_pairs_3source(
    pairs_to_search: List[Tuple[int, int]],
    p_names_cn: List[str],
    p_pinyin: Dict[int, str],
    d_names: Dict[int, str],
    d_syns: Dict[int, str],
    cache_path: Path,
    seed_cache_path: Path | None = None,
) -> Dict[Tuple[int, int], dict]:
    """Uniform 3-source EN retrieval (PubMed + EuropePMC + CT.gov v2), 0 channel errors."""
    cached = {}
    for cp in ([seed_cache_path, cache_path] if seed_cache_path else [cache_path]):
        if cp and cp.exists():
            for ln in cp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    o = json.loads(ln)
                    if not (o.get("any_channel_error", False) or o.get("any_error", False)):
                        cached[(int(o["p_idx"]), int(o["d_idx"]))] = o

    todo = [pk for pk in sorted(set(pairs_to_search)) if pk not in cached]
    if todo:
        print(f"  Running 3-source EN search for {len(todo)} pairs (4 workers, NCBI throttled)...", flush=True)

        def run_one(pk: Tuple[int, int]) -> dict:
            p, d = pk
            res = fetch_pair_3source(p_pinyin[p], d_names[d].strip(), d_syns.get(d, ""))
            res["p_idx"] = p
            res["d_idx"] = d
            res["formula_cn"] = p_names_cn[p]
            res["formula_pinyin"] = p_pinyin[p]
            res["disease_name"] = d_names[d].strip()
            return res

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(run_one, pk) for pk in todo]
            done = 0
            for f in as_completed(futs):
                res = f.result()
                cached[(res["p_idx"], res["d_idx"])] = res
                done += 1
                if done % 60 == 0 or done == len(todo):
                    print(f"    Search progress: {done}/{len(todo)}", flush=True)

        # Retry any errored pairs sequentially
        errs = [pk for pk in todo if cached[pk].get("any_channel_error", False)]
        if errs:
            print(f"    Retrying {len(errs)} errored pairs sequentially...", flush=True)
            for pk in errs:
                time.sleep(1.2)
                cached[pk] = run_one(pk)

        with cache_path.open("w", encoding="utf-8") as f:
            for pk in sorted(set(pairs_to_search)):
                f.write(json.dumps(cached[pk], ensure_ascii=False) + "\n")

    n_err = sum(1 for pk in set(pairs_to_search) if cached[pk].get("any_channel_error", False))
    assert n_err == 0, f"Channel errors remaining: {n_err}"
    return {pk: cached[pk] for pk in set(pairs_to_search)}


def adjudicate_and_summarize_cohort(
    cohort_name: str,
    cohort_ps: List[int],
    arms_top10: Dict[str, Dict[int, List[int]]],
    search_map: Dict[Tuple[int, int], dict],
    base: str,
    headers: dict,
    p_names_cn: List[str],
    p_pinyin: Dict[int, str],
    p_herbs: Dict[int, List[str]],
    d_names: Dict[int, str],
    sup_cn: dict,
    sup_py: dict,
    full_1911_pairs: Set[Tuple[int, int]],
    train_ps_set: Set[int],
    judge_cache_path: Path,
    ledger_tsv_path: Path,
    contrasts_to_run: List[Tuple[str, str, str]],
    prior_stage18c_cache_path: Path | None = None,
    sup_cn_recheck: Set[int] | None = None,
) -> dict:
    """Run composition-aware, superstring-rejecting dual-LLM judging on ALL non-preprint records across the cohort."""
    sup_cn_recheck = sup_cn_recheck or set()
    j_cached = {}
    if judge_cache_path.exists():
        for ln in judge_cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o["qwen"]["formula_regimen"] != "api_error" and o["deepseek"]["formula_regimen"] != "api_error":
                    j_cached[(int(o["p_idx"]), int(o["d_idx"]), str(o["study_id"]))] = o

    # Optional clean carry-over of dual-negative non-flag26 records from Stage 18C
    # while FORCE re-judging: (a) 100% of flag26 substring-risk formulas (incl. p=1066), (b) 100% of any prior
    # positive/single-judge record, (c) 100% of new HGT_A1u records, AND (d) 100 random dual-negative audit controls!
    if prior_stage18c_cache_path and prior_stage18c_cache_path.exists():
        prior_negs = []
        for ln in prior_stage18c_cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            po = json.loads(ln)
            pk = (int(po["p_idx"]), int(po["d_idx"]), str(po["study_id"]))
            if pk in j_cached:
                continue
            p_i = int(po["p_idx"])
            q_qual = bool(po.get("qwen", {}).get("qualifying", False))
            d_qual = bool(po.get("deepseek", {}).get("qualifying", False))
            if (not q_qual) and (not d_qual) and (p_i not in sup_cn_recheck):
                prior_negs.append((pk, po))
        # Hold out 100 random dual-negatives for fresh verification under composition-aware prompt
        rng_neg = np.random.default_rng(2026)
        holdout_idx = set(rng_neg.choice(len(prior_negs), size=min(100, len(prior_negs)), replace=False).tolist()) if prior_negs else set()
        n_carried = 0
        for idx_n, (pk, po) in enumerate(prior_negs):
            if idx_n in holdout_idx:
                continue
            title_s = str(po.get("title", ""))
            sup_f, sup_m = deterministic_superstring_hit(pk[0], title_s, "", p_names_cn, p_pinyin, sup_cn, sup_py)
            j_cached[pk] = {
                "p_idx": pk[0],
                "d_idx": pk[1],
                "pair_key": f"{pk[0]}_{pk[1]}",
                "formula_cn": po.get("formula_cn", p_names_cn[pk[0]]),
                "disease_name": po.get("disease_name", d_names[pk[1]]),
                "study_id": pk[2],
                "channel": po.get("source_channel", ""),
                "year": parse_year(po.get("year")) or 0,
                "title": title_s,
                "det_superstring_rejected": sup_f,
                "det_superstring_match": sup_m,
                "carried_dual_neg_from_s18c": True,
                "qwen": {"formula_regimen": "unrelated", "disease_match": False, "evidence_level": "unrelated", "quote": "", "reason": "dual_neg_s18c"},
                "deepseek": {"formula_regimen": "unrelated", "disease_match": False, "evidence_level": "unrelated", "quote": "", "reason": "dual_neg_s18c"},
                "qwen_grounded": False, "qwen_ground_mode": "none",
                "deepseek_grounded": False, "deepseek_ground_mode": "none",
            }
            n_carried += 1
        print(f"  [{cohort_name}] Carried {n_carried} non-superstring dual-negatives from Stage 18C (freshly re-judging ALL superstring formulas, ALL positives/uncertain, ALL new HGT_A1u pairs, + 100 random negative controls).", flush=True)

    # Collect all non-preprint pair-study jobs
    jobs = []
    n_ppr = 0
    for pk, srec in sorted(search_map.items()):
        for r in srec["records"]:
            if is_preprint_record(r):
                n_ppr += 1
                continue
            key = (pk[0], pk[1], str(r["study_id"]))
            if key not in j_cached:
                jobs.append((pk[0], pk[1], r))

    if jobs:
        print(f"  [{cohort_name}] Adjudicating {len(jobs)} non-preprint pair-record pairs (10 workers, incremental flush, comp-aware + superstring-rejecting)...", flush=True)

        def judge_one(item) -> dict:
            p, d, r = item
            sid = str(r["study_id"])
            yr = parse_year(r.get("year")) or 0
            title = str(r.get("title", ""))
            text = str(r.get("abstract") or r.get("text") or "")
            chan = str(r.get("source_channel") or r.get("channel") or "")
            sup_flag, sup_match = deterministic_superstring_hit(p, title, text, p_names_cn, p_pinyin, sup_cn, sup_py)
            jq = call_comp_aware_study_judge(
                base, headers, "qwen4-max", p_names_cn[p], p_pinyin[p], p_herbs[p],
                sup_cn.get(p, []), d_names[d], sid, yr, title, text
            )
            jd = call_comp_aware_study_judge(
                base, headers, "deepseek-v3", p_names_cn[p], p_pinyin[p], p_herbs[p],
                sup_cn.get(p, []), d_names[d], sid, yr, title, text
            )
            gq_ok, gq_mode, _ = check_verbatim_grounding_detailed(jq["quote"], title, text)
            gd_ok, gd_mode, _ = check_verbatim_grounding_detailed(jd["quote"], title, text)
            return {
                "p_idx": p,
                "d_idx": d,
                "pair_key": f"{p}_{d}",
                "formula_cn": p_names_cn[p],
                "disease_name": d_names[d],
                "study_id": sid,
                "channel": chan,
                "year": yr,
                "title": title,
                "det_superstring_rejected": sup_flag,
                "det_superstring_match": sup_match,
                "qwen": jq,
                "deepseek": jd,
                "qwen_grounded": gq_ok,
                "qwen_ground_mode": gq_mode,
                "deepseek_grounded": gd_ok,
                "deepseek_ground_mode": gd_mode,
            }

        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(judge_one, it) for it in jobs]
            done = 0
            for f in as_completed(futs):
                res = f.result()
                j_cached[(res["p_idx"], res["d_idx"], res["study_id"])] = res
                done += 1
                with judge_cache_path.open("a", encoding="utf-8") as fa:
                    fa.write(json.dumps(res, ensure_ascii=False) + "\n")
                if done % 25 == 0 or done == len(jobs):
                    print(f"    [{cohort_name}] Judged {done}/{len(jobs)}", flush=True)

        # Rewrite clean deduplicated cache
        with judge_cache_path.open("w", encoding="utf-8") as f:
            for k in sorted(j_cached):
                f.write(json.dumps(j_cached[k], ensure_ascii=False) + "\n")

    # Collect all records belonging to this cohort's union
    union_keys = set(search_map.keys())
    all_recs = [o for (p, d, _), o in sorted(j_cached.items()) if (p, d) in union_keys]
    n_api_err = sum(1 for o in all_recs if o["qwen"]["formula_regimen"] == "api_error" or o["deepseek"]["formula_regimen"] == "api_error")
    assert n_api_err == 0, f"{cohort_name} has {n_api_err} API errors!"

    QUAL_EV = {"human_rct_or_clinical", "human_registered_trial", "animal_invivo"}
    QUAL_REG = {"original_monotherapy", "original_addon", "modified_or_combined"}
    ORIG_REG = {"original_monotherapy", "original_addon"}

    def is_qual(v: dict, det_sup: bool) -> bool:
        return (not det_sup) and v["disease_match"] and (v["formula_regimen"] in QUAL_REG) and (v["evidence_level"] in QUAL_EV)

    def is_orig(v: dict, det_sup: bool) -> bool:
        return (not det_sup) and v["disease_match"] and (v["formula_regimen"] in ORIG_REG) and (v["evidence_level"] in QUAL_EV)

    q_qual_b, d_qual_b = [], []
    q_orig_cond, d_orig_cond = [], []
    pair_status = {}  # (p, d) -> bucket & details
    by_pair_recs = defaultdict(list)
    n_det_sup_caught = 0
    for o in all_recs:
        by_pair_recs[(o["p_idx"], o["d_idx"])].append(o)
        dsup = bool(o.get("det_superstring_rejected", False))
        qq = is_qual(o["qwen"], dsup)
        dq = is_qual(o["deepseek"], dsup)
        # Count deterministic superstring catches where BOTH LLMs would otherwise have said orig
        if dsup and is_orig(o["qwen"], False) and is_orig(o["deepseek"], False):
            n_det_sup_caught += 1
        q_qual_b.append(qq)
        d_qual_b.append(dq)
        if qq and dq:
            q_orig_cond.append(is_orig(o["qwen"], dsup))
            d_orig_cond.append(is_orig(o["deepseek"], dsup))

    kappa_q = cohens_kappa(q_qual_b, d_qual_b)
    kappa_o = cohens_kappa(q_orig_cond, d_orig_cond) if q_orig_cond else 1.0

    # Write clean study-level ledger of all dual-qualifying records!
    qual_rows = []
    n_grounded = 0
    for pk in sorted(union_keys):
        recs_pk = by_pair_recs.get(pk, [])
        if not recs_pk:
            pair_status[pk] = {"bucket": "no_records", "dual_qual": False, "dual_orig": False, "human_orig": False, "earliest_orig_yr": 9999}
            continue
        dual_q_recs = [o for o in recs_pk if is_qual(o["qwen"], bool(o.get("det_superstring_rejected"))) and is_qual(o["deepseek"], bool(o.get("det_superstring_rejected")))]
        single_q_recs = [o for o in recs_pk if is_qual(o["qwen"], bool(o.get("det_superstring_rejected"))) != is_qual(o["deepseek"], bool(o.get("det_superstring_rejected")))]
        dual_o_recs = [o for o in dual_q_recs if is_orig(o["qwen"], bool(o.get("det_superstring_rejected"))) and is_orig(o["deepseek"], bool(o.get("det_superstring_rejected")))]
        for o in dual_q_recs:
            g_both = bool(o["qwen_grounded"] or o["deepseek_grounded"])
            if g_both:
                n_grounded += 1
            is_o = o in dual_o_recs
            qual_rows.append({
                "p_idx": o["p_idx"],
                "d_idx": o["d_idx"],
                "formula_cn": o["formula_cn"],
                "disease_name": o["disease_name"],
                "study_id": o["study_id"],
                "source_channel": o["channel"],
                "year": o["year"],
                "dual_orig": is_o,
                "qwen_regimen": o["qwen"]["formula_regimen"],
                "deepseek_regimen": o["deepseek"]["formula_regimen"],
                "qwen_modality": o["qwen"]["evidence_level"],
                "deepseek_modality": o["deepseek"]["evidence_level"],
                "qwen_ground": o["qwen_ground_mode"],
                "deepseek_ground": o["deepseek_ground_mode"],
                "det_superstring_rejected": o.get("det_superstring_rejected", False),
                "title": o["title"],
            })
        if dual_o_recs:
            yrs = [o["year"] for o in dual_o_recs if o["year"] and o["year"] > 1900]
            hum = any(o["qwen"]["evidence_level"] in ("human_rct_or_clinical", "human_registered_trial") and o["deepseek"]["evidence_level"] in ("human_rct_or_clinical", "human_registered_trial") for o in dual_o_recs)
            pair_status[pk] = {"bucket": "dual_confirmed_orig", "dual_qual": True, "dual_orig": True, "human_orig": hum, "earliest_orig_yr": min(yrs) if yrs else 9999}
        elif dual_q_recs:
            pair_status[pk] = {"bucket": "dual_qual_modified_only", "dual_qual": True, "dual_orig": False, "human_orig": False, "earliest_orig_yr": 9999}
        elif single_q_recs:
            pair_status[pk] = {"bucket": "single_judge_uncertain", "dual_qual": False, "dual_orig": False, "human_orig": False, "earliest_orig_yr": 9999}
        else:
            pair_status[pk] = {"bucket": "retrieved_non_qualifying", "dual_qual": False, "dual_orig": False, "human_orig": False, "earliest_orig_yr": 9999}

    with ledger_tsv_path.open("w", encoding="utf-8", newline="") as f:
        if qual_rows:
            w = csv.DictWriter(f, fieldnames=list(qual_rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(qual_rows)

    # Compute exact 4-bucket accounting + hits per arm
    arm_totals = {}
    arm_pf_orig = {}
    arm_pf_all = {}
    for arm_name, by_p in arms_top10.items():
        buckets = Counter()
        orig_cnt = all_cnt = hum_cnt = anim_cnt = pre23_cnt = post22_cnt = out1911_orig = unseen_orig = 0
        pf_o, pf_a = {}, {}
        for p in cohort_ps:
            ds = by_p[p]
            assert len(ds) == 10, f"{arm_name} p={p} has {len(ds)} slots"
            po = pa = 0
            for d in ds:
                st = pair_status[(p, d)]
                buckets[st["bucket"]] += 1
                if st["dual_qual"]:
                    all_cnt += 1
                    pa += 1
                if st["dual_orig"]:
                    orig_cnt += 1
                    po += 1
                    if st["human_orig"]:
                        hum_cnt += 1
                    else:
                        anim_cnt += 1
                    if st["earliest_orig_yr"] <= 2022:
                        pre23_cnt += 1
                    elif st["earliest_orig_yr"] < 9999:
                        post22_cnt += 1
                    if (p, d) not in full_1911_pairs:
                        out1911_orig += 1
                    if p not in train_ps_set:
                        unseen_orig += 1
            pf_o[p] = po
            pf_a[p] = pa
        arm_pf_orig[arm_name] = pf_o
        arm_pf_all[arm_name] = pf_a
        arm_totals[arm_name] = {
            "total_slots": len(cohort_ps) * 10,
            "all_qual": all_cnt,
            "orig": orig_cnt,
            "orig_human": hum_cnt,
            "orig_animal": anim_cnt,
            "orig_le2022": pre23_cnt,
            "orig_ge2023": post22_cnt,
            "orig_outside_1911": out1911_orig,
            "orig_on_train_unseen_formulas": unseen_orig,
            "four_buckets": {
                "no_records": buckets["no_records"],
                "retrieved_non_qualifying": buckets["retrieved_non_qualifying"],
                "single_judge_uncertain": buckets["single_judge_uncertain"],
                "dual_qual_modified_only": buckets["dual_qual_modified_only"],
                "dual_confirmed_orig": buckets["dual_confirmed_orig"],
            },
        }
        print(
            f"  [{cohort_name} | {arm_name:10s}] Orig={orig_cnt:2d}/300 (All={all_cnt:2d} | H={hum_cnt}/A={anim_cnt} | <=22:{pre23_cnt} >=23:{post22_cnt} | Out1911:{out1911_orig}) "
            f"| Buckets: NoRec={buckets['no_records']}, NonQ={buckets['retrieved_non_qualifying']}, Unc={buckets['single_judge_uncertain']}, Mod={buckets['dual_qual_modified_only']}, Orig={buckets['dual_confirmed_orig']}",
            flush=True,
        )

    # Paired contrasts + Holm/BH
    contrasts = {}
    orig_ps = []
    c_keys = []
    for cname, a, b in contrasts_to_run:
        d_orig = [arm_pf_orig[a][p] - arm_pf_orig[b][p] for p in cohort_ps]
        d_all = [arm_pf_all[a][p] - arm_pf_all[b][p] for p in cohort_ps]
        st_o = paired_stats(d_orig)
        st_a = paired_stats(d_all)
        contrasts[cname] = {
            "arm_a": a, "arm_b": b,
            "a_orig": arm_totals[a]["orig"], "b_orig": arm_totals[b]["orig"],
            "a_all": arm_totals[a]["all_qual"], "b_all": arm_totals[b]["all_qual"],
            "orig": st_o, "all": st_a,
        }
        orig_ps.append(st_o["exact_sign_flip_p"])
        c_keys.append(cname)
    holms = holm_bonferroni(orig_ps)
    bhs = bh_fdr(orig_ps)
    for idx, ck in enumerate(c_keys):
        contrasts[ck]["orig"]["holm_p"] = round(float(holms[idx]), 6)
        contrasts[ck]["orig"]["bh_q"] = round(float(bhs[idx]), 6)
        c = contrasts[ck]
        print(
            f"    Contrast {ck}: {c['a_orig']} vs {c['b_orig']} orig (delta={c['orig']['mean_delta_per10']:+.2f}/10 {c['orig']['ci95']}, "
            f"flip p={c['orig']['exact_sign_flip_p']:.4f}, Holm={c['orig']['holm_p']:.4f}) | all {c['a_all']} vs {c['b_all']} (flip p={c['all']['exact_sign_flip_p']:.4f})",
            flush=True,
        )

    distinct_sids = len({o["study_id"] for o in all_recs})
    n_pairs_with_recs = len({(o["p_idx"], o["d_idx"]) for o in all_recs})
    n_pairs_zero = len(union_keys) - n_pairs_with_recs
    return {
        "cohort_name": cohort_name,
        "cohort_size": len(cohort_ps),
        "n_train_seen": sum(1 for p in cohort_ps if p in train_ps_set),
        "n_train_unseen": sum(1 for p in cohort_ps if p not in train_ps_set),
        "n_union_pairs": len(union_keys),
        "n_pairs_with_non_preprint_records": n_pairs_with_recs,
        "n_pairs_zero_records": n_pairs_zero,
        "n_preprints_excluded": n_ppr,
        "n_pair_record_judgments": len(all_recs),
        "n_distinct_study_ids": distinct_sids,
        "n_det_superstring_catches": n_det_sup_caught,
        "n_api_errors": n_api_err,
        "n_dual_qual_records": len(qual_rows),
        "n_grounded_records": n_grounded,
        "kappa_qual": round(float(kappa_q), 6),
        "kappa_orig_given_qual": round(float(kappa_o), 6),
        "arm_totals_of_300": arm_totals,
        "contrasts": contrasts,
    }


def main():
    t0 = time.time()
    base, headers = load_api_config()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Stage 19C starting on {dev}", flush=True)

    data = load_real_tcm_benchmark(ppi_top_k_hgt=12)
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    p_names_cn = g["p_names_cn"]
    p_rows = list(csv.DictReader(open(PROC_DIR / "prescriptions.tsv", encoding="utf-8-sig"), delimiter="\t"))
    pid_to_idx = {r["prescription_id"]: i for i, r in enumerate(p_rows)}
    p_pinyin = {i: r.get("name_pinyin", "") for i, r in enumerate(p_rows)}
    d_rows = list(csv.DictReader(open(PROC_DIR / "diseases.tsv", encoding="utf-8-sig"), delimiter="\t"))
    d_names = {int(r["disease_idx"]): r["disease_name"] for r in d_rows}
    d_syns = {int(r["disease_idx"]): r.get("synonyms", "") for r in d_rows}
    d_idx_to_doid = {int(r["disease_idx"]): r["doid"] for r in d_rows}
    doid_to_idx = {r["doid"]: int(r["disease_idx"]) for r in d_rows if r["doid"].startswith("DOID:")}

    anon = {r["node_idx"]: r for r in map(json.loads, (PROC_DIR / "anonymized_formulas_for_llm.jsonl").read_text().splitlines())}
    p_herbs = {i: [h["herb_cn"] for h in anon[i]["herbs"]] for i in range(len(p_names_cn))}
    p_herb_sets = {i: set(hs) for i, hs in p_herbs.items()}

    elig_mask, parents, children, depth = get_unified_eligible_doids(d_rows)
    n_elig = int(elig_mask.sum())
    print(f"Unified specific named DOID universe: {n_elig} DOIDs", flush=True)
    sup_cn, sup_py = build_superstring_map(p_names_cn, p_pinyin)

    # Load uncapped 1,911 pairs & Stage 19A cleaned 1,911 pairs
    l1911_orig = list(csv.DictReader(open(R14_DIR / "labels_prescription_disease_uncapped.tsv", encoding="utf-8-sig"), delimiter="\t"))
    full_1911_orig = {(pid_to_idx[r["prescription_id"]], int(r["disease_idx"])) for r in l1911_orig}
    le2022_1911_orig = defaultdict(set)
    for r in l1911_orig:
        if int(r["first_year"]) <= 2022:
            le2022_1911_orig[pid_to_idx[r["prescription_id"]]].add(int(r["disease_idx"]))

    c1911_p = OUT_DIR / "labels_1911_entity_cleaned.tsv"
    c_temp_p = OUT_DIR / "temporal_entity_cleaned_pubyear_split.json"
    s19a_p = OUT_DIR / "stage19a_results.json"
    assert c1911_p.exists() and c_temp_p.exists() and s19a_p.exists(), "Run Stage 19A before Stage 19C!"
    l1911_clean = list(csv.DictReader(open(c1911_p, encoding="utf-8-sig"), delimiter="\t"))
    full_1911_clean = {(pid_to_idx[r["prescription_id"]], int(r["disease_idx"])) for r in l1911_clean}
    le2022_1911_clean = defaultdict(set)
    for r in l1911_clean:
        if int(r["first_year"]) <= 2022:
            le2022_1911_clean[pid_to_idx[r["prescription_id"]]].add(int(r["disease_idx"]))
    flag26 = set(json.loads(s19a_p.read_text())["entity_disambiguation"]["flag26_p_indices"])

    def mask_for_formula(p: int, known_le22: Dict[int, Set[int]]) -> np.ndarray:
        m = elig_mask.copy()
        for dk in known_le22.get(p, set()):
            m[dk] = False
            doid = d_idx_to_doid.get(dk, "")
            if doid.startswith("DOID:"):
                for rel in get_related_doids(doid, parents, children, depth):
                    if rel in doid_to_idx:
                        m[doid_to_idx[rel]] = False
        return m

    # =========================================================================
    # PART 19C-1: Gen-3 Disjoint Cohort Re-Audited Across ALL 5 Arms (+ HGT_A1u!)
    # =========================================================================
    print("\n=== PART 19C-1: Gen-3 Disjoint Cohort 5-Arm Composition-Aware Re-Audit ===", flush=True)
    g3_nom_old = json.loads((R18_DIR / "stage18c_gen3_frozen_4arm_nominations.json").read_text())
    g3_cohort = [int(p) for p in g3_nom_old["cohort_p_idx"]]
    sp_tmp_orig = json.loads((R14_DIR / "temporal_uncapped_pubyear_split.json").read_text())
    tr_orig_set = set(map(int, sp_tmp_orig["train"].keys()))

    # Add 5th arm HGT_A1u directly from Stage 14B uncapped temporal frozen 3-seed ranks!
    z14_tm = np.load(R14_DIR / "stage14b_uncapped_temporal_ranks_int16.npz")
    p2r14 = {int(p): i for i, p in enumerate(z14_tm["labeled_p_indices"])}
    rk_hgt_a1u = z14_tm["uncapped_pubyear__A1_untrunc"]  # (3, 297, 1749) lower rank = better

    g3_arms = {k: {int(p): [int(d) for d in ds] for p, ds in v.items()} for k, v in g3_nom_old["arms_top10"].items()}
    g3_arms["HGT_A1u"] = {}
    for p in g3_cohort:
        m = mask_for_formula(p, le2022_1911_orig)
        mean_r = rk_hgt_a1u[:, p2r14[p], :].mean(axis=0)
        mean_r = np.where(m, mean_r, 1e9)
        top10 = [int(x) for x in np.argsort(mean_r, kind="stable")[:10]]
        g3_arms["HGT_A1u"][p] = top10

    # Verify all 1,500 Gen-3 slots fall in unified eligible DOIDs & 0 <=2022 violations
    for ak, by_p in g3_arms.items():
        for p, ds in by_p.items():
            assert len(ds) == 10
            for d in ds:
                assert elig_mask[d], f"Gen-3 {ak} ({p},{d}) outside unified eligible DOIDs!"
                assert d not in le2022_1911_orig[p], f"Gen-3 {ak} ({p},{d}) violates <=2022 mask!"

    g3_union = sorted({(p, d) for by_p in g3_arms.values() for p, ds in by_p.items() for d in ds})
    print(f"  Gen-3 5-Arm union = {len(g3_union)} unique pairs across 1,500 slots (was 592 for 4 arms).", flush=True)

    g3_nom_5arm = {
        "protocol": "Gen-3 Disjoint Cohort 5-Arm Composition-Aware Superstring-Rejecting Audit",
        "n_eligible_doids": n_elig,
        "cohort_p_idx": g3_cohort,
        "n_train_seen": sum(1 for p in g3_cohort if p in tr_orig_set),
        "n_train_unseen": sum(1 for p in g3_cohort if p not in tr_orig_set),
        "arms_top10": {k: {str(p): ds for p, ds in v.items()} for k, v in g3_arms.items()},
        "n_union_pairs": len(g3_union),
    }
    (OUT_DIR / "stage19c_gen3_frozen_5arm_nominations.json").write_text(json.dumps(g3_nom_5arm, indent=2), encoding="utf-8")

    g3_search = search_pairs_3source(
        g3_union, p_names_cn, p_pinyin, d_names, d_syns,
        cache_path=OUT_DIR / "stage19c_gen3_5arm_search_cache.jsonl",
        seed_cache_path=R18_DIR / "stage18c_gen3_search_cache.jsonl",
    )
    g3_summary = adjudicate_and_summarize_cohort(
        cohort_name="Gen3_Disjoint_5Arm",
        cohort_ps=g3_cohort,
        arms_top10=g3_arms,
        search_map=g3_search,
        base=base, headers=headers,
        p_names_cn=p_names_cn, p_pinyin=p_pinyin, p_herbs=p_herbs, d_names=d_names,
        sup_cn=sup_cn, sup_py=sup_py,
        full_1911_pairs=full_1911_orig,
        train_ps_set=tr_orig_set,
        judge_cache_path=OUT_DIR / "stage19c_gen3_5arm_comp_aware_judge_cache.jsonl",
        ledger_tsv_path=OUT_DIR / "stage19c_gen3_5arm_study_ledger.tsv",
        contrasts_to_run=[
            ("Ridge_B2_vs_Ridge_A1u", "Ridge_B2", "Ridge_A1u"),
            ("HGT_B2_vs_HGT_A1u", "HGT_B2", "HGT_A1u"),
            ("Ridge_B2_vs_HGT_B2", "Ridge_B2", "HGT_B2"),
            ("Ridge_B2_vs_Herb_kNN", "Ridge_B2", "Herb_kNN"),
            ("HGT_B2_vs_Herb_kNN", "HGT_B2", "Herb_kNN"),
        ],
        prior_stage18c_cache_path=R18_DIR / "stage18c_gen3_judge_cache.jsonl",
        sup_cn_recheck=flag26,
    )

    # =========================================================================
    # PART 19C-2: NEW Gen-4 Truly Train-Unseen Cold-Start 30-Formula 5-Arm Audit
    # =========================================================================
    print("\n=== PART 19C-2: NEW Gen-4 Truly Train-Unseen Cold-Start 30-Formula 5-Arm Audit ===", flush=True)
    sp_tmp_clean = json.loads(c_temp_p.read_text())
    tr_clean_ps = set(map(int, sp_tmp_clean["train"].keys()))
    va_clean_ps = set(map(int, sp_tmp_clean["val"].keys()))
    te_clean_ps = set(map(int, sp_tmp_clean["test"].keys()))
    p_dev30 = R12_DIR / "frozen_4arm_top10_and_243_status.json"
    if not p_dev30.exists():
        p_dev30 = ROOT / "submission_package/09_Code_Release_Clean/results/stage12_round2_revision/frozen_4arm_top10_and_243_status.json"
    dev30_ps = set(json.loads(p_dev30.read_text())["cohort_p_idx"])
    g3_set = set(g3_cohort)

    labeled_all = sorted({pid_to_idx[r["prescription_id"]] for r in l1911_orig})
    comp_map = build_herb_components(labeled_all, p_herb_sets, thr=0.50)

    # Strictly train-AND-val-unseen, non-dev30, non-Gen3, non-flag26 formulas!
    cand_unseen = sorted(
        p for p in te_clean_ps
        if (p not in tr_clean_ps) and (p not in va_clean_ps) and (p not in dev30_ps) and (p not in g3_set) and (p not in flag26)
    )
    by_fam_u = defaultdict(list)
    for p in cand_unseen:
        by_fam_u[comp_map[p]].append(p)
    print(f"  Eligible truly unseen clean formulas: {len(cand_unseen)} across {len(by_fam_u)} distinct <0.50 families.", flush=True)
    assert len(by_fam_u) >= 30, f"Only {len(by_fam_u)} families available!"

    # Deterministic seed=2026 stratified draw of 30 distinct families (1 formula/family)
    rng = np.random.default_rng(2026)
    rec19b_p = OUT_DIR / "stage19b_recog297_v2_clean.jsonl"
    rec19b = {int(o["p_idx"]): o for o in map(json.loads, rec19b_p.read_text().splitlines())} if rec19b_p.exists() else {}
    # Pick 1 representative per family (deterministic sort by degree desc then p_idx)
    fam_reps = []
    for cid in sorted(by_fam_u):
        rep = sorted(by_fam_u[cid], key=lambda p: (-len(sp_tmp_clean["test"][str(p)]), p))[0]
        fam_reps.append(rep)
    unrec_reps = [p for p in fam_reps if rec19b and not rec19b[p]["top1"]]
    rec_reps = [p for p in fam_reps if (not rec19b) or rec19b[p]["top1"]]
    rng.shuffle(unrec_reps)
    rng.shuffle(rec_reps)
    n_u_take = min(15, len(unrec_reps))
    g4_cohort = sorted(unrec_reps[:n_u_take] + rec_reps[: (30 - n_u_take)])
    assert len(g4_cohort) == 30
    assert len(set(g4_cohort) & tr_clean_ps) == 0 and len(set(g4_cohort) & va_clean_ps) == 0
    assert len(set(g4_cohort) & dev30_ps) == 0 and len(set(g4_cohort) & g3_set) == 0 and len(set(g4_cohort) & flag26) == 0
    assert len({comp_map[p] for p in g4_cohort}) == 30
    print(f"  Gen-4 Cohort frozen: 30 formulas (0/30 train, 0/30 val, 0/30 dev30, 0/30 Gen3, 0/30 flag26, 30 distinct families; {sum(1 for p in g4_cohort if rec19b and not rec19b[p]['top1'])} Top-1 Unrec).", flush=True)

    # Train ALL 5 arms cleanly on entity-cleaned Temporal <=2021!
    priors_b2 = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11_bundle = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    X_b2 = l2_norm_rows(priors_b2["macro_p"].numpy())
    X_a1u = l2_norm_rows(s11_bundle["macro_p_a1_untrunc"].numpy())

    tr_ids = sorted(tr_clean_ps)
    Y_tr = np.zeros((len(tr_ids), 1749), dtype=np.float64)
    for ri, p in enumerate(tr_ids):
        Y_tr[ri, sp_tmp_clean["train"][str(p)]] = 1.0
    sc_r_b2 = fit_ridge_scores(X_b2, tr_ids, g4_cohort, Y_tr, lam=1.0)
    sc_r_a1u = fit_ridge_scores(X_a1u, tr_ids, g4_cohort, Y_tr, lam=1.0)
    sc_knn_all = compute_herb_knn_scores(data, sp_tmp_clean, mode="idf_cosine")

    # 3-seed 1L-Linear HGT (B2 & A1u) on entity-cleaned Temporal <=2021
    ei_dev = {k: v.to(dev) for k, v in data.edge_index_with_ppi.items()}
    bf_dev = {k: v.to(dev) for k, v in data.bio_feats.items()}
    herb_idf_dev = compute_herb_idf_prior(data).to(dev)
    macro_d_dev = priors_b2["macro_d"].float().to(dev)

    g4_hgt_cache = OUT_DIR / "stage19c_gen4_hgt_ranks_int16.npz"
    if g4_hgt_cache.exists():
        z4 = np.load(g4_hgt_cache)
        rk4_b2 = z4["hgt_b2"]
        rk4_a1u = z4["hgt_a1u"]
    else:
        print("  Training 3-seed 1L-Linear HGT (B2 & A1-untrunc) on Entity-Cleaned Temporal <=2021...", flush=True)
        mp_b2_d = priors_b2["macro_p"].float().to(dev)
        mp_a1u_d = s11_bundle["macro_p_a1_untrunc"].float().to(dev)
        rk4_b2 = np.stack([scores_to_int16_ranks(train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, mp_b2_d, macro_d_dev, sp_tmp_clean, sd, dev), g4_cohort) for sd in SEEDS], axis=0)
        rk4_a1u = np.stack([scores_to_int16_ranks(train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, mp_a1u_d, macro_d_dev, sp_tmp_clean, sd, dev), g4_cohort) for sd in SEEDS], axis=0)
        np.savez_compressed(g4_hgt_cache, hgt_b2=rk4_b2, hgt_a1u=rk4_a1u, cohort_p_idx=np.array(g4_cohort, dtype=np.int32))

    # Build frozen Top-10 nominations for all 5 arms over unified 1,159 eligible DOIDs!
    g4_arms = {k: {} for k in ["Ridge_B2", "Ridge_A1u", "HGT_B2", "HGT_A1u", "Herb_kNN"]}
    for ci, p in enumerate(g4_cohort):
        m = mask_for_formula(p, le2022_1911_clean)
        g4_arms["Ridge_B2"][p] = [int(x) for x in np.argsort(-np.where(m, sc_r_b2[ci], -1e18), kind="stable")[:10]]
        g4_arms["Ridge_A1u"][p] = [int(x) for x in np.argsort(-np.where(m, sc_r_a1u[ci], -1e18), kind="stable")[:10]]
        g4_arms["Herb_kNN"][p] = [int(x) for x in np.argsort(-np.where(m, sc_knn_all[p], -1e18), kind="stable")[:10]]
        g4_arms["HGT_B2"][p] = [int(x) for x in np.argsort(np.where(m, rk4_b2[:, ci, :].mean(axis=0), 1e9), kind="stable")[:10]]
        g4_arms["HGT_A1u"][p] = [int(x) for x in np.argsort(np.where(m, rk4_a1u[:, ci, :].mean(axis=0), 1e9), kind="stable")[:10]]

    g4_union = sorted({(p, d) for by_p in g4_arms.values() for p, ds in by_p.items() for d in ds})
    print(f"  Gen-4 Truly Unseen 5-Arm union = {len(g4_union)} unique pairs across 1,500 slots.", flush=True)

    g4_nom = {
        "protocol": "Gen-4 Truly Train-Unseen Cold-Start 30-Formula 5-Arm Uniform 3-Source External Audit",
        "seed": 2026,
        "n_eligible_doids": n_elig,
        "train_split": "temporal_entity_cleaned_pubyear_le2021",
        "cohort_p_idx": g4_cohort,
        "n_train_seen": 0,
        "n_val_seen": 0,
        "n_flag26_overlap": 0,
        "n_dev30_overlap": 0,
        "n_gen3_overlap": 0,
        "n_distinct_families": 30,
        "n_top1_unrec": sum(1 for p in g4_cohort if rec19b and not rec19b[p]["top1"]),
        "arms_top10": {k: {str(p): ds for p, ds in v.items()} for k, v in g4_arms.items()},
        "n_union_pairs": len(g4_union),
    }
    (OUT_DIR / "stage19c_gen4_truly_unseen_frozen_5arm_nominations.json").write_text(json.dumps(g4_nom, indent=2), encoding="utf-8")

    g4_search = search_pairs_3source(
        g4_union, p_names_cn, p_pinyin, d_names, d_syns,
        cache_path=OUT_DIR / "stage19c_gen4_5arm_search_cache.jsonl",
    )
    g4_summary = adjudicate_and_summarize_cohort(
        cohort_name="Gen4_TrulyUnseen_ColdStart_5Arm",
        cohort_ps=g4_cohort,
        arms_top10=g4_arms,
        search_map=g4_search,
        base=base, headers=headers,
        p_names_cn=p_names_cn, p_pinyin=p_pinyin, p_herbs=p_herbs, d_names=d_names,
        sup_cn=sup_cn, sup_py=sup_py,
        full_1911_pairs=full_1911_clean,
        train_ps_set=tr_clean_ps,
        judge_cache_path=OUT_DIR / "stage19c_gen4_5arm_comp_aware_judge_cache.jsonl",
        ledger_tsv_path=OUT_DIR / "stage19c_gen4_5arm_study_ledger.tsv",
        contrasts_to_run=[
            ("Ridge_B2_vs_Ridge_A1u", "Ridge_B2", "Ridge_A1u"),
            ("HGT_B2_vs_HGT_A1u", "HGT_B2", "HGT_A1u"),
            ("Ridge_B2_vs_HGT_B2", "Ridge_B2", "HGT_B2"),
            ("Ridge_B2_vs_Herb_kNN", "Ridge_B2", "Herb_kNN"),
            ("HGT_B2_vs_Herb_kNN", "HGT_B2", "Herb_kNN"),
        ],
    )

    out_all = {
        "runtime_sec": round(time.time() - t0, 1),
        "n_unified_eligible_doids": n_elig,
        "gen3_disjoint_5arm_comp_aware": g3_summary,
        "gen4_truly_unseen_5arm_comp_aware": g4_summary,
    }
    (OUT_DIR / "stage19c_results.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nStage 19C COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR / 'stage19c_results.json'}", flush=True)


if __name__ == "__main__":
    main()
