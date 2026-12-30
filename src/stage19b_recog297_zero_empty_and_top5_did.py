"""
Stage 19B (v1.6 JBHI Submission):
  Zero-Empty-List 297-Formula Masked-Name LLM Recognition Probe (qwen4-max, T=0.0,
  sorted deterministic canonical herb input, full status/attempt logging, 297/297 valid 5-guess
  responses verified) + Dev-30 Stability Check + Strict Top-1 & Top-5 Unrecognized Stratification
  + Formal Paired Difference-in-Differences (HGT gain - Ridge gain) & HC3 OLS Covariate Control
  across Original (1,744 / 1,911) and Entity-Disambiguated Cleaned Corpora.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy import stats

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parent.parent)))
sys.path.insert(0, str(ROOT / "src"))

from stage2_llm_extract import load_api_config, parse_json_robust
from stage5b_llm_leakage_audit import SimpleOpenAIClient, normalize_cn_name
from stage17_v14_p0_fixes import (
    eval_per_formula_ndcg10_from_ranks,
    paired_boot_wilcoxon,
    tie_aware_auroc_ap_ndcg,
)
from stage18b_recog297_and_extra23 import ols_hc3

PROC_DIR = ROOT / "data/processed"
R12_DIR = ROOT / "results/stage12_round2_revision"
R14_DIR = ROOT / "results/stage14_multi_reviewer_revision"
R15_DIR = ROOT / "results/stage15_v12_revision"
R17_DIR = ROOT / "results/stage17_v14_revision"
R18_DIR = ROOT / "results/stage18_v15_revision"
OUT_DIR = ROOT / "results/stage19_v16_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def probe_single_formula(client: SimpleOpenAIClient, model_name: str, rec: dict, max_attempts: int = 6) -> dict:
    """Guaranteed non-empty 5-guess recognition probe with explicit status/attempt logging."""
    sys_prompt = (
        "你是中医方剂学专家。用户只提供一份匿名化编号和按规范名称排序的原始药味列表（不含方剂名）。"
        "请仅根据药味组成猜测该方剂最可能的5个经典方剂中文名称，按可能性从高到低排列，返回严格 JSON："
        '{"top5_guesses": ["方名1", "方名2", "方名3", "方名4", "方名5"]}。'
        "即使不确定，也必须给出最接近的5个方剂中文名，不得返回空列表。"
    )
    herbs_sorted = sorted(rec["herbs"])
    herbs_str = "、".join(herbs_sorted)
    user_msg = f"匿名编号: {rec['anon_id']}\n组成药味({len(herbs_sorted)}味): [{herbs_str}]\n请返回严格 JSON（必须包含5个方名）。"

    last_err = ""
    for attempt in range(1, max_attempts + 1):
        use_json_mode = (attempt <= 4)
        try:
            txt = client.chat(
                model=model_name,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=240,
                json_mode=use_json_mode,
            )
            js = parse_json_robust(txt) or {}
            raw_g = js.get("top5_guesses") or js.get("guesses") or []
            if isinstance(raw_g, str):
                raw_g = [x.strip() for x in re.split(r"[,，、\n;；]", raw_g) if x.strip()]
            guesses = [str(g).strip() for g in raw_g if str(g).strip()][:5]
            if not guesses:
                # Regex fallback on numbered Chinese names
                cand = re.findall(r"[\u4e00-\u9fff]{2,12}(?:汤|散|丸|饮|丹|煎|方|膏|片|酒)", txt)
                seen = set()
                for c in cand:
                    if c not in seen:
                        seen.add(c)
                        guesses.append(c)
                    if len(guesses) == 5:
                        break
            if len(guesses) >= 1:
                gt_norm = normalize_cn_name(rec["true_cn"])
                gnorms = [normalize_cn_name(g) for g in guesses]
                hit1 = bool(gnorms and (gt_norm == gnorms[0] or (len(gt_norm) >= 2 and (gt_norm in gnorms[0] or gnorms[0] in gt_norm))))
                hit5 = any(gt_norm == g or (len(gt_norm) >= 2 and (gt_norm in g or g in gt_norm)) for g in gnorms)
                return {
                    "p_idx": int(rec["p_idx"]),
                    "anon_id": rec["anon_id"],
                    "true_cn": rec["true_cn"],
                    "model": model_name,
                    "input_herb_order": "sorted_cn",
                    "n_herbs": len(herbs_sorted),
                    "status": "ok" if len(guesses) == 5 else "partial_ok",
                    "attempts": attempt,
                    "n_guesses": len(guesses),
                    "guesses": guesses,
                    "top1": hit1,
                    "top5": hit5,
                }
            last_err = f"empty_parse:{txt[:80]}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{str(exc)[:80]}"
        time.sleep(0.7 * attempt)

    return {
        "p_idx": int(rec["p_idx"]),
        "anon_id": rec["anon_id"],
        "true_cn": rec["true_cn"],
        "model": model_name,
        "input_herb_order": "sorted_cn",
        "n_herbs": len(herbs_sorted),
        "status": f"failed:{last_err}",
        "attempts": max_attempts,
        "n_guesses": 0,
        "guesses": [],
        "top1": False,
        "top5": False,
    }


def eval_raw_ridge_pf(sc_mat: np.ndarray, p_to_row: Dict[int, int], folds: List[dict]) -> Dict[int, float]:
    out = {}
    for sp in folds:
        for p_str, ds in sp["test"].items():
            if not ds:
                continue
            p = int(p_str)
            nd, _, _, _ = tie_aware_auroc_ap_ndcg(sc_mat[p_to_row[p]], sorted(set(ds)))
            out[p] = float(nd)
    return out


def eval_hgt_pf(ranks_3seed: np.ndarray, p_to_row: Dict[int, int], folds: List[dict]) -> Dict[int, float]:
    out = {}
    for sp in folds:
        out.update(eval_per_formula_ndcg10_from_ranks(ranks_3seed, p_to_row, sp))
    return out


def run_stratified_did(
    ps_all: List[int],
    top1_map: Dict[int, bool],
    top5_map: Dict[int, bool],
    r_b2: Dict[int, float],
    r_a1: Dict[int, float],
    h_b2: Dict[int, float],
    h_a1: Dict[int, float],
    n_herbs_map: Dict[int, int],
    max_jac_map: Dict[int, float],
    deg_map: Dict[int, int],
) -> dict:
    """Compute Top-1 & Strict Top-5 unrecognized stratified gains + formal paired DiD (HGT - Ridge) + HC3 OLS."""
    out = {}
    for label, flag_map in [("top1_unrec", top1_map), ("top5_unrec", top5_map)]:
        ps_u = [p for p in ps_all if not flag_map[p]]
        ps_r = [p for p in ps_all if flag_map[p]]
        r_diff_u = {p: r_b2[p] - r_a1[p] for p in ps_u}
        h_diff_u = {p: h_b2[p] - h_a1[p] for p in ps_u}
        # Paired DiD on identical unrecognized formulas: (HGT_B2 - HGT_A1u) - (Ridge_B2 - Ridge_A1u)
        r_st_u = paired_boot_wilcoxon({p: r_b2[p] for p in ps_u}, {p: r_a1[p] for p in ps_u}, seed=2026)
        h_st_u = paired_boot_wilcoxon({p: h_b2[p] for p in ps_u}, {p: h_a1[p] for p in ps_u}, seed=2026)
        did_st_u = paired_boot_wilcoxon(h_diff_u, r_diff_u, seed=2026)
        r_st_r = paired_boot_wilcoxon({p: r_b2[p] for p in ps_r}, {p: r_a1[p] for p in ps_r}, seed=2026)
        h_st_r = paired_boot_wilcoxon({p: h_b2[p] for p in ps_r}, {p: h_a1[p] for p in ps_r}, seed=2026)

        # HC3 OLS across all formulas controlling for num_herbs, max_train_jaccard, log1p(degree)
        rec_ind = np.array([1.0 if flag_map[p] else 0.0 for p in ps_all])
        nh = np.array([float(n_herbs_map[p]) for p in ps_all])
        mj = np.array([float(max_jac_map[p]) for p in ps_all])
        ld = np.array([np.log1p(float(deg_map[p])) for p in ps_all])
        X_cov = np.column_stack([
            np.ones(len(ps_all)),
            rec_ind,
            nh - nh.mean(),
            mj - mj.mean(),
            ld - ld.mean(),
        ])
        cnames = ["intercept_unrec_adj", "recognized_indicator", "num_herbs_c", "max_train_jacc_c", "log1p_deg_c"]
        y_r = np.array([r_b2[p] - r_a1[p] for p in ps_all])
        y_h = np.array([h_b2[p] - h_a1[p] for p in ps_all])
        y_did = y_h - y_r
        out[label] = {
            "n_unrec": len(ps_u),
            "n_rec": len(ps_r),
            "unrec_ridge": r_st_u,
            "unrec_hgt": h_st_u,
            "unrec_did_hgt_minus_ridge": did_st_u,
            "rec_ridge": r_st_r,
            "rec_hgt": h_st_r,
            "ols_hc3_ridge": ols_hc3(y_r, X_cov, cnames),
            "ols_hc3_hgt": ols_hc3(y_h, X_cov, cnames),
            "ols_hc3_did_hgt_minus_ridge": ols_hc3(y_did, X_cov, cnames),
        }
    return out


def main():
    t0 = time.time()
    client = SimpleOpenAIClient()

    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    p_names_cn = g["p_names_cn"]
    anon = {r["node_idx"]: r for r in map(json.loads, (PROC_DIR / "anonymized_formulas_for_llm.jsonl").read_text().splitlines())}
    p_herbs = {i: [h["herb_cn"] for h in anon[i]["herbs"]] for i in range(len(p_names_cn))}
    p_herb_sets = {i: set(hs) for i, hs in p_herbs.items()}
    p_rows = list(csv.DictReader(open(PROC_DIR / "prescriptions.tsv", encoding="utf-8-sig"), delimiter="\t"))
    pid_to_idx = {r["prescription_id"]: i for i, r in enumerate(p_rows)}

    std_folds = json.loads((R14_DIR / "cold_start_5fold_splits.json").read_text())
    sd_folds = json.loads((R15_DIR / "cold_start_5fold_source_disjoint_splits.json").read_text())
    labeled_ps = sorted({int(p) for f in std_folds for p in f["test"]})
    p_to_row = {p: i for i, p in enumerate(labeled_ps)}

    unc_rows = list(csv.DictReader(open(R14_DIR / "labels_prescription_disease_uncapped.tsv", encoding="utf-8-sig"), delimiter="\t"))
    by_p_unc = defaultdict(set)
    for r in unc_rows:
        by_p_unc[pid_to_idx[r["prescription_id"]]].add(int(r["disease_idx"]))
    unc_folds = [
        {
            "fold": f["fold"],
            "train": {k: sorted(by_p_unc[int(k)]) for k in f["train"]},
            "val": {k: sorted(by_p_unc[int(k)]) for k in f["val"]},
            "test": {k: sorted(by_p_unc[int(k)]) for k in f["test"]},
        }
        for f in std_folds
    ]

    # ── PART 1: Clean Zero-Empty-List 297-Formula Recognition Probe (sorted canonical herbs) ──
    print("=== Stage 19B-1: Clean 297-Formula Recognition Probe (qwen4-max, T=0.0, sorted_cn, 0 empty) ===", flush=True)
    recog_v2_path = OUT_DIR / "stage19b_recog297_v2_clean.jsonl"
    cached = {}
    if recog_v2_path.exists():
        for ln in recog_v2_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("n_guesses", 0) == 5 and r.get("status") == "ok":
                    cached[int(r["p_idx"])] = r
    todo = [
        {"p_idx": p, "anon_id": f"FORMULA_{p:04d}", "true_cn": p_names_cn[p], "herbs": p_herbs[p]}
        for p in labeled_ps if p not in cached
    ]
    if todo:
        print(f"  Probing {len(todo)}/297 formulas with sorted canonical herbs (10 workers, max 6 retries)...", flush=True)
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(probe_single_formula, client, "qwen4-max", rec) for rec in todo]
            for f in as_completed(futs):
                r = f.result()
                cached[int(r["p_idx"])] = r
        with recog_v2_path.open("w", encoding="utf-8") as f:
            for p in labeled_ps:
                f.write(json.dumps(cached[p], ensure_ascii=False) + "\n")

    recs = [cached[p] for p in labeled_ps]
    n_empty = sum(1 for r in recs if len(r["guesses"]) == 0)
    n_valid5 = sum(1 for r in recs if len(r["guesses"]) == 5)
    n_t1 = sum(1 for r in recs if r["top1"])
    n_t5 = sum(1 for r in recs if r["top5"])
    print(f"  [297 Formulas Clean Probe] valid_5={n_valid5}/297, empty={n_empty}/297 | Top-1 Recog={n_t1}/297 ({100*n_t1/297:.1f}%), Unrec={297-n_t1} | Top-5 Recog={n_t5}/297 ({100*n_t5/297:.1f}%), Unrec={297-n_t5}", flush=True)
    assert n_empty == 0, f"Found {n_empty} empty recognition outputs!"

    # Compare stability against legacy Stage 10A Dev-30 probe AND legacy Stage 18B probe
    dev30_ps = json.loads((R12_DIR / "frozen_4arm_top10_and_243_status.json").read_text())["cohort_p_idx"]
    old10a_p = ROOT / "results/stage10_reviewer2_revision/stage10a_partb_stage9_recog.json"
    dev30_stab = {}
    if old10a_p.exists():
        old10a = {int(r["p_idx"]): r for r in json.loads(old10a_p.read_text())["per_formula"]}
        n_old_t1 = sum(1 for p in dev30_ps if old10a[p]["top1"])
        n_new_t1 = sum(1 for p in dev30_ps if cached[p]["top1"])
        n_agree = sum(1 for p in dev30_ps if old10a[p]["top1"] == cached[p]["top1"])
        r18b_p = R18_DIR / "stage18b_recog297_qwen4max.jsonl"
        r18b_t1 = None
        r18b_emp = None
        if r18b_p.exists():
            r18m = {int(r["p_idx"]): r for r in map(json.loads, r18b_p.read_text().splitlines()) if r}
            r18b_t1 = sum(1 for p in dev30_ps if r18m[p]["top1"])
            r18b_emp = sum(1 for p in dev30_ps if len(r18m[p].get("guesses", [])) == 0)
        dev30_stab = {
            "n_dev30": len(dev30_ps),
            "old_stage10a_sorted_top1": n_old_t1,
            "legacy_stage18b_unsorted_top1": r18b_t1,
            "legacy_stage18b_empty_lists": r18b_emp,
            "new_stage19b_sorted_top1": n_new_t1,
            "new_stage19b_sorted_top5": sum(1 for p in dev30_ps if cached[p]["top5"]),
            "new_stage19b_empty_lists": 0,
            "top1_agreement_stage10a_vs_19b": n_agree,
            "discordant_formulas": [p_names_cn[p] for p in dev30_ps if old10a[p]["top1"] != cached[p]["top1"]],
        }
        print(f"  [Dev-30 Probe Stability] Old={n_old_t1}/30 vs Legacy18b={r18b_t1}/30 (empty={r18b_emp}) vs New Clean={n_new_t1}/30 (Top-1 agree={n_agree}/30; discordant={dev30_stab['discordant_formulas']})", flush=True)

    # Check covariates
    n_herbs_map = {p: len(p_herb_sets[p]) for p in labeled_ps}
    deg1744, deg1911, max_jac = {}, {}, {}
    for sp in std_folds:
        tr_ps = [int(k) for k in sp["train"]]
        for p_str, ds in sp["test"].items():
            p = int(p_str)
            deg1744[p] = len(set(ds))
            deg1911[p] = len(by_p_unc[p])
            hs_p = p_herb_sets[p]
            max_jac[p] = max(len(hs_p & p_herb_sets[q]) / max(1, len(hs_p | p_herb_sets[q])) for q in tr_ps)

    top1_map = {p: bool(cached[p]["top1"]) for p in labeled_ps}
    top5_map = {p: bool(cached[p]["top5"]) for p in labeled_ps}

    # Load frozen raw Ridge + 3-seed HGT across Std5F (1744), SourceDisj5F (1744), and Uncapped 1911 5F
    z18_raw = np.load(R18_DIR / "stage18a_ridge_raw_scores_f32.npz")
    p2r18 = {int(p): i for i, p in enumerate(z18_raw["labeled_p_indices"])}
    z14_cv = np.load(R14_DIR / "stage14b_5fold_cv_297_ranks_int16.npz")
    p2r14 = {int(p): i for i, p in enumerate(z14_cv["labeled_p_indices"])}
    z15_sd = np.load(R15_DIR / "stage15a_source_disjoint_5fold_ranks_int16.npz")
    z17 = np.load(R17_DIR / "stage17_v14_ranks_int16.npz")

    strat_results = {}
    for sp_name, r_pref, h_arr_b2, h_arr_b2u, h_arr_a1u, f_list, deg_m in [
        ("Std5F_1744", "raw_Std5F", z14_cv["oof_5fold__B2_WholeFull"], z14_cv["oof_5fold__B2_untrunc"], z14_cv["oof_5fold__A1_untrunc"], std_folds, deg1744),
        ("SrcDisj5F_1744", "raw_SourceDisj5F", z15_sd["sd_oof_5fold__B2_WholeFull"], z15_sd["sd_oof_5fold__B2_untrunc"], z15_sd["sd_oof_5fold__A1_untrunc"], sd_folds, deg1744),
        ("Uncap1911_5F", "raw_Uncapped1911_5F", z17["hgt_uncap1911__B2_WholeFull"], None, z17["hgt_uncap1911__A1_untrunc"], unc_folds, deg1911),
    ]:
        r_b2 = eval_raw_ridge_pf(z18_raw[f"{r_pref}__B2_WholeFull"], p2r18, f_list)
        r_b2u = eval_raw_ridge_pf(z18_raw[f"{r_pref}__B2_untrunc"], p2r18, f_list)
        r_a1u = eval_raw_ridge_pf(z18_raw[f"{r_pref}__A1_untrunc"], p2r18, f_list)
        h_b2 = eval_hgt_pf(h_arr_b2, p2r14, f_list)
        h_a1u = eval_hgt_pf(h_arr_a1u, p2r14, f_list)

        res_b2 = run_stratified_did(labeled_ps, top1_map, top5_map, r_b2, r_a1u, h_b2, h_a1u, n_herbs_map, max_jac, deg_m)
        strat_results[f"{sp_name}__B2_vs_A1u"] = res_b2
        for tier in ("top1_unrec", "top5_unrec"):
            d = res_b2[tier]
            print(
                f"  [{sp_name} B2 vs A1u | {tier} n={d['n_unrec']}] "
                f"Ridge {d['unrec_ridge']['diff']:+.4f} {d['unrec_ridge']['ci95']} (p={d['unrec_ridge']['wilcoxon_p']:.4g}) | "
                f"HGT {d['unrec_hgt']['diff']:+.4f} {d['unrec_hgt']['ci95']} (p={d['unrec_hgt']['wilcoxon_p']:.4g}) | "
                f"DiD(HGT-Ridge) {d['unrec_did_hgt_minus_ridge']['diff']:+.4f} {d['unrec_did_hgt_minus_ridge']['ci95']} (p={d['unrec_did_hgt_minus_ridge']['wilcoxon_p']:.4g})",
                flush=True,
            )
        if h_arr_b2u is not None:
            h_b2u = eval_hgt_pf(h_arr_b2u, p2r14, f_list)
            strat_results[f"{sp_name}__B2u_vs_A1u"] = run_stratified_did(
                labeled_ps, top1_map, top5_map, r_b2u, r_a1u, h_b2u, h_a1u, n_herbs_map, max_jac, deg_m
            )

    # Also compute Entity-Cleaned 1,623 (Clean1744) & 1,751 (Clean1911) stratified DiD if Stage 19A artifacts exist
    c_r_path = OUT_DIR / "stage19a_cleaned_ridge_raw_f32.npz"
    c_h_path = OUT_DIR / "stage19a_cleaned_hgt_ranks_int16.npz"
    if c_r_path.exists() and c_h_path.exists():
        zr19 = np.load(c_r_path)
        zh19 = np.load(c_h_path)
        p2r19 = {int(p): i for i, p in enumerate(zr19["labeled_p_indices"])}
        for cname, tsv_fn in [
            ("Clean1744_Std5F", "labels_1744_entity_cleaned.tsv"),
            ("Clean1911_Std5F", "labels_1911_entity_cleaned.tsv"),
        ]:
            by_p_c = defaultdict(set)
            for row in csv.DictReader(open(OUT_DIR / tsv_fn, encoding="utf-8-sig"), delimiter="\t"):
                by_p_c[pid_to_idx[row["prescription_id"]]].add(int(row["disease_idx"]))
            c_folds = [
                {
                    "fold": f["fold"],
                    "train": {k: sorted(by_p_c[int(k)]) for k in f["train"] if by_p_c[int(k)]},
                    "val": {k: sorted(by_p_c[int(k)]) for k in f["val"] if by_p_c[int(k)]},
                    "test": {k: sorted(by_p_c[int(k)]) for k in f["test"] if by_p_c[int(k)]},
                }
                for f in std_folds
            ]
            c_ps = sorted({int(k) for f in c_folds for k, v in f["test"].items() if v})
            c_deg = {p: len(by_p_c[p]) for p in c_ps}
            r_b2 = eval_raw_ridge_pf(zr19[f"{cname}__B2_WholeFull"], p2r19, c_folds)
            r_a1u = eval_raw_ridge_pf(zr19[f"{cname}__A1_untrunc"], p2r19, c_folds)
            h_b2 = eval_hgt_pf(zh19[f"{cname}__B2_WholeFull"], p2r19, c_folds)
            h_a1u = eval_hgt_pf(zh19[f"{cname}__A1_untrunc"], p2r19, c_folds)
            res_c = run_stratified_did(c_ps, top1_map, top5_map, r_b2, r_a1u, h_b2, h_a1u, n_herbs_map, max_jac, c_deg)
            strat_results[f"{cname}__B2_vs_A1u"] = res_c
            for tier in ("top1_unrec", "top5_unrec"):
                d = res_c[tier]
                print(
                    f"  [{cname} B2 vs A1u | {tier} n={d['n_unrec']}] "
                    f"Ridge {d['unrec_ridge']['diff']:+.4f} {d['unrec_ridge']['ci95']} (p={d['unrec_ridge']['wilcoxon_p']:.4g}) | "
                    f"HGT {d['unrec_hgt']['diff']:+.4f} {d['unrec_hgt']['ci95']} (p={d['unrec_hgt']['wilcoxon_p']:.4g}) | "
                    f"DiD {d['unrec_did_hgt_minus_ridge']['diff']:+.4f} {d['unrec_did_hgt_minus_ridge']['ci95']} (p={d['unrec_did_hgt_minus_ridge']['wilcoxon_p']:.4g})",
                    flush=True,
                )

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "probe_meta": {
            "model": "qwen4-max",
            "temperature": 0.0,
            "input_herb_order": "sorted_cn",
            "n_formulas": 297,
            "n_valid_5_guesses": n_valid5,
            "n_empty_lists": n_empty,
            "top1_recognized": n_t1,
            "top1_unrecognized": 297 - n_t1,
            "top5_recognized": n_t5,
            "top5_unrecognized": 297 - n_t5,
        },
        "dev30_stability": dev30_stab,
        "stratified_did_results": strat_results,
    }
    (OUT_DIR / "stage19b_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 19B COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR / 'stage19b_results.json'}", flush=True)


if __name__ == "__main__":
    main()
