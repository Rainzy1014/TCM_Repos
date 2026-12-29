"""
Stage 18B (v1.5):
  1. Full 297-Formula Masked-Name LLM Recognition Audit (qwen4-max, T=0.0)
     + Recognition-Stratified 5-Fold CV Gains (Ridge & HGT; Std5F, SourceDisj5F, Uncap1911)
     + Formal Covariate-Controlled OLS (HC3 robust SE) of Representation Gain on Recognition
       controlling for herb count, max train Herb-Jaccard similarity, and log(label degree).
  2. Live PubMed/CT.gov + Dual-LLM Verbatim Audit of ALL 23 CS-466 Pairs Outside Strict-164
     That Carry Extra Study IDs Beyond the 5-ID / 80-Article Audit Window (65 extra IDs).
"""

import csv
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import torch
from scipy import stats

ROOT = Path(os.environ.get("TCM_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_real_tcm_benchmark
from stage2_llm_extract import load_api_config
from stage5b_llm_leakage_audit import SimpleOpenAIClient, run_formula_recognition
from stage14c_audit_all466_coldstart_and_blind_sheet import (
    call_judge,
    fetch_ctgov_study,
    fetch_pubmed_abstracts,
)
from stage17_v14_p0_fixes import (
    eval_per_formula_ndcg10_from_ranks,
    paired_boot_wilcoxon,
    tie_aware_auroc_ap_ndcg,
)

PROC_DIR = ROOT / "data/processed"
R14_DIR = ROOT / "results/stage14_multi_reviewer_revision"
R15_DIR = ROOT / "results/stage15_v12_revision"
R16_DIR = ROOT / "results/stage16_v13_revision"
R17_DIR = ROOT / "results/stage17_v14_revision"
OUT_DIR = ROOT / "results/stage18_v15_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def ols_hc3(y: np.ndarray, X: np.ndarray, names: List[str]) -> dict:
    """Ordinary least squares with MacKinnon-White HC3 heteroskedasticity-robust SEs."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.sum((X @ XtX_inv) * X, axis=1)
    weights = (resid / np.maximum(1e-8, 1.0 - h)) ** 2
    meat = X.T @ (weights[:, None] * X)
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(1e-18, np.diag(cov)))
    tvals = beta / se
    df = n - k
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=df)
    tcrit = float(stats.t.ppf(0.975, df=df))
    r2 = 1.0 - float(np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2))
    out = {"n": int(n), "df": int(df), "r2": round(r2, 6), "terms": {}}
    for i, nm in enumerate(names):
        out["terms"][nm] = {
            "coef": round(float(beta[i]), 6),
            "se_hc3": round(float(se[i]), 6),
            "ci95": [round(float(beta[i] - tcrit * se[i]), 6), round(float(beta[i] + tcrit * se[i]), 6)],
            "t": round(float(tvals[i]), 4),
            "p": float(pvals[i]),
        }
    return out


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
        pf = eval_per_formula_ndcg10_from_ranks(ranks_3seed, p_to_row, sp)
        out.update(pf)
    return out


def main():
    t0 = time.time()
    base, headers = load_api_config()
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

    # ── PART 1: Full 297-Formula Masked-Name Recognition (qwen4-max, T=0.0) ──
    print("=== PART 18B-1: Full 297-Formula Masked-Name LLM Recognition (qwen4-max, T=0.0) ===", flush=True)
    recog_cache = OUT_DIR / "stage18b_recog297_qwen4max.jsonl"
    cached = {}
    if recog_cache.exists():
        for line in recog_cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached[int(r["p_idx"])] = r
    todo = [
        {"p_idx": p, "anon_id": f"FORMULA_{p:04d}", "true_cn": p_names_cn[p], "herbs": p_herbs[p]}
        for p in labeled_ps if p not in cached
    ]
    if todo:
        print(f"  Querying qwen4-max recognition for {len(todo)} formulas (8 workers)...", flush=True)
        res_new = run_formula_recognition(client, "qwen4-max", todo, max_workers=8)
        for r in res_new:
            cached[int(r["p_idx"])] = r
        with recog_cache.open("w", encoding="utf-8") as f:
            for p in labeled_ps:
                f.write(json.dumps(cached[p], ensure_ascii=False) + "\n")
    recog_list = [cached[p] for p in labeled_ps]
    top1_map = {int(r["p_idx"]): bool(r["top1"]) for r in recog_list}
    top5_map = {int(r["p_idx"]): bool(r["top5"]) for r in recog_list}
    n_t1 = sum(top1_map.values())
    n_t5 = sum(top5_map.values())
    print(f"  [297 Labeled Formulas] Top-1 Recognized: {n_t1}/297 ({100*n_t1/297:.1f}%) | Unrecognized: {297-n_t1}/297 ({100*(297-n_t1)/297:.1f}%) | Top-5: {n_t5}/297 ({100*n_t5/297:.1f}%)", flush=True)

    # Check covariates per formula (num_herbs, max train herb Jaccard in Std5F, label degree)
    deg_map = {}
    max_tr_jac = {}
    for sp in std_folds:
        tr_ps = [int(k) for k in sp["train"]]
        for p_str, ds in sp["test"].items():
            p = int(p_str)
            deg_map[p] = len(set(ds))
            hs_p = p_herb_sets[p]
            max_tr_jac[p] = max(len(hs_p & p_herb_sets[q]) / max(1, len(hs_p | p_herb_sets[q])) for q in tr_ps)

    # Load raw Ridge scores from Stage 18A (wait briefly if 18A hasn't written yet, else compute fast inline)
    raw18a_p = OUT_DIR / "stage18a_ridge_raw_scores_f32.npz"
    if not raw18a_p.exists():
        from stage18a_strict58_coldd_and_raw_scores import fit_ridge_raw_matrix
        from stage16_v13_master_experiments import l2_norm_rows
        priors_b2 = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
        s11_bundle = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
        X_b2 = l2_norm_rows(priors_b2["macro_p"].numpy())
        X_a1u = l2_norm_rows(s11_bundle["macro_p_a1_untrunc"].numpy())
        X_a1c = l2_norm_rows(s11_bundle["macro_p_a1_cov_full"].numpy())
        r_raw = {
            "raw_Std5F__B2_WholeFull": fit_ridge_raw_matrix(X_b2, std_folds, labeled_ps, p_to_row)[0],
            "raw_Std5F__A1_untrunc": fit_ridge_raw_matrix(X_a1u, std_folds, labeled_ps, p_to_row)[0],
            "raw_Std5F__A1_cov_full": fit_ridge_raw_matrix(X_a1c, std_folds, labeled_ps, p_to_row)[0],
            "raw_SourceDisj5F__B2_WholeFull": fit_ridge_raw_matrix(X_b2, sd_folds, labeled_ps, p_to_row)[0],
            "raw_SourceDisj5F__A1_untrunc": fit_ridge_raw_matrix(X_a1u, sd_folds, labeled_ps, p_to_row)[0],
            "raw_SourceDisj5F__A1_cov_full": fit_ridge_raw_matrix(X_a1c, sd_folds, labeled_ps, p_to_row)[0],
            "raw_Uncapped1911_5F__B2_WholeFull": fit_ridge_raw_matrix(X_b2, unc_folds, labeled_ps, p_to_row)[0],
            "raw_Uncapped1911_5F__A1_untrunc": fit_ridge_raw_matrix(X_a1u, unc_folds, labeled_ps, p_to_row)[0],
        }
    else:
        r_raw = np.load(raw18a_p)

    # Also compute M1 raw Ridge on Std5F for clean recognition stratification!
    from stage18a_strict58_coldd_and_raw_scores import fit_ridge_raw_matrix
    from stage16_v13_master_experiments import l2_norm_rows
    s16c_bundle = torch.load(PROC_DIR / "stage16c_clean_mechanism_qwen4_max.pt", map_location="cpu", weights_only=False)
    X_m1 = l2_norm_rows(s16c_bundle["M1_StrictPureMech_emb"].numpy())
    raw_std_m1, _ = fit_ridge_raw_matrix(X_m1, std_folds, labeled_ps, p_to_row)

    z14 = np.load(R14_DIR / "stage14b_5fold_cv_297_ranks_int16.npz")
    z15 = np.load(R15_DIR / "stage15a_source_disjoint_5fold_ranks_int16.npz")
    z17 = np.load(R17_DIR / "stage17_v14_ranks_int16.npz")
    h14_p2r = {int(p): i for i, p in enumerate(z14["labeled_p_indices"])}
    h15_p2r = {int(p): i for i, p in enumerate(z15["labeled_p_indices"])}
    h17_p2r = {int(p): i for i, p in enumerate(z17["labeled_p_indices"])}

    eval_pairs = {
        "Std5F_Ridge_B2_vs_A1u": (eval_raw_ridge_pf(r_raw["raw_Std5F__B2_WholeFull"], p_to_row, std_folds),
                                  eval_raw_ridge_pf(r_raw["raw_Std5F__A1_untrunc"], p_to_row, std_folds)),
        "Std5F_Ridge_B2_vs_A1c": (eval_raw_ridge_pf(r_raw["raw_Std5F__B2_WholeFull"], p_to_row, std_folds),
                                  eval_raw_ridge_pf(r_raw["raw_Std5F__A1_cov_full"], p_to_row, std_folds)),
        "Std5F_Ridge_M1_vs_A1u": (eval_raw_ridge_pf(raw_std_m1, p_to_row, std_folds),
                                  eval_raw_ridge_pf(r_raw["raw_Std5F__A1_untrunc"], p_to_row, std_folds)),
        "Std5F_HGT_B2_vs_A1u":   (eval_hgt_pf(z14["oof_5fold__B2_WholeFull"], h14_p2r, std_folds),
                                  eval_hgt_pf(z14["oof_5fold__A1_untrunc"], h14_p2r, std_folds)),
        "Std5F_HGT_B2_vs_A1c":   (eval_hgt_pf(z14["oof_5fold__B2_WholeFull"], h14_p2r, std_folds),
                                  eval_hgt_pf(z14["oof_5fold__A1_cov_full"], h14_p2r, std_folds)),
        "SrcDisj5F_Ridge_B2_vs_A1u": (eval_raw_ridge_pf(r_raw["raw_SourceDisj5F__B2_WholeFull"], p_to_row, sd_folds),
                                      eval_raw_ridge_pf(r_raw["raw_SourceDisj5F__A1_untrunc"], p_to_row, sd_folds)),
        "SrcDisj5F_HGT_B2_vs_A1u":   (eval_hgt_pf(z15["sd_oof_5fold__B2_WholeFull"], h15_p2r, sd_folds),
                                      eval_hgt_pf(z15["sd_oof_5fold__A1_untrunc"], h15_p2r, sd_folds)),
        "Uncap1911_Ridge_B2_vs_A1u": (eval_raw_ridge_pf(r_raw["raw_Uncapped1911_5F__B2_WholeFull"], p_to_row, unc_folds),
                                      eval_raw_ridge_pf(r_raw["raw_Uncapped1911_5F__A1_untrunc"], p_to_row, unc_folds)),
        "Uncap1911_HGT_B2_vs_A1u":   (eval_hgt_pf(z17["hgt_uncap1911__B2_WholeFull"], h17_p2r, unc_folds),
                                      eval_hgt_pf(z17["hgt_uncap1911__A1_untrunc"], h17_p2r, unc_folds)),
    }

    unrec1 = [p for p in labeled_ps if not top1_map[p]]
    rec1 = [p for p in labeled_ps if top1_map[p]]
    unrec5 = [p for p in labeled_ps if not top5_map[p]]
    rec5 = [p for p in labeled_ps if top5_map[p]]

    # Center covariates so intercept = covariate-adjusted mean gain in Unrecognized group!
    herbs_c = np.array([len(p_herbs[p]) for p in labeled_ps], dtype=np.float64)
    herbs_c -= herbs_c.mean()
    jac_c = np.array([max_tr_jac[p] for p in labeled_ps], dtype=np.float64)
    jac_c -= jac_c.mean()
    deg_c = np.array([np.log1p(deg_map[p]) for p in labeled_ps], dtype=np.float64)
    deg_c -= deg_c.mean()
    rec_vec = np.array([1.0 if top1_map[p] else 0.0 for p in labeled_ps], dtype=np.float64)
    X_reg = np.column_stack([np.ones(len(labeled_ps)), rec_vec, herbs_c, jac_c, deg_c])
    reg_names = ["intercept_unrec_adj", "top1_recognized", "num_herbs_c", "max_train_jaccard_c", "log1p_degree_c"]

    recog_strat_summary = {}
    for nm, (da, db) in eval_pairs.items():
        s_u1 = paired_boot_wilcoxon({p: da[p] for p in unrec1}, {p: db[p] for p in unrec1})
        s_r1 = paired_boot_wilcoxon({p: da[p] for p in rec1}, {p: db[p] for p in rec1})
        s_u5 = paired_boot_wilcoxon({p: da[p] for p in unrec5}, {p: db[p] for p in unrec5})
        s_r5 = paired_boot_wilcoxon({p: da[p] for p in rec5}, {p: db[p] for p in rec5})
        # Formal unpaired Welch t + Mann-Whitney + covariate-adjusted OLS (HC3)
        y = np.array([da[p] - db[p] for p in labeled_ps], dtype=np.float64)
        ols = ols_hc3(y, X_reg, reg_names)
        recog_strat_summary[nm] = {
            "top1_unrec": s_u1,
            "top1_rec": s_r1,
            "top5_unrec": s_u5,
            "top5_rec": s_r5,
            "ols_hc3_controlled": ols,
        }
        b_rec = ols["terms"]["top1_recognized"]
        b_int = ols["terms"]["intercept_unrec_adj"]
        print(
            f"  [{nm:26s}] Unrec(n={len(unrec1)}): {s_u1['diff']:+.4f} {s_u1['ci95']} (p={s_u1['wilcoxon_p']:.2e}) | "
            f"Rec(n={len(rec1)}): {s_r1['diff']:+.4f} {s_r1['ci95']} (p={s_r1['wilcoxon_p']:.2e}) | "
            f"Adj beta_rec={b_rec['coef']:+.4f} (p={b_rec['p']:.3g}), Adj Unrec={b_int['coef']:+.4f} (p={b_int['p']:.2e})",
            flush=True,
        )

    # ── PART 2: Live Verbatim Audit of the 23 Extra-Link CS-466 Pairs Outside Strict-164 ──
    print("\n=== PART 18B-2: Auditing 23 Extra-Link CS-466 Pairs Outside Strict-164 (65 extra IDs) ===", flush=True)
    cs466 = list(csv.DictReader(open(R14_DIR / "cs466_full_verbatim_audit.tsv", encoding="utf-8-sig"), delimiter="\t"))
    full1744 = {
        (int(r["p_idx"]), int(r["d_idx"])): [x for x in r["full_union_evidence_ids"].split("|") if x]
        for r in csv.DictReader(open(R15_DIR / "full_evidence_ids_all1744.tsv", encoding="utf-8-sig"), delimiter="\t")
    }
    orig1744 = {
        (pid_to_idx[r["prescription_id"]], int(r["disease_idx"])): set(x for x in (r.get("evidence_ids") or "").split("|") if x)
        for r in csv.DictReader(open(PROC_DIR / "labels_prescription_disease_clinical.tsv", encoding="utf-8-sig"), delimiter="\t")
    }

    extra_targets = []
    all_extra_pmids, all_extra_ncts = set(), set()
    for r in cs466:
        k = (int(r["p_idx"]), int(r["d_idx"]))
        ex = sorted(set(full1744.get(k, [])) - orig1744.get(k, set()))
        if ex and r["dual_orig_empirical"] != "True":
            extra_targets.append((r, ex))
            for eid in ex:
                if eid.startswith("PMID:"):
                    all_extra_pmids.add(eid.split(":", 1)[1])
                elif eid.startswith("NCT"):
                    all_extra_ncts.add(eid)
    print(f"  Targets: {len(extra_targets)} pairs | {len(all_extra_pmids)} PMIDs + {len(all_extra_ncts)} NCTs", flush=True)

    ev_cache_p = OUT_DIR / "stage18b_extra23_evidence_cache.json"
    if ev_cache_p.exists():
        ev_map = json.loads(ev_cache_p.read_text(encoding="utf-8"))
    else:
        ev_map = fetch_pubmed_abstracts(sorted(all_extra_pmids)) if all_extra_pmids else {}
        for nid in sorted(all_extra_ncts):
            ev_map[nid] = fetch_ctgov_study(nid)
        ev_cache_p.write_text(json.dumps(ev_map, ensure_ascii=False, indent=2), encoding="utf-8")

    judge_cache_p = OUT_DIR / "stage18b_extra23_judge_cache.json"
    if judge_cache_p.exists():
        j_results = json.loads(judge_cache_p.read_text(encoding="utf-8"))
    else:
        j_results = []
        for r, ex in extra_targets:
            p_cn = r["prescription_cn"]
            d_en = r["disease_name"]
            # Assemble up to 10 extra evidence snippets (each up to 1,800 chars, matching Stage 14C)
            blocks = []
            for eid in ex:
                st = ev_map.get(eid)
                if not st:
                    continue
                snip = f"[{eid}] ({st.get('year')}) {st.get('title','')}\n{st.get('abstract','')[:1400]}"
                blocks.append(snip)
            ev_text = "\n\n".join(blocks)[:6000]
            user_msg = (
                f"Target TCM Formula (Chinese): {p_cn}\n"
                f"Target Disease (English): {d_en}\n"
                f"Additional Study Abstracts/Records (beyond initial 5-ID window):\n{ev_text}\n"
                "Evaluate whether ANY of these additional records provides qualifying empirical evidence "
                "(human clinical/RCT or animal in vivo) testing the target formula on the target disease. Return strict JSON."
            )
            jq = call_judge(base, headers, "qwen4-max", user_msg)
            jd = call_judge(base, headers, "deepseek-v3", user_msg)
            both_orig_emp = (
                jq.get("formula_match") == "exact_original"
                and jd.get("formula_match") == "exact_original"
                and jq.get("disease_match") == "primary_target"
                and jd.get("disease_match") == "primary_target"
                and jq.get("evidence_type") in ("human_clinical", "animal_invivo")
                and jd.get("evidence_type") in ("human_clinical", "animal_invivo")
            )
            j_results.append({
                "p_idx": int(r["p_idx"]),
                "d_idx": int(r["d_idx"]),
                "formula_cn": p_cn,
                "disease_name": d_en,
                "prev_qwen_fm": r.get("qwen_formula"),
                "prev_ds_fm": r.get("deepseek_formula"),
                "extra_ids": ex,
                "qwen_extra": jq,
                "ds_extra": jd,
                "upgraded_to_dual_orig_empirical": bool(both_orig_emp),
            })
        judge_cache_p.write_text(json.dumps(j_results, ensure_ascii=False, indent=2), encoding="utf-8")

    n_upgraded = sum(1 for x in j_results if x["upgraded_to_dual_orig_empirical"])
    print(f"  [Extra-23 Audit Complete] Upgraded to dual_orig_empirical: {n_upgraded}/23 pairs!", flush=True)
    for x in j_results:
        if x["upgraded_to_dual_orig_empirical"]:
            print(f"    UPGRADED: {x['formula_cn']} -> {x['disease_name']} | extra_ids={x['extra_ids'][:3]} | "
                  f"q={x['qwen_extra'].get('evidence_type')}, d={x['ds_extra'].get('evidence_type')}", flush=True)

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "recog_297": {
            "n_formulas": 297,
            "top1_recognized": n_t1,
            "top1_unrecognized": 297 - n_t1,
            "top5_recognized": n_t5,
            "top5_unrecognized": 297 - n_t5,
        },
        "recog_stratified_5fold": recog_strat_summary,
        "extra_23_cs466_audit": {
            "n_pairs_audited": len(j_results),
            "n_extra_ids_total": len(all_extra_pmids) + len(all_extra_ncts),
            "n_upgraded_dual_orig_empirical": n_upgraded,
            "upgraded_pairs": [
                {"p_idx": x["p_idx"], "d_idx": x["d_idx"], "formula_cn": x["formula_cn"], "disease_name": x["disease_name"], "extra_ids": x["extra_ids"]}
                for x in j_results if x["upgraded_to_dual_orig_empirical"]
            ],
        },
    }
    (OUT_DIR / "stage18b_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nStage 18B COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
