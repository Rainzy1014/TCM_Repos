"""
Stage 11B: P0 #2 & M7/Section 5 Clean-Training Sensitivity, PMID/NCT Source-Disjoint Audit,
           Stratified 60-Pair Corpus Audit Weighted CI, and Both-Sides Cold-Start Twin Check.

Directly addresses Peer Review #2 & #5:
  1. Clean-Training Sensitivity: Remove all training pairs flagged for `substring_collision == True`
     in the cross-split 896-pair audit (Warm: 100, Cold-Start: 93, Temporal: 45) and retrain
     B2_WholeFull vs A1_cov_full vs A1_untrunc vs C1_Graph_Only across Warm, Cold-Start, Temporal
     (3 seeds) to report before-vs-after performance on BOTH overall and 514/403/316 verified tiers.
  2. Source-ID-Disjoint (PMID/NCT-Disjoint) Evaluation: Exclude test pairs sharing any evidence_id
     with the training set (Warm: 198/426 shared -> 228 disjoint; Cold-Start: 123/466 -> 343 disjoint;
     Temporal: 94/907 -> 813 disjoint) and re-evaluate B2 vs A1_cov_full vs A1_untrunc vs kNN!
  3. Both-Sides Cold-Start Twin Check: Restrict Cold-Start twin pairs to pairs where BOTH formulas
     are in the Cold-Start test set (zero training labels on either side!).
  4. Tier-Weighted Stratified Estimate + Stratified Bootstrap 95% CI for the 60-pair corpus audit
     (Tier 1: 6/15 of 52; Tier 2: 15/20 of 250; Tier 3: 16/25 of 1,442 -> 64.9% weighted).
"""

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch

from dataset import load_real_tcm_benchmark
from stage5a_benchmark_and_ablations import evaluate_comprehensive, split_dict_to_pairs
from stage6_unified_master_eval import (
    aggregate_seed_per_formula,
    compute_herb_knn_scores,
    get_formula_herb_sets,
    paired_wilcoxon_unit_formula,
)
from stage7c_holistic_decomposition import (
    build_similar_herb_divergent_indication_benchmark,
    train_commtcm_condition,
    train_linear1l_condition,
)
from stage8c_run_holistic_experiments import (
    eval_subset_excl,
    evaluate_twin_with_cluster_stats,
    paired_cluster_contrast,
)

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data/processed"
OUT_DIR = ROOT / "results/stage11_code_audit_revision"
MAT_DIR = OUT_DIR / "score_mats_3seed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def stratified_60pair_audit_ci(n_boot: int = 10000, seed: int = 2026) -> Dict:
    """Compute exact stratified Horvitz-Thompson weighted estimate + stratified bootstrap 95% CI
    for the 60-pair stratified corpus audit (Table II)."""
    strata = [
        ("Tier1_TrialReg",   52,   15,  6),
        ("Tier2_ClinRCT",    250,  20, 15),
        ("Tier3_InVivoObs",  1442, 25, 16),
    ]
    N_tot = sum(N for _, N, _, _ in strata)
    pt_est = sum(N * (k / n) for _, N, n, k in strata) / N_tot
    rng = np.random.default_rng(seed)
    boots = np.zeros(n_boot, dtype=np.float64)
    for _, N, n, k in strata:
        arr = np.array([1.0] * k + [0.0] * (n - k))
        draws = rng.choice(arr, size=(n_boot, n), replace=True).mean(axis=1)
        boots += (N / N_tot) * draws
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Exact stratified variance normal-approx CI as secondary check
    var = sum(((N / N_tot) ** 2) * ((N - n) / max(N - 1, 1)) * (k / n) * (1 - k / n) / max(n - 1, 1) for _, N, n, k in strata)
    return {
        "crude_60_rate": round(37 / 60, 4),
        "tier_weighted_rate": round(float(pt_est), 4),
        "stratified_boot_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "fpc_se": round(float(np.sqrt(var)), 4),
        "strata": {name: {"N": N, "n": n, "k": k, "rate": round(k / n, 4)} for name, N, n, k in strata},
    }


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    data = load_real_tcm_benchmark()
    base_priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s8 = torch.load(PROC_DIR / "stage8_holistic_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11 = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    p_herbs = get_formula_herb_sets(data)
    seeds = [42, 100, 2024]

    # Load labels with evidence_ids for source-ID disjoint check
    p_df = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")
    pid2idx = {r["prescription_id"]: i for i, r in p_df.iterrows()}
    lbl_df = pd.read_csv(PROC_DIR / "labels_prescription_disease_clinical.tsv", sep="\t")
    ev_ids: Dict[Tuple[int, int], Set[str]] = {}
    for _, r in lbl_df.iterrows():
        k = (pid2idx[r["prescription_id"]], int(r["disease_idx"]))
        ids = {s.strip() for s in str(r.get("evidence_ids", "")).split("|") if s.strip() and s.strip() != "nan"}
        ev_ids[k] = ids

    # Load 896 audit ledger
    audit_df = pd.read_csv(ROOT / "results/stage8_holistic_proof/verified_twin_audit_all896.tsv", sep="\t")
    sub_coll_pairs = set(zip(
        audit_df[audit_df["substring_collision"] == True]["p_idx"].astype(int),
        audit_df[audit_df["substring_collision"] == True]["d_idx"].astype(int),
    ))
    tier_514 = set(zip(
        audit_df[audit_df["consensus_valid_all"] == True]["p_idx"].astype(int),
        audit_df[audit_df["consensus_valid_all"] == True]["d_idx"].astype(int),
    ))
    tier_403 = set(zip(
        audit_df[(audit_df["consensus_valid_all"] == True) & (audit_df["qwen_evidence"] == "has_results") & (audit_df["deepseek_evidence"] == "has_results")]["p_idx"].astype(int),
        audit_df[(audit_df["consensus_valid_all"] == True) & (audit_df["qwen_evidence"] == "has_results") & (audit_df["deepseek_evidence"] == "has_results")]["d_idx"].astype(int),
    ))
    tier_316 = set(zip(
        audit_df[(audit_df["consensus_valid_orig_only"] == True) & (audit_df["qwen_evidence"] == "has_results") & (audit_df["deepseek_evidence"] == "has_results")]["p_idx"].astype(int),
        audit_df[(audit_df["consensus_valid_orig_only"] == True) & (audit_df["qwen_evidence"] == "has_results") & (audit_df["deepseek_evidence"] == "has_results")]["d_idx"].astype(int),
    ))

    out = {
        "stratified_60pair_audit": stratified_60pair_audit_ci(),
        "source_disjoint_evaluation": {},
        "both_sides_cold_start_twins": {},
        "clean_training_sensitivity": {},
    }
    print("[1] Stratified 60-pair corpus audit:", out["stratified_60pair_audit"], flush=True)

    # ==========================================================================
    # 2. Source-ID-Disjoint (PMID/NCT-Disjoint) Evaluation using saved Stage 11A score mats!
    # ==========================================================================
    for exp_name, sp_name, arms in [
        ("commtcm_warm",        "warm",       ["C1_Graph_Only", "A1_cov_mech", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        ("linear1l_cold_start", "cold_start", ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        ("linear1l_temporal",   "temporal",   ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
    ]:
        sp = json.load(open(PROC_DIR / "splits" / f"{sp_name}.json"))
        train_pairs = split_dict_to_pairs(sp["train"])
        train_refs = set().union(*(ev_ids.get(k, set()) for k in train_pairs))
        mask_pos = defaultdict(set)
        for p, d in train_pairs + split_dict_to_pairs(sp["val"]):
            mask_pos[p].add(d)
        test_all = split_dict_to_pairs(sp["test"])
        disjoint_pos = defaultdict(set)
        n_shared, n_disj = 0, 0
        for p, d in test_all:
            if ev_ids.get((p, d), set()) & train_refs:
                n_shared += 1
            else:
                disjoint_pos[p].add(d)
                n_disj += 1
        disj_set = {(p, d) for p, ds in disjoint_pos.items() for d in ds}

        # Evaluate saved 3-seed score mats + kNN on source-ID-disjoint test pairs!
        knn_sc = compute_herb_knn_scores(data, sp, mode="idf_cosine")
        knn_m, knn_pf = evaluate_comprehensive(knn_sc, mask_pos, disjoint_pos, seed=42)
        _, twin_triples = build_similar_herb_divergent_indication_benchmark(data, sp)

        res_sp = {"n_test_total": len(test_all), "n_shared_source": n_shared, "n_source_disjoint": n_disj, "n_disjoint_formulas": len(disjoint_pos), "arms": {"HerbIDF_kNN": knn_m}, "contrasts": {}}
        pfs = {"HerbIDF_kNN": knn_pf}
        tw_disj = {}
        for arm in arms:
            mp = MAT_DIR / f"{exp_name}__{arm}.npy"
            if not mp.exists():
                continue
            sc_arr = np.load(mp)
            sc_list = [sc_arr[i] for i in range(len(seeds))]
            pf_seeds = [evaluate_comprehensive(sc, mask_pos, disjoint_pos, seed=sd)[1] for sc, sd in zip(sc_list, seeds)]
            mean_m, sd_m, pf_agg = aggregate_seed_per_formula(pf_seeds)
            pfs[arm] = pf_agg
            tw_d = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, tier_514 & disj_set)
            tw_d_emp = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, tier_316 & disj_set)
            tw_disj[arm] = tw_d
            res_sp["arms"][arm] = {
                "overall_disjoint": mean_m,
                "twin_514_disjoint_pair_acc": tw_d.get("pair_macro_acc"),
                "twin_514_disjoint_n_pairs": tw_d.get("n_unique_pairs", 0),
                "twin_316_disjoint_pair_acc": tw_d_emp.get("pair_macro_acc"),
                "twin_316_disjoint_n_pairs": tw_d_emp.get("n_unique_pairs", 0),
            }
        for lbl, ca, cb in [("B2_vs_A1covFull", "B2_WholeFull", "A1_cov_full"), ("B2_vs_A1untrunc", "B2_WholeFull", "A1_untrunc"), ("B1_vs_A1covMech", "B1_PureMech", "A1_cov_mech"), ("B2_vs_kNN", "B2_WholeFull", "HerbIDF_kNN")]:
            if ca in pfs and cb in pfs:
                c = {"overall_disjoint_ndcg10": paired_wilcoxon_unit_formula(pfs[ca], pfs[cb], "NDCG@10")}
                if ca in tw_disj and cb in tw_disj and tw_disj[ca].get("per_pair") and tw_disj[cb].get("per_pair"):
                    c["twin_514_disjoint_pair"] = paired_cluster_contrast(tw_disj[ca]["per_pair"], tw_disj[cb]["per_pair"])
                res_sp["contrasts"][lbl] = c
        out["source_disjoint_evaluation"][exp_name] = res_sp
        print(f"[2] Source-disjoint {exp_name}: {n_disj}/{len(test_all)} pairs | B2 NDCG={res_sp['arms'].get('B2_WholeFull',{}).get('overall_disjoint',{}).get('NDCG@10')} vs A1cov={res_sp['arms'].get('A1_cov_full',{}).get('overall_disjoint',{}).get('NDCG@10')} vs kNN={knn_m['NDCG@10']}", flush=True)

    # ==========================================================================
    # 3. Both-Sides Cold-Start Twin Pairs (BOTH pt and p_twin in Cold-Start test set!)
    # ==========================================================================
    sp_cs = json.load(open(PROC_DIR / "splits/cold_start.json"))
    cs_test_ps = {int(p) for p in sp_cs["test"].keys()}
    _, cs_twins = build_similar_herb_divergent_indication_benchmark(data, sp_cs)
    both_cs_twins = [t for t in cs_twins if t[0] in cs_test_ps and t[1] in cs_test_ps]
    print(f"[3] Both-sides Cold-Start twin triples: {len(both_cs_twins)} (out of {len(cs_twins)})", flush=True)
    both_res = {"n_triples_unfiltered": len(both_cs_twins), "arms": {}, "contrasts": {}}
    both_tw = {}
    for arm in ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]:
        mp = MAT_DIR / f"linear1l_cold_start__{arm}.npy"
        if not mp.exists():
            continue
        sc_arr = np.load(mp)
        sc_list = [sc_arr[i] for i in range(len(seeds))]
        t5 = evaluate_twin_with_cluster_stats(sc_list, both_cs_twins, p_herbs, tier_514)
        t3 = evaluate_twin_with_cluster_stats(sc_list, both_cs_twins, p_herbs, tier_316)
        both_tw[arm] = t5
        both_res["arms"][arm] = {
            "twin_514": {k: v for k, v in t5.items() if not k.startswith("per_")},
            "twin_316": {k: v for k, v in t3.items() if not k.startswith("per_")},
        }
    for lbl, ca, cb in [("B2_vs_A1covFull", "B2_WholeFull", "A1_cov_full"), ("B2_vs_A1untrunc", "B2_WholeFull", "A1_untrunc"), ("B2_vs_A2AttnPool", "B2_WholeFull", "A2_AttnPool")]:
        if ca in both_tw and cb in both_tw and both_tw[ca].get("per_pair"):
            both_res["contrasts"][lbl] = paired_cluster_contrast(both_tw[ca]["per_pair"], both_tw[cb]["per_pair"])
    out["both_sides_cold_start_twins"] = both_res

    # ==========================================================================
    # 4. Clean-Training Sensitivity: Drop ALL substring_collision-flagged training pairs & retrain!
    # ==========================================================================
    def make_priors(key: str):
        p = dict(base_priors)
        if key == "B2_WholeFull":
            pass
        elif key == "B1_PureMech":
            p["macro_p"] = s8["macro_p_pure_mech"].clone()
        elif key == "A1_cov_mech":
            p["macro_p"] = s11["macro_p_a1_cov_mech"].clone()
        elif key == "A1_cov_full":
            p["macro_p"] = s11["macro_p_a1_cov_full"].clone()
        elif key == "A1_untrunc":
            p["macro_p"] = s11["macro_p_a1_untrunc"].clone()
        return p

    for exp_name, backbone, sp_name, arms in [
        ("commtcm_warm_clean",        "commtcm",  "warm",       ["C1_Graph_Only", "A1_cov_mech", "A1_cov_full", "A1_untrunc", "B1_PureMech", "B2_WholeFull"]),
        ("linear1l_cold_start_clean", "linear1l", "cold_start", ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "B2_WholeFull"]),
        ("linear1l_temporal_clean",   "linear1l", "temporal",   ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "B2_WholeFull"]),
    ]:
        sp_raw = json.load(open(PROC_DIR / "splits" / f"{sp_name}.json"))
        # Clean training dict by removing cross-split substring_collision-flagged pairs
        clean_train = {}
        n_dropped = 0
        for p_str, ds in sp_raw["train"].items():
            pi = int(p_str)
            kept = [d for d in ds if (pi, int(d)) not in sub_coll_pairs]
            n_dropped += len(ds) - len(kept)
            if kept:
                clean_train[p_str] = kept
        sp_clean = {"train": clean_train, "val": sp_raw["val"], "test": sp_raw["test"]}
        mask_pos = defaultdict(set)
        for p, d in split_dict_to_pairs(sp_raw["train"]) + split_dict_to_pairs(sp_raw["val"]):
            mask_pos[p].add(d)
        test_pos = defaultdict(set)
        for p, d in split_dict_to_pairs(sp_raw["test"]):
            test_pos[p].add(d)
        _, twin_triples = build_similar_herb_divergent_indication_benchmark(data, sp_raw)
        train_fn = train_linear1l_condition if backbone == "linear1l" else train_commtcm_condition

        print(f"\n[4] Clean-Train {exp_name}: dropped {n_dropped} substring-collision train pairs", flush=True)
        cres = {"n_train_dropped": n_dropped, "arms": {}, "contrasts": {}}
        ov_pfs = {}
        tw514, tw403, tw316 = {}, {}, {}
        for arm in arms:
            sc_list = []
            for sd in seeds:
                if arm == "C1_Graph_Only":
                    sc = train_fn(data, base_priors, sp_clean, use_llm_macro=False, use_llm_role=False, seed=sd, epochs=90)
                else:
                    sc = train_fn(data, make_priors(arm), sp_clean, use_llm_macro=True, use_llm_role=False, seed=sd, epochs=90)
                sc_list.append(sc)
            pf_seeds = [evaluate_comprehensive(sc, mask_pos, test_pos, seed=sd)[1] for sc, sd in zip(sc_list, seeds)]
            ov_mean, ov_sd, ov_pf = aggregate_seed_per_formula(pf_seeds)
            ov_pfs[arm] = ov_pf
            t5 = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, tier_514)
            t4 = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, tier_403)
            t3 = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, tier_316)
            tw514[arm], tw403[arm], tw316[arm] = t5, t4, t3
            cres["arms"][arm] = {
                "overall_mean": ov_mean,
                "twin_514_pair": t5.get("pair_macro_acc"),
                "twin_403_pair": t4.get("pair_macro_acc"),
                "twin_316_pair": t3.get("pair_macro_acc"),
            }
            print(f"  {arm:16s} | OV NDCG={ov_mean['NDCG@10']:.4f} | T514={t5.get('pair_macro_acc',0)*100:.2f}% T403={t4.get('pair_macro_acc',0)*100:.2f}% T316={t3.get('pair_macro_acc',0)*100:.2f}%", flush=True)
        for lbl, ca, cb in [("B2_vs_A1covFull", "B2_WholeFull", "A1_cov_full"), ("B2_vs_A1untrunc", "B2_WholeFull", "A1_untrunc"), ("B1_vs_A1covMech", "B1_PureMech", "A1_cov_mech")]:
            if ca in ov_pfs and cb in ov_pfs:
                cres["contrasts"][lbl] = {
                    "overall_ndcg10": paired_wilcoxon_unit_formula(ov_pfs[ca], ov_pfs[cb], "NDCG@10"),
                    "twin_514_pair": paired_cluster_contrast(tw514[ca]["per_pair"], tw514[cb]["per_pair"]),
                    "twin_403_pair": paired_cluster_contrast(tw403[ca]["per_pair"], tw403[cb]["per_pair"]),
                    "twin_316_pair": paired_cluster_contrast(tw316[ca]["per_pair"], tw316[cb]["per_pair"]),
                }
        out["clean_training_sensitivity"][exp_name] = cres

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT_DIR / "stage11b_clean_train_and_source_audit.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Stage 11B DONE] Saved {out_p} in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
