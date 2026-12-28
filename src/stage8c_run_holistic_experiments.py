"""
Stage 8C: Whole-Formula Holistic Semantics vs. Per-Herb Additive Text (Group A vs. B)
          & Global Static Herb Role vs. LLM Contextual Role Assignment
          Evaluated on BOTH Full & Frozen Verbatim-Source-Verified Similar-Herb Twin Pairs
          with Formula-Pair & Formula-Family Cluster Bootstrap 95% CIs + Case Anatomy Extraction.

Conditions (identical HGT backbone, identical formulas, identical splits, identical disease text `macro_d`):
  1. C1_Graph_Only             : Herbs + molecular graph + log-IDF only (zero text, zero LLM roles)
  2. C2a_HerbConcat_MechMatch  : Group A1 — Isolated per-herb summaries concatenated, length-matched to PureMech (~113 chars)
  3. C2a_HerbConcat_FullMatch  : Group A1b — Isolated per-herb summaries concatenated, length-matched to Full (~194 chars)
  4. C2b_HerbEmb_MeanPool      : Group A2 — Isolated per-herb text-embedding-v4 mean pool (zero cross-herb text interaction)
  5. C2b_HerbEmb_IDFPool       : Group A2b — Isolated per-herb text-embedding-v4 log-IDF weighted pool
  6. C2c_WholeFormula_PureMech : Group B1 — Pure whole-formula syndrome summary ONLY (~113 chars, NO role tags / synergy pairs)
  7. C2_WholeFormula_Full      : Group B2 — Full whole-formula compatibility + synergy + syndrome summary (~194 chars)
  8. C4b_ShuffledRole_Only     : Within-formula shuffled role weights (exact per-formula multiset, zero macro text)
  9. C3c_StaticHerbRole_Only   : Global static herb average role across formulas (zero context switching, zero macro text)
 10. C3b_ContextualRole_Only   : LLM raw context-dependent role assignment (zero macro text)
 11. C3_Full                   : C2_WholeFormula_Full + LLM contextual roles
 12. C3_StaticOnFull           : C2_WholeFormula_Full + global static herb roles
 13. C4_ShuffledOnFull         : C2_WholeFormula_Full + within-formula shuffled roles
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from dataset import PROC_DIR as _PROC_DIR_STR, load_real_tcm_benchmark
from stage5a_benchmark_and_ablations import evaluate_comprehensive, split_dict_to_pairs
from stage6_unified_master_eval import (
    aggregate_seed_per_formula,
    compute_herb_knn_scores,
    get_formula_herb_sets,
    paired_wilcoxon_unit_formula,
)
from stage7c_holistic_decomposition import (
    build_similar_herb_divergent_indication_benchmark,
    make_within_formula_shuffled_priors,
    train_commtcm_condition,
    train_linear1l_condition,
)

PROC_DIR = Path(_PROC_DIR_STR)
OUT_DIR = Path("./results/stage8_holistic_proof")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_formula_families(p_herbs: Dict[int, Set[int]], ps: List[int], jacc_thresh: float = 0.50) -> Dict[int, int]:
    """Connected-component formula families at tighter Herb Jaccard >= 0.50 for cluster bootstrap."""
    parent = {p: p for p in ps}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for i in range(len(ps)):
        hi = p_herbs[ps[i]]
        if not hi:
            continue
        for j in range(i + 1, len(ps)):
            hj = p_herbs[ps[j]]
            if hj and len(hi & hj) / len(hi | hj) >= jacc_thresh:
                union(ps[i], ps[j])
    roots = sorted({find(p) for p in ps})
    rmap = {r: idx for idx, r in enumerate(roots)}
    return {p: rmap[find(p)] for p in ps}


def evaluate_twin_with_cluster_stats(
    sc_list: List[np.ndarray],
    twin_triples: List[Tuple],
    p_herbs: Dict[int, Set[int]],
    allowed_pd: Set[Tuple[int, int]] = None,
) -> Dict:
    """Evaluate Twin Separation Accuracy across 3-seed averaged score matrices (and per-seed mean)
    with:
      - Macro mean over test formulas (`formula_macro_acc`)
      - Macro mean over unique unordered formula pairs `{p1, p2}` (`pair_macro_acc`)
      - Macro mean over Herb-Jaccard>=0.50 formula families (`family_macro_acc`)
      - Per-formula, per-pair, and per-family dict vectors for paired Wilcoxon & cluster bootstrap!
    """
    triples = [t for t in twin_triples if (allowed_pd is None or (t[0], t[2]) in allowed_pd)]
    if not triples:
        return {"n_triples": 0}

    unique_ps = sorted({t[0] for t in triples} | {t[1] for t in triples})
    fam_map = compute_formula_families(p_herbs, unique_ps, jacc_thresh=0.50)

    # Compute per-seed triple outcomes (1.0 if rank(p_test, d) < rank(p_twin, d), 0.5 tie, 0.0 else)
    seed_triple_hits = np.zeros((len(sc_list), len(triples)), dtype=np.float64)
    seed_triple_rmargin = np.zeros((len(sc_list), len(triples)), dtype=np.float64)
    for si, sc in enumerate(sc_list):
        ranks_map = {}
        for p in unique_ps:
            s = sc[p].astype(np.float64)
            ord_d = np.argsort(-s)
            r = np.empty_like(ord_d)
            r[ord_d] = np.arange(1, len(ord_d) + 1)
            ranks_map[p] = r
        for ti, (pt, p2, d_excl, hj, dj) in enumerate(triples):
            rt = int(ranks_map[pt][d_excl])
            r2 = int(ranks_map[p2][d_excl])
            seed_triple_hits[si, ti] = 1.0 if rt < r2 else (0.5 if rt == r2 else 0.0)
            seed_triple_rmargin[si, ti] = float(r2 - rt)

    mean_hits = seed_triple_hits.mean(axis=0)
    mean_rmargin = seed_triple_rmargin.mean(axis=0)

    by_formula = defaultdict(list)
    by_pair = defaultdict(list)
    by_family = defaultdict(list)
    for ti, (pt, p2, d_excl, hj, dj) in enumerate(triples):
        h = float(mean_hits[ti])
        by_formula[pt].append(h)
        pair_key = f"{min(pt, p2)}_{max(pt, p2)}"
        by_pair[pair_key].append(h)
        fam_key = fam_map[pt]
        by_family[fam_key].append(h)

    per_formula = {int(k): float(np.mean(v)) for k, v in by_formula.items()}
    per_pair = {k: float(np.mean(v)) for k, v in by_pair.items()}
    per_family = {int(k): float(np.mean(v)) for k, v in by_family.items()}

    return {
        "n_triples": len(triples),
        "n_test_formulas": len(per_formula),
        "n_unique_pairs": len(per_pair),
        "n_families_j50": len(per_family),
        "triple_micro_acc": round(float(mean_hits.mean()), 4),
        "formula_macro_acc": round(float(np.mean(list(per_formula.values()))), 4),
        "pair_macro_acc": round(float(np.mean(list(per_pair.values()))), 4),
        "family_macro_acc": round(float(np.mean(list(per_family.values()))), 4),
        "median_rank_margin": round(float(np.median(mean_rmargin)), 1),
        "per_formula": per_formula,
        "per_pair": per_pair,
        "per_family": per_family,
    }


def paired_cluster_contrast(dict_a: Dict, dict_b: Dict, n_boot: int = 2000, seed: int = 2026) -> Dict:
    keys = sorted(set(dict_a.keys()) & set(dict_b.keys()))
    if len(keys) < 3:
        return {"n": len(keys), "diff": 0.0, "ci95": [0.0, 0.0], "p": 1.0}
    a = np.array([dict_a[k] for k in keys], dtype=np.float64)
    b = np.array([dict_b[k] for k in keys], dtype=np.float64)
    diffs = a - b
    mean_diff = float(diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    if np.all(np.abs(diffs) < 1e-12):
        p = 1.0
    else:
        _, p = wilcoxon(a, b, zero_method="wilcox")
        p = float(p)
    return {
        "n": len(keys),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "diff": round(mean_diff, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p": p,
    }


def eval_subset_excl(sc_list: List[np.ndarray], mask_pos, excl_pos: Dict[int, Set[int]], allowed_pd: Set[Tuple[int, int]] = None) -> Tuple[Dict, Dict]:
    if allowed_pd is None:
        sub_pos = excl_pos
    else:
        sub_pos = {}
        for p, ds in excl_pos.items():
            kept = {d for d in ds if (p, d) in allowed_pd}
            if kept:
                sub_pos[p] = kept
    if not sub_pos:
        return {}, {}
    pf_seeds = [evaluate_comprehensive(sc, mask_pos, sub_pos, seed=42)[1] for sc in sc_list]
    mean_m, sd_m, pf_agg = aggregate_seed_per_formula(pf_seeds)
    return {"mean": mean_m, "sd": sd_m, "n_formulas": len(sub_pos), "n_pairs": sum(len(v) for v in sub_pos.values())}, pf_agg


def make_prior_variant(base_priors: dict, s8a: dict, data, macro_key: str, role_mode: str, perm_seed: int = 777) -> dict:
    p = dict(base_priors)
    if macro_key != "full":
        p["macro_p"] = s8a[macro_key].clone()
    if role_mode == "static":
        p["role_edge_raw"] = s8a["static_role_raw"].clone()
        p["role_edge_zscore"] = s8a["static_role_zscore"].clone()
    elif role_mode == "shuffled":
        p = make_within_formula_shuffled_priors(data, p, perm_seed=perm_seed)
    return p


def extract_case_anatomy(
    data,
    split: dict,
    twin_triples: List[Tuple],
    allowed_orig: Set[Tuple[int, int]],
    audit_df: pd.DataFrame,
    scores_by_cond: Dict[str, np.ndarray],
    knn_sc: np.ndarray,
    s8a: dict,
) -> Dict:
    """Extract (A) top verified-original twin cases where WholeFormula beats C1 & HerbSum, and
    (B) exact Guizhi Tang (1) vs Xiao Jianzhong Tang (287) diagnostic failure-mode anatomy!"""
    p_herbs = get_formula_herb_sets(data)
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    p_names = g["p_names_cn"]
    h_names = g["h_names_cn"]
    d_names = g["d_names"]

    audit_lookup = {}
    if audit_df is not None and len(audit_df) > 0:
        for _, r in audit_df.iterrows():
            audit_lookup[(int(r["p_idx"]), int(r["d_idx"]))] = dict(r)

    def get_rank(sc_mat, p_idx, d_idx):
        s = sc_mat[p_idx].astype(np.float64)
        return int(np.sum(s > s[d_idx]) + 1)

    all_mats = {"HerbIDF_kNN": knn_sc, **scores_by_cond}

    # (A) Rank verified-original twin triples where C2c/C2 beats BOTH C1 and C2a/C2b cleanly
    cands = []
    for pt, p2, d_excl, hj, dj in twin_triples:
        if (pt, d_excl) not in allowed_orig:
            continue
        if hj >= 0.99 or hj < 0.40:
            continue
        ranks_pt = {k: get_rank(m, pt, d_excl) for k, m in all_mats.items()}
        ranks_p2 = {k: get_rank(m, p2, d_excl) for k, m in all_mats.items()}
        # Score how cleanly C2c_WholeFormula_PureMech & C2_WholeFormula_Full separate pt from p2 vs C1 & C2a
        r_wf = ranks_pt.get("C2c_WholeFormula_PureMech", 999)
        r_wf_p2 = ranks_p2.get("C2c_WholeFormula_PureMech", 999)
        r_hc = ranks_pt.get("C2a_HerbConcat_MechMatch", 999)
        r_c1 = ranks_pt.get("C1_Graph_Only", 999)
        if r_wf <= 15 and r_wf < r_wf_p2 and r_wf < r_hc and r_wf < r_c1:
            rec = audit_lookup.get((pt, d_excl), {})
            cands.append({
                "p_test": int(pt),
                "p_test_cn": p_names[pt],
                "p_twin": int(p2),
                "p_twin_cn": p_names[p2],
                "d_excl": int(d_excl),
                "d_name": d_names[d_excl],
                "herb_jacc": hj,
                "dis_jacc": dj,
                "herbs_shared": sorted([h_names[h] for h in (p_herbs[pt] & p_herbs[p2])]),
                "herbs_pt_only": sorted([h_names[h] for h in (p_herbs[pt] - p_herbs[p2])]),
                "herbs_p2_only": sorted([h_names[h] for h in (p_herbs[p2] - p_herbs[pt])]),
                "ranks_p_test": ranks_pt,
                "ranks_p_twin": ranks_p2,
                "record_ids": rec.get("record_ids", ""),
                "record_title": rec.get("record_title", ""),
                "verbatim_quote": rec.get("verbatim_quote", ""),
                "pure_mech_pt": s8a["pure_mech_texts"][pt],
                "pure_mech_p2": s8a["pure_mech_texts"][p2],
                "herb_concat_pt": s8a["herb_concat_matched_mech_texts"][pt],
                "herb_concat_p2": s8a["herb_concat_matched_mech_texts"][p2],
                "gain_score": (r_hc - r_wf) + (r_c1 - r_wf) + 0.5 * (r_wf_p2 - r_wf),
            })
    cands.sort(key=lambda x: -x["gain_score"])

    # (B) Guizhi Tang (1) vs Xiao Jianzhong Tang (287) diagnostic failure-mode anatomy
    test_pos = defaultdict(set)
    for p, d in split_dict_to_pairs(split["test"]):
        test_pos[p].add(d)
    all_pos = defaultdict(set)
    for k in ("train", "val", "test"):
        for p, d in split_dict_to_pairs(split[k]):
            all_pos[p].add(d)

    gz, xjz = 1, 287
    xjz_ds = sorted(all_pos[xjz])
    gz_ds = sorted(all_pos[gz])
    gz_xjz_cases = []
    for d in xjz_ds:
        rec = audit_lookup.get((xjz, d), {})
        gz_xjz_cases.append({
            "d_idx": int(d),
            "d_name": d_names[d],
            "in_xjz_test": d in test_pos[xjz],
            "in_gz_all": d in all_pos[gz],
            "ranks_xjz": {k: get_rank(m, xjz, d) for k, m in all_mats.items()},
            "ranks_gz": {k: get_rank(m, gz, d) for k, m in all_mats.items()},
            "audit": {k: rec.get(k, "") for k in ("record_ids", "record_title", "qwen_formula", "deepseek_formula", "qwen_disease", "deepseek_disease", "verbatim_quote")},
        })
    return {
        "top_verified_success_cases": cands[:15],
        "guizhi_vs_xiaojianzhong": {
            "guizhi_herbs_in_graph": sorted([h_names[h] for h in p_herbs[gz]]),
            "xjz_herbs_in_graph": sorted([h_names[h] for h in p_herbs[xjz]]),
            "guizhi_pure_mech": s8a["pure_mech_texts"][gz],
            "xjz_pure_mech": s8a["pure_mech_texts"][xjz],
            "xjz_diseases": gz_xjz_cases,
            "gz_sample_diseases": [d_names[d] for d in gz_ds[:10]],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["linear1l", "commtcm"], required=True)
    parser.add_argument("--splits", default="cold_start")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(args.threads)
    data = load_real_tcm_benchmark()
    base_priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s8a = torch.load(PROC_DIR / "stage8_holistic_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    p_herbs = get_formula_herb_sets(data)
    seeds = [42, 100, 2024]

    # Load frozen verbatim audit ledger from Stage 8B
    audit_tsv = OUT_DIR / "verified_twin_audit_all896.tsv"
    audit_df = pd.read_csv(audit_tsv, sep="\t") if audit_tsv.exists() else pd.DataFrame()
    allowed_all = set(zip(audit_df[audit_df["consensus_valid_all"] == True]["p_idx"].astype(int),
                          audit_df[audit_df["consensus_valid_all"] == True]["d_idx"].astype(int))) if len(audit_df) else None
    allowed_orig_mod = set(zip(audit_df[audit_df["consensus_valid_orig_mod"] == True]["p_idx"].astype(int),
                               audit_df[audit_df["consensus_valid_orig_mod"] == True]["d_idx"].astype(int))) if len(audit_df) else None
    allowed_orig = set(zip(audit_df[audit_df["consensus_valid_orig_only"] == True]["p_idx"].astype(int),
                           audit_df[audit_df["consensus_valid_orig_only"] == True]["d_idx"].astype(int))) if len(audit_df) else None

    print(
        f"[Stage 8C | {args.backbone}] Loaded frozen audit: total={len(audit_df)}, "
        f"valid_all={len(allowed_all) if allowed_all else 0}, "
        f"orig_mod={len(allowed_orig_mod) if allowed_orig_mod else 0}, "
        f"orig_only={len(allowed_orig) if allowed_orig else 0}",
        flush=True,
    )

    conditions = [
        ("C1_Graph_Only",              False, False, "full",                     "none"),
        ("C2a_HerbConcat_MechMatch",   True,  False, "macro_p_herb_concat_mech", "none"),
        ("C2a_HerbConcat_FullMatch",   True,  False, "macro_p_herb_concat_full", "none"),
        ("C2b_HerbEmb_MeanPool",       True,  False, "macro_p_herb_pool_mean",   "none"),
        ("C2c_WholeFormula_PureMech",  True,  False, "macro_p_pure_mech",        "none"),
        ("C2_WholeFormula_Full",       True,  False, "full",                     "none"),
        ("C4b_ShuffledRole_Only",      False, True,  "full",                     "shuffled"),
        ("C3c_StaticHerbRole_Only",    False, True,  "full",                     "static"),
        ("C3b_ContextualRole_Only",    False, True,  "full",                     "true"),
        ("C3_Full",                    True,  True,  "full",                     "true"),
    ]

    train_fn = train_linear1l_condition if args.backbone == "linear1l" else train_commtcm_condition
    results = {"backbone": args.backbone, "seeds": seeds, "epochs": args.epochs, "splits": {}}

    for sp_name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        sp = json.load(open(PROC_DIR / "splits" / f"{sp_name}.json"))
        mask_pos = defaultdict(set)
        for p, d in split_dict_to_pairs(sp["train"]) + split_dict_to_pairs(sp["val"]):
            mask_pos[p].add(d)
        test_pos = defaultdict(set)
        for p, d in split_dict_to_pairs(sp["test"]):
            test_pos[p].add(d)

        excl_pos, twin_triples = build_similar_herb_divergent_indication_benchmark(data, sp)
        knn_sc = compute_herb_knn_scores(data, sp, mode="idf_cosine")

        print(f"\n=== [{args.backbone}] Split: {sp_name} (test P={len(test_pos)}, excl P={len(excl_pos)}, twin_triples={len(twin_triples)}) ===", flush=True)

        # Evaluate Herb-IDF kNN reference across all verification filters
        knn_ov_m, knn_ov_pf = evaluate_comprehensive(knn_sc, mask_pos, test_pos, seed=42)
        knn_ref = {
            "overall": knn_ov_m,
            "excl_unfiltered": eval_subset_excl([knn_sc], mask_pos, excl_pos, None)[0],
            "excl_verified_all": eval_subset_excl([knn_sc], mask_pos, excl_pos, allowed_all)[0],
            "excl_verified_orig_mod": eval_subset_excl([knn_sc], mask_pos, excl_pos, allowed_orig_mod)[0],
            "twin_unfiltered": evaluate_twin_with_cluster_stats([knn_sc], twin_triples, p_herbs, None),
            "twin_verified_all": evaluate_twin_with_cluster_stats([knn_sc], twin_triples, p_herbs, allowed_all),
            "twin_verified_orig_mod": evaluate_twin_with_cluster_stats([knn_sc], twin_triples, p_herbs, allowed_orig_mod),
            "twin_verified_orig_only": evaluate_twin_with_cluster_stats([knn_sc], twin_triples, p_herbs, allowed_orig),
        }

        cond_results = {}
        ov_pfs = {}
        excl_pfs_unf, excl_pfs_ver = {}, {}
        twin_stats_unf, twin_stats_ver, twin_stats_om, twin_stats_orig = {}, {}, {}, {}
        mean_score_mats = {}

        for cname, use_mac, use_role, mkey, rmode in conditions:
            t_c = time.time()
            sc_list = []
            ov_seed_pfs = []
            for si, seed in enumerate(seeds):
                pr = make_prior_variant(base_priors, s8a, data, mkey, rmode, perm_seed=777 + si * 101)
                sc = train_fn(data, pr, sp, use_llm_macro=use_mac, use_llm_role=use_role, seed=seed, epochs=args.epochs)
                sc_list.append(sc)
                _, pf = evaluate_comprehensive(sc, mask_pos, test_pos, seed=seed)
                ov_seed_pfs.append(pf)

            ov_mean, ov_sd, ov_pf = aggregate_seed_per_formula(ov_seed_pfs)
            ov_pfs[cname] = ov_pf
            mean_score_mats[cname] = np.mean(sc_list, axis=0)

            ex_unf, pf_ex_unf = eval_subset_excl(sc_list, mask_pos, excl_pos, None)
            ex_ver, pf_ex_ver = eval_subset_excl(sc_list, mask_pos, excl_pos, allowed_all)
            ex_om, _ = eval_subset_excl(sc_list, mask_pos, excl_pos, allowed_orig_mod)
            ex_orig, _ = eval_subset_excl(sc_list, mask_pos, excl_pos, allowed_orig)
            excl_pfs_unf[cname] = pf_ex_unf
            excl_pfs_ver[cname] = pf_ex_ver

            tw_unf = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, None)
            tw_ver = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, allowed_all)
            tw_om = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, allowed_orig_mod)
            tw_orig = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, allowed_orig)
            twin_stats_unf[cname] = tw_unf
            twin_stats_ver[cname] = tw_ver
            twin_stats_om[cname] = tw_om
            twin_stats_orig[cname] = tw_orig

            def strip_vecs(d):
                return {k: v for k, v in d.items() if not k.startswith("per_")}

            cond_results[cname] = {
                "overall_mean": ov_mean,
                "overall_sd": ov_sd,
                "excl_unfiltered": ex_unf,
                "excl_verified_all": ex_ver,
                "excl_verified_orig_mod": ex_om,
                "excl_verified_orig_only": ex_orig,
                "twin_unfiltered": strip_vecs(tw_unf),
                "twin_verified_all": strip_vecs(tw_ver),
                "twin_verified_orig_mod": strip_vecs(tw_om),
                "twin_verified_orig_only": strip_vecs(tw_orig),
                "elapsed_sec": round(time.time() - t_c, 1),
            }
            print(
                f"  {cname:26s} | OV NDCG={ov_mean['NDCG@10']:.4f} AUC={ov_mean['AUROC']:.4f} "
                f"| ExclVer NDCG={ex_ver.get('mean',{}).get('NDCG@10',0):.4f} "
                f"| TwinVer(Form/Pair/Fam)={tw_ver.get('formula_macro_acc',0):.4f}/{tw_ver.get('pair_macro_acc',0):.4f}/{tw_ver.get('family_macro_acc',0):.4f} "
                f"({time.time()-t_c:.1f}s)",
                flush=True,
            )

        # Compute ALL key statistical contrasts (including pair-cluster & family-cluster bootstrap CIs!)
        contrast_pairs = [
            # Group B (Whole-Formula) vs Group A (Per-Herb Additive Text) — THE KEY HYPOTHESIS!
            ("WholePure_vs_HerbConcatMech", "C2c_WholeFormula_PureMech", "C2a_HerbConcat_MechMatch"),
            ("WholeFull_vs_HerbConcatFull", "C2_WholeFormula_Full",      "C2a_HerbConcat_FullMatch"),
            ("WholePure_vs_HerbEmbMean",    "C2c_WholeFormula_PureMech", "C2b_HerbEmb_MeanPool"),
            ("WholeFull_vs_HerbEmbMean",    "C2_WholeFormula_Full",      "C2b_HerbEmb_MeanPool"),
            ("WholeFull_vs_WholePure",      "C2_WholeFormula_Full",      "C2c_WholeFormula_PureMech"),
            ("HerbConcatMech_vs_Graph",     "C2a_HerbConcat_MechMatch",  "C1_Graph_Only"),
            ("HerbEmbMean_vs_Graph",        "C2b_HerbEmb_MeanPool",      "C1_Graph_Only"),
            ("WholePure_vs_Graph",          "C2c_WholeFormula_PureMech", "C1_Graph_Only"),
            ("WholeFull_vs_Graph",          "C2_WholeFormula_Full",      "C1_Graph_Only"),
            # Contextual LLM Role vs Global Static Herb Role vs Within-Formula Shuffled Role!
            ("CtxRole_vs_StaticRole",       "C3b_ContextualRole_Only",   "C3c_StaticHerbRole_Only"),
            ("CtxRole_vs_ShuffledRole",     "C3b_ContextualRole_Only",   "C4b_ShuffledRole_Only"),
            ("StaticRole_vs_ShuffledRole",  "C3c_StaticHerbRole_Only",   "C4b_ShuffledRole_Only"),
            ("StaticRole_vs_Graph",         "C3c_StaticHerbRole_Only",   "C1_Graph_Only"),
            ("Full_vs_WholeFull",           "C3_Full",                   "C2_WholeFormula_Full"),
        ]

        contrasts = {}
        for label, ca, cb in contrast_pairs:
            contrasts[label] = {
                "overall_ndcg10": paired_wilcoxon_unit_formula(ov_pfs[ca], ov_pfs[cb], "NDCG@10"),
                "overall_auprc": paired_wilcoxon_unit_formula(ov_pfs[ca], ov_pfs[cb], "AUPRC"),
                "overall_auroc": paired_wilcoxon_unit_formula(ov_pfs[ca], ov_pfs[cb], "AUROC"),
                "excl_ver_ndcg10": paired_wilcoxon_unit_formula(excl_pfs_ver[ca], excl_pfs_ver[cb], "NDCG@10"),
                "twin_ver_formula": paired_cluster_contrast(twin_stats_ver[ca].get("per_formula", {}), twin_stats_ver[cb].get("per_formula", {})),
                "twin_ver_pair": paired_cluster_contrast(twin_stats_ver[ca].get("per_pair", {}), twin_stats_ver[cb].get("per_pair", {})),
                "twin_ver_family": paired_cluster_contrast(twin_stats_ver[ca].get("per_family", {}), twin_stats_ver[cb].get("per_family", {})),
                "twin_origmod_pair": paired_cluster_contrast(twin_stats_om[ca].get("per_pair", {}), twin_stats_om[cb].get("per_pair", {})),
                "twin_origonly_pair": paired_cluster_contrast(twin_stats_orig[ca].get("per_pair", {}), twin_stats_orig[cb].get("per_pair", {})),
                "twin_unfiltered_pair": paired_cluster_contrast(twin_stats_unf[ca].get("per_pair", {}), twin_stats_unf[cb].get("per_pair", {})),
            }

        # Extract case anatomy for Fig. 4!
        anatomy = extract_case_anatomy(
            data, sp, twin_triples,
            allowed_orig if allowed_orig else set(),
            audit_df, mean_score_mats, knn_sc, s8a,
        )

        # Strip per_* from knn_ref before JSON save
        for k in list(knn_ref.keys()):
            if k.startswith("twin_") and isinstance(knn_ref[k], dict):
                knn_ref[k] = {kk: vv for kk, vv in knn_ref[k].items() if not kk.startswith("per_")}

        results["splits"][sp_name] = {
            "knn_reference": knn_ref,
            "conditions": cond_results,
            "contrasts": contrasts,
            "case_anatomy": anatomy,
        }

    results["total_elapsed_sec"] = round(time.time() - t0, 1)
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = OUT_DIR / f"stage8c_{args.backbone}{suffix}.json"
    json.dump(results, open(out_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nSaved {out_path} in {results['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
