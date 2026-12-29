"""
Stage 18A (v1.5): Cross-Split Tie-Aware Strict-58 Sensitivity, 1L-Linear HGT on Cold-Disease,
Exact 1,744 vs. 1,911 Link Audit, and Raw-Score Tie-Aware Archive for Offline Recomputation.
"""

import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import torch

ROOT = Path(os.environ.get("TCM_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_real_tcm_benchmark
from stage16_v13_master_experiments import fit_ridge_scores, l2_norm_rows
from stage17_v14_p0_fixes import (
    compute_herb_idf_prior,
    eval_per_formula_ndcg10_from_ranks,
    eval_ridge_tie_aware,
    paired_boot_wilcoxon,
    scores_to_int16_ranks,
    tie_aware_auroc_ap_ndcg,
    train_linear1l_mps,
    verify_permutation_invariance,
)

PROC_DIR = ROOT / "data/processed"
R12_DIR = ROOT / "results/stage12_round2_revision"
R14_DIR = ROOT / "results/stage14_multi_reviewer_revision"
R15_DIR = ROOT / "results/stage15_v12_revision"
R16_DIR = ROOT / "results/stage16_v13_revision"
R17_DIR = ROOT / "results/stage17_v14_revision"
OUT_DIR = ROOT / "results/stage18_v15_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 100, 2024]


def fit_ridge_raw_matrix(
    X: np.ndarray,
    sp_list: List[dict],
    labeled_ps: List[int],
    p_to_row: Dict[int, int],
    n_d: int = 1749,
    lam: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Fit closed-form Multi-Output Ridge across folds and return exact raw float64 score matrix (297, n_d)."""
    sc_oof = np.zeros((len(labeled_ps), n_d), dtype=np.float64)
    aucs, aps, ndcgs, recs = [], [], [], []
    for sp in sp_list:
        tr_ids = [int(k) for k in sp["train"]]
        te_ids = [int(k) for k in sp["test"] if sp["test"][k]]
        Y_tr = np.zeros((len(tr_ids), n_d), dtype=np.float64)
        for ri, p in enumerate(tr_ids):
            Y_tr[ri, sp["train"][str(p)]] = 1.0
        sc_te = fit_ridge_scores(X, tr_ids, te_ids, Y_tr, lam=lam)
        for ti, p in enumerate(te_ids):
            if p in p_to_row:
                sc_oof[p_to_row[p]] = sc_te[ti]
            pos = sorted(set(int(d) for d in sp["test"][str(p)]))
            known = sorted((set(sp["train"].get(str(p), [])) | set(sp.get("val", {}).get(str(p), []))) - set(pos))
            if pos:
                ndcg, rec, ap, auc = tie_aware_auroc_ap_ndcg(sc_te[ti], pos, known)
                aucs.append(auc); aps.append(ap); ndcgs.append(ndcg); recs.append(rec)
    summ = {
        "NDCG@10": round(float(np.mean(ndcgs)), 6),
        "Recall@10": round(float(np.mean(recs)), 6),
        "AP_tieaware": round(float(np.mean(aps)), 6),
        "AUROC_tieaware": round(float(np.mean(aucs)), 6),
        "n_formulas": len(ndcgs),
    }
    return sc_oof, summ


def eval_per_formula_ndcg_and_hits_from_raw(
    sc_mat: np.ndarray,
    p_to_row: Dict[int, int],
    labels_by_p: Dict[int, List[int]],
    masked_by_p: Dict[int, List[int]] | None = None,
) -> tuple[Dict[int, float], Dict[int, float]]:
    ndcgs, hits = {}, {}
    for p, pos in sorted(labels_by_p.items()):
        if not pos:
            continue
        masked = masked_by_p.get(p) if masked_by_p else None
        ndcg, rec, _, _ = tie_aware_auroc_ap_ndcg(sc_mat[p_to_row[p]], pos, masked_indices=masked)
        ndcgs[p] = float(ndcg)
        hits[p] = float(rec * len(pos))
    return ndcgs, hits


def eval_per_formula_ndcg_and_hits_from_ranks(
    ranks_3seed: np.ndarray,
    p_to_row: Dict[int, int],
    labels_by_p: Dict[int, List[int]],
) -> tuple[Dict[int, float], Dict[int, float]]:
    ndcgs, hits = {}, {}
    for p, pos in sorted(labels_by_p.items()):
        if not pos:
            continue
        row = ranks_3seed[:, p_to_row[p], :]
        pos_arr = np.asarray(sorted(pos), dtype=np.int64)
        vals = row[:, pos_arr].astype(np.float64)
        hit = (vals < 10).astype(np.float64)
        ideal = float(np.sum(1.0 / np.log2(2.0 + np.arange(min(10, len(pos_arr))))))
        dcg = np.sum(hit / np.log2(2.0 + vals), axis=1)
        ndcgs[p] = float(np.mean(dcg / ideal))
        hits[p] = float(np.mean(np.sum(hit, axis=1)))
    return ndcgs, hits


def eval_cold_d_3seed(scs_3seed: List[np.ndarray], cold_d_sp: dict) -> dict:
    # Evaluate raw continuous scores per seed with exact tie-aware AUROC/AP/NDCG@10/Recall@10,
    # then average across the 3 seeds per formula (consistent with 3-seed neural evaluation).
    test_map = {int(p): sorted(ds) for p, ds in cold_d_sp["test"].items() if ds}
    mask_map = defaultdict(set)
    for part in ("train", "val"):
        for p, ds in cold_d_sp[part].items():
            mask_map[int(p)].update(ds)
    per_seed = []
    pf_aucs = defaultdict(list)
    pf_aps = defaultdict(list)
    pf_ndcgs = defaultdict(list)
    pf_recs = defaultdict(list)
    for sc in scs_3seed:
        aucs, aps, ndcgs, recs = [], [], [], []
        for p, pos in sorted(test_map.items()):
            # Cold-disease evaluation in Table S4 evaluates over ALL 1,749 disease nodes (unmasked train/val)
            # AND also report train/val-masked for full transparency.
            ndcg, rec, ap, auc = tie_aware_auroc_ap_ndcg(sc[p], pos, masked_indices=None)
            aucs.append(auc); aps.append(ap); ndcgs.append(ndcg); recs.append(rec)
            pf_aucs[p].append(auc); pf_aps[p].append(ap); pf_ndcgs[p].append(ndcg); pf_recs[p].append(rec)
        per_seed.append({
            "AUROC": round(float(np.mean(aucs)), 6),
            "AP": round(float(np.mean(aps)), 6),
            "NDCG@10": round(float(np.mean(ndcgs)), 6),
            "Recall@10": round(float(np.mean(recs)), 6),
        })
    # Masked check (excluding train/val diseases per formula, matching standard link prediction)
    masked_aucs, masked_aps, masked_ndcgs, masked_recs = [], [], [], []
    for sc in scs_3seed:
        ma, mp, mn, mr = [], [], [], []
        for p, pos in sorted(test_map.items()):
            ndcg, rec, ap, auc = tie_aware_auroc_ap_ndcg(sc[p], pos, masked_indices=sorted(mask_map[p]))
            ma.append(auc); mp.append(ap); mn.append(ndcg); mr.append(rec)
        masked_aucs.append(np.mean(ma)); masked_aps.append(np.mean(mp))
        masked_ndcgs.append(np.mean(mn)); masked_recs.append(np.mean(mr))
    return {
        "n_formulas": len(test_map),
        "n_pairs": sum(len(v) for v in test_map.values()),
        "unmasked_all1749": {
            "AUROC_mean": round(float(np.mean([np.mean(v) for v in pf_aucs.values()])), 6),
            "AP_mean": round(float(np.mean([np.mean(v) for v in pf_aps.values()])), 6),
            "NDCG@10_mean": round(float(np.mean([np.mean(v) for v in pf_ndcgs.values()])), 6),
            "Recall@10_mean": round(float(np.mean([np.mean(v) for v in pf_recs.values()])), 6),
            "per_seed": per_seed,
        },
        "masked_trainval": {
            "AUROC_mean": round(float(np.mean(masked_aucs)), 6),
            "AP_mean": round(float(np.mean(masked_aps)), 6),
            "NDCG@10_mean": round(float(np.mean(masked_ndcgs)), 6),
            "Recall@10_mean": round(float(np.mean(masked_recs)), 6),
        },
    }


def main():
    t0 = time.time()
    verify_permutation_invariance()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Stage 18A running on {dev}", flush=True)

    data = load_real_tcm_benchmark(ppi_top_k_hgt=12)
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    priors_b2 = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    b2u_bundle = torch.load(PROC_DIR / "stage13_b2_untrunc_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11_bundle = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    p_rows = list(csv.DictReader(open(PROC_DIR / "prescriptions.tsv", encoding="utf-8-sig"), delimiter="\t"))
    pid_to_idx = {r["prescription_id"]: i for i, r in enumerate(p_rows)}

    feat_mats = {
        "B2_WholeFull": l2_norm_rows(priors_b2["macro_p"].numpy()),
        "B2_untrunc": l2_norm_rows(b2u_bundle["macro_p"].numpy()),
        "A1_cov_full": l2_norm_rows(s11_bundle["macro_p_a1_cov_full"].numpy()),
        "A1_untrunc": l2_norm_rows(s11_bundle["macro_p_a1_untrunc"].numpy()),
    }

    std_folds = json.loads((R14_DIR / "cold_start_5fold_splits.json").read_text())
    sd_folds = json.loads((R15_DIR / "cold_start_5fold_source_disjoint_splits.json").read_text())
    fam_folds = json.loads((R16_DIR / "fresh_family_grouped_5fold_seed101.json").read_text())
    orig_cs = json.loads((PROC_DIR / "splits/cold_start.json").read_text())
    labeled_ps = sorted({int(p) for f in std_folds for p in f["test"]})
    p_to_row = {p: i for i, p in enumerate(labeled_ps)}

    # Uncapped 1,911 folds (fixed original folds with updated labels)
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

    # Exact 1,744 vs 1,911 evidence link audit (Bug 2 verification!)
    full1744_rows = list(csv.DictReader(open(R15_DIR / "full_evidence_ids_all1744.tsv", encoding="utf-8-sig"), delimiter="\t"))
    links_1744_total = sum(len([x for x in r["full_union_evidence_ids"].split("|") if x]) for r in full1744_rows)
    uniq_1744_ids = len({x for r in full1744_rows for x in r["full_union_evidence_ids"].split("|") if x})
    links_1911_listed = sum(len([x for x in (r.get("evidence_ids") or "").split("|") if x]) for r in unc_rows)
    uniq_1911_listed = len({x for r in unc_rows for x in (r.get("evidence_ids") or "").split("|") if x})
    print(f"[Link Audit] 1,744 full-source recovery: {links_1744_total} links across {uniq_1744_ids} distinct IDs | "
          f"1,911 uncapped listed IDs: {links_1911_listed} links across {uniq_1911_listed} distinct IDs", flush=True)

    # Strict-58 (164 strict original empirical labels from CS-466 audit)
    cs466_rows = list(csv.DictReader(open(R14_DIR / "cs466_full_verbatim_audit.tsv", encoding="utf-8-sig"), delimiter="\t"))
    strict58 = defaultdict(list)
    orig58_all = defaultdict(list)
    for r in cs466_rows:
        p, d = int(r["p_idx"]), int(r["d_idx"])
        orig58_all[p].append(d)
        if r["dual_orig_empirical"] == "True":
            strict58[p].append(d)
    strict58 = {p: sorted(ds) for p, ds in strict58.items()}
    orig58 = {p: sorted(orig58_all[p]) for p in strict58}
    assert len(strict58) == 58 and sum(len(v) for v in strict58.values()) == 164

    # ── PART 1: Raw-Score Tie-Aware Ridge Across All 4 Splits + Raw Score Archive ──
    print("\n=== PART 18A-1: Tie-Aware Raw-Score Strict-58 Cross-Split Sensitivity ===", flush=True)
    ridge_raw = {}
    for sp_name, sp_list in [
        ("CS", [orig_cs]),
        ("Std5F", std_folds),
        ("SourceDisj5F", sd_folds),
        ("Uncapped1911_5F", unc_folds),
        ("Fam5F_s101", fam_folds),
    ]:
        ridge_raw[sp_name] = {}
        for rep_name, X in feat_mats.items():
            sc_mat, sm = fit_ridge_raw_matrix(X, sp_list, labeled_ps, p_to_row, lam=1.0)
            ridge_raw[sp_name][rep_name] = sc_mat.astype(np.float32)
            if rep_name in ("B2_WholeFull", "A1_untrunc", "A1_cov_full"):
                print(f"  Raw Ridge [{sp_name:15s} | {rep_name:12s}]: full-split NDCG@10={sm['NDCG@10']:.6f}", flush=True)

    # Also compute strict exclude-giant-82 (both train and test) raw scores for B2, B2u, A1c, A1u
    giant82 = {int(p) for p in fam_folds[0]["test"]}
    strict_nog82_folds = [
        {
            "fold": f["fold"],
            "train": {k: v for k, v in f["train"].items() if int(k) not in giant82},
            "val": {k: v for k, v in f["val"].items() if int(k) not in giant82},
            "test": {k: v for k, v in f["test"].items() if int(k) not in giant82},
        }
        for f in fam_folds[1:]
    ]
    ridge_raw["StrictNoGiant82"] = {}
    for rep_name, X in feat_mats.items():
        sc_mat, sm = fit_ridge_raw_matrix(X, strict_nog82_folds, labeled_ps, p_to_row, lam=1.0)
        ridge_raw["StrictNoGiant82"][rep_name] = sc_mat.astype(np.float32)
        print(f"  Raw Ridge [StrictNoGiant82 | {rep_name:12s}]: NDCG@10={sm['NDCG@10']:.6f}", flush=True)

    # Load 3-seed HGT ranks for all 4 splits
    z12_p = R12_DIR / "stage12_ranks_part1_cs_warm_int16.npz"
    if not z12_p.exists():
        z12_p = ROOT / "submission_package/09_Code_Release_Clean/results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    z12 = np.load(z12_p)
    z14 = np.load(R14_DIR / "stage14b_5fold_cv_297_ranks_int16.npz")
    z15 = np.load(R15_DIR / "stage15a_source_disjoint_5fold_ranks_int16.npz")
    z17 = np.load(R17_DIR / "stage17_v14_ranks_int16.npz")

    hgt_packs = {
        "CS": (z12, "linear1l_cold_start"),
        "Std5F": (z14, "oof_5fold"),
        "SourceDisj5F": (z15, "sd_oof_5fold"),
        "Uncapped1911_5F": (z17, "hgt_uncap1911"),
    }

    strict58_cross_split = {}
    for sp_name in ["CS", "Std5F", "SourceDisj5F", "Uncapped1911_5F"]:
        z_h, h_pref = hgt_packs[sp_name]
        h_p2r = {int(p): i for i, p in enumerate(z_h["labeled_p_indices"])}
        # Evaluate vs A1_untrunc AND vs A1_cov_full using EXACT tie-aware raw Ridge scores!
        r_b2_n, r_b2_h = eval_per_formula_ndcg_and_hits_from_raw(ridge_raw[sp_name]["B2_WholeFull"], p_to_row, strict58)
        r_b2u_n, r_b2u_h = eval_per_formula_ndcg_and_hits_from_raw(ridge_raw[sp_name]["B2_untrunc"], p_to_row, strict58)
        r_a1u_n, r_a1u_h = eval_per_formula_ndcg_and_hits_from_raw(ridge_raw[sp_name]["A1_untrunc"], p_to_row, strict58)
        r_a1c_n, r_a1c_h = eval_per_formula_ndcg_and_hits_from_raw(ridge_raw[sp_name]["A1_cov_full"], p_to_row, strict58)

        h_b2_n, h_b2_h = eval_per_formula_ndcg_and_hits_from_ranks(z_h[f"{h_pref}__B2_WholeFull"], h_p2r, strict58)
        h_a1u_n, h_a1u_h = eval_per_formula_ndcg_and_hits_from_ranks(z_h[f"{h_pref}__A1_untrunc"], h_p2r, strict58)
        h_a1c_n, h_a1c_h = eval_per_formula_ndcg_and_hits_from_ranks(z_h[f"{h_pref}__A1_cov_full"], h_p2r, strict58)

        r_g_u = {p: r_b2_n[p] - r_a1u_n[p] for p in strict58}
        h_g_u = {p: h_b2_n[p] - h_a1u_n[p] for p in strict58}
        r_g_c = {p: r_b2_n[p] - r_a1c_n[p] for p in strict58}
        h_g_c = {p: h_b2_n[p] - h_a1c_n[p] for p in strict58}

        res_u = {
            "Ridge_B2_ndcg": round(float(np.mean(list(r_b2_n.values()))), 6),
            "Ridge_B2u_ndcg": round(float(np.mean(list(r_b2u_n.values()))), 6),
            "Ridge_A1u_ndcg": round(float(np.mean(list(r_a1u_n.values()))), 6),
            "Ridge_A1c_ndcg": round(float(np.mean(list(r_a1c_n.values()))), 6),
            "Ridge_B2_hits10": round(float(np.sum(list(r_b2_h.values()))), 2),
            "Ridge_A1u_hits10": round(float(np.sum(list(r_a1u_h.values()))), 2),
            "Ridge_A1c_hits10": round(float(np.sum(list(r_a1c_h.values()))), 2),
            "HGT_B2_ndcg": round(float(np.mean(list(h_b2_n.values()))), 6),
            "HGT_A1u_ndcg": round(float(np.mean(list(h_a1u_n.values()))), 6),
            "HGT_A1c_ndcg": round(float(np.mean(list(h_a1c_n.values()))), 6),
            "HGT_B2_hits10": round(float(np.sum(list(h_b2_h.values()))), 2),
            "HGT_A1u_hits10": round(float(np.sum(list(h_a1u_h.values()))), 2),
            "Ridge_B2_vs_A1u": paired_boot_wilcoxon(r_b2_n, r_a1u_n),
            "Ridge_B2u_vs_A1u": paired_boot_wilcoxon(r_b2u_n, r_a1u_n),
            "Ridge_B2_vs_A1c": paired_boot_wilcoxon(r_b2_n, r_a1c_n),
            "HGT_B2_vs_A1u": paired_boot_wilcoxon(h_b2_n, h_a1u_n),
            "HGT_B2_vs_A1c": paired_boot_wilcoxon(h_b2_n, h_a1c_n),
            "Interaction_HGT_minus_Ridge_vs_A1u": paired_boot_wilcoxon(h_g_u, r_g_u),
            "Interaction_HGT_minus_Ridge_vs_A1c": paired_boot_wilcoxon(h_g_c, r_g_c),
        }
        strict58_cross_split[sp_name] = res_u
        ix = res_u["Interaction_HGT_minus_Ridge_vs_A1u"]
        rg = res_u["Ridge_B2_vs_A1u"]
        hg = res_u["HGT_B2_vs_A1u"]
        print(
            f"  [Strict-58 | {sp_name:15s}] Ridge {res_u['Ridge_B2_ndcg']:.4f}/{res_u['Ridge_A1u_ndcg']:.4f} "
            f"(hits {res_u['Ridge_B2_hits10']:.0f}/{res_u['Ridge_A1u_hits10']:.0f}, d={rg['diff']:+.4f} {rg['ci95']}) | "
            f"HGT {res_u['HGT_B2_ndcg']:.4f}/{res_u['HGT_A1u_ndcg']:.4f} "
            f"(hits {res_u['HGT_B2_hits10']:.1f}/{res_u['HGT_A1u_hits10']:.1f}, d={hg['diff']:+.4f} {hg['ci95']}) | "
            f"I={ix['diff']:+.4f} {ix['ci95']} p={ix['wilcoxon_p']:.3g}",
            flush=True,
        )

    # ── PART 2: Train & Evaluate 1L-Linear HGT (B2 & A1_untrunc) on Dedicated 44-Disease Cold-Disease Split ──
    print("\n=== PART 18A-2: 1L-Linear HGT on Dedicated 44-Disease Cold-Disease Split (184P, 408p) ===", flush=True)
    lbl_rows = list(csv.DictReader(open(PROC_DIR / "labels_prescription_disease_clinical.tsv", encoding="utf-8-sig"), delimiter="\t"))
    all_d_sorted = sorted({int(r["disease_idx"]) for r in lbl_rows})
    perm_d = np.random.default_rng(42).permutation(all_d_sorted)
    test_d_set = set(perm_d[:44].tolist())
    val_d_set = set(perm_d[44:66].tolist())
    train_d_set = set(perm_d[66:].tolist())
    by_p_all = defaultdict(set)
    for r in lbl_rows:
        by_p_all[pid_to_idx[r["prescription_id"]]].add(int(r["disease_idx"]))
    cold_d_sp = {
        "train": {str(p): sorted(ds & train_d_set) for p, ds in by_p_all.items() if ds & train_d_set},
        "val": {str(p): sorted(ds & val_d_set) for p, ds in by_p_all.items() if ds & val_d_set},
        "test": {str(p): sorted(ds & test_d_set) for p, ds in by_p_all.items() if ds & test_d_set},
    }
    assert len(cold_d_sp["test"]) == 184 and sum(len(v) for v in cold_d_sp["test"].values()) == 408

    ei_dev = {k: v.to(dev) for k, v in data.edge_index_with_ppi.items()}
    bf_dev = {k: v.to(dev) for k, v in data.bio_feats.items()}
    herb_idf_dev = compute_herb_idf_prior(data).to(dev)
    macro_d_dev = priors_b2["macro_d"].to(dev)

    cold_d_hgt_results = {}
    cold_d_ranks_npz = {}
    for rep_name, emb_t in [
        ("B2_WholeFull", priors_b2["macro_p"]),
        ("A1_untrunc", s11_bundle["macro_p_a1_untrunc"]),
    ]:
        cpath = OUT_DIR / f"cold_d_1l_linear_{rep_name}_3seed.npz"
        if cpath.exists():
            z = np.load(cpath)
            scs = [z[f"s{sd}"] for sd in SEEDS]
        else:
            ts = time.time()
            scs = [
                train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, emb_t.to(dev), macro_d_dev, cold_d_sp, sd, dev)
                for sd in SEEDS
            ]
            np.savez_compressed(cpath, **{f"s{sd}": sc.astype(np.float32) for sd, sc in zip(SEEDS, scs)})
            print(f"  [TRAINED] Cold-D 1L-Linear HGT ({rep_name}) 3 seeds in {time.time()-ts:.1f}s", flush=True)
        cold_d_hgt_results[rep_name] = eval_cold_d_3seed(scs, cold_d_sp)
        cold_d_ranks_npz[f"cold_d_1l_linear__{rep_name}"] = np.stack(
            [scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0
        )
        u = cold_d_hgt_results[rep_name]["unmasked_all1749"]
        m = cold_d_hgt_results[rep_name]["masked_trainval"]
        print(
            f"  Cold-D 1L-Linear HGT ({rep_name:12s}): Unmasked(1749) AUROC={u['AUROC_mean']:.4f} AP={u['AP_mean']:.4f} "
            f"R@10={u['Recall@10_mean']:.4f} | Masked(train/val) AUROC={m['AUROC_mean']:.4f} R@10={m['Recall@10_mean']:.4f}",
            flush=True,
        )

    # Save compact raw float32 Ridge score archive for direct tie-aware offline verification!
    # Keep essential representations (B2, B2u, A1c, A1u) across the 6 core splits (~12 MB compressed).
    raw_save = {"labeled_p_indices": np.array(labeled_ps, dtype=np.int32)}
    for sp_name, d_sp in ridge_raw.items():
        for rep_name, arr in d_sp.items():
            raw_save[f"raw_{sp_name}__{rep_name}"] = arr
    np.savez_compressed(OUT_DIR / "stage18a_ridge_raw_scores_f32.npz", **raw_save)
    np.savez_compressed(OUT_DIR / "stage18a_cold_d_1l_linear_ranks_int16.npz", labeled_p_indices=np.array(labeled_ps, dtype=np.int32), **cold_d_ranks_npz)

    out = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(dev),
        "evidence_link_audit": {
            "orig_1744_full_source_links": links_1744_total,
            "orig_1744_distinct_study_ids": uniq_1744_ids,
            "uncapped_1911_listed_links": links_1911_listed,
            "uncapped_1911_distinct_listed_ids": uniq_1911_listed,
        },
        "strict58_cross_split_tieaware": strict58_cross_split,
        "cold_disease_1l_linear_hgt": cold_d_hgt_results,
    }
    (OUT_DIR / "stage18a_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nStage 18A COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
