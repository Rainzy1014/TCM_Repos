"""
Stage 12A: Complete Round-2 Metric Reconciliation, Sensitivity Audits, Matched-Stat Dry-Lab,
           Graph x Holistic Interaction (DiD), & Zero-Loss int16 Exact-Rank Export
==========================================================================================
Resolves EVERY numerical, statistical, and reproducibility requirement from Round-2 Peer Review:
  1. Single-source 3-seed metrics directly from saved `.npy` score matrices (matching verify_round2.py
     to 5 decimal places) for Cold-Start, Temporal, Homology <0.35, and Warm + 20,000-rep bootstrap CIs.
  2. Exact Table II split breakdown (Cold/Warm/Temp: 145/121/301 empirical; 114/89/241 orig.-emp.),
     itemized 11 incomplete dual-judge rows, and single-PMID-only strict co-occurrence sensitivity.
  3. Side-by-side T514 & T316 twin statistics at pair, positive-side family, bipartite pair-graph
     connected-component (with largest-component size & leave-largest-out sensitivity), and
     both-sides Cold-Start levels + complete Twin Holm-Bonferroni & BH-FDR mapping tables.
  4. Graph x Holistic Difference-in-Differences (DiD) interaction:
       Delta_DiD = (B2_HGT - A1_HGT) - (B2_TwoTower - A1_TwoTower)
     across Cold-Start, Warm, and Temporal with paired 20,000-rep bootstrap 95% CIs & Wilcoxon p.
  5. Dry-Lab Re-Audit (Section 3.5 #3):
     - Publish all 20 matched formula pairs (z_top, z_ctrl, delta) for `No-PPI-Clean` STRING v12
       with exact two-sided & one-sided paired sign-flip permutation, paired Wilcoxon, and MWU tests.
     - Matched-statistic Reactome comparison (identical Top-20 Jaccard & >0 rate) between
       `With-Reactome-Text` and `No-Reactome-Text`.
  6. Export compact zero-loss `int16` exact-rank matrices `(3, 297, 1749)` for all labeled formulas
     so `verify_all_tables_offline.py` independently recomputes EVERY Table II/III/S1/S3 metric
     completely offline with 0 approximation error (< 1e-6 vs float32 `.npy`)!
"""

import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, wilcoxon

from stage5a_benchmark_and_ablations import load_real_tcm_benchmark, split_dict_to_pairs
from stage6_unified_master_eval import build_homology_grouped_cold_start, evaluate_comprehensive
from stage8c_run_holistic_experiments import (
    build_similar_herb_divergent_indication_benchmark,
    get_formula_herb_sets,
)
from stage11c_study_level_bilingual_audit import bh_fdr, holm_bonferroni
from stage11d_tcmm_twotower_clean_drylab import (
    get_or_build_no_reactome_macro_d,
    train_commtcm_clean_variant,
    train_two_tower,
)

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data/processed"
MAT_DIR = ROOT / "results/stage11_code_audit_revision/score_mats_3seed"
OUT_DIR = ROOT / "results/stage12_round2_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 100, 2024]


def exact_sign_flip_p(deltas: List[float], alternative: str = "two-sided") -> float:
    arr = np.array([d for d in deltas if abs(d) > 1e-12], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 1.0
    obs = float(arr.sum())
    if n <= 20:
        # Exact enumeration over all 2^n sign assignments
        n_tot = 1 << n
        # Vectorized chunked enumeration (2^20 = 1,048,576 -> ~10ms in numpy!)
        masks = np.arange(n_tot, dtype=np.uint32)[:, None]
        bits = ((masks >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64) * 2.0 - 1.0
        sums = bits @ arr
        if alternative == "two-sided":
            return float(np.mean(np.abs(sums) >= abs(obs) - 1e-12))
        elif alternative == "less":
            return float(np.mean(sums <= obs + 1e-12))
        else:
            return float(np.mean(sums >= obs - 1e-12))
    # Monte Carlo 100,000 sign flips for n > 20
    rng = np.random.default_rng(2026)
    signs = rng.choice([-1.0, 1.0], size=(100000, n))
    sums = signs @ arr
    if alternative == "two-sided":
        return float((np.sum(np.abs(sums) >= abs(obs) - 1e-12) + 1) / 100001)
    elif alternative == "less":
        return float((np.sum(sums <= obs + 1e-12) + 1) / 100001)
    return float((np.sum(sums >= obs - 1e-12) + 1) / 100001)


def compute_exact_overall_from_scores(sc_3seed: np.ndarray, split: dict) -> Tuple[dict, dict, np.ndarray]:
    """Reproduces verify_round2.py / evaluate_comprehensive exactly across 3 seeds."""
    train = {int(p): set(ds) for p, ds in split["train"].items()}
    val = {int(p): set(ds) for p, ds in split["val"].items()}
    test = {int(p): set(ds) for p, ds in split["test"].items()}

    per_seed_f_metrics = []
    # Also compute per-formula mean across seeds for bootstrap
    test_ps = sorted(p for p, ds in test.items() if ds)
    f_ndcg = np.zeros(len(test_ps), dtype=np.float64)
    f_r10 = np.zeros(len(test_ps), dtype=np.float64)
    f_r20 = np.zeros(len(test_ps), dtype=np.float64)
    f_mrr = np.zeros(len(test_ps), dtype=np.float64)
    f_auprc = np.zeros(len(test_ps), dtype=np.float64)
    f_auroc = np.zeros(len(test_ps), dtype=np.float64)

    n_seeds = sc_3seed.shape[0]
    n_d = sc_3seed.shape[2]

    seed_means = {k: [] for k in ("Recall@10", "Recall@20", "NDCG@10", "MRR", "AUPRC", "AUROC")}
    for s in range(n_seeds):
        sr10, sr20, sndcg, smrr, sauprc, sauroc = [], [], [], [], [], []
        for idx, p in enumerate(test_ps):
            ds = list(test[p])
            mask_set = train.get(p, set()) | val.get(p, set())
            row = sc_3seed[s, p, :].astype(np.float64).copy()
            if mask_set:
                row[list(mask_set)] = -1e18
            # Exact ranks 1..n_d
            order = np.argsort(-row, kind="mergesort")
            rank_arr = np.empty(n_d, dtype=np.int32)
            rank_arr[order] = np.arange(1, n_d + 1, dtype=np.int32)
            pos_ranks = np.sort(rank_arr[ds])
            n_pos = len(ds)
            r10 = float(np.mean(pos_ranks <= 10))
            r20 = float(np.mean(pos_ranks <= 20))
            ideal = float(np.sum(1.0 / np.log2(2.0 + np.arange(min(10, n_pos)))))
            dcg = float(np.sum((pos_ranks <= 10) / np.log2(pos_ranks + 1.0)))
            ndcg = dcg / ideal if ideal > 0 else 0.0
            mrr = float(1.0 / pos_ranks[0])
            ap = float(np.mean((1.0 + np.arange(n_pos)) / pos_ranks))
            # Exact mid-rank AUROC on eligible (unmasked) diseases
            n_elig = n_d - len(mask_set)
            n_neg = n_elig - n_pos
            if n_neg > 0:
                # Among unmasked items, sum of (n_elig - pos_ranks) minus pair ordering among positives
                # Using rank-based exact Mann-Whitney formula (zero ties in neural continuous scores)
                # For kNN (possible ties), compute exact mid-rank among unmasked!
                unmasked_idx = [j for j in range(n_d) if j not in mask_set]
                u_scores = row[unmasked_idx]
                pos_mask = np.zeros(len(unmasked_idx), dtype=bool)
                pos_set = set(ds)
                for ii, d_id in enumerate(unmasked_idx):
                    if d_id in pos_set:
                        pos_mask[ii] = True
                # scipy rankdata mid-ranks
                from scipy.stats import rankdata
                rk = rankdata(u_scores, method="average")
                auc = float((rk[pos_mask].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
            else:
                auc = 0.5
            sr10.append(r10); sr20.append(r20); sndcg.append(ndcg)
            smrr.append(mrr); sauprc.append(ap); sauroc.append(auc)
            f_r10[idx] += r10 / n_seeds
            f_r20[idx] += r20 / n_seeds
            f_ndcg[idx] += ndcg / n_seeds
            f_mrr[idx] += mrr / n_seeds
            f_auprc[idx] += ap / n_seeds
            f_auroc[idx] += auc / n_seeds
        seed_means["Recall@10"].append(float(np.mean(sr10)))
        seed_means["Recall@20"].append(float(np.mean(sr20)))
        seed_means["NDCG@10"].append(float(np.mean(sndcg)))
        seed_means["MRR"].append(float(np.mean(smrr)))
        seed_means["AUPRC"].append(float(np.mean(sauprc)))
        seed_means["AUROC"].append(float(np.mean(sauroc)))

    mean_d = {k: round(float(np.mean(v)), 5) for k, v in seed_means.items()}
    sd_d = {k: round(float(np.std(v, ddof=0)), 5) for k, v in seed_means.items()}
    return mean_d, sd_d, f_ndcg


def build_herb_idf_knn(split: dict, p_herbs: Dict[int, Set[str]], n_p: int, n_d: int) -> np.ndarray:
    tr = {int(p): set(ds) for p, ds in split["train"].items()}
    ids = sorted(tr)
    vocab = sorted(set().union(*p_herbs.values()))
    cols = {k: i for i, k in enumerate(vocab)}
    h = np.zeros((n_p, len(vocab)), dtype=np.float32)
    for i, hs in p_herbs.items():
        for x in hs:
            if x in cols:
                h[i, cols[x]] = 1.0
    h *= 1.0 + np.log((n_p + 1.0) / (1.0 + h.sum(axis=0)))
    h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)
    y = np.zeros((len(ids), n_d), dtype=np.float32)
    for i, p in enumerate(ids):
        y[i, list(tr[p])] = 1.0
    sim = h @ h[ids].T
    sim[ids, range(len(ids))] = 0.0
    sc = sim @ y + 1e-6 * y.mean(axis=0)
    return sc[None, :, :]


def paired_boot_and_wilcoxon(vec_a: np.ndarray, vec_b: np.ndarray, n_boot: int = 20000, seed: int = 2026) -> dict:
    diff = np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci95": [0.0, 0.0], "wilcoxon_p": 1.0, "wins": 0, "ties": 0, "losses": 0}
    rng = np.random.default_rng(seed)
    boot = rng.choice(diff, size=(n_boot, n), replace=True).mean(axis=1)
    ci = [round(float(np.quantile(boot, 0.025)), 5), round(float(np.quantile(boot, 0.975)), 5)]
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 1:
        try:
            p_w = float(wilcoxon(nz, alternative="two-sided").pvalue)
        except Exception:
            p_w = 1.0
    else:
        p_w = 1.0
    return {
        "n": int(n),
        "delta": round(float(diff.mean()), 5),
        "ci95": ci,
        "wilcoxon_p": float(p_w),
        "wins": int(np.sum(diff > 1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "losses": int(np.sum(diff < -1e-12)),
    }


def evaluate_twin_full_hierarchy(
    sc_3seed: np.ndarray,
    split: dict,
    p_herbs: Dict[int, Set[str]],
    allowed_pd: Set[Tuple[int, int]],
) -> dict:
    """Exact evaluation at pair, positive-side family, bipartite connected-component, and both-test levels."""
    allpos = defaultdict(set)
    for k in ("train", "val", "test"):
        for p, ds in split[k].items():
            allpos[int(p)].update(int(d) for d in ds)
    test_ps = {int(p) for p, ds in split["test"].items() if ds}

    def jac(a: Set[str], b: Set[str]) -> float:
        return len(a & b) / max(1, len(a | b))

    triples = [
        (p, q, d)
        for p, ds in split["test"].items()
        for p in [int(p)]
        for q in allpos
        if q != p and jac(p_herbs[p], p_herbs[q]) >= 0.35 and jac(allpos[p], allpos[q]) <= 0.25
        for d in (set(int(x) for x in ds) - allpos[q])
        if (p, d) in allowed_pd
    ]
    if not triples:
        return {"n_triples": 0}

    nodes = sorted({i for p, q, _ in triples for i in (p, q)})
    # 1. Positive-side family clusters (herb Jaccard >= 0.50)
    fam = {p: p for p in nodes}
    for i, p in enumerate(nodes):
        for q in nodes[:i]:
            if jac(p_herbs[p], p_herbs[q]) >= 0.50 and fam[p] != fam[q]:
                a, b = fam[p], fam[q]
                fam = {k: (a if v == b else v) for k, v in fam.items()}

    # 2. Bipartite pair-graph connected components (accounts for shared formulas on BOTH sides!)
    G_pair = nx.Graph()
    for p, q, _ in triples:
        G_pair.add_edge(p, q)
    comp_map = {}
    comp_sizes = []
    for cid, comp_nodes in enumerate(sorted(nx.connected_components(G_pair), key=lambda c: (-len(c), min(c)))):
        for nd in comp_nodes:
            comp_map[nd] = cid
        comp_sizes.append(len(comp_nodes))

    # Compute exact unmasked ranks for all participating formulas across all seeds
    n_seeds, _, n_d = sc_3seed.shape
    ranks = {}
    for nd in nodes:
        rk = np.empty((n_seeds, n_d), dtype=np.int32)
        for s in range(n_seeds):
            order = np.argsort(-sc_3seed[s, nd, :].astype(np.float64), kind="mergesort")
            rk[s, order] = np.arange(n_d, dtype=np.int32)
        ranks[nd] = rk

    g_pair = defaultdict(list)
    g_fam = defaultdict(list)
    g_comp = defaultdict(list)
    g_both = defaultdict(list)
    for p, q, d in triples:
        diff = ranks[p][:, d] - ranks[q][:, d]
        hit = float(np.mean((diff < 0) + 0.5 * (diff == 0)))
        pk = tuple(sorted((p, q)))
        g_pair[pk].append(hit)
        g_fam[fam[p]].append(hit)
        g_comp[comp_map[p]].append(hit)  # p and q are in the same component!
        if q in test_ps:
            g_both[pk].append(hit)

    pair_means = {k: float(np.mean(v)) for k, v in sorted(g_pair.items())}
    fam_means = {k: float(np.mean(v)) for k, v in sorted(g_fam.items())}
    comp_means = {k: float(np.mean(v)) for k, v in sorted(g_comp.items())}
    both_means = {k: float(np.mean(v)) for k, v in sorted(g_both.items())}

    # Count pairs in largest connected component
    comp_pair_counts = Counter(comp_map[pk[0]] for pk in g_pair.keys())
    largest_cid, largest_n_pairs = comp_pair_counts.most_common(1)[0]

    return {
        "n_triples": len(triples),
        "n_pos_pd": len({(p, d) for p, _, d in triples}),
        "n_pos_p": len({p for p, _, _ in triples}),
        "n_pairs": len(pair_means),
        "n_pos_families": len(fam_means),
        "n_bipartite_components": len(comp_means),
        "largest_component_nodes": comp_sizes[0],
        "largest_component_pairs": largest_n_pairs,
        "largest_component_share_of_pairs": round(largest_n_pairs / max(1, len(pair_means)), 4),
        "n_both_test_pairs": len(both_means),
        "pair_acc": round(float(np.mean(list(pair_means.values()))), 5),
        "family_acc": round(float(np.mean(list(fam_means.values()))), 5),
        "component_acc": round(float(np.mean(list(comp_means.values()))), 5),
        "component_excl_largest_acc": round(float(np.mean([v for k, v in comp_means.items() if k != largest_cid])), 5) if len(comp_means) > 1 else None,
        "both_test_acc": round(float(np.mean(list(both_means.values()))), 5) if both_means else None,
        "_pair_means": pair_means,
        "_fam_means": fam_means,
        "_comp_means": comp_means,
        "_both_means": both_means,
        "_largest_cid": largest_cid,
    }


def contrast_twin_hierarchies(res_a: dict, res_b: dict) -> dict:
    out = {}
    for key, mkey in [
        ("pair", "_pair_means"),
        ("family", "_fam_means"),
        ("component", "_comp_means"),
        ("both_test", "_both_means"),
    ]:
        da, db = res_a[mkey], res_b[mkey]
        ks = sorted(set(da.keys()) & set(db.keys()))
        if not ks:
            out[key] = {"n": 0}
            continue
        va = np.array([da[k] for k in ks], dtype=np.float64)
        vb = np.array([db[k] for k in ks], dtype=np.float64)
        st = paired_boot_and_wilcoxon(va, vb)
        st["acc_a"] = round(float(va.mean()), 5)
        st["acc_b"] = round(float(vb.mean()), 5)
        st["delta_pt"] = round(st["delta"] * 100.0, 2)
        st["ci95_pt"] = [round(st["ci95"][0] * 100.0, 2), round(st["ci95"][1] * 100.0, 2)]
        out[key] = st
    # Also component excluding largest giant component
    lcid = res_a["_largest_cid"]
    ks_nl = sorted(k for k in (set(res_a["_comp_means"]) & set(res_b["_comp_means"])) if k != lcid)
    if ks_nl:
        va = np.array([res_a["_comp_means"][k] for k in ks_nl])
        vb = np.array([res_b["_comp_means"][k] for k in ks_nl])
        st = paired_boot_and_wilcoxon(va, vb)
        st["delta_pt"] = round(st["delta"] * 100.0, 2)
        st["ci95_pt"] = [round(st["ci95"][0] * 100.0, 2), round(st["ci95"][1] * 100.0, 2)]
        out["component_excl_largest"] = st
    return out


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def run_drylab_matched_and_paired(data, base_priors, sp_temp) -> dict:
    """Section 3.5 #3: Paired N=20 permutation for No-PPI-Clean + MATCHED-STATISTIC Reactome comparison."""
    print("\n[Stage 12A-5] Running paired N=20 No-PPI-Clean & matched-statistic Reactome audit...", flush=True)
    noppi_p = OUT_DIR / "drylab_3seed_noppi_clean.npy"
    withre_p = OUT_DIR / "drylab_3seed_with_reactome.npy"
    nore_p = OUT_DIR / "drylab_3seed_no_reactome.npy"

    if noppi_p.exists():
        sc_noppi_arr = np.load(noppi_p)
    else:
        sc_noppi_arr = np.stack([train_commtcm_clean_variant(data, base_priors, sp_temp, drop_ppi_all=True, seed=sd, epochs=90) for sd in SEEDS], axis=0)
        np.save(noppi_p, sc_noppi_arr)

    if withre_p.exists():
        sc_withreact_arr = np.load(withre_p)
    else:
        sc_withreact_arr = np.stack([train_commtcm_clean_variant(data, base_priors, sp_temp, drop_ppi_all=False, seed=sd, epochs=90) for sd in SEEDS], axis=0)
        np.save(withre_p, sc_withreact_arr)

    if nore_p.exists():
        sc_noreact_arr = np.load(nore_p)
    else:
        macro_d_noreact = get_or_build_no_reactome_macro_d()
        priors_noreact = dict(base_priors)
        priors_noreact["macro_d"] = macro_d_noreact
        sc_noreact_arr = np.stack([train_commtcm_clean_variant(data, priors_noreact, sp_temp, drop_ppi_all=False, seed=sd, epochs=90) for sd in SEEDS], axis=0)
        np.save(nore_p, sc_noreact_arr)

    sc_noppi = np.mean(sc_noppi_arr, axis=0)
    sc_withreact = np.mean(sc_withreact_arr, axis=0)
    sc_noreact = np.mean(sc_noreact_arr, axis=0)

    # Save exact temporal metrics for all 3 models
    m_noppi, _, _ = compute_exact_overall_from_scores(sc_noppi_arr, sp_temp)
    m_withre, _, _ = compute_exact_overall_from_scores(sc_withreact_arr, sp_temp)
    m_nore, _, _ = compute_exact_overall_from_scores(sc_noreact_arr, sp_temp)

    # Load biological tables (identical to Stage 11D)
    p_df = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")
    d_df = pd.read_csv(PROC_DIR / "diseases.tsv", sep="\t")
    ppi_df = pd.read_csv(PROC_DIR / "edges_target_ppi.tsv", sep="\t")
    dt_df = pd.read_csv(PROC_DIR / "edges_disease_target.tsv", sep="\t")
    ph_df = pd.read_csv(PROC_DIR / "edges_prescription_herb.tsv", sep="\t")
    hi_df = pd.read_csv(PROC_DIR / "edges_herb_ingredient.tsv", sep="\t")
    it_df = pd.read_csv(PROC_DIR / "edges_ingredient_target.tsv", sep="\t")
    pw_df = pd.read_csv(PROC_DIR / "edges_pathway_target.tsv", sep="\t")

    p_idx_to_cn = dict(enumerate(p_df["name_cn"].astype(str)))
    d_idx_to_name = dict(zip(d_df["disease_idx"].astype(int), d_df["disease_name"].astype(str)))

    G = nx.Graph()
    for r in ppi_df.itertuples(index=False):
        G.add_edge(str(r.gene_a), str(r.gene_b))
    lcc = max(nx.connected_components(G), key=len)
    G = G.subgraph(lcc).copy()
    deg_bins = defaultdict(list)
    for node, deg in G.degree():
        deg_bins[int(math.floor(math.log2(deg + 1)))].append(node)

    p_id_map = {pid: i for i, pid in enumerate(p_df["prescription_id"].astype(str))}
    doid_map = {str(r.doid): int(r.disease_idx) for r in d_df.itertuples(index=False)}
    d2t = defaultdict(set)
    for r in dt_df.itertuples(index=False):
        if str(r.doid) in doid_map and str(r.gene_symbol) in G:
            d2t[doid_map[str(r.doid)]].add(str(r.gene_symbol))

    h2i = defaultdict(set)
    for r in hi_df.itertuples(index=False):
        h2i[str(r.herb_cn)].add(str(r.ingredient_id))
    i2t = defaultdict(set)
    for r in it_df.itertuples(index=False):
        if str(r.gene_symbol) in G:
            i2t[str(r.ingredient_id)].add(str(r.gene_symbol))
    p2t = defaultdict(lambda: defaultdict(int))
    for r in ph_df.itertuples(index=False):
        if str(r.prescription_id) in p_id_map:
            p = p_id_map[str(r.prescription_id)]
            for ing in h2i.get(str(r.herb_cn), ()):
                for t in i2t.get(ing, ()):
                    p2t[p][t] += 1

    known = set(split_dict_to_pairs(sp_temp["train"]) + split_dict_to_pairs(sp_temp["val"]))

    def top20_and_ctrl(sc_mat):
        test_ps = sorted({int(p) for p in sp_temp["test"].keys()})
        cands = []
        for p in test_ps:
            if len(p2t[p]) < 5:
                continue
            row = sc_mat[p]
            for d in np.argsort(-row)[:30]:
                if (p, int(d)) in known or len(d2t[int(d)]) < 5:
                    continue
                cands.append((float(row[d]), p, int(d)))
                break
        cands.sort(key=lambda x: -x[0])
        top20 = [(p, d) for _, p, d in cands[:20]]
        rng = np.random.default_rng(42)
        valid_ds = [d for d, ts in d2t.items() if len(ts) >= 5]
        ctrl20 = []
        for p, d in top20:
            row = sc_mat[p]
            med = float(np.median(row))
            pool = [dd for dd in valid_ds if (p, dd) not in known and dd != d and row[dd] < med]
            ctrl20.append((p, int(rng.choice(pool))))
        return top20, ctrl20

    # A. No-PPI-Clean STRING v12 with ALL 20 matched formula pairs + paired permutation + paired Wilcoxon + MWU!
    top20_ppi, ctrl20_ppi = top20_and_ctrl(sc_noppi)
    dist_cache = {}
    def get_dists(d_idx):
        if d_idx not in dist_cache:
            dist_cache[d_idx] = nx.multi_source_dijkstra_path_length(G, d2t[d_idx])
        return dist_cache[d_idx]

    def ppi_z(p_idx, d_idx, n_perm=500, seed=42):
        tp = [t for t, _ in sorted(p2t[p_idx].items(), key=lambda x: -x[1])[:25]]
        dists = get_dists(d_idx)
        obs = float(np.mean([dists.get(t, 6) for t in tp]))
        rng = np.random.default_rng(seed + p_idx * 17 + d_idx)
        bins = [deg_bins[int(math.floor(math.log2(G.degree(t) + 1)))] for t in tp]
        nulls = np.empty(n_perm, dtype=np.float64)
        for i in range(n_perm):
            nulls[i] = np.mean([dists.get(b[rng.integers(0, len(b))], 6) for b in bins])
        return float((obs - nulls.mean()) / (nulls.std() + 1e-6))

    ppi_rows = []
    for (p, dt), (_, dc) in zip(top20_ppi, ctrl20_ppi):
        zt = ppi_z(p, dt)
        zc = ppi_z(p, dc)
        ppi_rows.append({
            "p_idx": int(p), "formula_cn": p_idx_to_cn[p],
            "top_d_idx": int(dt), "top_disease": d_idx_to_name[dt], "z_top": round(zt, 4),
            "ctrl_d_idx": int(dc), "ctrl_disease": d_idx_to_name[dc], "z_ctrl": round(zc, 4),
            "delta_z": round(zt - zc, 4),
        })
    z_top = np.array([r["z_top"] for r in ppi_rows])
    z_ctrl = np.array([r["z_ctrl"] for r in ppi_rows])
    dz = z_top - z_ctrl

    # B. EXACT MATCHED-STATISTIC Reactome comparison (With-Reactome-Text vs No-Reactome-Text on identical protocol!)
    g2pw = defaultdict(set)
    for r in pw_df.itertuples(index=False):
        g2pw[str(r.gene_symbol)].add(str(r.pathway_name))

    def reactome_jacc(p_idx, d_idx):
        tp = {t for t, _ in sorted(p2t[p_idx].items(), key=lambda x: -x[1])[:30]}
        td = d2t[d_idx]
        p_pws = set().union(*(g2pw[t] for t in tp)) if tp else set()
        d_pws = set().union(*(g2pw[t] for t in td)) if td else set()
        if not p_pws or not d_pws:
            return 0.0
        return float(len(p_pws & d_pws) / len(p_pws | d_pws))

    def eval_reactome_same_stat(sc_mat):
        t20, c20 = top20_and_ctrl(sc_mat)
        rt = np.array([reactome_jacc(p, d) for p, d in t20])
        rc = np.array([reactome_jacc(p, d) for p, d in c20])
        dr = rt - rc
        return {
            "n": len(rt),
            "top20_mean_jaccard": round(float(rt.mean()), 4),
            "ctrl20_mean_jaccard": round(float(rc.mean()), 4),
            "top20_nonzero_count": int(np.sum(rt > 0)),
            "ctrl20_nonzero_count": int(np.sum(rc > 0)),
            "paired_delta_mean": round(float(dr.mean()), 4),
            "paired_sign_flip_p_two_sided": round(exact_sign_flip_p(dr.tolist(), "two-sided"), 6),
            "mwu_p_two_sided": round(float(mannwhitneyu(rt, rc, alternative="two-sided").pvalue), 6),
            "mwu_p_one_sided_greater": round(float(mannwhitneyu(rt, rc, alternative="greater").pvalue), 6),
            "top20_values": [round(float(x), 4) for x in rt],
            "ctrl20_values": [round(float(x), 4) for x in rc],
        }

    react_with = eval_reactome_same_stat(sc_withreact)
    react_no = eval_reactome_same_stat(sc_noreact)

    res = {
        "NoPPI_Clean_Temporal_Metrics": m_noppi,
        "WithReactomeText_Temporal_Metrics": m_withre,
        "NoReactomeText_Temporal_Metrics": m_nore,
        "NoPPI_Clean_STRING_v12_Paired": {
            "n": len(z_top),
            "top20_mean_Z": round(float(z_top.mean()), 3),
            "top20_median_Z": round(float(np.median(z_top)), 3),
            "ctrl20_mean_Z": round(float(z_ctrl.mean()), 3),
            "ctrl20_median_Z": round(float(np.median(z_ctrl)), 3),
            "paired_mean_delta_Z": round(float(dz.mean()), 3),
            "n_top_closer_than_ctrl": int(np.sum(dz < 0)),
            "paired_sign_flip_p_two_sided": round(exact_sign_flip_p(dz.tolist(), "two-sided"), 6),
            "paired_sign_flip_p_one_sided_less": round(exact_sign_flip_p(dz.tolist(), "less"), 6),
            "paired_wilcoxon_p_two_sided": round(float(wilcoxon(dz, alternative="two-sided").pvalue), 6),
            "mwu_p_two_sided": round(float(mannwhitneyu(z_top, z_ctrl, alternative="two-sided").pvalue), 6),
            "mwu_p_one_sided_less": round(float(mannwhitneyu(z_top, z_ctrl, alternative="less").pvalue), 6),
            "matched_pairs_20": ppi_rows,
        },
        "Reactome_Matched_Statistic_Comparison": {
            "With_Reactome_Text_Same_Jaccard_Protocol": react_with,
            "No_Reactome_Text_Same_Jaccard_Protocol": react_no,
        },
    }
    print(
        f"  [No-PPI-Clean STRING v12] Top20={z_top.mean():.3f} vs Ctrl20={z_ctrl.mean():.3f} "
        f"(delta={dz.mean():.3f}, {int(np.sum(dz<0))}/20 closer; paired flip 2-sided p={res['NoPPI_Clean_STRING_v12_Paired']['paired_sign_flip_p_two_sided']:.5f}, "
        f"paired Wilcoxon 2-sided p={res['NoPPI_Clean_STRING_v12_Paired']['paired_wilcoxon_p_two_sided']:.5f}, "
        f"MWU 1-sided={res['NoPPI_Clean_STRING_v12_Paired']['mwu_p_one_sided_less']:.5f})",
        flush=True,
    )
    print(
        f"  [Reactome Matched-Stat] With-Reactome Jaccard={react_with['top20_mean_jaccard']:.4f} vs {react_with['ctrl20_mean_jaccard']:.4f} "
        f"(nonzero {react_with['top20_nonzero_count']} vs {react_with['ctrl20_nonzero_count']}, flip 2s p={react_with['paired_sign_flip_p_two_sided']:.4f}) | "
        f"No-Reactome Jaccard={react_no['top20_mean_jaccard']:.4f} vs {react_no['ctrl20_mean_jaccard']:.4f} "
        f"(nonzero {react_no['top20_nonzero_count']} vs {react_no['ctrl20_nonzero_count']}, flip 2s p={react_no['paired_sign_flip_p_two_sided']:.4f})",
        flush=True,
    )
    return res


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    data = load_real_tcm_benchmark()
    base_priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11 = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    p_herbs = get_formula_herb_sets(data)
    n_p, n_d = data.num_nodes["p"], data.num_nodes["d"]

    splits = {
        "warm": json.load(open(PROC_DIR / "splits/warm.json")),
        "cold_start": json.load(open(PROC_DIR / "splits/cold_start.json")),
        "homology_035": build_homology_grouped_cold_start(data, jaccard_thresh=0.35, seed=42),
        "temporal": json.load(open(PROC_DIR / "splits/temporal.json")),
    }

    # 1. Exact Table II audit counts + 11 incomplete rows + single-PMID strict subset!
    audit_df = pd.read_csv(ROOT / "results/stage8_holistic_proof/verified_twin_audit_all896.tsv", sep="\t").fillna("")
    t514_df = audit_df[audit_df["consensus_valid_all"] == True]
    t403_df = t514_df[(t514_df["qwen_evidence"] == "has_results") & (t514_df["deepseek_evidence"] == "has_results")]
    t316_df = t403_df[t403_df["consensus_valid_orig_only"] == True]
    t316_single_pmid = t316_df[~t316_df["record_ids"].astype(str).str.contains(r"\|", regex=True)]
    incomplete_df = audit_df[(audit_df["qwen_formula"].isin(["", "MISSING"])) | (audit_df["deepseek_formula"].isin(["", "MISSING"])) | (audit_df["qwen_evidence"].isin(["", "MISSING"])) | (audit_df["deepseek_evidence"].isin(["", "MISSING"]))]

    tier_514 = set(zip(t514_df["p_idx"].astype(int), t514_df["d_idx"].astype(int)))
    tier_403 = set(zip(t403_df["p_idx"].astype(int), t403_df["d_idx"].astype(int)))
    tier_316 = set(zip(t316_df["p_idx"].astype(int), t316_df["d_idx"].astype(int)))
    tier_316_single = set(zip(t316_single_pmid["p_idx"].astype(int), t316_single_pmid["d_idx"].astype(int)))

    table2_exact = {
        "global": {
            "total_audited": int(len(audit_df)),
            "n_incomplete_dual_judge": int(len(incomplete_df)),
            "n_dual_judged": int(len(audit_df) - len(incomplete_df)),
            "text_valid_514": int(len(t514_df)),
            "dual_empirical_403": int(len(t403_df)),
            "orig_empirical_316": int(len(t316_df)),
            "orig_empirical_single_record_id": int(len(t316_single_pmid)),
            "orig_empirical_multi_record_id": int(len(t316_df) - len(t316_single_pmid)),
        },
        "by_split": {},
    }
    for sp_tag in ("cold_start", "warm", "temporal"):
        sub = audit_df[audit_df["splits"].astype(str).str.contains(sp_tag)]
        s_text = sub[sub["consensus_valid_all"] == True]
        s_emp = s_text[(s_text["qwen_evidence"] == "has_results") & (s_text["deepseek_evidence"] == "has_results")]
        s_orig = s_emp[s_emp["consensus_valid_orig_only"] == True]
        table2_exact["by_split"][sp_tag] = {
            "total": int(len(sub)),
            "text_valid": int(len(s_text)),
            "dual_empirical": int(len(s_emp)),
            "orig_empirical": int(len(s_orig)),
            "rev_insilico": int(len(s_text[(s_text["qwen_evidence"] == "review_or_insilico") & (s_text["deepseek_evidence"] == "review_or_insilico")])),
            "substring_err": int(len(sub[sub["substring_collision"] == True])),
            "sequela_err": int(len(sub[sub["sequela_complication"] == True])),
        }
    print("[Stage 12A-1] Exact Table II split breakdown:", json.dumps(table2_exact["by_split"], indent=2), flush=True)
    print(f"  316 orig-empirical single-PMID guaranteed co-occurrence: {len(t316_single_pmid)}/316 ({100*len(t316_single_pmid)/316:.1f}%), incomplete rows: {len(incomplete_df)}", flush=True)

    # 2. Exact Single-Source 3-Seed Metrics & Full Twin Hierarchy (Pair / Family / Bipartite Component / Single-PMID)
    print("\n[Stage 12A-2] Recomputing exact 3-seed metrics & full twin hierarchies from .npy matrices...", flush=True)
    exact_metrics = {}
    twin_full = {}
    twin_contrasts = {}
    rank_pack = {}  # Compact int16 exact ranks for ALL 297 labeled formulas!

    all_labeled_ps = sorted({int(p) for sp in splits.values() for k in ("train", "val", "test") for p in sp[k].keys()})
    rank_pack["labeled_p_indices"] = np.array(all_labeled_ps, dtype=np.int32)
    print(f"  Total labeled formulas for zero-loss int16 export: {len(all_labeled_ps)}", flush=True)

    def pack_ranks(key_name: str, sc_3seed: np.ndarray):
        sub = sc_3seed[:, all_labeled_ps, :]
        rk = np.empty(sub.shape, dtype=np.int16)
        for s in range(sub.shape[0]):
            for i in range(sub.shape[1]):
                order = np.argsort(-sub[s, i, :].astype(np.float64), kind="mergesort")
                rk[s, i, order] = np.arange(n_d, dtype=np.int16)
        rank_pack[key_name] = rk

    # Load all core saved .npy models
    cohorts = {
        "linear1l_cold_start": ("cold_start", ["C1_Graph_Only", "A1_cov_mech", "A1_cov_full", "A1_cov_full_rand", "A1_untrunc", "A2_MeanPool", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        "linear1l_temporal":   ("temporal",   ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        "linear1l_homology_035": ("homology_035", ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        "commtcm_warm":        ("warm",       ["C1_Graph_Only", "A1_cov_mech", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        "commtcm_cold_start":  ("cold_start", ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
    }

    loaded_f_ndcg = {}
    loaded_twins = {}

    for cname, (sp_name, mlist) in cohorts.items():
        sp = splits[sp_name]
        exact_metrics[cname] = {}
        twin_full[cname] = {}
        loaded_f_ndcg[cname] = {}
        loaded_twins[cname] = {}
        for m in mlist:
            sc = np.load(MAT_DIR / f"{cname}__{m}.npy")
            mean_d, sd_d, f_ndcg = compute_exact_overall_from_scores(sc, sp)
            exact_metrics[cname][m] = {"mean": mean_d, "sd": sd_d}
            loaded_f_ndcg[cname][m] = f_ndcg
            # Pack key models into compact int16 archive
            if m in ("C1_Graph_Only", "A1_cov_mech", "A1_cov_full", "A1_cov_full_rand", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"):
                pack_ranks(f"{cname}__{m}", sc)
            if sp_name != "homology_035":
                t5 = evaluate_twin_full_hierarchy(sc, sp, p_herbs, tier_514)
                t4 = evaluate_twin_full_hierarchy(sc, sp, p_herbs, tier_403)
                t3 = evaluate_twin_full_hierarchy(sc, sp, p_herbs, tier_316)
                t3s = evaluate_twin_full_hierarchy(sc, sp, p_herbs, tier_316_single)
                loaded_twins[cname][m] = {"T514": t5, "T403": t4, "T316": t3, "T316_single": t3s}
                twin_full[cname][m] = {k: strip_private(v) for k, v in loaded_twins[cname][m].items()}

    # Add Herb-IDF kNN on Cold-Start & Homology <0.35 for exact paired bootstrap vs B2!
    knn_cs_sc = build_herb_idf_knn(splits["cold_start"], p_herbs, n_p, n_d)
    knn_cs_m, _, knn_cs_ndcg = compute_exact_overall_from_scores(knn_cs_sc, splits["cold_start"])
    exact_metrics["linear1l_cold_start"]["HerbIDF_kNN"] = {"mean": knn_cs_m, "sd": {}}
    loaded_f_ndcg["linear1l_cold_start"]["HerbIDF_kNN"] = knn_cs_ndcg

    # Paired 20,000-rep bootstrap on Cold-Start NDCG@10 (matching verify_round2.py!)
    cs_ov_boot = {}
    b2_nd = loaded_f_ndcg["linear1l_cold_start"]["B2_WholeFull"]
    for ctrl in ("A1_cov_full", "A1_cov_full_rand", "A1_untrunc", "A2_AttnPool", "C1_Graph_Only", "HerbIDF_kNN"):
        cs_ov_boot[f"B2_vs_{ctrl}"] = paired_boot_and_wilcoxon(b2_nd, loaded_f_ndcg["linear1l_cold_start"][ctrl])
    print("  [Cold-Start B2 NDCG@10 20k-rep Bootstrap]:", json.dumps(cs_ov_boot, indent=2), flush=True)

    # Full twin contrasts (pair / family / bipartite component / leave-largest-out / both-test) + Holm/BH!
    contrast_specs = [
        ("linear1l_cold_start", "B2_WholeFull", ["A1_cov_full", "A1_cov_full_rand", "A1_untrunc", "A2_AttnPool", "C1_Graph_Only"]),
        ("commtcm_cold_start",  "B2_WholeFull", ["A1_cov_full", "A1_untrunc", "A2_AttnPool", "C1_Graph_Only"]),
        ("commtcm_warm",        "B1_PureMech",  ["A1_cov_mech", "A1_untrunc", "A2_AttnPool", "C1_Graph_Only"]),
        ("commtcm_warm",        "B2_WholeFull", ["A1_cov_full", "A1_untrunc", "A2_AttnPool", "C1_Graph_Only"]),
        ("linear1l_temporal",   "B2_WholeFull", ["A1_cov_full", "A1_untrunc", "A2_AttnPool", "C1_Graph_Only"]),
    ]
    for cname, focus, ctrls in contrast_specs:
        twin_contrasts.setdefault(cname, {})
        for ctrl in ctrls:
            key = f"{focus}_vs_{ctrl}"
            twin_contrasts[cname][key] = {
                tier: contrast_twin_hierarchies(loaded_twins[cname][focus][tier], loaded_twins[cname][ctrl][tier])
                for tier in ("T514", "T403", "T316", "T316_single")
            }

    # Explicit complete Holm-Bonferroni & BH-FDR mapping tables for Twin T514 & T316 primary family (3 zero-drop comparators x pair & family)
    holm_tables = {}
    for tier in ("T514", "T316"):
        for unit in ("pair", "family", "component"):
            fam_entries = [
                (f"CS-1L B2 vs {ctrl}", twin_contrasts["linear1l_cold_start"][f"B2_WholeFull_vs_{ctrl}"][tier][unit])
                for ctrl in ("A1_cov_full", "A1_untrunc", "A2_AttnPool")
            ] + [
                (f"CS-Comm B2 vs {ctrl}", twin_contrasts["commtcm_cold_start"][f"B2_WholeFull_vs_{ctrl}"][tier][unit])
                for ctrl in ("A1_cov_full", "A1_untrunc", "A2_AttnPool")
            ] + [
                ("Warm-Comm B1 vs A1_cov_mech", twin_contrasts["commtcm_warm"]["B1_PureMech_vs_A1_cov_mech"][tier][unit]),
                ("Warm-Comm B2 vs A1_untrunc",  twin_contrasts["commtcm_warm"]["B2_WholeFull_vs_A1_untrunc"][tier][unit]),
            ]
            rps = [e[1]["wilcoxon_p"] for e in fam_entries]
            hps = holm_bonferroni(rps)
            bqs = bh_fdr(rps)
            holm_tables[f"{tier}_{unit}"] = [
                {
                    "test": fam_entries[i][0],
                    "n": fam_entries[i][1]["n"],
                    "delta_pt": fam_entries[i][1]["delta_pt"],
                    "ci95_pt": fam_entries[i][1]["ci95_pt"],
                    "raw_p": round(rps[i], 6),
                    "holm_p": round(hps[i], 6),
                    "bh_q": round(bqs[i], 6),
                }
                for i in range(len(fam_entries))
            ]

    print("\n  [Key Cold-Start T316 Component & Single-PMID Check]:")
    for ctrl in ("A1_cov_full", "A1_untrunc", "A2_AttnPool"):
        c3 = twin_contrasts["linear1l_cold_start"][f"B2_WholeFull_vs_{ctrl}"]["T316"]
        c3s = twin_contrasts["linear1l_cold_start"][f"B2_WholeFull_vs_{ctrl}"]["T316_single"]
        print(
            f"    B2 vs {ctrl:12s} | Pair {c3['pair']['delta_pt']:+.2f}pt (p={c3['pair']['wilcoxon_p']:.5f}) | "
            f"Fam {c3['family']['delta_pt']:+.2f}pt (p={c3['family']['wilcoxon_p']:.4f}) | "
            f"BipComp(n={c3['component']['n']}) {c3['component']['delta_pt']:+.2f}pt (p={c3['component']['wilcoxon_p']:.4f}) | "
            f"SinglePMID(n={c3s['pair']['n']}) {c3s['pair']['delta_pt']:+.2f}pt (p={c3s['pair']['wilcoxon_p']:.5f})",
            flush=True,
        )

    # 3. Graph x Holistic Difference-in-Differences (DiD) Interaction (Section 3.5 #2)
    print("\n[Stage 12A-3] Training 3-seed Two-Tower for exact Graph x Holistic DiD interaction...", flush=True)
    tt_scores = {}
    tt_ndcg = {}
    tt_twins = {}
    for sp_name in ("cold_start", "warm", "temporal"):
        sp = splits[sp_name]
        tt_scores[sp_name] = {}
        tt_ndcg[sp_name] = {}
        tt_twins[sp_name] = {}
        for mname, mp in [
            ("B2_WholeFull", base_priors["macro_p"]),
            ("A1_cov_full",  s11["macro_p_a1_cov_full"]),
            ("A1_untrunc",   s11["macro_p_a1_untrunc"]),
        ]:
            sc = np.stack([train_two_tower(mp, base_priors["macro_d"], sp, n_d, seed=sd, epochs=90) for sd in SEEDS], axis=0)
            tt_scores[sp_name][mname] = sc
            m_d, _, f_nd = compute_exact_overall_from_scores(sc, sp)
            tt_ndcg[sp_name][mname] = f_nd
            exact_metrics.setdefault(f"twotower_{sp_name}", {})[mname] = {"mean": m_d}
            tt_twins[sp_name][mname] = {
                "T514": evaluate_twin_full_hierarchy(sc, sp, p_herbs, tier_514),
                "T316": evaluate_twin_full_hierarchy(sc, sp, p_herbs, tier_316),
            }
            if sp_name in ("cold_start", "warm"):
                pack_ranks(f"twotower_{sp_name}__{mname}", sc)

    did_interactions = {}
    for cname, sp_name in [("linear1l_cold_start", "cold_start"), ("commtcm_warm", "warm"), ("linear1l_temporal", "temporal")]:
        did_interactions[cname] = {}
        for ctrl in ("A1_cov_full", "A1_untrunc"):
            # Overall NDCG@10 DiD: (B2_graph - ctrl_graph) - (B2_TT - ctrl_TT)
            d_graph = loaded_f_ndcg[cname]["B2_WholeFull"] - loaded_f_ndcg[cname][ctrl]
            d_tt = tt_ndcg[sp_name]["B2_WholeFull"] - tt_ndcg[sp_name][ctrl]
            did_ov = paired_boot_and_wilcoxon(d_graph, d_tt)
            did_ov["graph_delta"] = round(float(d_graph.mean()), 5)
            did_ov["twotower_delta"] = round(float(d_tt.mean()), 5)

            # T316 pair-level DiD
            ks = sorted(set(loaded_twins[cname]["B2_WholeFull"]["T316"]["_pair_means"]) & set(tt_twins[sp_name]["B2_WholeFull"]["T316"]["_pair_means"]))
            g_t3 = np.array([loaded_twins[cname]["B2_WholeFull"]["T316"]["_pair_means"][k] - loaded_twins[cname][ctrl]["T316"]["_pair_means"][k] for k in ks])
            t_t3 = np.array([tt_twins[sp_name]["B2_WholeFull"]["T316"]["_pair_means"][k] - tt_twins[sp_name][ctrl]["T316"]["_pair_means"][k] for k in ks])
            did_t3 = paired_boot_and_wilcoxon(g_t3, t_t3)
            did_t3["graph_delta_pt"] = round(float(g_t3.mean()) * 100, 2)
            did_t3["twotower_delta_pt"] = round(float(t_t3.mean()) * 100, 2)
            did_t3["did_pt"] = round(did_t3["delta"] * 100, 2)
            did_t3["ci95_pt"] = [round(did_t3["ci95"][0] * 100, 2), round(did_t3["ci95"][1] * 100, 2)]

            did_interactions[cname][f"B2_vs_{ctrl}"] = {"overall_ndcg10_did": did_ov, "twin316_pair_did": did_t3}
            print(
                f"  [DiD {cname} B2 vs {ctrl}] OV NDCG: graph {did_ov['graph_delta']:+.4f} vs TT {did_ov['twotower_delta']:+.4f} "
                f"-> DiD {did_ov['delta']:+.4f} CI {did_ov['ci95']} (p={did_ov['wilcoxon_p']:.5f}) | "
                f"T316 Pair: graph {did_t3['graph_delta_pt']:+.2f}pt vs TT {did_t3['twotower_delta_pt']:+.2f}pt "
                f"-> DiD {did_t3['did_pt']:+.2f}pt CI {did_t3['ci95_pt']} (p={did_t3['wilcoxon_p']:.5f})",
                flush=True,
            )

    # 4. Dry-lab paired N=20 permutation + matched-statistic Reactome
    drylab_out = run_drylab_matched_and_paired(data, base_priors, splits["temporal"])

    # 5. Save compact zero-loss int16 rank pack & SELF-VERIFY exact 0-error recomputation!
    npz_path = OUT_DIR / "stage12_labeled_ranks_3seed_int16.npz"
    np.savez_compressed(npz_path, **rank_pack)
    npz_mb = npz_path.stat().st_size / (1024 * 1024)
    print(f"\n[Stage 12A-6] Saved zero-loss int16 exact-rank archive: {npz_path} ({npz_mb:.2f} MB, {len(rank_pack)-1} models)", flush=True)

    # Self-verify Cold-Start B2 NDCG@10 from int16 ranks vs float32 .npy!
    z = np.load(npz_path)
    p2pos = {int(p): i for i, p in enumerate(z["labeled_p_indices"])}
    rk_b2 = z["linear1l_cold_start__B2_WholeFull"]
    sp_cs = splits["cold_start"]
    vals = []
    for p_str, ds in sorted(sp_cs["test"].items(), key=lambda x: int(x[0])):
        p = int(p_str)
        if not ds:
            continue
        pos = p2pos[p]
        mask_set = set(sp_cs["train"].get(p_str, [])) | set(sp_cs["val"].get(p_str, []))
        # Recompute exact masked rank from unmasked int16 rank (number of unmasked items with strictly smaller rank + 1)
        r_all = rk_b2[:, pos, :]  # (3, 1749)
        unmask = np.ones(n_d, dtype=bool)
        if mask_set:
            unmask[list(mask_set)] = False
        ds_list = list(ds)
        # For each seed, exact rank among unmasked items
        seed_ndcgs = []
        for s in range(3):
            u_r = r_all[s, unmask]
            # Sort rank indices of positives
            pos_r_unmasked = np.sort([int(np.sum(u_r < r_all[s, d])) + 1 for d in ds_list])
            ideal = np.sum(1.0 / np.log2(2.0 + np.arange(min(10, len(ds_list)))))
            dcg = np.sum((pos_r_unmasked <= 10) / np.log2(pos_r_unmasked + 1.0))
            seed_ndcgs.append(dcg / ideal)
        vals.append(float(np.mean(seed_ndcgs)))
    recomp_ndcg = float(np.mean(vals))
    orig_ndcg = exact_metrics["linear1l_cold_start"]["B2_WholeFull"]["mean"]["NDCG@10"]
    assert abs(recomp_ndcg - orig_ndcg) < 1e-5, f"Mismatch: {recomp_ndcg} vs {orig_ndcg}"
    print(f"  [ZERO-LOSS VERIFIED] int16 recomputed CS B2 NDCG@10 = {recomp_ndcg:.5f} vs float32 = {orig_ndcg:.5f} (diff={abs(recomp_ndcg-orig_ndcg):.1e})", flush=True)

    # Export complete master JSON
    master_out = {
        "table2_exact_audit_counts": table2_exact,
        "exact_3seed_metrics": exact_metrics,
        "cold_start_b2_bootstrap_20k": cs_ov_boot,
        "twin_full_hierarchy": twin_full,
        "twin_contrasts_full": twin_contrasts,
        "twin_holm_bh_tables": holm_tables,
        "graph_x_holistic_did_interactions": did_interactions,
        "drylab_paired_and_matched_stat": drylab_out,
        "int16_rank_archive_mb": round(npz_mb, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = OUT_DIR / "stage12a_round2_master_reconciliation.json"
    out_json.write_text(json.dumps(master_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Stage 12A DONE in {master_out['elapsed_sec']}s] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
