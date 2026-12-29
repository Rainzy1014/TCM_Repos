"""
Stage 16 (v1.3 JBHI Revision): Cross-Architecture Representation Study & Zero-Confound Controls
================================================================================================
Portable, cached, 100% reproducible master experiment suite addressing all v1.2 review items:
  - Part 16A (Multi-Output Ridge Cross-Architecture Matrix):
      Fixed lambda=1.0, L2-normalized inputs, zero tuning, train-only, verified solve==SVD.
      Evaluates Herb-IDF, Graph P->H->I->T, A1-cov, A1-untrunc, A2-MeanPool, B2, B2-untrunc,
      B1-RawFreeText, and all 5 zero-confound mechanism controls (M1-M5) across:
        * Standard 5-Fold CV (297P, all 1,749 & pure 1,168-DOID NDCG/AUPRC/AUROC)
        * Strict Evidence-Source-Disjoint 5-Fold CV (297P)
        * Fresh Family-Grouped Repeated 5-Fold CV (Jaccard < 0.50 strict family isolation, 3 repeats)
        * Rebuilt Uncapped Temporal (228P/833p) stratified by train-seen (156P), train-unseen (72P),
          and train+val-unseen (64P) with exact between-stratum contrasts & CIs
        * Warm (184P), CS-All (74P/466p), CS-Strict (58P/164p), CS-SameID (54P/149p), CS-Human (14P/17p)
  - Part 16B (Matched Zero-Message-Passing Neural Control, NoID Ablation, Source-Disjoint SetTF,
              & Fresh Family-Grouped 5-Fold HGT + ZeroMP + Ridge):
      * ZeroMP-1L-Linear (exact FlexibleLinearHGT with num_layers=0: identical u_p/u_d, bio_proj,
        1-layer text adapter, d_bias, 0.6 BPR+0.4 BCE, 50/50 active-disease + uniform sampler, 90 ep, 3 seeds)
      * ZeroMP-1L-NoID & HGT-1L-NoID (u_p=0 for formulas) decomposing the Ridge-vs-HGT gap cleanly
      * Missing Source-Disjoint A2-SetTransformer (all 5 folds x 3 seeds)
      * Fresh Family-Grouped 5-Fold CV (Repeat 1, Jaccard < 0.50) across HGT, ZeroMP, Ridge, & kNN
  - Part 16C (5 Zero-Confound Mechanism Controls M1-M5 under BOTH HGT and Ridge):
      * Standard 5-Fold CV (297P) and Original CS (74P/466p & Strict 58P/164p)
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_real_tcm_benchmark
from eval_commhgt_v2 import compute_herb_idf_prior
from metrics import evaluate_full_universe
from models import RoleGuidedHGTLayer
from stage5a_benchmark_and_ablations import split_dict_to_pairs
from stage6_unified_master_eval import build_homology_grouped_cold_start, compute_herb_knn_scores
from stage7c_holistic_decomposition import FlexibleLinearHGT
from stage14b_5fold_cv_settransformer_and_uncapped_temp import (
    LinearHGTSetTransformer,
    build_bucketed_formula_herb_tensors,
    eval_per_formula_ndcg10_from_ranks,
    eval_summary_from_ranks,
    paired_boot_wilcoxon,
    scores_to_int16_ranks,
    set_seed,
    train_linear1l_mps,
    train_set_transformer_mps,
)
from train_benchmark import sample_bpr_bce_batch

PROC_DIR = ROOT / "data/processed"
R14_DIR = ROOT / "results/stage14_multi_reviewer_revision"
R15_DIR = ROOT / "results/stage15_v12_revision"
OUT_DIR = ROOT / "results/stage16_v13_revision"
CACHE_DIR = OUT_DIR / "stage16_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 100, 2024]


# ==============================================================================
# Matched Zero-Message-Passing & NoID Controls (Exact FlexibleLinearHGT Parity)
# ==============================================================================
class FlexibleLinearControlledHGT(nn.Module):
    """Exact FlexibleLinearHGT with clean toggles for message passing (num_layers=0 vs 2)
    and formula ID embeddings (use_p_id=True vs False)."""
    def __init__(
        self,
        num_nodes,
        edge_types,
        bio_dims,
        herb_idf_prior,
        macro_dim: int = 1024,
        dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.15,
        use_p_id: bool = True,
    ):
        super().__init__()
        self.node_types = list(num_nodes.keys())
        self.num_layers = num_layers
        self.use_p_id = use_p_id
        self.emb = nn.ModuleDict({nt: nn.Embedding(n, dim) for nt, n in num_nodes.items()})
        for e in self.emb.values():
            nn.init.xavier_uniform_(e.weight)
        self.bio_proj = nn.ModuleDict({nt: nn.Sequential(nn.Linear(bio_dims[nt], dim), nn.GELU()) for nt in self.node_types})
        self.macro_p_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(macro_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.macro_d_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(macro_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.register_buffer("herb_idf_prior", herb_idf_prior)
        self.layers = nn.ModuleList([
            RoleGuidedHGTLayer(self.node_types, edge_types, dim, num_heads=num_heads, use_role_bias=True, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.d_bias = nn.Embedding(num_nodes["d"], 1)
        nn.init.zeros_(self.d_bias.weight)
        self.scale = 1.0 / math.sqrt(dim)

    def encode(self, edge_index, bio_feats, macro_p, macro_d):
        x_dict = {}
        for nt in self.node_types:
            base = self.emb[nt].weight
            bf = self.bio_proj[nt](bio_feats[nt])
            if nt == "p":
                p_id = base if self.use_p_id else torch.zeros_like(base)
                x_dict[nt] = p_id + 0.35 * bf + 0.35 * self.macro_p_proj(macro_p)
            elif nt == "d":
                x_dict[nt] = base + 0.35 * bf + 0.35 * self.macro_d_proj(macro_d)
            else:
                x_dict[nt] = base + 0.35 * bf
        if self.num_layers > 0:
            ph_role = 0.5 * self.herb_idf_prior[edge_index[("h", "in_p", "p")][0]]
            for layer in self.layers:
                x_dict, _ = layer(x_dict, edge_index, ph_role_prior=ph_role, return_ph_attn=False)
        return x_dict["p"], x_dict["d"]

    def score_pairs(self, pv, dv, p_idx, d_idx):
        return (pv[p_idx] * dv[d_idx]).sum(dim=-1) * self.scale + self.d_bias(d_idx).squeeze(-1)

    @torch.no_grad()
    def full_score_matrix(self, edge_index, bio_feats, macro_p, macro_d):
        pv, dv = self.encode(edge_index, bio_feats, macro_p, macro_d)
        return (pv @ dv.T) * self.scale + self.d_bias.weight.T


def train_controlled_mps(
    data, ei_dev, bf_dev, herb_idf_dev, macro_p_dev, macro_d_dev,
    split: dict, seed: int, dev: torch.device,
    num_layers: int = 0, use_p_id: bool = True, epochs: int = 90,
) -> np.ndarray:
    set_seed(seed)
    n_d = data.num_nodes["d"]
    bio_dims = {nt: data.bio_feats[nt].size(1) for nt in data.num_nodes}
    train_pos, val_pos = defaultdict(set), defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    for p, d in split_dict_to_pairs(split["val"]):
        val_pos[p].add(d)

    model = FlexibleLinearControlledHGT(
        data.num_nodes, list(ei_dev.keys()), bio_dims, herb_idf_dev,
        macro_dim=macro_p_dev.size(1), dim=64, num_layers=num_layers, num_heads=4,
        dropout=0.15, use_p_id=use_p_id,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    neg_ratio = 8
    best_val, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        p_pos, d_pos, p_neg, d_neg = p_pos.to(dev), d_pos.to(dev), p_neg.to(dev), d_neg.to(dev)
        pv, dv = model.encode(ei_dev, bf_dev, macro_p_dev, macro_d_dev)
        pos_s = model.score_pairs(pv, dv, p_pos, d_pos)
        neg_s = model.score_pairs(pv, dv, p_neg, d_neg)
        bpr = -F.logsigmoid(pos_s.repeat_interleave(neg_ratio) - neg_s).mean()
        all_s = torch.cat([pos_s, neg_s], dim=0)
        all_y = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)], dim=0)
        loss = 0.6 * bpr + 0.4 * F.binary_cross_entropy_with_logits(all_s, all_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if ep % 15 == 0 or ep == epochs:
            model.eval()
            sc = model.full_score_matrix(ei_dev, bf_dev, macro_p_dev, macro_d_dev).detach().cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model.full_score_matrix(ei_dev, bf_dev, macro_p_dev, macro_d_dev).detach().cpu().numpy()


# ==============================================================================
# Exact Multi-Output Ridge (Fixed lambda=1.0, L2-norm, Solve == SVD Verified)
# ==============================================================================
def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_ridge_scores(X: np.ndarray, tr_ids: List[int], te_ids: List[int], Y_tr: np.ndarray, lam: float = 1.0) -> np.ndarray:
    a, b = X[tr_ids], X[te_ids]
    gram = a @ a.T
    pred = (b @ a.T) @ np.linalg.solve(gram + lam * np.eye(len(a)), Y_tr)
    # Cross-check with SVD on first call shape
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    check = ((b @ vt.T) * (s / (lam + s ** 2))) @ (u.T @ Y_tr)
    np.testing.assert_allclose(pred, check, rtol=1e-8, atol=1e-9)
    return pred


def eval_ridge_on_splits(
    X: np.ndarray, splits: List[dict], labeled_ps: List[int], p_to_row: Dict[int, int],
    doid_indices: np.ndarray | None = None, lam: float = 1.0,
) -> Tuple[np.ndarray, Dict[int, float], Dict[str, float]]:
    n_d = 1749
    oof_ranks = np.zeros((1, len(labeled_ps), n_d), dtype=np.int16)
    pf_ndcg: Dict[int, float] = {}
    pf_auroc: Dict[int, float] = {}
    pf_auprc: Dict[int, float] = {}
    pf_rec10: Dict[int, float] = {}
    doid_set = set(doid_indices.tolist()) if doid_indices is not None else None
    doid_map = {int(d): i for i, d in enumerate(doid_indices)} if doid_indices is not None else None

    for sp in splits:
        tr = [int(k) for k in sp["train"]]
        te = [int(k) for k in sp["test"] if sp["test"][k]]
        Y = np.zeros((len(tr), n_d), dtype=np.float64)
        for j, p in enumerate(tr):
            Y[j, sp["train"][str(p)]] = 1.0
        pred = fit_ridge_scores(X, tr, te, Y, lam=lam)
        for j, p in enumerate(te):
            truth = sorted(set(sp["test"][str(p)]))
            known = sorted((set(sp["train"].get(str(p), [])) | set(sp["val"].get(str(p), []))) - set(truth))
            sc_full = pred[j].copy()
            order_full = np.argsort(-sc_full, kind="stable")
            rk_full = np.empty_like(order_full, dtype=np.int16)
            rk_full[order_full] = np.arange(n_d, dtype=np.int16)
            oof_ranks[0, p_to_row[p], :] = rk_full

            # Eval on masked universe (all 1,749 or restricted 1,168 DOID)
            if doid_indices is not None:
                sc = sc_full[doid_indices].copy()
                known_sub = [doid_map[d] for d in known if d in doid_map]
                truth_sub = [doid_map[d] for d in truth if d in doid_map]
                sc[known_sub] = -np.inf
                n_cand = len(doid_indices) - len(known_sub)
                order = np.argsort(-sc, kind="stable")
                rk = np.empty_like(order)
                rk[order] = np.arange(len(doid_indices))
                pos_r = np.sort(rk[truth_sub])
            else:
                sc = sc_full.copy()
                sc[known] = -np.inf
                n_cand = n_d - len(known)
                order = np.argsort(-sc, kind="stable")
                rk = np.empty_like(order)
                rk[order] = np.arange(n_d)
                pos_r = np.sort(rk[truth])
            m = len(pos_r)
            ideal = float(np.sum(1.0 / np.log2(2.0 + np.arange(min(10, m)))))
            hits = pos_r[pos_r < 10]
            pf_ndcg[p] = float(np.sum(1.0 / np.log2(hits + 2.0))) / ideal if len(hits) else 0.0
            pf_rec10[p] = float(len(hits)) / m
            pf_auprc[p] = float(np.mean((1.0 + np.arange(m)) / (pos_r + 1.0)))
            pf_auroc[p] = 1.0 - float(np.mean(pos_r - np.arange(m))) / max(1, n_cand - m)

    summary = {
        "NDCG@10": round(float(np.mean(list(pf_ndcg.values()))), 6),
        "Recall@10": round(float(np.mean(list(pf_rec10.values()))), 6),
        "AUPRC": round(float(np.mean(list(pf_auprc.values()))), 6),
        "AUROC": round(float(np.mean(list(pf_auroc.values()))), 6),
        "n_formulas": len(pf_ndcg),
    }
    return oof_ranks, pf_ndcg, summary


def build_fresh_family_grouped_5folds(
    labeled_ps: List[int], all_labels: Dict[int, List[int]], p_herbs: Dict[int, Set[str]],
    jac_thr: float = 0.50, seed: int = 101,
) -> Tuple[List[dict], dict]:
    """Partition all 297 labeled formulas into 5 family-disjoint folds (no edge with
    Herb Jaccard >= jac_thr crosses train/val and test!)."""
    adj = defaultdict(set)
    for i in range(len(labeled_ps)):
        for j in range(i + 1, len(labeled_ps)):
            a, b = labeled_ps[i], labeled_ps[j]
            if len(p_herbs[a] & p_herbs[b]) / max(1, len(p_herbs[a] | p_herbs[b])) >= jac_thr:
                adj[a].add(b); adj[b].add(a)
    vis, comps = set(), []
    for u in labeled_ps:
        if u in vis:
            continue
        q = [u]; vis.add(u); c = []
        while q:
            x = q.pop(); c.append(x)
            for y in adj[x]:
                if y not in vis:
                    vis.add(y); q.append(y)
        comps.append(sorted(c))
    comps.sort(key=len, reverse=True)

    # Greedy balanced bin assignment with seeded shuffle of non-giant components
    rng = random.Random(seed)
    giant = comps[0]
    rest = comps[1:]
    rng.shuffle(rest)
    rest.sort(key=len, reverse=True)
    fold_bins: List[List[int]] = [list(giant), [], [], [], []]
    for c in rest:
        # place into smallest of bins 1..4 (so giant stays isolated in fold 0)
        tgt = min(range(1, 5), key=lambda k: len(fold_bins[k]))
        fold_bins[tgt].extend(c)

    # Build 5 splits where val is a deterministic ~15% family-disjoint subset of non-test bins
    folds = []
    max_cross_jac = 0.0
    for fi in range(5):
        test_set = set(fold_bins[fi])
        non_test_comps = [c for c in comps if c[0] not in test_set]
        rng_v = random.Random(seed * 10 + fi)
        rng_v.shuffle(non_test_comps)
        val_set = set()
        for c in non_test_comps:
            if len(val_set) + len(c) <= max(38, int(0.18 * (len(labeled_ps) - len(test_set)))):
                val_set.update(c)
        train_set = set(labeled_ps) - test_set - val_set
        assert train_set.isdisjoint(test_set) and val_set.isdisjoint(test_set) and train_set.isdisjoint(val_set)
        for p in test_set:
            for q in train_set | val_set:
                jac = len(p_herbs[p] & p_herbs[q]) / max(1, len(p_herbs[p] | p_herbs[q]))
                if jac > max_cross_jac:
                    max_cross_jac = jac
        folds.append({
            "fold": fi,
            "train": {str(p): all_labels[p] for p in sorted(train_set)},
            "val": {str(p): all_labels[p] for p in sorted(val_set)},
            "test": {str(p): all_labels[p] for p in sorted(test_set)},
        })
    assert max_cross_jac < jac_thr, f"Family leakage: max_cross_jac={max_cross_jac}"
    meta = {
        "seed": seed,
        "jac_thr": jac_thr,
        "n_components": len(comps),
        "giant_size": len(giant),
        "fold_sizes": [len(b) for b in fold_bins],
        "max_cross_jaccard": round(max_cross_jac, 4),
    }
    return folds, meta


def main():
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Stage 16 running on device: {dev} | ROOT={ROOT}", flush=True)

    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    data = load_real_tcm_benchmark()
    n_p, n_d = data.num_nodes["p"], data.num_nodes["d"]

    ei_dev = {k: v.to(dev) for k, v in data.edge_index_with_ppi.items()}
    bf_dev = {k: v.to(dev) for k, v in data.bio_feats.items()}
    herb_idf_dev = compute_herb_idf_prior(data).to(dev)
    buckets_dev = build_bucketed_formula_herb_tensors(data.edge_index_with_ppi, n_p, dev)

    priors_b2 = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    b2u_bundle = torch.load(PROC_DIR / "stage13_b2_untrunc_qwen4_max.pt", map_location="cpu", weights_only=False)
    s8_bundle = torch.load(PROC_DIR / "stage8_holistic_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11_bundle = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s16c_bundle = torch.load(PROC_DIR / "stage16c_clean_mechanism_qwen4_max.pt", map_location="cpu", weights_only=False)

    macro_d_dev = priors_b2["macro_d"].to(dev)
    emb_h_dev = s8_bundle["emb_h_single"].to(dev)

    # Feature matrices (L2-normalized float64) for Ridge
    anon = {r["node_idx"]: r for r in map(json.loads, (PROC_DIR / "anonymized_formulas_for_llm.jsonl").read_text().splitlines())}
    p_herbs = {i: {h["herb_cn"] for h in anon[i]["herbs"]} for i in range(n_p)}
    vocab = sorted({h for hs in p_herbs.values() for h in hs})
    v2i = {h: i for i, h in enumerate(vocab)}
    H_idf = np.zeros((n_p, len(vocab)), dtype=np.float64)
    for i, hs in p_herbs.items():
        for h in hs:
            H_idf[i, v2i[h]] = 1.0
    H_idf *= 1.0 + np.log((n_p + 1.0) / (1.0 + H_idf.sum(axis=0)))

    # Graph P->H->I->T molecular target matrix
    ei_ph = g["edge_index"][("h", "in_p", "p")].numpy()
    ei_hi = g["edge_index"][("h", "has_i", "i")].numpy()
    ei_it = g["edge_index"][("i", "targets", "t")].numpy()
    P_H = sparse.coo_matrix((np.ones(ei_ph.shape[1]), (ei_ph[1], ei_ph[0])), shape=(n_p, 494)).tocsr()
    H_I = sparse.coo_matrix((np.ones(ei_hi.shape[1]), (ei_hi[0], ei_hi[1])), shape=(494, 1756)).tocsr()
    I_T = sparse.coo_matrix((np.ones(ei_it.shape[1]), (ei_it[0], ei_it[1])), shape=(1756, 16186)).tocsr()
    P_T = np.log1p((P_H @ H_I @ I_T).toarray().astype(np.float64))

    ridge_feats = {
        "Herb_IDF": l2_norm_rows(H_idf),
        "Graph_PT": l2_norm_rows(P_T),
        "A1_cov_full": l2_norm_rows(s11_bundle["macro_p_a1_cov_full"].numpy()),
        "A1_untrunc": l2_norm_rows(s11_bundle["macro_p_a1_untrunc"].numpy()),
        "A2_MeanPool": l2_norm_rows(s8_bundle["macro_p_herb_pool_mean"].numpy()),
        "B2_WholeFull": l2_norm_rows(priors_b2["macro_p"].numpy()),
        "B2_untrunc": l2_norm_rows(b2u_bundle["macro_p"].numpy()),
        "B1_RawFreeText": l2_norm_rows(s8_bundle["macro_p_pure_mech"].numpy()),
        "M1_StrictPureMech": l2_norm_rows(s16c_bundle["M1_StrictPureMech_emb"].numpy()),
        "M2_PureRolePerm": l2_norm_rows(s16c_bundle["M2_PureRolePerm_emb"].numpy()),
        "M3_PurePairPerm": l2_norm_rows(s16c_bundle["M3_PurePairPerm_emb"].numpy()),
        "M4_StructOnly_NoMech": l2_norm_rows(s16c_bundle["M4_StructOnly_NoMech_emb"].numpy()),
        "M5_CrossFormulaMechSwap": l2_norm_rows(s16c_bundle["M5_CrossFormulaMechSwap_emb"].numpy()),
        "B2_plus_05Graph": np.hstack([l2_norm_rows(priors_b2["macro_p"].numpy()), 0.5 * l2_norm_rows(P_T)]),
        "B2_plus_05HerbIDF": np.hstack([l2_norm_rows(priors_b2["macro_p"].numpy()), 0.5 * l2_norm_rows(H_idf)]),
    }

    dis_rows = list(csv.DictReader(open(PROC_DIR / "diseases.tsv", encoding="utf-8-sig"), delimiter="\t"))
    doid_indices = np.array([int(r["disease_idx"]) for r in dis_rows if r["doid"].startswith("DOID:")], dtype=np.int64)

    std_folds = json.loads((R14_DIR / "cold_start_5fold_splits.json").read_text())
    sd_folds = json.loads((R15_DIR / "cold_start_5fold_source_disjoint_splits.json").read_text())
    temp_pub = json.loads((R14_DIR / "temporal_uncapped_pubyear_split.json").read_text())
    warm_sp = json.loads((PROC_DIR / "splits/warm.json").read_text())
    orig_cs = json.loads((PROC_DIR / "splits/cold_start.json").read_text())
    _h35_raw = build_homology_grouped_cold_start(data, jaccard_thresh=0.35)
    homol35_sp = {k: {str(p): sorted(v) for p, v in _h35_raw[k].items()} for k in ("train", "val", "test")}

    labeled_ps = sorted({int(p) for f in std_folds for p in f["test"]})
    p_to_row = {p: i for i, p in enumerate(labeled_ps)}
    all_labels = {int(p): v for f in std_folds for p, v in f["test"].items()}

    # Build 3 fresh family-grouped 5-fold splits (Jaccard < 0.50)
    fam_repeats = []
    for r_seed in [101, 202, 303]:
        ff, fmeta = build_fresh_family_grouped_5folds(labeled_ps, all_labels, p_herbs, jac_thr=0.50, seed=r_seed)
        fam_repeats.append((ff, fmeta))
    (OUT_DIR / "fresh_family_grouped_5fold_seed101.json").write_text(json.dumps(fam_repeats[0][0], indent=2), encoding="utf-8")
    print(f"Fresh family-grouped 5-fold (Jaccard < 0.50): {fam_repeats[0][1]}", flush=True)

    # ==========================================================================
    # PART 16A: Complete Multi-Output Ridge Matrix Across All Splits & Controls
    # ==========================================================================
    print("\n=== PART 16A: Multi-Output Ridge Cross-Architecture Matrix ===", flush=True)
    ridge_results = {"std_5f": {}, "doid1168_5f": {}, "sd_5f": {}, "fam_5f_3rep": {}, "temp_uncap": {}, "warm": {}, "orig_cs": {}, "homol35": {}}
    ridge_ranks_npz = {"labeled_p_indices": np.array(labeled_ps, dtype=np.int32)}

    # Load frozen HGT ranks for direct paired CIs vs Ridge
    z14_cv = np.load(R14_DIR / "stage14b_5fold_cv_297_ranks_int16.npz")
    z14_tm = np.load(R14_DIR / "stage14b_uncapped_temporal_ranks_int16.npz")
    z15a = np.load(R15_DIR / "stage15a_source_disjoint_5fold_ranks_int16.npz")
    z15w = np.load(R15_DIR / "stage15_warm_linear1l_b2_ranks_int16.npz")
    z12_path = ROOT / "results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    if not z12_path.exists():
        z12_path = ROOT / "submission_package/09_Code_Release_Clean/results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    z12 = np.load(z12_path)

    std_all_sp = {"train": {}, "val": {}, "test": {k: v for f in std_folds for k, v in f["test"].items()}}
    hgt_std_pf = eval_per_formula_ndcg10_from_ranks(z14_cv["oof_5fold__B2_WholeFull"], p_to_row, std_all_sp)
    knn_std_pf = eval_per_formula_ndcg10_from_ranks(z14_cv["oof_5fold__Herb_IDF_kNN"], p_to_row, std_all_sp)
    hgt_sd_pf = eval_per_formula_ndcg10_from_ranks(z15a["sd_oof_5fold__B2_WholeFull"], p_to_row, std_all_sp)
    knn_sd_pf = eval_per_formula_ndcg10_from_ranks(z15a["sd_oof_5fold__Herb_IDF_kNN"], p_to_row, std_all_sp)
    hgt_tm_pf = eval_per_formula_ndcg10_from_ranks(z14_tm["uncapped_pubyear__B2_WholeFull"], p_to_row, temp_pub)
    knn_tm_pf = eval_per_formula_ndcg10_from_ranks(z14_tm["uncapped_pubyear__Herb_IDF_kNN"], p_to_row, temp_pub)
    hgt_wm_pf = eval_per_formula_ndcg10_from_ranks(z15w["warm__1L_Linear_WholeFull_B2"], p_to_row, warm_sp)

    std_pf_map, sd_pf_map, tm_pf_map, wm_pf_map, cs_pf_map = {}, {}, {}, {}, {}
    for nm, X in ridge_feats.items():
        rk_std, pf_std, sm_std = eval_ridge_on_splits(X, std_folds, labeled_ps, p_to_row)
        _, _, sm_doid = eval_ridge_on_splits(X, std_folds, labeled_ps, p_to_row, doid_indices=doid_indices)
        rk_sd, pf_sd, sm_sd = eval_ridge_on_splits(X, sd_folds, labeled_ps, p_to_row)
        rk_tm, pf_tm, sm_tm = eval_ridge_on_splits(X, [temp_pub], labeled_ps, p_to_row)
        rk_wm, pf_wm, sm_wm = eval_ridge_on_splits(X, [warm_sp], labeled_ps, p_to_row)
        rk_cs, pf_cs, sm_cs = eval_ridge_on_splits(X, [orig_cs], labeled_ps, p_to_row)
        _, _, sm_h35 = eval_ridge_on_splits(X, [homol35_sp], labeled_ps, p_to_row)

        # Fresh family-grouped 3-repeat average
        rep_vals = []
        rep0_pf = None
        for ri, (ff, _) in enumerate(fam_repeats):
            rk_f, pf_f, sm_f = eval_ridge_on_splits(X, ff, labeled_ps, p_to_row)
            rep_vals.append(sm_f["NDCG@10"])
            if ri == 0:
                rep0_pf = pf_f
                if nm in ("B2_WholeFull", "A1_cov_full", "A1_untrunc", "Herb_IDF", "M1_StrictPureMech"):
                    ridge_ranks_npz[f"ridge_fam5f_s101__{nm}"] = rk_f

        std_pf_map[nm], sd_pf_map[nm], tm_pf_map[nm], wm_pf_map[nm], cs_pf_map[nm] = pf_std, pf_sd, pf_tm, pf_wm, pf_cs
        ridge_results["std_5f"][nm] = sm_std
        ridge_results["doid1168_5f"][nm] = sm_doid
        ridge_results["sd_5f"][nm] = sm_sd
        ridge_results["fam_5f_3rep"][nm] = {
            "mean_3rep": round(float(np.mean(rep_vals)), 6),
            "sd_3rep": round(float(np.std(rep_vals, ddof=1)), 6),
            "per_rep": [round(v, 5) for v in rep_vals],
        }
        ridge_results["temp_uncap"][nm] = sm_tm
        ridge_results["warm"][nm] = sm_wm
        ridge_results["orig_cs"][nm] = sm_cs
        ridge_results["homol35"][nm] = sm_h35

        if nm in ("B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "Herb_IDF", "M1_StrictPureMech", "M2_PureRolePerm", "M3_PurePairPerm", "M4_StructOnly_NoMech", "M5_CrossFormulaMechSwap"):
            ridge_ranks_npz[f"ridge_std5f__{nm}"] = rk_std
            ridge_ranks_npz[f"ridge_sd5f__{nm}"] = rk_sd
            ridge_ranks_npz[f"ridge_temp__{nm}"] = rk_tm
            ridge_ranks_npz[f"ridge_warm__{nm}"] = rk_wm
            ridge_ranks_npz[f"ridge_cs74__{nm}"] = rk_cs
        print(
            f"  Ridge({nm:24s}) | Std5F={sm_std['NDCG@10']:.4f} (DOID AUC={sm_doid['AUROC']:.4f}) | "
            f"SD5F={sm_sd['NDCG@10']:.4f} | Fam5F(3r)={np.mean(rep_vals):.4f} | Temp={sm_tm['NDCG@10']:.4f} | Warm={sm_wm['NDCG@10']:.4f}",
            flush=True,
        )

    # CS-466 strict original (58P/164p), same-ID (54/149), both-human (14/17) for Ridge
    df_466 = pd.read_csv(R14_DIR / "cs466_full_verbatim_audit.tsv", sep="\t")
    cs466_orig = {(int(r.p_idx), int(r.d_idx)) for r in df_466.itertuples(index=False) if bool(r.dual_orig_empirical)}
    cs466_same = {(int(r.p_idx), int(r.d_idx)) for r in df_466.itertuples(index=False) if bool(r.dual_orig_empirical) and str(r.qwen_supporting_id) == str(r.deepseek_supporting_id)}
    cs466_hum = {(int(r.p_idx), int(r.d_idx)) for r in df_466.itertuples(index=False) if bool(r.dual_orig_empirical) and r.qwen_evidence == "human_clinical" and r.deepseek_evidence == "human_clinical"}

    def eval_cs_sub_ridge(X, keep_set):
        sub_sp = {"train": orig_cs["train"], "val": orig_cs["val"],
                  "test": {k: [d for d in v if (int(k), d) in keep_set] for k, v in orig_cs["test"].items()}}
        sub_sp["test"] = {k: v for k, v in sub_sp["test"].items() if v}
        _, pf, sm = eval_ridge_on_splits(X, [sub_sp], labeled_ps, p_to_row)
        return pf, sm

    ridge_strict_summary = {}
    for sub_nm, kset in [("Strict164_58P", cs466_orig), ("SameID149_54P", cs466_same), ("BothHuman17_14P", cs466_hum)]:
        row = {}
        pfs = {}
        for nm in ["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "Herb_IDF", "M1_StrictPureMech", "M2_PureRolePerm", "M3_PurePairPerm", "M4_StructOnly_NoMech", "M5_CrossFormulaMechSwap"]:
            pfs[nm], sm = eval_cs_sub_ridge(ridge_feats[nm], kset)
            row[nm] = sm["NDCG@10"]
        row["B2_vs_A1cov"] = paired_boot_wilcoxon(pfs["B2_WholeFull"], pfs["A1_cov_full"])
        row["B2_vs_A1unt"] = paired_boot_wilcoxon(pfs["B2_WholeFull"], pfs["A1_untrunc"])
        row["B2_vs_M1"] = paired_boot_wilcoxon(pfs["B2_WholeFull"], pfs["M1_StrictPureMech"])
        ridge_strict_summary[sub_nm] = row
        print(f"  Ridge {sub_nm:15s}: B2={row['B2_WholeFull']:.4f} | A1c={row['A1_cov_full']:.4f} | A1u={row['A1_untrunc']:.4f} | M1={row['M1_StrictPureMech']:.4f} | M4_NoMech={row['M4_StructOnly_NoMech']:.4f}", flush=True)

    # Exact Temporal stratification (train-seen 156P, train-unseen 72P, train+val-unseen 64P) + between-stratum contrast!
    tr_tm_ps = {int(k) for k in temp_pub["train"]}
    va_tm_ps = {int(k) for k in temp_pub["val"]}
    te_tm_ps = sorted(int(k) for k in temp_pub["test"])
    strata_def = {
        "all_228": te_tm_ps,
        "train_seen_156": [p for p in te_tm_ps if p in tr_tm_ps],
        "train_unseen_72": [p for p in te_tm_ps if p not in tr_tm_ps],
        "neither_tr_val_64": [p for p in te_tm_ps if p not in tr_tm_ps and p not in va_tm_ps],
    }
    temp_strata = {}
    for snm, plist in strata_def.items():
        n_pairs = sum(len(temp_pub["test"][str(p)]) for p in plist)
        sub_hgt = {p: hgt_tm_pf[p] for p in plist}
        sub_knn = {p: knn_tm_pf[p] for p in plist}
        sub_rb2 = {p: tm_pf_map["B2_WholeFull"][p] for p in plist}
        sub_ra1 = {p: tm_pf_map["A1_cov_full"][p] for p in plist}
        temp_strata[snm] = {
            "n_formulas": len(plist), "n_pairs": n_pairs,
            "HGT_B2": round(float(np.mean(list(sub_hgt.values()))), 6),
            "Herb_IDF_kNN": round(float(np.mean(list(sub_knn.values()))), 6),
            "Ridge_B2": round(float(np.mean(list(sub_rb2.values()))), 6),
            "Ridge_A1cov": round(float(np.mean(list(sub_ra1.values()))), 6),
            "HGT_B2_vs_kNN": paired_boot_wilcoxon(sub_hgt, sub_knn),
            "Ridge_B2_vs_HGT_B2": paired_boot_wilcoxon(sub_rb2, sub_hgt),
            "Ridge_B2_vs_Ridge_A1cov": paired_boot_wilcoxon(sub_rb2, sub_ra1),
            "Ridge_B2_vs_kNN": paired_boot_wilcoxon(sub_rb2, sub_knn),
        }
        print(f"  Temp stratum {snm:18s} ({len(plist)}P/{n_pairs}p): HGT_B2={temp_strata[snm]['HGT_B2']:.4f} | kNN={temp_strata[snm]['Herb_IDF_kNN']:.4f} | Ridge_B2={temp_strata[snm]['Ridge_B2']:.4f} | Ridge_A1c={temp_strata[snm]['Ridge_A1cov']:.4f}", flush=True)

    # Recognition-stratified Ridge on Cold-Start 74P (Top-1 unrec 29 vs rec 45)
    s5b_p = ROOT / "results/stage5b_llm_leakage_audit.json"
    ridge_recog_strat = {}
    if s5b_p.exists():
        s5b = json.loads(s5b_p.read_text())
        r_top1 = {int(x["p_idx"]): bool(x["top1"]) for x in s5b["formula_recognition_test"]["per_formula_qwen4_max"]}
        cs_ps = sorted(int(k) for k in orig_cs["test"])
        for gnm, plist in [("Top1_Unrecognized_29", [p for p in cs_ps if not r_top1.get(p, False)]),
                           ("Top1_Recognized_45", [p for p in cs_ps if r_top1.get(p, False)])]:
            b2s = {p: cs_pf_map["B2_WholeFull"][p] for p in plist}
            a1s = {p: cs_pf_map["A1_cov_full"][p] for p in plist}
            a1us = {p: cs_pf_map["A1_untrunc"][p] for p in plist}
            m1s = {p: cs_pf_map["M1_StrictPureMech"][p] for p in plist}
            ridge_recog_strat[gnm] = {
                "n": len(plist),
                "B2": round(float(np.mean(list(b2s.values()))), 6),
                "A1_cov": round(float(np.mean(list(a1s.values()))), 6),
                "A1_untrunc": round(float(np.mean(list(a1us.values()))), 6),
                "M1_StrictPureMech": round(float(np.mean(list(m1s.values()))), 6),
                "B2_vs_A1cov": paired_boot_wilcoxon(b2s, a1s),
                "B2_vs_A1unt": paired_boot_wilcoxon(b2s, a1us),
                "M1_vs_A1cov": paired_boot_wilcoxon(m1s, a1s),
            }
            print(f"  Ridge Recog {gnm:22s}: B2={ridge_recog_strat[gnm]['B2']:.4f} | M1={ridge_recog_strat[gnm]['M1_StrictPureMech']:.4f} | A1c={ridge_recog_strat[gnm]['A1_cov']:.4f} | B2-A1c={ridge_recog_strat[gnm]['B2_vs_A1cov']['diff']:+.4f} p={ridge_recog_strat[gnm]['B2_vs_A1cov']['wilcoxon_p']:.3g}", flush=True)

    # Ridge paired contrasts on Standard 5F, Source-Disjoint 5F, & Warm 184P
    ridge_contrasts = {
        "warm_184": {
            "HGT_B2_vs_Ridge_B2": paired_boot_wilcoxon(hgt_wm_pf, wm_pf_map["B2_WholeFull"]),
        },
        "std_5f": {
            "RidgeB2_vs_HGTB2": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], hgt_std_pf),
            "RidgeB2_vs_kNN": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], knn_std_pf),
            "RidgeB2_vs_RidgeA1cov": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], std_pf_map["A1_cov_full"]),
            "RidgeB2_vs_RidgeA1unt": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], std_pf_map["A1_untrunc"]),
            "RidgeB2_vs_RidgeHerbIDF": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], std_pf_map["Herb_IDF"]),
            "RidgeB2_vs_M1_StrictPureMech": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], std_pf_map["M1_StrictPureMech"]),
            "RidgeM1_vs_RidgeA1cov": paired_boot_wilcoxon(std_pf_map["M1_StrictPureMech"], std_pf_map["A1_cov_full"]),
            "RidgeB2_vs_M2_PureRolePerm": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], std_pf_map["M2_PureRolePerm"]),
            "RidgeB2_vs_M3_PurePairPerm": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], std_pf_map["M3_PurePairPerm"]),
            "RidgeB2_vs_M4_StructOnly": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], std_pf_map["M4_StructOnly_NoMech"]),
            "RidgeB2_vs_M5_CrossSwap": paired_boot_wilcoxon(std_pf_map["B2_WholeFull"], std_pf_map["M5_CrossFormulaMechSwap"]),
        },
        "sd_5f": {
            "RidgeB2_vs_HGTB2": paired_boot_wilcoxon(sd_pf_map["B2_WholeFull"], hgt_sd_pf),
            "RidgeB2_vs_kNN": paired_boot_wilcoxon(sd_pf_map["B2_WholeFull"], knn_sd_pf),
            "RidgeB2_vs_RidgeA1cov": paired_boot_wilcoxon(sd_pf_map["B2_WholeFull"], sd_pf_map["A1_cov_full"]),
            "RidgeB2_vs_RidgeA1unt": paired_boot_wilcoxon(sd_pf_map["B2_WholeFull"], sd_pf_map["A1_untrunc"]),
            "RidgeB2_vs_M1_StrictPureMech": paired_boot_wilcoxon(sd_pf_map["B2_WholeFull"], sd_pf_map["M1_StrictPureMech"]),
            "RidgeB2_vs_M4_StructOnly": paired_boot_wilcoxon(sd_pf_map["B2_WholeFull"], sd_pf_map["M4_StructOnly_NoMech"]),
            "RidgeB2_vs_M5_CrossSwap": paired_boot_wilcoxon(sd_pf_map["B2_WholeFull"], sd_pf_map["M5_CrossFormulaMechSwap"]),
        },
    }
    np.savez_compressed(OUT_DIR / "stage16a_ridge_all_splits_ranks_int16.npz", **ridge_ranks_npz)

    # ==========================================================================
    # PART 16B: Matched ZeroMP-1L-Linear, NoID Ablation, SD SetTF, & Fresh Fam-5F HGT
    # ==========================================================================
    print("\n=== PART 16B: ZeroMP Control, NoID Ablation, SD SetTransformer, & Fresh Family-Grouped 5F ===", flush=True)
    b2_dev = priors_b2["macro_p"].to(dev)
    a1c_dev = s11_bundle["macro_p_a1_cov_full"].to(dev)

    # 1) Standard 5-Fold: ZeroMP_B2, ZeroMP_A1cov, ZeroMP_NoID_B2, HGT_NoID_B2
    zmp_models = [
        ("ZeroMP_B2", b2_dev, 0, True),
        ("ZeroMP_A1cov", a1c_dev, 0, True),
        ("ZeroMP_NoID_B2", b2_dev, 0, False),
        ("HGT_NoID_B2", b2_dev, 2, False),
    ]
    zmp_oof_ranks = {nm: np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16) for nm, *_ in zmp_models}
    zmp_oof_pf = {nm: {} for nm, *_ in zmp_models}
    for fi, fold in enumerate(std_folds):
        cpath = CACHE_DIR / f"zmp_std5f_fold{fi}.npz"
        if cpath.exists():
            z = np.load(cpath)
            r_dict = {nm: z[nm] for nm, *_ in zmp_models}
        else:
            t_f = time.time()
            r_dict = {}
            for nm, emb_dev, nl, uid in zmp_models:
                scs = [train_controlled_mps(data, ei_dev, bf_dev, herb_idf_dev, emb_dev, macro_d_dev, fold, sd, dev, num_layers=nl, use_p_id=uid) for sd in SEEDS]
                r_dict[nm] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0)
            np.savez_compressed(cpath, **r_dict)
            print(f"  [TRAINED] zmp_std5f_fold{fi} in {time.time()-t_f:.1f}s", flush=True)
        for nm, *_ in zmp_models:
            pf = eval_per_formula_ndcg10_from_ranks(r_dict[nm], p_to_row, fold)
            for p, v in pf.items():
                zmp_oof_pf[nm][p] = v
                zmp_oof_ranks[nm][:, p_to_row[p], :] = r_dict[nm][:, p_to_row[p], :]

    zmp_summary = {}
    for nm, *_ in zmp_models:
        sm = eval_summary_from_ranks(zmp_oof_ranks[nm], p_to_row, std_all_sp)
        zmp_summary[nm] = sm
        print(f"  [Std 5F 297P] {nm:16s}: NDCG@10={sm['NDCG@10']:.4f} | AUPRC={sm['AUPRC']:.4f} | AUROC={sm['AUROC']:.4f}", flush=True)
    zmp_summary["HGT_B2_vs_ZeroMP_B2"] = paired_boot_wilcoxon(hgt_std_pf, zmp_oof_pf["ZeroMP_B2"])
    zmp_summary["ZeroMP_B2_vs_ZeroMP_A1cov"] = paired_boot_wilcoxon(zmp_oof_pf["ZeroMP_B2"], zmp_oof_pf["ZeroMP_A1cov"])
    zmp_summary["ZeroMP_NoID_vs_ZeroMP_B2"] = paired_boot_wilcoxon(zmp_oof_pf["ZeroMP_NoID_B2"], zmp_oof_pf["ZeroMP_B2"])
    zmp_summary["HGT_NoID_vs_HGT_B2"] = paired_boot_wilcoxon(zmp_oof_pf["HGT_NoID_B2"], hgt_std_pf)

    # Also ZeroMP_B2 on Warm (184P) to test whether graph helps on Warm!
    cpath_zw = CACHE_DIR / "zmp_warm.npz"
    if cpath_zw.exists():
        zw_rk = np.load(cpath_zw)["ZeroMP_B2"]
    else:
        scs = [train_controlled_mps(data, ei_dev, bf_dev, herb_idf_dev, b2_dev, macro_d_dev, warm_sp, sd, dev, num_layers=0, use_p_id=True) for sd in SEEDS]
        zw_rk = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0)
        np.savez_compressed(cpath_zw, ZeroMP_B2=zw_rk)
    zmp_warm_sm = eval_summary_from_ranks(zw_rk, p_to_row, warm_sp)
    zmp_wm_pf = eval_per_formula_ndcg10_from_ranks(zw_rk, p_to_row, warm_sp)
    warm_hgt_vs_zmp = paired_boot_wilcoxon(hgt_wm_pf, zmp_wm_pf)
    warm_zmp_vs_ridge = paired_boot_wilcoxon(zmp_wm_pf, wm_pf_map["B2_WholeFull"])
    print(f"  [Warm 184P] ZeroMP_B2={zmp_warm_sm['NDCG@10']:.4f} (AUC={zmp_warm_sm['AUROC']:.4f}) vs HGT_B2=0.2925 (diff={warm_hgt_vs_zmp['diff']:+.4f}, p={warm_hgt_vs_zmp['wilcoxon_p']:.3g}) vs Ridge_B2={ridge_results['warm']['B2_WholeFull']['NDCG@10']:.4f}", flush=True)

    # 2) Missing Source-Disjoint A2_SetTransformer (5 folds x 3 seeds)
    sd_stf_oof = np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16)
    sd_stf_pf = {}
    for fi, sd_fold in enumerate(sd_folds):
        cpath = CACHE_DIR / f"sd5_settf_fold{fi}.npz"
        if cpath.exists():
            rk = np.load(cpath)["A2_SetTransformer"]
        else:
            t_f = time.time()
            scs = [train_set_transformer_mps(data, ei_dev, bf_dev, herb_idf_dev, emb_h_dev, buckets_dev, macro_d_dev, sd_fold, sd, dev) for sd in SEEDS]
            rk = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0)
            np.savez_compressed(cpath, A2_SetTransformer=rk)
            print(f"  [TRAINED] sd5_settf_fold{fi} in {time.time()-t_f:.1f}s", flush=True)
        pf = eval_per_formula_ndcg10_from_ranks(rk, p_to_row, sd_fold)
        for p, v in pf.items():
            sd_stf_pf[p] = v
            sd_stf_oof[:, p_to_row[p], :] = rk[:, p_to_row[p], :]
    sd_stf_sm = eval_summary_from_ranks(sd_stf_oof, p_to_row, std_all_sp)
    sd_b2_vs_stf = paired_boot_wilcoxon(hgt_sd_pf, sd_stf_pf)
    print(f"  [Source-Disjoint 5F] A2_SetTransformer={sd_stf_sm['NDCG@10']:.4f} (AUC={sd_stf_sm['AUROC']:.4f}) | B2 vs SetTF: {sd_b2_vs_stf['diff']:+.4f} CI={sd_b2_vs_stf['ci95']} p={sd_b2_vs_stf['wilcoxon_p']:.2e}", flush=True)

    # 3) Fresh Family-Grouped 5-Fold CV (Repeat 1, seed=101, Jaccard < 0.50) across HGT, ZeroMP, kNN, & Ridge!
    fam_folds0, fam_meta0 = fam_repeats[0]
    fam_models = ["HGT_B2", "HGT_A1cov", "ZeroMP_B2", "Herb_IDF_kNN"]
    fam_oof_ranks = {m: np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16) for m in fam_models}
    fam_oof_pf = {m: {} for m in fam_models}
    for fi, ffold in enumerate(fam_folds0):
        cpath = CACHE_DIR / f"fam5f_s101_fold{fi}.npz"
        if cpath.exists():
            z = np.load(cpath)
            r_dict = {m: z[m] for m in fam_models}
        else:
            t_f = time.time()
            r_dict = {}
            scs_b2 = [train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, b2_dev, macro_d_dev, ffold, sd, dev) for sd in SEEDS]
            r_dict["HGT_B2"] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs_b2], axis=0)
            scs_a1 = [train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, a1c_dev, macro_d_dev, ffold, sd, dev) for sd in SEEDS]
            r_dict["HGT_A1cov"] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs_a1], axis=0)
            scs_zm = [train_controlled_mps(data, ei_dev, bf_dev, herb_idf_dev, b2_dev, macro_d_dev, ffold, sd, dev, num_layers=0, use_p_id=True) for sd in SEEDS]
            r_dict["ZeroMP_B2"] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs_zm], axis=0)
            sc_knn = compute_herb_knn_scores(data, ffold, mode="idf_cosine")
            r_knn = scores_to_int16_ranks(sc_knn, labeled_ps)
            r_dict["Herb_IDF_kNN"] = np.stack([r_knn, r_knn, r_knn], axis=0)
            np.savez_compressed(cpath, **r_dict)
            print(f"  [TRAINED] fam5f_s101_fold{fi} in {time.time()-t_f:.1f}s", flush=True)
        for m in fam_models:
            pf = eval_per_formula_ndcg10_from_ranks(r_dict[m], p_to_row, ffold)
            for p, v in pf.items():
                fam_oof_pf[m][p] = v
                fam_oof_ranks[m][:, p_to_row[p], :] = r_dict[m][:, p_to_row[p], :]

    # Add Ridge repeat 0 on exact same fresh family-grouped 5-fold splits
    _, r_fam_b2_pf, r_fam_b2_sm = eval_ridge_on_splits(ridge_feats["B2_WholeFull"], fam_folds0, labeled_ps, p_to_row)
    _, r_fam_a1_pf, r_fam_a1_sm = eval_ridge_on_splits(ridge_feats["A1_cov_full"], fam_folds0, labeled_ps, p_to_row)
    _, r_fam_a1u_pf, r_fam_a1u_sm = eval_ridge_on_splits(ridge_feats["A1_untrunc"], fam_folds0, labeled_ps, p_to_row)
    fam_summary = {
        "meta": fam_meta0,
        "HGT_B2": eval_summary_from_ranks(fam_oof_ranks["HGT_B2"], p_to_row, std_all_sp),
        "HGT_A1cov": eval_summary_from_ranks(fam_oof_ranks["HGT_A1cov"], p_to_row, std_all_sp),
        "ZeroMP_B2": eval_summary_from_ranks(fam_oof_ranks["ZeroMP_B2"], p_to_row, std_all_sp),
        "Herb_IDF_kNN": eval_summary_from_ranks(fam_oof_ranks["Herb_IDF_kNN"], p_to_row, std_all_sp),
        "Ridge_B2": r_fam_b2_sm,
        "Ridge_A1cov": r_fam_a1_sm,
        "Ridge_A1untrunc": r_fam_a1u_sm,
        "contrasts": {
            "HGT_B2_vs_HGT_A1cov": paired_boot_wilcoxon(fam_oof_pf["HGT_B2"], fam_oof_pf["HGT_A1cov"]),
            "Ridge_B2_vs_Ridge_A1cov": paired_boot_wilcoxon(r_fam_b2_pf, r_fam_a1_pf),
            "Ridge_B2_vs_HGT_B2": paired_boot_wilcoxon(r_fam_b2_pf, fam_oof_pf["HGT_B2"]),
            "Ridge_B2_vs_kNN": paired_boot_wilcoxon(r_fam_b2_pf, fam_oof_pf["Herb_IDF_kNN"]),
            "HGT_B2_vs_ZeroMP_B2": paired_boot_wilcoxon(fam_oof_pf["HGT_B2"], fam_oof_pf["ZeroMP_B2"]),
        },
    }
    print(
        f"  [Fresh Fam-5F <0.50] HGT_B2={fam_summary['HGT_B2']['NDCG@10']:.4f} | HGT_A1c={fam_summary['HGT_A1cov']['NDCG@10']:.4f} | "
        f"ZeroMP={fam_summary['ZeroMP_B2']['NDCG@10']:.4f} | kNN={fam_summary['Herb_IDF_kNN']['NDCG@10']:.4f} | "
        f"Ridge_B2={r_fam_b2_sm['NDCG@10']:.4f} | Ridge_A1c={r_fam_a1_sm['NDCG@10']:.4f}",
        flush=True,
    )

    np.savez_compressed(
        OUT_DIR / "stage16b_zeromp_sdsettf_fam5f_ranks_int16.npz",
        labeled_p_indices=np.array(labeled_ps, dtype=np.int32),
        sd_oof_5fold__A2_SetTransformer=sd_stf_oof,
        warm__ZeroMP_B2=zw_rk,
        **{f"std5f__{nm}": zmp_oof_ranks[nm] for nm, *_ in zmp_models},
        **{f"fam5f_s101__{m}": fam_oof_ranks[m] for m in fam_models},
    )

    # ==========================================================================
    # PART 16C: Zero-Confound Mechanism Controls (M1-M5) under 1L-Linear HGT
    # ==========================================================================
    print("\n=== PART 16C: 5 Zero-Confound Mechanism Controls under 1L-Linear HGT (5-Fold 297P) ===", flush=True)
    m_keys = ["M1_StrictPureMech", "M2_PureRolePerm", "M3_PurePairPerm", "M4_StructOnly_NoMech", "M5_CrossFormulaMechSwap"]
    m_devs = {k: s16c_bundle[f"{k}_emb"].to(dev) for k in m_keys}
    hgt_m_oof = {k: np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16) for k in m_keys}
    hgt_m_pf = {k: {} for k in m_keys}
    for fi, fold in enumerate(std_folds):
        cpath = CACHE_DIR / f"hgt_clean_mech_fold{fi}.npz"
        if cpath.exists():
            z = np.load(cpath)
            r_dict = {k: z[k] for k in m_keys}
        else:
            t_f = time.time()
            r_dict = {}
            for k in m_keys:
                scs = [train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, m_devs[k], macro_d_dev, fold, sd, dev) for sd in SEEDS]
                r_dict[k] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0)
            np.savez_compressed(cpath, **r_dict)
            print(f"  [TRAINED] hgt_clean_mech_fold{fi} in {time.time()-t_f:.1f}s", flush=True)
        for k in m_keys:
            pf = eval_per_formula_ndcg10_from_ranks(r_dict[k], p_to_row, fold)
            for p, v in pf.items():
                hgt_m_pf[k][p] = v
                hgt_m_oof[k][:, p_to_row[p], :] = r_dict[k][:, p_to_row[p], :]

    a1c_std_pf = eval_per_formula_ndcg10_from_ranks(z14_cv["oof_5fold__A1_cov_full"], p_to_row, std_all_sp)
    hgt_mech_summary = {"meta": s16c_bundle["meta"]}
    for k in m_keys:
        sm = eval_summary_from_ranks(hgt_m_oof[k], p_to_row, std_all_sp)
        c_b2 = paired_boot_wilcoxon(hgt_std_pf, hgt_m_pf[k])
        c_a1 = paired_boot_wilcoxon(hgt_m_pf[k], a1c_std_pf)
        hgt_mech_summary[k] = {"metrics": sm, "B2_vs_M": c_b2, "M_vs_A1cov": c_a1}
        print(
            f"  HGT({k:24s}) = {sm['NDCG@10']:.4f} | B2-M={c_b2['diff']:+.4f} (p={c_b2['wilcoxon_p']:.2e}) | "
            f"M-A1cov={c_a1['diff']:+.4f} (p={c_a1['wilcoxon_p']:.2e})",
            flush=True,
        )

    np.savez_compressed(
        OUT_DIR / "stage16c_clean_mech_hgt_ranks_int16.npz",
        labeled_p_indices=np.array(labeled_ps, dtype=np.int32),
        **{f"std5f__{k}": hgt_m_oof[k] for k in m_keys},
    )

    master = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(dev),
        "part16a_ridge": {
            "results": ridge_results,
            "strict_cs_subsets": ridge_strict_summary,
            "recog_stratified_cs74": ridge_recog_strat,
            "temporal_stratified": temp_strata,
            "contrasts": ridge_contrasts,
        },
        "part16b_arch_and_fam": {
            "std5f_zeromp_and_noid": zmp_summary,
            "warm_zeromp_b2": {
                "metrics": zmp_warm_sm,
                "HGT_B2_vs_ZeroMP_B2": warm_hgt_vs_zmp,
                "ZeroMP_B2_vs_Ridge_B2": warm_zmp_vs_ridge,
            },
            "sd5f_settransformer": {"metrics": sd_stf_sm, "B2_vs_SetTF": sd_b2_vs_stf},
            "fresh_fam5f_seed101": fam_summary,
        },
        "part16c_clean_mech_hgt": hgt_mech_summary,
    }
    (OUT_DIR / "stage16_master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nStage 16 COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
