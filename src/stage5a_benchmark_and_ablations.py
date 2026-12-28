"""
Stage 5A (Exact-Recipe Fast Runner): Comprehensive P0 Reviewer Revision Benchmark & Audit Suite
Uses the EXACT training recipe of stage2_eval_llm_commhgt.py (0.6*BPR + 0.4*BCE + 0.02*InfoNCE
+ 0.02*MacroAlign, AdamW lr=3e-3, wd=2e-4, CosineAnnealingLR T_max=90, validation selection
NDCG@10 + 0.3*R@20 + 0.25*AUROC) for 100% consistency with main benchmark numbers!

Covers ALL Reviewer P0 evaluations across Warm, Cold-Start, Temporal (>=2023), and Cold-Disease:
  1. Open-World (1,749 DOID) + Closed-World (219 labeled D) + Degree-Matched Hard-Negative (1:20)
     reporting Recall@10, Recall@20, Precision@10, NDCG@10, MRR, AUPRC, AUROC.
  2. Paired Wilcoxon signed-rank tests + 95% Bootstrap CIs over test formulas.
  3. High-Confidence Evidence Tier Stratification: Clinical/RCT+NCT (n=302) vs In-Vivo/Obs (n=1,442).
  4. New Baselines & Cross-Family LLM:
       - Bag-of-Herbs (Additive Herb-Only -> tests multi-herb synergy)
       - Vanilla HGT (identical loss/LR recipe)
       - Same-Feature HGT + LLM Priors (No Community Anchors -> isolates architecture vs LLM)
       - Stage 1 CommHGT (No LLM)
       - CommTCM-LLM (qwen4-max) + Formula-ID-Zero Inference (u_p = 0)
       - CommTCM-LLM (DeepSeek-V3, cross-family LLM backbone!)
  5. Granular Leakage & Component Ablations:
       - Curated+Exp D-T Only (removes 24,260 integrated_high/text-mined D-T edges!)
       - No-STRING-PPI (removes 184,092 PPI edges; saves temporal_scores_no_ppi.npy for non-circular PPI!)
       - No-ID-Dropout (id_dropout = 0.0)
       - No-InfoNCE (lambda_micro = lambda_macro = 0)
  6. Cold-Disease Split (20% unseen diseases held out from supervision, with & without disease-bias zeroing).
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

from dataset import PROC_DIR as _PROC_DIR_STR, load_real_tcm_benchmark
from eval_commhgt_v2 import compute_herb_idf_prior
from metrics import evaluate_full_universe
from models import RoleGuidedHGTLayer, VanillaHGTModel
from stage2_eval_llm_commhgt import CommTCM_LLM, build_role_weighted_m_ph
from train_benchmark import sample_bpr_bce_batch, set_seed

PROC_DIR = Path(_PROC_DIR_STR)
RES_DIR = Path(os.path.join(_REPO_ROOT, "/results".lstrip("/")))


def split_dict_to_pairs(dmap) -> List[Tuple[int, int]]:
    if isinstance(dmap, dict):
        return [(int(p), int(d)) for p, ds in dmap.items() for d in ds]
    return [(int(p), int(d)) for p, d in dmap]


def compute_ap_from_ranking(y_true_sorted: np.ndarray) -> float:
    n_pos = int(y_true_sorted.sum())
    if n_pos == 0:
        return 0.0
    cum_pos = np.cumsum(y_true_sorted)
    ranks = np.arange(1, len(y_true_sorted) + 1, dtype=np.float64)
    return float((cum_pos / ranks)[y_true_sorted > 0.5].mean())


def evaluate_comprehensive(
    score_matrix: np.ndarray,
    mask_pos: Dict[int, Set[int]],
    eval_pos: Dict[int, Set[int]],
    candidate_subset: Optional[Set[int]] = None,
    d_degrees: Optional[np.ndarray] = None,
    hard_neg_k: int = 20,
    seed: int = 42,
) -> Tuple[Dict[str, float], Dict[int, Dict[str, float]]]:
    n_p, n_d = score_matrix.shape
    log_disc = 1.0 / np.log2(np.arange(2, 12))
    rng = np.random.default_rng(seed)
    cand_arr = np.array(sorted(candidate_subset), dtype=np.int64) if candidate_subset is not None else np.arange(n_d, dtype=np.int64)
    per_p = {}

    for p, gt_raw in eval_pos.items():
        gt = {d for d in gt_raw if (candidate_subset is None or d in candidate_subset)}
        if not gt:
            continue
        masked = mask_pos.get(p, set())
        valid_ids = np.array([d for d in cand_arr if d not in masked], dtype=np.int64)
        if len(valid_ids) <= len(gt):
            continue

        scores = score_matrix[p, valid_ids]
        order_local = np.argsort(-scores)
        ordered_ids = valid_ids[order_local]
        y_sorted = np.isin(ordered_ids, list(gt)).astype(np.float64)

        k10 = min(10, len(ordered_ids))
        k20 = min(20, len(ordered_ids))
        hits10 = y_sorted[:k10]
        hits20 = y_sorted[:k20]

        r10 = float(hits10.sum() / len(gt))
        p10 = float(hits10.sum() / k10)
        r20 = float(hits20.sum() / len(gt))
        dcg = float((hits10 * log_disc[:k10]).sum())
        idcg = float((np.ones(min(10, len(gt))) * log_disc[: min(10, len(gt))]).sum())
        ndcg10 = dcg / idcg if idcg > 0 else 0.0
        pos_ranks = np.where(y_sorted > 0.5)[0]
        mrr = float(1.0 / (pos_ranks[0] + 1)) if len(pos_ranks) > 0 else 0.0
        auprc = compute_ap_from_ranking(y_sorted)

        y_true = np.isin(valid_ids, list(gt))
        pos_s = scores[y_true]
        neg_s = scores[~y_true]
        cmp = (pos_s[:, None] > neg_s[None, :]).astype(np.float64)
        ties = (pos_s[:, None] == neg_s[None, :]).astype(np.float64)
        auroc = float((cmp.sum() + 0.5 * ties.sum()) / (len(pos_s) * len(neg_s)))

        rec = {
            "Recall@10": r10,
            "Recall@20": r20,
            "Precision@10": p10,
            "NDCG@10": ndcg10,
            "MRR": mrr,
            "AUPRC": auprc,
            "AUROC": auroc,
        }
        if d_degrees is not None:
            neg_ids = valid_ids[~y_true]
            neg_degs = d_degrees[neg_ids]
            hard_negs = []
            for pd_id in gt:
                dist = np.abs(neg_degs - d_degrees[pd_id])
                pool_idx = np.argsort(dist)[: min(len(neg_ids), hard_neg_k * 3)]
                chosen = rng.choice(pool_idx, size=min(len(pool_idx), hard_neg_k), replace=False)
                hard_negs.extend(neg_ids[chosen].tolist())
            hard_negs = np.unique(hard_negs)
            if len(hard_negs) > 0:
                hn_ids = np.concatenate([np.array(list(gt), dtype=np.int64), hard_negs])
                hn_scores = score_matrix[p, hn_ids]
                hn_ord = np.argsort(-hn_scores)
                hn_y = np.isin(hn_ids[hn_ord], list(gt)).astype(np.float64)
                rec["HardNeg_AUPRC"] = compute_ap_from_ranking(hn_y)
                hn_neg_s = score_matrix[p, hard_negs]
                c2 = (pos_s[:, None] > hn_neg_s[None, :]).astype(np.float64)
                t2 = (pos_s[:, None] == hn_neg_s[None, :]).astype(np.float64)
                rec["HardNeg_AUROC"] = float((c2.sum() + 0.5 * t2.sum()) / (len(pos_s) * len(hn_neg_s)))
        per_p[p] = rec

    keys = list(next(iter(per_p.values())).keys()) if per_p else []
    agg = {k: float(np.mean([v[k] for v in per_p.values()])) for k in keys}
    return agg, per_p


def bootstrap_ci_and_wilcoxon(per_p_a, per_p_b, metric: str, n_boot: int = 2000, seed: int = 42):
    common = sorted(set(per_p_a.keys()) & set(per_p_b.keys()))
    va = np.array([per_p_a[p][metric] for p in common], dtype=np.float64)
    vb = np.array([per_p_b[p][metric] for p in common], dtype=np.float64)
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    boot_a = va[idx].mean(axis=1)
    boot_diff = diff[idx].mean(axis=1)
    try:
        _, pval = wilcoxon(va, vb) if np.any(diff != 0) else (0.0, 1.0)
    except Exception:
        pval = 1.0
    return {
        "n_formulas": len(common),
        "mean_a": round(float(va.mean()), 4),
        "ci95_a": [round(float(np.percentile(boot_a, 2.5)), 4), round(float(np.percentile(boot_a, 97.5)), 4)],
        "mean_b": round(float(vb.mean()), 4),
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_diff": [round(float(np.percentile(boot_diff, 2.5)), 4), round(float(np.percentile(boot_diff, 97.5)), 4)],
        "wilcoxon_p": float(pval),
    }


class BagOfHerbsModel(nn.Module):
    def __init__(self, num_nodes, bio_dims, dim=64):
        super().__init__()
        self.h_emb = nn.Embedding(num_nodes["h"], dim)
        self.d_emb = nn.Embedding(num_nodes["d"], dim)
        self.h_bio = nn.Sequential(nn.Linear(bio_dims["h"], dim), nn.GELU())
        self.d_bio = nn.Sequential(nn.Linear(bio_dims["d"], dim), nn.GELU())
        self.d_bias = nn.Embedding(num_nodes["d"], 1)
        nn.init.xavier_uniform_(self.h_emb.weight)
        nn.init.xavier_uniform_(self.d_emb.weight)
        nn.init.zeros_(self.d_bias.weight)
        self.scale = 1.0 / math.sqrt(dim)

    def encode(self, comm_mats, bio_feats):
        h = self.h_emb.weight + 0.35 * self.h_bio(bio_feats["h"])
        p = torch.sparse.mm(comm_mats["M_ph_uniform"], h)
        d = self.d_emb.weight + 0.35 * self.d_bio(bio_feats["d"])
        return p, d

    def score_pairs(self, p_vec, d_vec, p_idx, d_idx):
        return (p_vec[p_idx] * d_vec[d_idx]).sum(dim=-1) * self.scale + self.d_bias(d_idx).squeeze(-1)

    @torch.no_grad()
    def full_score_matrix(self, comm_mats, bio_feats):
        p, d = self.encode(comm_mats, bio_feats)
        return (p @ d.T) * self.scale + self.d_bias.weight.T


class SameFeatureHGTPlusLLM(nn.Module):
    def __init__(self, num_nodes, edge_types, bio_dims, herb_idf_prior, macro_dim=1024, dim=64, num_layers=2, num_heads=4, dropout=0.15):
        super().__init__()
        self.node_types = list(num_nodes.keys())
        self.emb = nn.ModuleDict({nt: nn.Embedding(n, dim) for nt, n in num_nodes.items()})
        for e in self.emb.values():
            nn.init.xavier_uniform_(e.weight)
        self.bio_proj = nn.ModuleDict({nt: nn.Sequential(nn.Linear(bio_dims[nt], dim), nn.GELU()) for nt in self.node_types})
        self.macro_p_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(macro_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.macro_d_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(macro_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.register_buffer("herb_idf_prior", herb_idf_prior)
        self.llm_role_mix = nn.Parameter(torch.tensor(1.0))
        self.layers = nn.ModuleList([
            RoleGuidedHGTLayer(self.node_types, edge_types, dim, num_heads=num_heads, use_role_bias=True, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.d_bias = nn.Embedding(num_nodes["d"], 1)
        nn.init.zeros_(self.d_bias.weight)
        self.scale = 1.0 / math.sqrt(dim)

    def encode(self, edge_index, bio_feats, llm_priors):
        x_dict = {}
        for nt in self.node_types:
            base = self.emb[nt].weight
            bf = self.bio_proj[nt](bio_feats[nt])
            if nt == "p":
                x_dict[nt] = base + 0.35 * bf + 0.35 * self.macro_p_proj(llm_priors["macro_p"])
            elif nt == "d":
                x_dict[nt] = base + 0.35 * bf + 0.35 * self.macro_d_proj(llm_priors["macro_d"])
            else:
                x_dict[nt] = base + 0.35 * bf
        ph_src = edge_index[("h", "in_p", "p")][0]
        ph_role = 0.5 * self.herb_idf_prior[ph_src] + self.llm_role_mix * llm_priors["role_edge_zscore"]
        for layer in self.layers:
            x_dict, _ = layer(x_dict, edge_index, ph_role_prior=ph_role, return_ph_attn=False)
        return x_dict["p"], x_dict["d"]

    def score_pairs(self, p_vec, d_vec, p_idx, d_idx):
        return (p_vec[p_idx] * d_vec[d_idx]).sum(dim=-1) * self.scale + self.d_bias(d_idx).squeeze(-1)

    @torch.no_grad()
    def full_score_matrix(self, edge_index, bio_feats, llm_priors):
        p, d = self.encode(edge_index, bio_feats, llm_priors)
        return (p @ d.T) * self.scale + self.d_bias.weight.T


def build_uniform_m_ph(data) -> torch.Tensor:
    ei_hp = data.edge_index_with_ppi[("h", "in_p", "p")].numpy()
    n_p, n_h = data.num_nodes["p"], data.num_nodes["h"]
    p_idx, h_idx = ei_hp[1], ei_hp[0]
    deg = np.bincount(p_idx, minlength=n_p).astype(np.float32)
    vals = 1.0 / np.maximum(deg[p_idx], 1.0)
    return torch.sparse_coo_tensor(
        torch.tensor(np.vstack([p_idx, h_idx]), dtype=torch.long),
        torch.tensor(vals, dtype=torch.float32),
        size=(n_p, n_h),
    ).coalesce()


def build_curated_only_dt(data):
    dt_df = pd.read_csv(PROC_DIR / "edges_disease_target.tsv", sep="\t")
    cur_df = dt_df[dt_df["source"].isin(["curated", "experimental"])].copy()
    t_map = {g: i for i, g in enumerate(data.t_symbols)}
    d_list, t_list = [], []
    n_d, n_t = data.num_nodes["d"], data.num_nodes["t"]
    for row in cur_df.itertuples(index=False):
        ti = t_map.get(row.gene_symbol)
        di = int(row.disease_idx)
        if ti is not None and 0 <= ti < n_t and 0 <= di < n_d:
            d_list.append(di)
            t_list.append(ti)
    ei_cur = dict(data.edge_index_with_ppi)
    ei_cur[("t", "causes_d", "d")] = torch.tensor([t_list, d_list], dtype=torch.long)
    ei_cur[("d", "related_t", "t")] = torch.tensor([d_list, t_list], dtype=torch.long)
    d_arr, t_arr = np.array(d_list, dtype=np.int64), np.array(t_list, dtype=np.int64)
    deg = np.bincount(d_arr, minlength=n_d).astype(np.float32)
    vals = 1.0 / np.maximum(deg[d_arr], 1.0)
    m_dt = torch.sparse_coo_tensor(
        torch.tensor(np.vstack([d_arr, t_arr]), dtype=torch.long),
        torch.tensor(vals, dtype=torch.float32),
        size=(n_d, n_t),
    ).coalesce()
    return ei_cur, m_dt, len(d_list)


@torch.no_grad()
def score_commtcm_with_zero_id(model: CommTCM_LLM, edge_index, comm_mats, bio_feats, llm_priors, zero_d_bias: bool = False):
    orig_p = model.emb["p"].weight.data.clone()
    orig_db = model.d_bias.weight.data.clone()
    model.emb["p"].weight.data.zero_()
    if zero_d_bias:
        model.d_bias.weight.data.zero_()
    try:
        scores = model.full_score_matrix(edge_index, comm_mats, bio_feats, llm_priors).cpu().numpy()
    finally:
        model.emb["p"].weight.data.copy_(orig_p)
        model.d_bias.weight.data.copy_(orig_db)
    return scores


def train_commtcm_exact(
    data,
    llm_priors: dict,
    split: dict,
    use_llm_role: bool = True,
    use_llm_macro: bool = True,
    use_ppi: bool = True,
    curated_dt_only: bool = False,
    use_id_dropout: bool = True,
    use_infonce: bool = True,
    epochs: int = 90,
    lr: float = 3e-3,
    seed: int = 42,
):
    """Exact training recipe matching stage2_eval_llm_commhgt.py."""
    set_seed(seed)
    n_d = data.num_nodes["d"]
    if curated_dt_only:
        edge_index, m_dt_cur, _ = build_curated_only_dt(data)
        comm_mats = dict(data.comm_mats_with_ppi)
        comm_mats["M_dt"] = m_dt_cur
    elif not use_ppi:
        edge_index = data.edge_index_no_ppi
        comm_mats = dict(data.comm_mats_no_ppi)
    else:
        edge_index = data.edge_index_with_ppi
        comm_mats = dict(data.comm_mats_with_ppi)

    if use_llm_role:
        comm_mats["M_ph"] = build_role_weighted_m_ph(data, llm_priors)

    herb_idf = compute_herb_idf_prior(data)
    bio_dims = {nt: data.bio_feats[nt].size(1) for nt in data.num_nodes}
    model = CommTCM_LLM(
        num_nodes=data.num_nodes,
        edge_types=list(edge_index.keys()),
        bio_dims=bio_dims,
        herb_idf_prior=herb_idf,
        macro_dim=llm_priors["macro_p"].size(1),
        dim=64,
        num_layers=2,
        num_heads=4,
        use_llm_role=use_llm_role,
        use_llm_macro=use_llm_macro,
        id_dropout=0.35 if use_id_dropout else 0.0,
        dropout=0.15,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_pos = defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    val_pos = defaultdict(set)
    for p, d in split_dict_to_pairs(split["val"]):
        val_pos[p].add(d)

    neg_ratio = 8
    best_val, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        x_dict, aux = model.encode(edge_index, comm_mats, data.bio_feats, llm_priors)
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        pos_s = model.score_pairs(x_dict, p_pos, d_pos)
        neg_s = model.score_pairs(x_dict, p_neg, d_neg)
        bpr = -F.logsigmoid(pos_s.repeat_interleave(neg_ratio) - neg_s).mean()
        all_s = torch.cat([pos_s, neg_s], dim=0)
        all_y = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)], dim=0)
        bce = F.binary_cross_entropy_with_logits(all_s, all_y)
        loss = 0.6 * bpr + 0.4 * bce
        if use_infonce:
            loss = loss + 0.02 * aux["infonce_loss"] + 0.02 * aux["macro_align_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        if ep % 15 == 0 or ep == epochs:
            model.eval()
            sc = model.full_score_matrix(edge_index, comm_mats, data.bio_feats, llm_priors).cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    sc_full = model.full_score_matrix(edge_index, comm_mats, data.bio_feats, llm_priors).cpu().numpy()
    sc_zero_id = score_commtcm_with_zero_id(model, edge_index, comm_mats, data.bio_feats, llm_priors)
    sc_zero_db = score_commtcm_with_zero_id(model, edge_index, comm_mats, data.bio_feats, llm_priors, zero_d_bias=True)
    return model, sc_full, sc_zero_id, sc_zero_db


def train_simple_exact(model_type: str, data, llm_priors, split, epochs=90, lr=3e-3, seed=42):
    set_seed(seed)
    n_d = data.num_nodes["d"]
    edge_index = data.edge_index_with_ppi
    comm_mats = dict(data.comm_mats_with_ppi)
    comm_mats["M_ph_uniform"] = build_uniform_m_ph(data)
    bio_dims = {nt: data.bio_feats[nt].size(1) for nt in data.num_nodes}

    if model_type == "BagOfHerbs":
        model = BagOfHerbsModel(data.num_nodes, bio_dims, dim=64)
    elif model_type == "HGT_plus_LLM_NoComm":
        model = SameFeatureHGTPlusLLM(data.num_nodes, list(edge_index.keys()), bio_dims, compute_herb_idf_prior(data), dim=64)
    elif model_type == "VanillaHGT":
        model = VanillaHGTModel(data.num_nodes, list(data.edge_index_no_ppi.keys()), dim=64, num_layers=2, num_heads=4)
    else:
        raise ValueError(model_type)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    train_pos = defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    val_pos = defaultdict(set)
    for p, d in split_dict_to_pairs(split["val"]):
        val_pos[p].add(d)

    neg_ratio = 8
    best_val, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        if model_type == "BagOfHerbs":
            pv, dv = model.encode(comm_mats, data.bio_feats)
            pos_s = model.score_pairs(pv, dv, p_pos, d_pos)
            neg_s = model.score_pairs(pv, dv, p_neg, d_neg)
        elif model_type == "HGT_plus_LLM_NoComm":
            pv, dv = model.encode(edge_index, data.bio_feats, llm_priors)
            pos_s = model.score_pairs(pv, dv, p_pos, d_pos)
            neg_s = model.score_pairs(pv, dv, p_neg, d_neg)
        else:
            xd, _ = model.encode(data.edge_index_no_ppi, comm_mats, data.bio_feats)
            pos_s = model.score_pairs(xd, p_pos, d_pos)
            neg_s = model.score_pairs(xd, p_neg, d_neg)

        bpr = -F.logsigmoid(pos_s.repeat_interleave(neg_ratio) - neg_s).mean()
        all_s = torch.cat([pos_s, neg_s], dim=0)
        all_y = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)], dim=0)
        bce = F.binary_cross_entropy_with_logits(all_s, all_y)
        loss = 0.6 * bpr + 0.4 * bce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        if ep % 15 == 0 or ep == epochs:
            model.eval()
            if model_type == "BagOfHerbs":
                sc = model.full_score_matrix(comm_mats, data.bio_feats).cpu().numpy()
            elif model_type == "HGT_plus_LLM_NoComm":
                sc = model.full_score_matrix(edge_index, data.bio_feats, llm_priors).cpu().numpy()
            else:
                sc = model.full_score_matrix(data.edge_index_no_ppi, comm_mats, data.bio_feats).cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if model_type == "BagOfHerbs":
        return model.full_score_matrix(comm_mats, data.bio_feats).cpu().numpy()
    elif model_type == "HGT_plus_LLM_NoComm":
        return model.full_score_matrix(edge_index, data.bio_feats, llm_priors).cpu().numpy()
    return model.full_score_matrix(data.edge_index_no_ppi, comm_mats, data.bio_feats).cpu().numpy()


def build_cold_disease_split(data, seed: int = 42):
    labels_df = pd.read_csv(PROC_DIR / "labels_prescription_disease_clinical.tsv", sep="\t")
    p_map = {pid: i for i, pid in enumerate(pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")["prescription_id"])}
    pairs = [(p_map[r.prescription_id], int(r.disease_idx)) for r in labels_df.itertuples(index=False) if r.prescription_id in p_map]
    all_d = sorted({d for _, d in pairs})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(all_d)
    n_test = int(round(0.20 * len(all_d)))
    n_val = int(round(0.10 * len(all_d)))
    test_d = set(perm[:n_test].tolist())
    val_d = set(perm[n_test : n_test + n_val].tolist())
    train_d = set(perm[n_test + n_val :].tolist())
    return {
        "train": [[p, d] for p, d in pairs if d in train_d],
        "val": [[p, d] for p, d in pairs if d in val_d],
        "test": [[p, d] for p, d in pairs if d in test_d],
        "n_train_d": len(train_d),
        "n_val_d": len(val_d),
        "n_test_d": len(test_d),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["warm", "cold_start", "temporal", "cold_disease"])
    parser.add_argument("--tag", default="all")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    t0 = time.time()
    data = load_real_tcm_benchmark()
    priors_max = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    priors_ds = torch.load(PROC_DIR / "llm_priors_deepseek_v3.pt", map_location="cpu", weights_only=False)
    labels_df = pd.read_csv(PROC_DIR / "labels_prescription_disease_clinical.tsv", sep="\t")
    p_map = {pid: i for i, pid in enumerate(pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")["prescription_id"])}
    ei_dt = data.edge_index_with_ppi[("d", "related_t", "t")].numpy()
    d_degrees = np.bincount(ei_dt[0], minlength=data.num_nodes["d"]).astype(np.float32)
    closed_d_set = set(int(x) for x in labels_df["disease_idx"].unique())

    hc_pairs, obs_pairs = set(), set()
    for r in labels_df.itertuples(index=False):
        if r.prescription_id not in p_map:
            continue
        pair = (p_map[r.prescription_id], int(r.disease_idx))
        if r.evidence_tier in ("clinical_trial", "pubmed_clinical"):
            hc_pairs.add(pair)
        else:
            obs_pairs.add(pair)

    results = {"splits": {}, "cold_disease": {}, "evidence_tier_stratification": {}, "significance_tests": {}}
    seeds = [42, 100, 2024]

    for split_name in args.splits:
        if split_name == "cold_disease":
            print("\n================ SPLIT: cold_disease ================")
            cd_sp = build_cold_disease_split(data, seed=42)
            mask_cd = defaultdict(set)
            for p, d in cd_sp["train"] + cd_sp["val"]:
                mask_cd[p].add(d)
            test_cd = defaultdict(set)
            for p, d in cd_sp["test"]:
                test_cd[p].add(d)
            cd_res = {"stats": {k: cd_sp[k] for k in ["n_train_d", "n_val_d", "n_test_d"]}, "n_test_pairs": len(cd_sp["test"])}
            for mname, cfg in [
                ("BagOfHerbs", "simple"),
                ("VanillaHGT", "simple"),
                ("Stage1_CommHGT_NoLLM", {"use_llm_role": False, "use_llm_macro": False}),
                ("CommTCM_LLM_Qwen4Max", {"use_llm_role": True, "use_llm_macro": True}),
                ("CommTCM_LLM_DeepSeekV3", {"use_llm_role": True, "use_llm_macro": True, "priors": "deepseek"}),
            ]:
                ow_l, dbz_l = [], []
                for sd in seeds:
                    if cfg == "simple":
                        sc = train_simple_exact(mname, data, priors_max, cd_sp, epochs=90, seed=sd)
                        sc_dbz = None
                    else:
                        pr = priors_ds if cfg.get("priors") == "deepseek" else priors_max
                        kw = {k: v for k, v in cfg.items() if k != "priors"}
                        _, sc, _, sc_dbz = train_commtcm_exact(data, pr, cd_sp, epochs=90, seed=sd, **kw)
                    ow_l.append(evaluate_comprehensive(sc, mask_cd, test_cd, d_degrees=d_degrees, seed=sd)[0])
                    if sc_dbz is not None:
                        dbz_l.append(evaluate_comprehensive(sc_dbz, mask_cd, test_cd, d_degrees=d_degrees, seed=sd)[0])
                cd_res[mname] = {k: round(float(np.mean([x[k] for x in ow_l])), 4) for k in ow_l[0]}
                if dbz_l:
                    cd_res[f"{mname}_NoBias"] = {k: round(float(np.mean([x[k] for x in dbz_l])), 4) for k in dbz_l[0]}
                print(f"  Cold-Disease {mname:22s} | R@10={cd_res[mname]['Recall@10']:.4f} R@20={cd_res[mname]['Recall@20']:.4f} AUPRC={cd_res[mname]['AUPRC']:.4f} AUROC={cd_res[mname]['AUROC']:.4f}")
                if dbz_l:
                    nb = cd_res[f"{mname}_NoBias"]
                    print(f"  Cold-Disease {mname:15s}(NoBias)| R@10={nb['Recall@10']:.4f} R@20={nb['Recall@20']:.4f} AUPRC={nb['AUPRC']:.4f} AUROC={nb['AUROC']:.4f}")
            results["cold_disease"] = cd_res
            continue

        print(f"\n================ SPLIT: {split_name} ================")
        sp = data.splits[split_name]
        mask_pos = defaultdict(set)
        for p, d in split_dict_to_pairs(sp["train"]) + split_dict_to_pairs(sp["val"]):
            mask_pos[p].add(d)
        test_pairs_sp = split_dict_to_pairs(sp["test"])
        test_pos = defaultdict(set)
        test_hc, test_obs = defaultdict(set), defaultdict(set)
        for p, d in test_pairs_sp:
            test_pos[p].add(d)
            if (p, d) in hc_pairs:
                test_hc[p].add(d)
            else:
                test_obs[p].add(d)

        model_configs = [
            ("BagOfHerbs", "simple"),
            ("VanillaHGT", "simple"),
            ("HGT_plus_LLM_NoComm", "simple"),
            ("Stage1_CommHGT_NoLLM", {"use_llm_role": False, "use_llm_macro": False}),
            ("CommTCM_LLM_Qwen4Max", {"use_llm_role": True, "use_llm_macro": True}),
            ("CommTCM_LLM_DeepSeekV3", {"use_llm_role": True, "use_llm_macro": True, "priors": "deepseek"}),
            ("CommTCM_NoPPI", {"use_llm_role": True, "use_llm_macro": True, "use_ppi": False}),
            ("CommTCM_CuratedDT_Only", {"use_llm_role": True, "use_llm_macro": True, "curated_dt_only": True}),
            ("CommTCM_NoIDDrop", {"use_llm_role": True, "use_llm_macro": True, "use_id_dropout": False}),
            ("CommTCM_NoInfoNCE", {"use_llm_role": True, "use_llm_macro": True, "use_infonce": False}),
        ]
        split_out, per_p_store = {}, {}
        for mname, cfg in model_configs:
            ow_l, cw_l, z_l, hc_l, obs_l = [], [], [], [], []
            avg_sc = None
            for sd in seeds:
                if cfg == "simple":
                    sc = train_simple_exact(mname, data, priors_max, sp, epochs=90, seed=sd)
                    sc_z = None
                else:
                    pr = priors_ds if cfg.get("priors") == "deepseek" else priors_max
                    kw = {k: v for k, v in cfg.items() if k != "priors"}
                    _, sc, sc_z, _ = train_commtcm_exact(data, pr, sp, epochs=90, seed=sd, **kw)
                avg_sc = sc if avg_sc is None else (avg_sc + sc)
                ow_l.append(evaluate_comprehensive(sc, mask_pos, test_pos, d_degrees=d_degrees, seed=sd)[0])
                cw_l.append(evaluate_comprehensive(sc, mask_pos, test_pos, candidate_subset=closed_d_set, seed=sd)[0])
                if mname in ("VanillaHGT", "Stage1_CommHGT_NoLLM", "CommTCM_LLM_Qwen4Max", "CommTCM_LLM_DeepSeekV3"):
                    hc_l.append(evaluate_comprehensive(sc, mask_pos, test_hc, seed=sd)[0])
                    obs_l.append(evaluate_comprehensive(sc, mask_pos, test_obs, seed=sd)[0])
                if mname == "CommTCM_LLM_Qwen4Max" and sc_z is not None:
                    z_l.append(evaluate_comprehensive(sc_z, mask_pos, test_pos, d_degrees=d_degrees, seed=sd)[0])

            avg_sc /= len(seeds)
            _, per_p_store[mname] = evaluate_comprehensive(avg_sc, mask_pos, test_pos, d_degrees=d_degrees, seed=42)

            if split_name == "temporal" and mname == "CommTCM_NoPPI":
                np.save(RES_DIR / "temporal_scores_no_ppi.npy", avg_sc)
            if split_name == "cold_start" and mname in ("VanillaHGT", "Stage1_CommHGT_NoLLM", "CommTCM_LLM_Qwen4Max", "CommTCM_LLM_DeepSeekV3"):
                np.save(RES_DIR / f"coldstart_scores_{mname}.npy", avg_sc)

            md = lambda lst: {k: round(float(np.mean([x[k] for x in lst])), 4) for k in lst[0]}
            sd_fn = lambda lst: {k: round(float(np.std([x[k] for x in lst])), 4) for k in lst[0]}
            split_out[mname] = {"open_world_mean": md(ow_l), "open_world_sd": sd_fn(ow_l), "closed_world_mean": md(cw_l)}
            if z_l:
                split_out["CommTCM_LLM_FormulaID_Zero"] = {"open_world_mean": md(z_l), "open_world_sd": sd_fn(z_l)}
            if hc_l:
                results["evidence_tier_stratification"].setdefault(split_name, {})[mname] = {
                    "clinical_rct_nct_n302": md(hc_l),
                    "invivo_obs_n1442": md(obs_l),
                    "n_test_hc_formulas": len(test_hc),
                    "n_test_obs_formulas": len(test_obs),
                }
            om, cm = split_out[mname]["open_world_mean"], split_out[mname]["closed_world_mean"]
            print(
                f"  {mname:23s} | OW: R10={om['Recall@10']:.4f} R20={om['Recall@20']:.4f} NDCG={om['NDCG@10']:.4f} "
                f"MRR={om['MRR']:.4f} AUPRC={om['AUPRC']:.4f} AUROC={om['AUROC']:.4f} HN-AP={om['HardNeg_AUPRC']:.4f} | CW-AP={cm['AUPRC']:.4f}"
            )
            if z_l:
                zm = split_out["CommTCM_LLM_FormulaID_Zero"]["open_world_mean"]
                print(
                    f"  {'CommTCM_ID_Zero (u_p=0)':23s} | OW: R10={zm['Recall@10']:.4f} R20={zm['Recall@20']:.4f} "
                    f"NDCG={zm['NDCG@10']:.4f} MRR={zm['MRR']:.4f} AUPRC={zm['AUPRC']:.4f} AUROC={zm['AUROC']:.4f}"
                )
        results["splits"][split_name] = split_out
        results["significance_tests"][split_name] = {
            f"CommTCM_vs_{c}": {m: bootstrap_ci_and_wilcoxon(per_p_store["CommTCM_LLM_Qwen4Max"], per_p_store[c], m) for m in ["NDCG@10", "AUPRC", "Recall@20", "AUROC"]}
            for c in ["BagOfHerbs", "VanillaHGT", "HGT_plus_LLM_NoComm", "Stage1_CommHGT_NoLLM"]
        }

    out_path = RES_DIR / f"stage5a_exact_{args.tag}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Stage 5A ({args.tag}) to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
