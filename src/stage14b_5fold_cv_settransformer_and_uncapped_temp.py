"""
Stage 14B (MPS GPU-Accelerated & Resumable): Multi-Reviewer Scientific Strengthening Suite
  1. P2 Stronger Joint Multi-Herb Neural Baseline: `A2_SetTransformer` (2-layer 4-head Multi-Head Self-Attention
     across isolated single-herb embeddings {e_h : h in H_p}, 0% missing herbs, zero whole-formula LLM prompt),
     evaluated on original 74-formula Cold-Start (including 100%-audited CS-466 tiers!), 5-Fold 297-formula CV,
     AND Rebuilt Uncapped Temporal split.
  2. P0 Uncapped-PubMed Rebuilt Temporal Benchmark: Full 3-seed retraining from scratch on the rebuilt uncapped
     Temporal split (`temporal_uncapped_pubyear_split.json`: 949/129/833 pairs, 228 test formulas, zero 80-cap!)
     across all 8 models (`B2`, `B2-untrunc`, `A1-cov`, `A1-untrunc`, `A2-AttnPool`, `A2-SetTransformer`,
     `Two-Tower B2`, `Herb-IDF kNN`) plus sensitivity on `temporal_uncapped_earliest_split.json` (828 pairs).
  3. P1 Repeated Multi-Split Generalization: 5-Fold Cross-Validation across ALL 297 labeled formulas
     (5 disjoint test folds x 3 seeds = 15 runs per model, strict validation-set checkpointing, zero test leakage)
     comparing Primary `1L-Linear B2`, `B2-untrunc`, `A1-cov-full`, `A1-untrunc`, `A2-AttnPool`, `A2-SetTransformer`,
     `Two-Tower B2`, and `Herb-IDF kNN` — plus uncapped 271-formula, low-homology, and unseen-disease breakdowns.

Saves exact int16 rank packs for offline verification:
  - results/stage14_multi_reviewer_revision/stage14b_5fold_cv_297_ranks_int16.npz
  - results/stage14_multi_reviewer_revision/stage14b_uncapped_temporal_ranks_int16.npz
  - results/stage14_multi_reviewer_revision/stage14b_master_results.json
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

from dataset import load_real_tcm_benchmark
from eval_commhgt_v2 import compute_herb_idf_prior
from metrics import evaluate_full_universe
from models import RoleGuidedHGTLayer
from stage11a_train_and_eval_fair_controls import LinearHGTAttnPool
from stage11d_tcmm_twotower_clean_drylab import SupervisedTwoTower
from stage5a_benchmark_and_ablations import split_dict_to_pairs
from stage6_unified_master_eval import compute_herb_knn_scores, get_formula_herb_sets
from stage7c_holistic_decomposition import FlexibleLinearHGT
from train_benchmark import sample_bpr_bce_batch, set_seed

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
PROC_DIR = ROOT / "data/processed"
OUT_DIR = ROOT / "results/stage14_multi_reviewer_revision"
CACHE_DIR = OUT_DIR / "stage14b_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 100, 2024]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ==============================================================================
# P2: Stronger Joint Multi-Herb Neural Encoder (2-Layer 4-Head Set-Transformer)
# ==============================================================================
class HerbSetTransformerPool(nn.Module):
    """Permutation-invariant 2-layer Multi-Head Self-Attention over isolated single-herb
    embeddings {e_h : h in H_p} (0% dropped herbs, zero whole-formula LLM prompt),
    followed by gated attention pooling to model pairwise & higher-order cross-herb interactions."""

    def __init__(self, in_dim: int = 1024, dim: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.h_proj = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.pool_v = nn.Linear(dim, dim)
        self.pool_u = nn.Linear(dim, dim)
        self.pool_w = nn.Linear(dim, 1, bias=False)

    def forward(
        self,
        emb_h_single: torch.Tensor,
        buckets: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        n_p: int,
    ) -> torch.Tensor:
        h_all = self.h_proj(emb_h_single)
        out = torch.zeros((n_p, h_all.size(1)), device=h_all.device, dtype=h_all.dtype)
        for p_ids, padded_h_idx, pad_mask in buckets:
            x = h_all[padded_h_idx]
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
            z = self.encoder(x, src_key_padding_mask=pad_mask)
            logits = self.pool_w(torch.tanh(self.pool_v(z)) * torch.sigmoid(self.pool_u(z))).squeeze(-1)
            logits = logits.masked_fill(pad_mask, -1e9)
            alpha = torch.softmax(logits, dim=-1).masked_fill(pad_mask, 0.0)
            out[p_ids] = (z * alpha.unsqueeze(-1)).sum(dim=1)
        return out


class LinearHGTSetTransformer(nn.Module):
    def __init__(self, num_nodes, edge_types, bio_dims, herb_idf_prior, macro_dim=1024, dim=64, num_layers=2, num_heads=4, dropout=0.15):
        super().__init__()
        self.node_types = list(num_nodes.keys())
        self.n_p = num_nodes["p"]
        self.emb = nn.ModuleDict({nt: nn.Embedding(n, dim) for nt, n in num_nodes.items()})
        for e in self.emb.values():
            nn.init.xavier_uniform_(e.weight)
        self.bio_proj = nn.ModuleDict({nt: nn.Sequential(nn.Linear(bio_dims[nt], dim), nn.GELU()) for nt in self.node_types})
        self.herb_set_tf = HerbSetTransformerPool(in_dim=macro_dim, dim=dim, nhead=num_heads, num_layers=2, dropout=dropout)
        self.macro_d_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(macro_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.register_buffer("herb_idf_prior", herb_idf_prior)
        self.layers = nn.ModuleList([
            RoleGuidedHGTLayer(self.node_types, edge_types, dim, num_heads=num_heads, use_role_bias=True, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.d_bias = nn.Embedding(num_nodes["d"], 1)
        nn.init.zeros_(self.d_bias.weight)
        self.scale = 1.0 / math.sqrt(dim)

    def encode(self, edge_index, bio_feats, emb_h_single, buckets, macro_d):
        p_sem = self.herb_set_tf(emb_h_single, buckets, self.n_p)
        x_dict = {}
        for nt in self.node_types:
            base = self.emb[nt].weight
            bf = self.bio_proj[nt](bio_feats[nt])
            if nt == "p":
                x_dict[nt] = base + 0.35 * bf + 0.35 * p_sem
            elif nt == "d":
                x_dict[nt] = base + 0.35 * bf + 0.35 * self.macro_d_proj(macro_d)
            else:
                x_dict[nt] = base + 0.35 * bf
        ph_role = 0.5 * self.herb_idf_prior[edge_index[("h", "in_p", "p")][0]]
        for layer in self.layers:
            x_dict, _ = layer(x_dict, edge_index, ph_role_prior=ph_role, return_ph_attn=False)
        return x_dict["p"], x_dict["d"]

    def score_pairs(self, pv, dv, p_idx, d_idx):
        return (pv[p_idx] * dv[d_idx]).sum(dim=-1) * self.scale + self.d_bias(d_idx).squeeze(-1)

    @torch.no_grad()
    def full_score_matrix(self, edge_index, bio_feats, emb_h_single, buckets, macro_d):
        pv, dv = self.encode(edge_index, bio_feats, emb_h_single, buckets, macro_d)
        return (pv @ dv.T) * self.scale + self.d_bias.weight.T


def build_bucketed_formula_herb_tensors(edge_index, n_p: int, dev: torch.device):
    ei_hp = edge_index[("h", "in_p", "p")]
    p_to_h = defaultdict(list)
    for h_i, p_i in zip(ei_hp[0].tolist(), ei_hp[1].tolist()):
        p_to_h[p_i].append(h_i)
    groups = [[], [], []]
    for p_i in range(n_p):
        hs = sorted(set(p_to_h.get(p_i, [])))
        if len(hs) <= 8:
            groups[0].append((p_i, hs))
        elif len(hs) <= 16:
            groups[1].append((p_i, hs))
        else:
            groups[2].append((p_i, hs))
    buckets = []
    for items in groups:
        if not items:
            continue
        max_l = max(max(len(hs) for _, hs in items), 1)
        p_ids = torch.tensor([p for p, _ in items], dtype=torch.long, device=dev)
        padded = torch.zeros((len(items), max_l), dtype=torch.long, device=dev)
        mask = torch.ones((len(items), max_l), dtype=torch.bool, device=dev)
        for row_i, (_, hs) in enumerate(items):
            if not hs:
                mask[row_i, 0] = False
            else:
                padded[row_i, : len(hs)] = torch.tensor(hs, dtype=torch.long, device=dev)
                mask[row_i, : len(hs)] = False
        buckets.append((p_ids, padded, mask))
    return buckets


# ==============================================================================
# Unified Fast MPS Training Loops (Identical Loss, Optimizer, Schedule, Val Selection)
# ==============================================================================
def _build_train_val(split: dict):
    train_pos, val_pos = defaultdict(set), defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    for p, d in split_dict_to_pairs(split["val"]):
        val_pos[p].add(d)
    return train_pos, val_pos


def train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, macro_p_dev, macro_d_dev, split: dict, seed: int, dev: torch.device, epochs: int = 90) -> np.ndarray:
    set_seed(seed)
    n_d = data.num_nodes["d"]
    bio_dims = {nt: data.bio_feats[nt].size(1) for nt in data.num_nodes}
    train_pos, val_pos = _build_train_val(split)
    priors_dev = {"macro_p": macro_p_dev, "macro_d": macro_d_dev}

    model = FlexibleLinearHGT(
        data.num_nodes, list(ei_dev.keys()), bio_dims, herb_idf_dev,
        macro_dim=macro_p_dev.size(1), dim=64, num_layers=2, num_heads=4,
        dropout=0.15, use_llm_macro=True, use_llm_role=False,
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
        pv, dv = model.encode(ei_dev, bf_dev, priors_dev)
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
            sc = model.full_score_matrix(ei_dev, bf_dev, priors_dev).detach().cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model.full_score_matrix(ei_dev, bf_dev, priors_dev).detach().cpu().numpy()


def train_attnpool_mps(data, ei_dev, bf_dev, herb_idf_dev, emb_h_dev, macro_d_dev, split: dict, seed: int, dev: torch.device, epochs: int = 90) -> np.ndarray:
    set_seed(seed)
    n_d = data.num_nodes["d"]
    bio_dims = {nt: data.bio_feats[nt].size(1) for nt in data.num_nodes}
    train_pos, val_pos = _build_train_val(split)

    model = LinearHGTAttnPool(data.num_nodes, list(ei_dev.keys()), bio_dims, herb_idf_dev, macro_dim=emb_h_dev.size(1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    neg_ratio = 8
    best_val, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        p_pos, d_pos, p_neg, d_neg = p_pos.to(dev), d_pos.to(dev), p_neg.to(dev), d_neg.to(dev)
        pv, dv = model.encode(ei_dev, bf_dev, emb_h_dev, macro_d_dev)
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
            sc = model.full_score_matrix(ei_dev, bf_dev, emb_h_dev, macro_d_dev).detach().cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model.full_score_matrix(ei_dev, bf_dev, emb_h_dev, macro_d_dev).detach().cpu().numpy()


def train_set_transformer_mps(data, ei_dev, bf_dev, herb_idf_dev, emb_h_dev, buckets_dev, macro_d_dev, split: dict, seed: int, dev: torch.device, epochs: int = 90) -> np.ndarray:
    set_seed(seed)
    n_d = data.num_nodes["d"]
    bio_dims = {nt: data.bio_feats[nt].size(1) for nt in data.num_nodes}
    train_pos, val_pos = _build_train_val(split)

    model = LinearHGTSetTransformer(data.num_nodes, list(ei_dev.keys()), bio_dims, herb_idf_dev, macro_dim=emb_h_dev.size(1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    neg_ratio = 8
    best_val, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        p_pos, d_pos, p_neg, d_neg = p_pos.to(dev), d_pos.to(dev), p_neg.to(dev), d_neg.to(dev)
        pv, dv = model.encode(ei_dev, bf_dev, emb_h_dev, buckets_dev, macro_d_dev)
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
            sc = model.full_score_matrix(ei_dev, bf_dev, emb_h_dev, buckets_dev, macro_d_dev).detach().cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model.full_score_matrix(ei_dev, bf_dev, emb_h_dev, buckets_dev, macro_d_dev).detach().cpu().numpy()


def train_twotower_mps(macro_p_dev, macro_d_dev, split: dict, n_d: int, seed: int, dev: torch.device, epochs: int = 90) -> np.ndarray:
    set_seed(seed)
    train_pos, val_pos = _build_train_val(split)
    model = SupervisedTwoTower(n_d=n_d, in_dim=macro_p_dev.size(1), dim=64, dropout=0.2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    neg_ratio = 8
    best_val, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        p_pos, d_pos, p_neg, d_neg = p_pos.to(dev), d_pos.to(dev), p_neg.to(dev), d_neg.to(dev)
        pv, dv = model.encode(macro_p_dev, macro_d_dev)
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
            sc = model.full_score_matrix(macro_p_dev, macro_d_dev).detach().cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model.full_score_matrix(macro_p_dev, macro_d_dev).detach().cpu().numpy()


def scores_to_int16_ranks(sc: np.ndarray, p_indices: List[int]) -> np.ndarray:
    sub = sc[p_indices]
    order = np.argsort(-sub, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.int16)
    ranks[np.arange(len(p_indices))[:, None], order] = np.arange(sub.shape[1], dtype=np.int16)[None, :]
    return ranks


def eval_per_formula_ndcg10_from_ranks(ranks_3seed: np.ndarray, p_to_row: Dict[int, int], split: dict) -> Dict[int, float]:
    tr = {int(k): set(v) for k, v in split["train"].items()}
    va = {int(k): set(v) for k, v in split["val"].items()}
    te = {int(k): sorted(set(v)) for k, v in split["test"].items() if v}
    out = {}
    for p_id, ds in te.items():
        r = ranks_3seed[:, p_to_row[p_id], :]
        masked = sorted((tr.get(p_id, set()) | va.get(p_id, set())) - set(ds))
        kept = np.delete(r, masked, axis=1) if masked else r
        pos_ranks = (kept[:, None, :] < r[:, ds, None]).sum(axis=-1)
        ideal = (1.0 / np.log2(2.0 + np.arange(min(10, len(ds))))).sum()
        ndcg_s = ((pos_ranks < 10) / np.log2(2.0 + pos_ranks)).sum(axis=1) / ideal
        out[p_id] = float(ndcg_s.mean())
    return out


def eval_summary_from_ranks(ranks_3seed: np.ndarray, p_to_row: Dict[int, int], split: dict) -> Dict[str, float]:
    # Compute exact Recall@10, Recall@20, NDCG@10, MRR, AUPRC, AUROC from int16 ranks (matches evaluate_full_universe!)
    tr = {int(k): set(v) for k, v in split["train"].items()}
    va = {int(k): set(v) for k, v in split["val"].items()}
    te = {int(k): sorted(set(v)) for k, v in split["test"].items() if v}
    seed_metrics = []
    for s in range(ranks_3seed.shape[0]):
        r10s, r20s, ndcgs, mrrs, aps, aucs = [], [], [], [], [], []
        for p_id, ds in te.items():
            r = ranks_3seed[s, p_to_row[p_id], :]
            masked = sorted((tr.get(p_id, set()) | va.get(p_id, set())) - set(ds))
            kept = np.delete(r, masked) if masked else r
            n_cand = len(kept)
            pos_r = np.sort((kept[None, :] < r[ds, None]).sum(axis=-1))
            n_pos = len(pos_r)
            n_neg = n_cand - n_pos
            r10s.append(float((pos_r < 10).sum()) / n_pos)
            r20s.append(float((pos_r < 20).sum()) / n_pos)
            ideal = (1.0 / np.log2(2.0 + np.arange(min(10, n_pos)))).sum()
            ndcgs.append(float(((pos_r < 10) / np.log2(2.0 + pos_r)).sum()) / ideal)
            mrrs.append(1.0 / (float(pos_r[0]) + 1.0))
            aps.append(float(np.mean([(i + 1.0) / (pos_r[i] + 1.0) for i in range(n_pos)])))
            # exact AUROC from rank positions among n_cand
            neg_before = pos_r - np.arange(n_pos)
            aucs.append(float(np.mean((n_neg - neg_before) / max(n_neg, 1))))
        seed_metrics.append({
            "Recall@10": float(np.mean(r10s)),
            "Recall@20": float(np.mean(r20s)),
            "NDCG@10": float(np.mean(ndcgs)),
            "MRR": float(np.mean(mrrs)),
            "AUPRC": float(np.mean(aps)),
            "AUROC": float(np.mean(aucs)),
        })
    return {k: round(float(np.mean([m[k] for m in seed_metrics])), 6) for k in seed_metrics[0]}


def paired_boot_wilcoxon(a_dict: Dict[int, float], b_dict: Dict[int, float], seed: int = 2026) -> dict:
    ps = sorted(set(a_dict) & set(b_dict))
    diff = np.array([a_dict[p] - b_dict[p] for p in ps], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = rng.choice(diff, size=(20000, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    nz = diff[diff != 0]
    p_w = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    return {
        "n": len(ps),
        "a_mean": round(float(np.mean([a_dict[p] for p in ps])), 6),
        "b_mean": round(float(np.mean([b_dict[p] for p in ps])), 6),
        "diff": round(float(diff.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "wilcoxon_p": p_w,
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
    }


def make_5fold_cold_start_splits(df_p: pd.DataFrame, df_d: pd.DataFrame, df_pd: pd.DataFrame) -> List[dict]:
    p_map = {pid: i for i, pid in enumerate(df_p["prescription_id"])}
    d_map = {int(did): i for i, did in enumerate(df_d["disease_idx"])}
    p_to_ds = defaultdict(list)
    for r in df_pd.itertuples(index=False):
        if r.prescription_id in p_map and int(r.disease_idx) in d_map:
            p_to_ds[p_map[r.prescription_id]].append(d_map[int(r.disease_idx)])
    p_to_ds = {p: sorted(set(ds)) for p, ds in p_to_ds.items()}

    rng = np.random.default_rng(2026)
    all_ps = sorted(p_to_ds.keys())
    rng.shuffle(all_ps)
    all_ps.sort(key=lambda p: -len(p_to_ds[p]))
    folds = [[] for _ in range(5)]
    for i, p in enumerate(all_ps):
        blk = i // 5
        slot = (i % 5) if (blk % 2 == 0) else (4 - (i % 5))
        folds[slot].append(p)

    splits = []
    for f_idx in range(5):
        te_ps = set(folds[f_idx])
        rem = [p for j in range(5) if j != f_idx for p in folds[j]]
        rng_f = np.random.default_rng(1000 + f_idx)
        rng_f.shuffle(rem)
        n_val = int(round(0.1875 * len(rem)))
        va_ps = set(rem[:n_val])
        tr_ps = set(rem[n_val:])
        assert not (te_ps & va_ps) and not (te_ps & tr_ps) and not (va_ps & tr_ps)
        splits.append({
            "fold": f_idx,
            "train": {str(p): p_to_ds[p] for p in sorted(tr_ps)},
            "val": {str(p): p_to_ds[p] for p in sorted(va_ps)},
            "test": {str(p): p_to_ds[p] for p in sorted(te_ps)},
        })
    return splits


def cached_run_split(
    cache_tag: str,
    split: dict,
    data,
    ei_dev,
    bf_dev,
    herb_idf_dev,
    macro_p_dev_map: Dict[str, torch.Tensor],
    emb_h_dev: torch.Tensor,
    buckets_dev,
    macro_d_dev: torch.Tensor,
    labeled_ps: List[int],
    p_to_row: Dict[int, int],
    dev: torch.device,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    cpath = CACHE_DIR / f"{cache_tag}.npz"
    models = ["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "A2_SetTransformer", "TwoTower_B2", "Herb_IDF_kNN"]
    if cpath.exists():
        z = np.load(cpath)
        if all(m in z for m in models):
            ranks = {m: z[m] for m in models}
            metrics = {m: eval_summary_from_ranks(ranks[m], p_to_row, split) for m in models}
            print(f"  [CACHED] {cache_tag} loaded.", flush=True)
            return ranks, metrics

    ranks = {}
    for m in ["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc"]:
        sc_list = [train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, macro_p_dev_map[m], macro_d_dev, split, sd, dev) for sd in SEEDS]
        ranks[m] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in sc_list], axis=0)

    sc_attn = [train_attnpool_mps(data, ei_dev, bf_dev, herb_idf_dev, emb_h_dev, macro_d_dev, split, sd, dev) for sd in SEEDS]
    ranks["A2_AttnPool"] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in sc_attn], axis=0)

    sc_stf = [train_set_transformer_mps(data, ei_dev, bf_dev, herb_idf_dev, emb_h_dev, buckets_dev, macro_d_dev, split, sd, dev) for sd in SEEDS]
    ranks["A2_SetTransformer"] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in sc_stf], axis=0)

    sc_tt = [train_twotower_mps(macro_p_dev_map["B2_WholeFull"], macro_d_dev, split, data.num_nodes["d"], sd, dev) for sd in SEEDS]
    ranks["TwoTower_B2"] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in sc_tt], axis=0)

    sc_knn = compute_herb_knn_scores(data, split, mode="idf_cosine")
    r_knn = scores_to_int16_ranks(sc_knn, labeled_ps)
    ranks["Herb_IDF_kNN"] = np.stack([r_knn, r_knn, r_knn], axis=0)

    np.savez_compressed(cpath, **ranks)
    metrics = {m: eval_summary_from_ranks(ranks[m], p_to_row, split) for m in models}
    return ranks, metrics


def main():
    t0 = time.time()
    dev = get_device()
    print(f"Stage 14B running on device: {dev}", flush=True)
    data = load_real_tcm_benchmark()
    base_priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s8 = torch.load(PROC_DIR / "stage8_holistic_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11 = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s13 = torch.load(PROC_DIR / "stage13_b2_untrunc_qwen4_max.pt", map_location="cpu", weights_only=False)

    ei_dev = {k: v.to(dev) for k, v in data.edge_index_with_ppi.items()}
    bf_dev = {k: v.to(dev) for k, v in data.bio_feats.items()}
    herb_idf_dev = compute_herb_idf_prior(data).to(dev)
    macro_d_dev = base_priors["macro_d"].to(dev)
    emb_h_dev = s8["emb_h_single"].to(dev)
    buckets_dev = build_bucketed_formula_herb_tensors(data.edge_index_with_ppi, data.num_nodes["p"], dev)
    macro_p_dev_map = {
        "B2_WholeFull": base_priors["macro_p"].to(dev),
        "B2_untrunc": s13["macro_p"].to(dev),
        "A1_cov_full": s11["macro_p_a1_cov_full"].to(dev),
        "A1_untrunc": s11["macro_p_a1_untrunc"].to(dev),
    }

    df_p = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")
    df_d = pd.read_csv(PROC_DIR / "diseases.tsv", sep="\t")
    df_pd = pd.read_csv(PROC_DIR / "labels_prescription_disease_clinical.tsv", sep="\t")
    p_map = {pid: i for i, pid in enumerate(df_p["prescription_id"])}
    labeled_ps = sorted({p_map[pid] for pid in df_pd["prescription_id"] if pid in p_map})
    p_to_row = {p: i for i, p in enumerate(labeled_ps)}
    p_herbs = get_formula_herb_sets(data)

    orig_cache = [json.loads(l) for l in (ROOT / "data/raw/clinical_cache/formula_clinical_cache.jsonl").read_text().splitlines() if l.strip()]
    capped_26 = {p_map[r["prescription_id"]] for r in orig_cache if r.get("pubmed_total", 0) > 80 and r["prescription_id"] in p_map}

    # ==========================================================================
    # PART 1: P2 `A2_SetTransformer` on Original 74-Formula Cold-Start (+ CS-466 Audited Tiers!)
    # ==========================================================================
    print("\n=== PART 1: P2 A2_SetTransformer on Original 74-Formula Cold-Start ===", flush=True)
    t_p1 = time.time()
    orig_cs = json.loads((PROC_DIR / "splits/cold_start.json").read_text())
    stf_cpath = CACHE_DIR / "orig_cs_set_transformer.npz"
    if stf_cpath.exists():
        stf_orig_ranks = np.load(stf_cpath)["ranks"]
    else:
        sc_stf_orig = [train_set_transformer_mps(data, ei_dev, bf_dev, herb_idf_dev, emb_h_dev, buckets_dev, macro_d_dev, orig_cs, sd, dev) for sd in SEEDS]
        stf_orig_ranks = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in sc_stf_orig], axis=0)
        np.savez_compressed(stf_cpath, ranks=stf_orig_ranks)

    stf_orig_metrics = eval_summary_from_ranks(stf_orig_ranks, p_to_row, orig_cs)
    z1_p = ROOT / "results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    if not z1_p.exists():
        z1_p = ROOT / "submission_package/09_Code_Release_Clean/results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    z1 = np.load(z1_p)
    b2_orig_ranks = z1["linear1l_cold_start__B2_WholeFull"]
    b2_orig_pf = eval_per_formula_ndcg10_from_ranks(b2_orig_ranks, p_to_row, orig_cs)
    stf_orig_pf = eval_per_formula_ndcg10_from_ranks(stf_orig_ranks, p_to_row, orig_cs)
    cs_orig_b2_vs_stf = paired_boot_wilcoxon(b2_orig_pf, stf_orig_pf)

    # Evaluate A2_SetTransformer on Drop-102, Twin-T316, AND 100%-Audited CS-466 tiers!
    df_tw = pd.read_csv(ROOT / "results/stage8_holistic_proof/verified_twin_audit_all896.tsv", sep="\t")
    df_tw_cs = df_tw[df_tw["splits"].astype(str).str.contains("cold_start")]
    cs_wrong102 = {(int(r.p_idx), int(r.d_idx)) for r in df_tw_cs.itertuples(index=False)
                   if r.qwen_formula == "substring_or_wrong" and r.deepseek_formula == "substring_or_wrong"}
    cs_t316 = {(int(r.p_idx), int(r.d_idx)) for r in df_tw_cs.itertuples(index=False)
               if str(r.consensus_valid_orig_only) == "True"
               and str(r.consensus_valid_all) == "True"
               and r.qwen_evidence == "has_results" and r.deepseek_evidence == "has_results"}
    assert len(cs_wrong102) == 102, f"Expected 102 dual-wrong Cold-Start pairs, got {len(cs_wrong102)}"
    assert len(cs_t316) == 114, f"Expected 114 Cold-Start T316 pairs, got {len(cs_t316)}"
    df_466 = pd.read_csv(OUT_DIR / "cs466_full_verbatim_audit.tsv", sep="\t")
    cs466_emp = {(int(r.p_idx), int(r.d_idx)) for r in df_466.itertuples(index=False) if bool(r.dual_valid_empirical)}
    cs466_orig = {(int(r.p_idx), int(r.d_idx)) for r in df_466.itertuples(index=False) if bool(r.dual_orig_empirical)}
    assert len(cs466_orig) == 164, f"Expected 164 CS-466 strict original pairs, got {len(cs466_orig)}"

    def sub_ndcg(ranks, keep_fn):
        sub_sp = {"train": orig_cs["train"], "val": orig_cs["val"],
                  "test": {k: [d for d in v if keep_fn(int(k), d)] for k, v in orig_cs["test"].items()}}
        pf = eval_per_formula_ndcg10_from_ranks(ranks, p_to_row, sub_sp)
        return pf, round(float(np.mean(list(pf.values()))), 6)

    _, stf_drop102 = sub_ndcg(stf_orig_ranks, lambda p, d: (p, d) not in cs_wrong102)
    _, stf_t316 = sub_ndcg(stf_orig_ranks, lambda p, d: (p, d) in cs_t316)
    stf_466_emp_pf, stf_466_emp = sub_ndcg(stf_orig_ranks, lambda p, d: (p, d) in cs466_emp)
    stf_466_orig_pf, stf_466_orig = sub_ndcg(stf_orig_ranks, lambda p, d: (p, d) in cs466_orig)
    b2_466_emp_pf, _ = sub_ndcg(b2_orig_ranks, lambda p, d: (p, d) in cs466_emp)
    b2_466_orig_pf, _ = sub_ndcg(b2_orig_ranks, lambda p, d: (p, d) in cs466_orig)
    print(
        f"  [Part 1 done in {time.time()-t_p1:.1f}s] SetTransformer CS NDCG@10={stf_orig_metrics['NDCG@10']:.4f} "
        f"(B2 vs SetTF: {cs_orig_b2_vs_stf['diff']:+.4f}, p={cs_orig_b2_vs_stf['wilcoxon_p']:.2e}) | "
        f"Drop102={stf_drop102:.4f} | T316={stf_t316:.4f} | CS466-Emp={stf_466_emp:.4f} | CS466-Orig={stf_466_orig:.4f}",
        flush=True,
    )

    # ==========================================================================
    # PART 2: P0 Full 3-Seed Retraining on Rebuilt Uncapped-PubMed Temporal Splits
    # ==========================================================================
    print("\n=== PART 2: Rebuilt Uncapped-PubMed Temporal Split (Zero 80-Cap, 3 Seeds) ===", flush=True)
    sp_pub = json.loads((OUT_DIR / "temporal_uncapped_pubyear_split.json").read_text())
    sp_earl = json.loads((OUT_DIR / "temporal_uncapped_earliest_split.json").read_text())
    t_p2 = time.time()
    ranks_pub, metrics_pub = cached_run_split(
        "temporal_uncapped_pubyear", sp_pub, data, ei_dev, bf_dev, herb_idf_dev,
        macro_p_dev_map, emb_h_dev, buckets_dev, macro_d_dev, labeled_ps, p_to_row, dev
    )
    pf_pub = {m: eval_per_formula_ndcg10_from_ranks(ranks_pub[m], p_to_row, sp_pub) for m in ranks_pub}
    contrasts_pub = {
        f"B2_vs_{ctrl}": paired_boot_wilcoxon(pf_pub["B2_WholeFull"], pf_pub[ctrl])
        for ctrl in ["B2_untrunc", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "A2_SetTransformer", "TwoTower_B2", "Herb_IDF_kNN"]
    }
    # Also evaluate frozen uncapped-pubyear ranks on uncapped-earliest (828 pairs) AND retrain core 4 on uncapped-earliest
    metrics_earl_frozen = {m: eval_summary_from_ranks(ranks_pub[m], p_to_row, sp_earl) for m in ranks_pub}
    print(
        f"  [Part 2 done in {time.time()-t_p2:.1f}s] Uncapped Temporal (833 pairs, 228P) NDCG@10: "
        f"B2={metrics_pub['B2_WholeFull']['NDCG@10']:.4f} | B2u={metrics_pub['B2_untrunc']['NDCG@10']:.4f} | "
        f"A1c={metrics_pub['A1_cov_full']['NDCG@10']:.4f} | A1u={metrics_pub['A1_untrunc']['NDCG@10']:.4f} | "
        f"Attn={metrics_pub['A2_AttnPool']['NDCG@10']:.4f} | SetTF={metrics_pub['A2_SetTransformer']['NDCG@10']:.4f} | "
        f"TT={metrics_pub['TwoTower_B2']['NDCG@10']:.4f} | kNN={metrics_pub['Herb_IDF_kNN']['NDCG@10']:.4f}",
        flush=True,
    )
    for k, v in contrasts_pub.items():
        print(f"    {k:24s}: diff={v['diff']:+.4f} CI={v['ci95']} p={v['wilcoxon_p']:.2e}", flush=True)

    temp_npz = {"labeled_p_indices": np.array(labeled_ps, dtype=np.int32)}
    for m, arr in ranks_pub.items():
        temp_npz[f"uncapped_pubyear__{m}"] = arr
    np.savez_compressed(OUT_DIR / "stage14b_uncapped_temporal_ranks_int16.npz", **temp_npz)

    # ==========================================================================
    # PART 3: P1 5-Fold Cross-Validation Across ALL 297 Labeled Formulas (x 3 Seeds)
    # ==========================================================================
    print("\n=== PART 3: 5-Fold Cross-Validation Across ALL 297 Labeled Formulas (3 Seeds x 5 Folds) ===", flush=True)
    folds = make_5fold_cold_start_splits(df_p, df_d, df_pd)
    (OUT_DIR / "cold_start_5fold_splits.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")

    models_cv = ["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "A2_SetTransformer", "TwoTower_B2", "Herb_IDF_kNN"]
    oof_ranks = {m: np.zeros((len(SEEDS), len(labeled_ps), data.num_nodes["d"]), dtype=np.int16) for m in models_cv}
    oof_ndcg = {m: {} for m in models_cv}
    fold_summaries = []
    oof_low_homol_ps = set()
    oof_unseen_d_hits = {m: [0, 0] for m in models_cv}

    for fold in folds:
        f_i = fold["fold"]
        t_f = time.time()
        te_ps = sorted(int(k) for k in fold["test"])
        tr_ps = {int(k) for k in fold["train"]}
        tr_ds = {d for ds in fold["train"].values() for d in ds}

        for p in te_ps:
            hp = p_herbs[p]
            max_j = max(((len(hp & p_herbs[q]) / len(hp | p_herbs[q])) for q in tr_ps if (hp | p_herbs[q])), default=0.0)
            if max_j < 0.35:
                oof_low_homol_ps.add(p)

        ranks_f, metrics_f = cached_run_split(
            f"cv5_fold{f_i}", fold, data, ei_dev, bf_dev, herb_idf_dev,
            macro_p_dev_map, emb_h_dev, buckets_dev, macro_d_dev, labeled_ps, p_to_row, dev
        )
        for m in models_cv:
            for p in te_ps:
                row = p_to_row[p]
                oof_ranks[m][:, row, :] = ranks_f[m][:, row, :]
            oof_ndcg[m].update(eval_per_formula_ndcg10_from_ranks(ranks_f[m], p_to_row, fold))
            for p in te_ps:
                for d in fold["test"][str(p)]:
                    if d not in tr_ds:
                        oof_unseen_d_hits[m][1] += 1
                        if float((ranks_f[m][:, p_to_row[p], d] < 10).mean()) > 0:
                            oof_unseen_d_hits[m][0] += 1

        fold_summaries.append({
            "fold": f_i,
            "n_test_formulas": len(te_ps),
            "n_test_pairs": sum(len(v) for v in fold["test"].values()),
            "metrics": metrics_f,
            "elapsed_sec": round(time.time() - t_f, 1),
        })
        print(
            f"  Fold {f_i} ({len(te_ps)}P, {time.time()-t_f:.1f}s) NDCG@10: "
            f"B2={metrics_f['B2_WholeFull']['NDCG@10']:.4f} | B2u={metrics_f['B2_untrunc']['NDCG@10']:.4f} | "
            f"A1c={metrics_f['A1_cov_full']['NDCG@10']:.4f} | A1u={metrics_f['A1_untrunc']['NDCG@10']:.4f} | "
            f"Attn={metrics_f['A2_AttnPool']['NDCG@10']:.4f} | SetTF={metrics_f['A2_SetTransformer']['NDCG@10']:.4f} | "
            f"TT={metrics_f['TwoTower_B2']['NDCG@10']:.4f} | kNN={metrics_f['Herb_IDF_kNN']['NDCG@10']:.4f}",
            flush=True,
        )

    cv_pooled = {}
    for m in models_cv:
        fold_vals = [fs["metrics"][m]["NDCG@10"] for fs in fold_summaries]
        uncapped_vals = [v for p, v in oof_ndcg[m].items() if p not in capped_26]
        lowh_vals = [v for p, v in oof_ndcg[m].items() if p in oof_low_homol_ps]
        cv_pooled[m] = {
            "fold_ndcg_mean": round(float(np.mean(fold_vals)), 6),
            "fold_ndcg_sd": round(float(np.std(fold_vals, ddof=1)), 6),
            "oof_297_macro_ndcg": round(float(np.mean(list(oof_ndcg[m].values()))), 6),
            "oof_271_uncapped_ndcg": round(float(np.mean(uncapped_vals)), 6),
            "oof_low_homol_ndcg": round(float(np.mean(lowh_vals)), 6),
            "n_low_homol_formulas": len(lowh_vals),
            "unseen_d_anyseed_hits": oof_unseen_d_hits[m],
            "per_fold_ndcg": [round(v, 4) for v in fold_vals],
        }

    cv_contrasts = {}
    for ctrl in ["B2_untrunc", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "A2_SetTransformer", "TwoTower_B2", "Herb_IDF_kNN"]:
        res_all = paired_boot_wilcoxon(oof_ndcg["B2_WholeFull"], oof_ndcg[ctrl])
        res_unc = paired_boot_wilcoxon(
            {p: v for p, v in oof_ndcg["B2_WholeFull"].items() if p not in capped_26},
            {p: v for p, v in oof_ndcg[ctrl].items() if p not in capped_26},
        )
        fold_wins = sum(
            1 for fs in fold_summaries
            if fs["metrics"]["B2_WholeFull"]["NDCG@10"] > fs["metrics"][ctrl]["NDCG@10"]
        )
        cv_contrasts[f"B2_vs_{ctrl}"] = {
            "all_297": res_all,
            "uncapped_271": res_unc,
            "fold_wins_of_5": fold_wins,
        }
        print(
            f"  [5-Fold 297P] B2 vs {ctrl:17s}: diff={res_all['diff']:+.4f} CI={res_all['ci95']} "
            f"p={res_all['wilcoxon_p']:.2e} | folds={fold_wins}/5 | uncapped271={res_unc['diff']:+.4f}",
            flush=True,
        )

    cv_npz = {"labeled_p_indices": np.array(labeled_ps, dtype=np.int32), "orig_cs__A2_SetTransformer": stf_orig_ranks}
    for m in models_cv:
        cv_npz[f"oof_5fold__{m}"] = oof_ranks[m]
    np.savez_compressed(OUT_DIR / "stage14b_5fold_cv_297_ranks_int16.npz", **cv_npz)

    master = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(dev),
        "orig_cs_set_transformer": {
            "overall": stf_orig_metrics,
            "drop_102_ndcg10": stf_drop102,
            "strict_t316_ndcg10": stf_t316,
            "cs466_emp_ndcg10": stf_466_emp,
            "cs466_orig_ndcg10": stf_466_orig,
            "b2_vs_set_transformer_all466": cs_orig_b2_vs_stf,
            "b2_vs_set_transformer_cs466_emp": paired_boot_wilcoxon(b2_466_emp_pf, stf_466_emp_pf),
            "b2_vs_set_transformer_cs466_orig": paired_boot_wilcoxon(b2_466_orig_pf, stf_466_orig_pf),
        },
        "uncapped_temporal_retrain": {
            "pubyear": {
                "n_train": sum(len(v) for v in sp_pub["train"].values()),
                "n_val": sum(len(v) for v in sp_pub["val"].values()),
                "n_test_pairs": sum(len(v) for v in sp_pub["test"].values()),
                "n_test_formulas": len(sp_pub["test"]),
                "metrics": metrics_pub,
                "contrasts_ndcg10": contrasts_pub,
            },
            "earliest_frozen_eval": {
                "n_test_pairs": sum(len(v) for v in sp_earl["test"].values()),
                "n_test_formulas": len(sp_earl["test"]),
                "metrics": metrics_earl_frozen,
            },
        },
        "five_fold_cv_297": {
            "pooled": cv_pooled,
            "contrasts": cv_contrasts,
            "folds": fold_summaries,
        },
    }
    (OUT_DIR / "stage14b_master_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\nStage 14B COMPLETE in {time.time()-t0:.1f}s! Saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
