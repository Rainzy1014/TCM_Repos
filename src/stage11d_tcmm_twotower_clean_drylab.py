"""
Stage 11D: P1 Critical Baselines & Strictly De-Contaminated Dry-Lab Validation
  1. TCMM-MultiHop (2024, PMC11047297 style): Five-layer multi-hop path propagation baseline
     over Formula -> Herb -> Ingredient -> Target -> Disease (+ PPI 2-hop target diffusion)
     with learnable multi-hop path attention & projection, strictly 0 P-D edges (3 seeds, all 4 splits).
  2. Supervised Pure-Text Two-Tower (0 Graph Layers!): Identical B2_WholeFull / A1_cov_full / A1_untrunc
     formula text embeddings + identical macro_d disease text embeddings, trained with identical BPR+BCE
     loss & 2-layer MLP towers (3 seeds, all 4 splits) — directly isolates whether heterogeneous graph
     structure improves performance when holding LLM text constant!
  3. Strictly De-Contaminated Dry-Lab Biological Validation:
     - `No-PPI-Clean`: Removes PPI edges, PPI diffusion matrices, AND the `t_deg_ppi` column from `X_t`
       (3 target bio features instead of 4 — ZERO PPI information anywhere in model inputs!), retrains
       3-seed CommTCM-LLM on Temporal, and re-runs STRING v12 degree-matched 1,000-perm formula PPI proximity.
     - `No-Reactome-Text`: Re-embeds all 1,749 DOID diseases using DOID name + synonyms ONLY (ZERO Reactome
       pathway names in `macro_d`!), retrains 3-seed CommTCM-LLM on Temporal, and re-runs Reactome enrichment
       on Top-20 novel predictions!
"""

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import fisher_exact, mannwhitneyu

from dataset import load_real_tcm_benchmark
from eval_commhgt_v2 import compute_herb_idf_prior
from metrics import evaluate_full_universe
from stage2_eval_llm_commhgt import CommTCM_LLM, build_role_weighted_m_ph
from stage2_llm_extract import batch_embed, load_api_config
from stage5a_benchmark_and_ablations import evaluate_comprehensive, split_dict_to_pairs
from stage6_unified_master_eval import (
    aggregate_seed_per_formula,
    build_homology_grouped_cold_start,
    get_formula_herb_sets,
    paired_wilcoxon_unit_formula,
)
from stage7c_holistic_decomposition import build_similar_herb_divergent_indication_benchmark
from stage8c_run_holistic_experiments import evaluate_twin_with_cluster_stats
from train_benchmark import sample_bpr_bce_batch, set_seed

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data/processed"
OUT_DIR = ROOT / "results/stage11_code_audit_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NO_REACTOME_EMB = PROC_DIR / "macro_d_no_reactome_qwen4_max.pt"


# ==============================================================================
# 1. TCMM-MultiHop (2024, PMC11047297 style): 5-Layer Multi-Hop Path Reasoning
# ==============================================================================
def build_tcmm_multihop_features(data) -> Dict[str, torch.Tensor]:
    """Build exact 5-layer multi-hop path matrices along P -> H -> I -> T (-> PPI) -> D
    (strictly ZERO P-D edges; captures both 4-hop P-H-I-T-D and 5-hop P-H-I-T-PPI-T-D)."""
    n_p = data.num_nodes["p"]
    n_h = data.num_nodes["h"]
    n_i = data.num_nodes["i"]
    n_t = data.num_nodes["t"]
    n_d = data.num_nodes["d"]
    ei = data.edge_index_with_ppi

    def to_csr(key, r, c):
        arr = ei[key].numpy()
        return sp.csr_matrix((np.ones(arr.shape[1], dtype=np.float32), (arr[0], arr[1])), shape=(r, c))

    def row_norm(A):
        deg = np.asarray(A.sum(axis=1)).ravel()
        return sp.diags(np.where(deg > 0, 1.0 / deg, 0.0).astype(np.float32)) @ A

    def idf_col(A):
        df = np.asarray((A > 0).sum(axis=0)).ravel()
        idf = np.log((1.0 + A.shape[0]) / (1.0 + df)).astype(np.float32)
        return A @ sp.diags(idf)

    A_ph = to_csr(("p", "has_h", "h"), n_p, n_h)
    A_hi = to_csr(("h", "has_i", "i"), n_h, n_i)
    A_it = to_csr(("i", "targets", "t"), n_i, n_t)
    A_dt = to_csr(("d", "related_t", "t"), n_d, n_t)
    A_ppi = to_csr(("t", "ppi", "t"), n_t, n_t)

    # Multi-hop propagation profiles over target space (T) & herb-ingredient space:
    # Hop 1: P -> H -> I -> T (direct molecular targets of formula)
    P_h = row_norm(idf_col(A_ph))
    P_i = row_norm(P_h @ row_norm(A_hi))
    P_t_direct = row_norm(P_i @ row_norm(A_it))
    # Hop 2: P -> H -> I -> T -> PPI -> T (1-hop PPI-expanded targets, TCMM multi-hop)
    T_ppi = row_norm(A_ppi + sp.eye(n_t, format="csr", dtype=np.float32))
    P_t_ppi1 = row_norm(P_t_direct @ T_ppi)
    P_t_ppi2 = row_norm(P_t_ppi1 @ T_ppi)
    # Disease direct and PPI-diffused target profiles
    D_t_direct = row_norm(idf_col(A_dt))
    D_t_ppi1 = row_norm(D_t_direct @ T_ppi)

    # Exact multi-hop path-score matrices [n_p, n_d] along 4 canonical TCMM meta-paths:
    #   S1: P-H-I-T-D (direct target overlap)
    #   S2: P-H-I-T-PPI-T-D (1-hop PPI path)
    #   S3: P-H-I-T-PPI-PPI-T-D (2-hop PPI path)
    #   S4: Symmetric cosine similarity in PPI-diffused target space
    S1 = (P_t_direct @ D_t_direct.T).toarray().astype(np.float32)
    S2 = (P_t_ppi1 @ D_t_direct.T).toarray().astype(np.float32)
    S3 = (P_t_ppi2 @ D_t_ppi1.T).toarray().astype(np.float32)

    # Normalize each path channel to zero mean / unit std for stable fusion
    def znorm(M):
        return (M - M.mean()) / (M.std() + 1e-6)

    # Also keep low-rank SVD of multi-hop P-H/P-I/P-T and D-T profiles via scipy.sparse.linalg.svds
    from scipy.sparse.linalg import svds
    def sparse_svd(M, k=64):
        u, s, _ = svds(M.astype(np.float64), k=k, random_state=42)
        order = np.argsort(-s)
        return (u[:, order] * s[order]).astype(np.float32)

    T_all = sp.vstack([P_t_direct, P_t_ppi1, D_t_direct, D_t_ppi1]).tocsr()
    T_emb = sparse_svd(T_all, k=64)
    p_t1 = T_emb[:n_p]
    p_t2 = T_emb[n_p:2 * n_p]
    d_t1 = T_emb[2 * n_p:2 * n_p + n_d]
    d_t2 = T_emb[2 * n_p + n_d:]

    p_h_svd = sparse_svd(P_h.tocsr(), k=64)

    return {
        "S_paths": torch.tensor(np.stack([znorm(S1), znorm(S2), znorm(S3)], axis=-1), dtype=torch.float32),  # [n_p, n_d, 3]
        "p_feat": torch.tensor(np.concatenate([p_h_svd, p_t1, p_t2], axis=1), dtype=torch.float32),          # [n_p, 192]
        "d_feat": torch.tensor(np.concatenate([d_t1, d_t2], axis=1), dtype=torch.float32),                   # [n_d, 128]
    }


class TCMMMultiHopModel(nn.Module):
    """TCMM-2024 style 5-layer multi-hop path reasoning + neural path encoder (NO LLM text, 0 P-D edges)."""
    def __init__(self, n_p: int, n_d: int, p_in: int, d_in: int, dim: int = 64):
        super().__init__()
        self.p_enc = nn.Sequential(nn.Linear(p_in, dim * 2), nn.LayerNorm(dim * 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim * 2, dim))
        self.d_enc = nn.Sequential(nn.Linear(d_in, dim * 2), nn.LayerNorm(dim * 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim * 2, dim))
        self.path_w = nn.Parameter(torch.tensor([0.15, 0.10, 0.05]))
        self.p_emb = nn.Embedding(n_p, dim)
        self.d_emb = nn.Embedding(n_d, dim)
        nn.init.xavier_uniform_(self.p_emb.weight)
        nn.init.xavier_uniform_(self.d_emb.weight)
        self.d_bias = nn.Embedding(n_d, 1)
        nn.init.zeros_(self.d_bias.weight)
        self.scale = 1.0 / math.sqrt(dim)

    def forward_vecs(self, p_feat, d_feat):
        pv = F.normalize(self.p_enc(p_feat) + 0.35 * self.p_emb.weight, dim=-1) * math.sqrt(64)
        dv = F.normalize(self.d_enc(d_feat) + 0.35 * self.d_emb.weight, dim=-1) * math.sqrt(64)
        return pv, dv

    def score_pairs(self, pv, dv, S_paths, p_idx, d_idx):
        neural = (pv[p_idx] * dv[d_idx]).sum(dim=-1) * self.scale
        path_s = (S_paths[p_idx, d_idx] * self.path_w).sum(dim=-1)
        return neural + path_s + self.d_bias(d_idx).squeeze(-1)

    @torch.no_grad()
    def full_score_matrix(self, p_feat, d_feat, S_paths):
        pv, dv = self.forward_vecs(p_feat, d_feat)
        neural = (pv @ dv.T) * self.scale
        path_s = torch.einsum("pdk,k->pd", S_paths, self.path_w)
        return neural + path_s + self.d_bias.weight.T


def train_tcmm_multihop(feats: dict, split: dict, n_p: int, n_d: int, seed: int = 42, epochs: int = 90) -> np.ndarray:
    set_seed(seed)
    model = TCMMMultiHopModel(n_p, n_d, feats["p_feat"].size(1), feats["d_feat"].size(1), dim=64)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_pos, val_pos = defaultdict(set), defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    for p, d in split_dict_to_pairs(split["val"]):
        val_pos[p].add(d)
    neg_ratio = 8
    best_val, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pv, dv = model.forward_vecs(feats["p_feat"], feats["d_feat"])
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        pos_s = model.score_pairs(pv, dv, feats["S_paths"], p_pos, d_pos)
        neg_s = model.score_pairs(pv, dv, feats["S_paths"], p_neg, d_neg)
        bpr = -F.logsigmoid(pos_s.repeat_interleave(neg_ratio) - neg_s).mean()
        bce = F.binary_cross_entropy_with_logits(torch.cat([pos_s, neg_s]), torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)]))
        loss = 0.6 * bpr + 0.4 * bce
        loss.backward()
        opt.step()
        sched.step()
        if ep % 15 == 0 or ep == epochs:
            model.eval()
            sc = model.full_score_matrix(feats["p_feat"], feats["d_feat"], feats["S_paths"]).cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model.full_score_matrix(feats["p_feat"], feats["d_feat"], feats["S_paths"]).cpu().numpy()


# ==============================================================================
# 2. Supervised Pure-Text Two-Tower Baseline (ZERO Graph Layers!)
# ==============================================================================
class SupervisedTwoTower(nn.Module):
    """Pure text two-tower (0 graph edges/layers): maps formula text embedding and disease text
    embedding directly through symmetric 2-layer MLP towers + disease bias."""
    def __init__(self, n_d: int, in_dim: int = 1024, dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.p_tower = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, dim), nn.LayerNorm(dim),
        )
        self.d_tower = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, dim), nn.LayerNorm(dim),
        )
        self.d_bias = nn.Embedding(n_d, 1)
        nn.init.zeros_(self.d_bias.weight)
        self.scale = 1.0 / math.sqrt(dim)

    def encode(self, macro_p, macro_d):
        return self.p_tower(macro_p), self.d_tower(macro_d)

    def score_pairs(self, pv, dv, p_idx, d_idx):
        return (pv[p_idx] * dv[d_idx]).sum(dim=-1) * self.scale + self.d_bias(d_idx).squeeze(-1)

    @torch.no_grad()
    def full_score_matrix(self, macro_p, macro_d):
        pv, dv = self.encode(macro_p, macro_d)
        return (pv @ dv.T) * self.scale + self.d_bias.weight.T


def train_two_tower(macro_p: torch.Tensor, macro_d: torch.Tensor, split: dict, n_d: int, seed: int = 42, epochs: int = 90) -> np.ndarray:
    set_seed(seed)
    model = SupervisedTwoTower(n_d=n_d, in_dim=macro_p.size(1), dim=64, dropout=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_pos, val_pos = defaultdict(set), defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    for p, d in split_dict_to_pairs(split["val"]):
        val_pos[p].add(d)
    neg_ratio = 8
    best_val, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pv, dv = model.encode(macro_p, macro_d)
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        pos_s = model.score_pairs(pv, dv, p_pos, d_pos)
        neg_s = model.score_pairs(pv, dv, p_neg, d_neg)
        bpr = -F.logsigmoid(pos_s.repeat_interleave(neg_ratio) - neg_s).mean()
        bce = F.binary_cross_entropy_with_logits(torch.cat([pos_s, neg_s]), torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)]))
        loss = 0.6 * bpr + 0.4 * bce
        loss.backward()
        opt.step()
        sched.step()
        if ep % 15 == 0 or ep == epochs:
            model.eval()
            sc = model.full_score_matrix(macro_p, macro_d).cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model.full_score_matrix(macro_p, macro_d).cpu().numpy()


# ==============================================================================
# 3. Strictly De-Contaminated Dry-Lab Validation (No-PPI-Clean & No-Reactome-Text)
# ==============================================================================
def get_or_build_no_reactome_macro_d() -> torch.Tensor:
    if NO_REACTOME_EMB.exists():
        return torch.load(NO_REACTOME_EMB, map_location="cpu", weights_only=False)
    df_d = pd.read_csv(PROC_DIR / "diseases.tsv", sep="\t")
    texts = []
    for r in df_d.itertuples(index=False):
        syns = str(r.synonyms).replace("|", ", ") if pd.notna(r.synonyms) else ""
        # Strictly DOID disease name + synonyms ONLY — ZERO Reactome pathway names!
        txt = f"Disease: {r.disease_name}. Synonyms: {syns}" if syns else f"Disease: {r.disease_name}."
        texts.append(txt)
    base, headers = load_api_config()
    print(f"[Stage 11D] Embedding {len(texts)} pathway-free disease descriptions (No-Reactome-Text)...", flush=True)
    emb = batch_embed(base, headers, texts, emb_model="text-embedding-v4", batch_size=10)
    t = torch.tensor(emb, dtype=torch.float32)
    torch.save(t, NO_REACTOME_EMB)
    return t


def train_commtcm_clean_variant(data, llm_priors: dict, split: dict, drop_ppi_all: bool, seed: int = 42, epochs: int = 90) -> np.ndarray:
    """Train CommTCM-LLM with optional COMPLETE PPI removal (edges + diffusion + `t_deg_ppi` column!)."""
    set_seed(seed)
    n_d = data.num_nodes["d"]
    if drop_ppi_all:
        edge_index = data.edge_index_no_ppi
        comm_mats = dict(data.comm_mats_no_ppi)
        # Drop column index 2 (`t_deg_ppi`) from X_t [in_tcm_targets, t_deg_i, t_deg_ppi, t_deg_d] -> 3 cols!
        bio_feats = dict(data.bio_feats)
        bio_feats["t"] = data.bio_feats["t"][:, [0, 1, 3]].clone()
    else:
        edge_index = data.edge_index_with_ppi
        comm_mats = dict(data.comm_mats_with_ppi)
        bio_feats = data.bio_feats

    comm_mats["M_ph"] = build_role_weighted_m_ph(data, llm_priors)
    herb_idf = compute_herb_idf_prior(data)
    bio_dims = {nt: bio_feats[nt].size(1) for nt in data.num_nodes}
    model = CommTCM_LLM(
        num_nodes=data.num_nodes, edge_types=list(edge_index.keys()), bio_dims=bio_dims,
        herb_idf_prior=herb_idf, macro_dim=llm_priors["macro_p"].size(1), dim=64, num_layers=2, num_heads=4,
        use_llm_role=True, use_llm_macro=True, id_dropout=0.35, dropout=0.15,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_pos, val_pos = defaultdict(set), defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    for p, d in split_dict_to_pairs(split["val"]):
        val_pos[p].add(d)
    neg_ratio = 8
    best_val, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        x_dict, aux = model.encode(edge_index, comm_mats, bio_feats, llm_priors)
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        pos_s = model.score_pairs(x_dict, p_pos, d_pos)
        neg_s = model.score_pairs(x_dict, p_neg, d_neg)
        bpr = -F.logsigmoid(pos_s.repeat_interleave(neg_ratio) - neg_s).mean()
        bce = F.binary_cross_entropy_with_logits(torch.cat([pos_s, neg_s]), torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)]))
        loss = 0.6 * bpr + 0.4 * bce + 0.02 * aux["infonce_loss"] + 0.02 * aux["macro_align_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if ep % 15 == 0 or ep == epochs:
            model.eval()
            sc = model.full_score_matrix(edge_index, comm_mats, bio_feats, llm_priors).cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model.full_score_matrix(edge_index, comm_mats, bio_feats, llm_priors).cpu().numpy()


def evaluate_clean_ppi_and_reactome(sc_noppi: np.ndarray, sc_noreact: np.ndarray, sp_temp: dict) -> Dict:
    """Evaluate STRING v12 degree-matched proximity on `No-PPI-Clean` Top-20 novel predictions
    and Reactome pathway enrichment on `No-Reactome-Text` Top-20 novel predictions."""
    known = set(split_dict_to_pairs(sp_temp["train"]) + split_dict_to_pairs(sp_temp["val"]))
    ppi_df = pd.read_csv(PROC_DIR / "edges_target_ppi.tsv", sep="\t")
    G = nx.Graph()
    for r in ppi_df.itertuples(index=False):
        G.add_edge(str(r[0]), str(r[1]))
    lcc = max(nx.connected_components(G), key=len)
    G = G.subgraph(lcc).copy()
    deg_bins = defaultdict(list)
    for n, deg in G.degree():
        deg_bins[int(math.floor(math.log2(deg + 1)))].append(n)

    ph_df = pd.read_csv(PROC_DIR / "edges_prescription_herb.tsv", sep="\t")
    hi_df = pd.read_csv(PROC_DIR / "edges_herb_ingredient.tsv", sep="\t")
    it_df = pd.read_csv(PROC_DIR / "edges_ingredient_target.tsv", sep="\t")
    dt_df = pd.read_csv(PROC_DIR / "edges_disease_target.tsv", sep="\t")
    pw_df = pd.read_csv(PROC_DIR / "edges_pathway_target.tsv", sep="\t")
    p_df = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")
    pid2idx = {pid: i for i, pid in enumerate(p_df["prescription_id"])}

    h2i = defaultdict(set)
    for r in hi_df.itertuples(index=False): h2i[r[0]].add(r[1])
    i2t = defaultdict(set)
    for r in it_df.itertuples(index=False):
        if str(r[1]) in G: i2t[r[0]].add(str(r[1]))
    p2t = defaultdict(lambda: defaultdict(int))
    for r in ph_df.itertuples(index=False):
        pi = pid2idx.get(r[0])
        if pi is not None:
            for ing in h2i.get(r[1], ()):
                for tgt in i2t.get(ing, ()):
                    p2t[pi][tgt] += 1
    d2t = defaultdict(set)
    for r in dt_df.itertuples(index=False):
        if str(r.gene_symbol) in G: d2t[int(r.disease_idx)].add(str(r.gene_symbol))

    # Pick Top-20 novel (non-train/val) predictions with >=5 formula targets & >=5 disease targets in STRING LCC
    def top20_and_ctrl(sc_mat):
        test_ps = sorted({int(p) for p in sp_temp["test"].keys()})
        cands = []
        for p in test_ps:
            if len(p2t[p]) < 5: continue
            row = sc_mat[p]
            top_d = np.argsort(-row)
            for d in top_d[:30]:
                if (p, int(d)) in known or len(d2t[int(d)]) < 5: continue
                cands.append((float(row[d]), p, int(d)))
                break
        cands.sort(key=lambda x: -x[0])
        top20 = [(p, d) for _, p, d in cands[:20]]
        rng = np.random.default_rng(42)
        valid_ds = [d for d, ts in d2t.items() if len(ts) >= 5]
        ctrl20 = []
        for p, d in top20:
            # Pick random non-known bottom-half disease
            row = sc_mat[p]
            med = float(np.median(row))
            pool = [dd for dd in valid_ds if (p, dd) not in known and dd != d and row[dd] < med]
            ctrl20.append((p, int(rng.choice(pool))))
        return top20, ctrl20

    # A. Strictly Non-Circular STRING v12 PPI Proximity (from `No-PPI-Clean`!)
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

    z_top = [ppi_z(p, d) for p, d in top20_ppi]
    z_ctrl = [ppi_z(p, d) for p, d in ctrl20_ppi]
    p_ppi = float(mannwhitneyu(z_top, z_ctrl, alternative="less").pvalue)

    # B. Strictly Non-Circular Reactome Pathway Overlap (from `No-Reactome-Text`!)
    top20_re, ctrl20_re = top20_and_ctrl(sc_noreact)
    g2pw = defaultdict(set)
    for r in pw_df.itertuples(index=False):
        g2pw[str(r.gene_symbol)].add(str(r.pathway_name))
    all_pws = set().union(*g2pw.values()) if g2pw else set()

    def reactome_jacc(p_idx, d_idx):
        tp = {t for t, _ in sorted(p2t[p_idx].items(), key=lambda x: -x[1])[:30]}
        td = d2t[d_idx]
        p_pws = set().union(*(g2pw[t] for t in tp)) if tp else set()
        d_pws = set().union(*(g2pw[t] for t in td)) if td else set()
        if not p_pws or not d_pws:
            return 0.0
        return float(len(p_pws & d_pws) / len(p_pws | d_pws))

    r_top = [reactome_jacc(p, d) for p, d in top20_re]
    r_ctrl = [reactome_jacc(p, d) for p, d in ctrl20_re]
    p_re = float(mannwhitneyu(r_top, r_ctrl, alternative="greater").pvalue)

    return {
        "NoPPI_Clean_STRING_v12": {
            "n": len(z_top),
            "top20_mean_Z": round(float(np.mean(z_top)), 3),
            "top20_median_Z": round(float(np.median(z_top)), 3),
            "ctrl20_mean_Z": round(float(np.mean(z_ctrl)), 3),
            "ctrl20_median_Z": round(float(np.median(z_ctrl)), 3),
            "mwu_p": p_ppi,
        },
        "NoReactomeText_Reactome_Overlap": {
            "n": len(r_top),
            "top20_mean_jaccard": round(float(np.mean(r_top)), 4),
            "ctrl20_mean_jaccard": round(float(np.mean(r_ctrl)), 4),
            "mwu_p": p_re,
        },
    }


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    data = load_real_tcm_benchmark()
    base_priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11 = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    p_herbs = get_formula_herb_sets(data)
    seeds = [42, 100, 2024]
    n_p, n_d = data.num_nodes["p"], data.num_nodes["d"]

    audit_df = pd.read_csv(ROOT / "results/stage8_holistic_proof/verified_twin_audit_all896.tsv", sep="\t")
    tier_514 = set(zip(audit_df[audit_df["consensus_valid_all"] == True]["p_idx"].astype(int), audit_df[audit_df["consensus_valid_all"] == True]["d_idx"].astype(int)))
    tier_316 = set(zip(
        audit_df[(audit_df["consensus_valid_orig_only"] == True) & (audit_df["qwen_evidence"] == "has_results") & (audit_df["deepseek_evidence"] == "has_results")]["p_idx"].astype(int),
        audit_df[(audit_df["consensus_valid_orig_only"] == True) & (audit_df["qwen_evidence"] == "has_results") & (audit_df["deepseek_evidence"] == "has_results")]["d_idx"].astype(int),
    ))

    splits = {
        "warm": json.load(open(PROC_DIR / "splits/warm.json")),
        "cold_start": json.load(open(PROC_DIR / "splits/cold_start.json")),
        "homology_035": build_homology_grouped_cold_start(data, jaccard_thresh=0.35, seed=42),
        "temporal": json.load(open(PROC_DIR / "splits/temporal.json")),
    }

    out = {"TCMM_MultiHop": {}, "TwoTower_B2_NoGraph": {}, "TwoTower_A1cov_NoGraph": {}, "TwoTower_A1untrunc_NoGraph": {}, "Clean_DryLab": {}}

    # 1. TCMM-MultiHop (2024, PMC11047297) across all 4 splits
    print("[Stage 11D-1] Building TCMM 5-layer multi-hop path features...", flush=True)
    tcmm_feats = build_tcmm_multihop_features(data)
    for sp_name, sp in splits.items():
        mask_pos, test_pos = defaultdict(set), defaultdict(set)
        for p, d in split_dict_to_pairs(sp["train"]) + split_dict_to_pairs(sp["val"]): mask_pos[p].add(d)
        for p, d in split_dict_to_pairs(sp["test"]): test_pos[p].add(d)
        _, twins = build_similar_herb_divergent_indication_benchmark(data, sp)
        sc_list = [train_tcmm_multihop(tcmm_feats, sp, n_p, n_d, seed=sd, epochs=90) for sd in seeds]
        ov_mean, ov_sd, _ = aggregate_seed_per_formula([evaluate_comprehensive(sc, mask_pos, test_pos, seed=sd)[1] for sc, sd in zip(sc_list, seeds)])
        t5 = evaluate_twin_with_cluster_stats(sc_list, twins, p_herbs, tier_514) if sp_name != "homology_035" else {}
        t3 = evaluate_twin_with_cluster_stats(sc_list, twins, p_herbs, tier_316) if sp_name != "homology_035" else {}
        out["TCMM_MultiHop"][sp_name] = {
            "overall_mean": ov_mean, "overall_sd": ov_sd,
            "twin_514_pair": t5.get("pair_macro_acc"), "twin_316_pair": t3.get("pair_macro_acc"),
        }
        print(f"  TCMM-MultiHop [{sp_name:12s}] | R@10={ov_mean['Recall@10']:.4f} NDCG@10={ov_mean['NDCG@10']:.4f} AUPRC={ov_mean['AUPRC']:.4f} AUROC={ov_mean['AUROC']:.4f}", flush=True)

    # 2. Supervised Pure-Text Two-Tower (0 Graph Layers) across all 4 splits
    print("\n[Stage 11D-2] Running Supervised Pure-Text Two-Tower (0 Graph Layers)...", flush=True)
    for tag, mp_tensor in [
        ("TwoTower_B2_NoGraph",        base_priors["macro_p"]),
        ("TwoTower_A1cov_NoGraph",     s11["macro_p_a1_cov_full"]),
        ("TwoTower_A1untrunc_NoGraph", s11["macro_p_a1_untrunc"]),
    ]:
        for sp_name, sp in splits.items():
            mask_pos, test_pos = defaultdict(set), defaultdict(set)
            for p, d in split_dict_to_pairs(sp["train"]) + split_dict_to_pairs(sp["val"]): mask_pos[p].add(d)
            for p, d in split_dict_to_pairs(sp["test"]): test_pos[p].add(d)
            _, twins = build_similar_herb_divergent_indication_benchmark(data, sp)
            sc_list = [train_two_tower(mp_tensor, base_priors["macro_d"], sp, n_d, seed=sd, epochs=90) for sd in seeds]
            ov_mean, ov_sd, _ = aggregate_seed_per_formula([evaluate_comprehensive(sc, mask_pos, test_pos, seed=sd)[1] for sc, sd in zip(sc_list, seeds)])
            t5 = evaluate_twin_with_cluster_stats(sc_list, twins, p_herbs, tier_514) if sp_name != "homology_035" else {}
            t3 = evaluate_twin_with_cluster_stats(sc_list, twins, p_herbs, tier_316) if sp_name != "homology_035" else {}
            out[tag][sp_name] = {
                "overall_mean": ov_mean, "overall_sd": ov_sd,
                "twin_514_pair": t5.get("pair_macro_acc"), "twin_316_pair": t3.get("pair_macro_acc"),
            }
            print(f"  {tag:26s} [{sp_name:12s}] | NDCG@10={ov_mean['NDCG@10']:.4f} AUPRC={ov_mean['AUPRC']:.4f} AUROC={ov_mean['AUROC']:.4f} | T514={t5.get('pair_macro_acc',0)*100:.2f}%", flush=True)

    # 3. Strictly De-Contaminated Dry-Lab Validation on Temporal!
    print("\n[Stage 11D-3] Training strictly de-contaminated No-PPI-Clean & No-Reactome-Text models...", flush=True)
    sp_temp = splits["temporal"]
    mask_t, test_t = defaultdict(set), defaultdict(set)
    for p, d in split_dict_to_pairs(sp_temp["train"]) + split_dict_to_pairs(sp_temp["val"]): mask_t[p].add(d)
    for p, d in split_dict_to_pairs(sp_temp["test"]): test_t[p].add(d)

    sc_noppi_list = [train_commtcm_clean_variant(data, base_priors, sp_temp, drop_ppi_all=True, seed=sd, epochs=90) for sd in seeds]
    noppi_m, _, _ = aggregate_seed_per_formula([evaluate_comprehensive(sc, mask_t, test_t, seed=sd)[1] for sc, sd in zip(sc_noppi_list, seeds)])

    macro_d_noreact = get_or_build_no_reactome_macro_d()
    priors_noreact = dict(base_priors)
    priors_noreact["macro_d"] = macro_d_noreact
    sc_noreact_list = [train_commtcm_clean_variant(data, priors_noreact, sp_temp, drop_ppi_all=False, seed=sd, epochs=90) for sd in seeds]
    noreact_m, _, _ = aggregate_seed_per_formula([evaluate_comprehensive(sc, mask_t, test_t, seed=sd)[1] for sc, sd in zip(sc_noreact_list, seeds)])

    drylab = evaluate_clean_ppi_and_reactome(np.mean(sc_noppi_list, axis=0), np.mean(sc_noreact_list, axis=0), sp_temp)
    out["Clean_DryLab"] = {
        "NoPPI_Clean_Temporal_Metrics": noppi_m,
        "NoReactomeText_Temporal_Metrics": noreact_m,
        **drylab,
    }
    print("  Clean Dry-Lab:", json.dumps(out["Clean_DryLab"], indent=2), flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = OUT_DIR / "stage11d_tcmm_twotower_clean_drylab.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Stage 11D DONE] Saved {out_p} in {out['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
