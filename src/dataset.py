"""
Real-World TCMHIN + STRING PPI Dataset Loader, Bio-Attribute Encoder,
and Leakage-Free Sparse Multi-Hop Community Builder.

Strict Anti-Leakage Invariant:
  - Graph edges & community matrices use ONLY:
      P-H, H-I, I-T, T-T (STRING PPI), D-T (Jensen DISEASES).
  - ZERO P-D clinical labels ever touch graph construction, bio-features,
    or community matrices!
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

PROC_DIR = os.path.join(_REPO_ROOT, "/data/processed".lstrip("/"))


@dataclass
class RealTCMBenchmark:
    num_nodes: Dict[str, int]
    edge_index_no_ppi: Dict[Tuple[str, str, str], torch.Tensor]
    edge_index_with_ppi: Dict[Tuple[str, str, str], torch.Tensor]
    bio_feats: Dict[str, torch.Tensor]
    comm_mats_no_ppi: Dict[str, torch.Tensor]
    comm_mats_with_ppi: Dict[str, torch.Tensor]
    netprox_scores: np.ndarray  # Unsupervised Barabasi PPI-module cosine similarity [N_p, N_d]
    p_names_cn: List[str]
    h_names_cn: List[str]
    d_names: List[str]
    t_symbols: List[str]
    splits: Dict[str, Dict[str, Dict[int, Set[int]]]]


def _scipy_to_torch_sparse(mat: sp.csr_matrix) -> torch.Tensor:
    coo = mat.tocoo()
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=coo.shape).coalesce()


def _idf_weight_csr(A: sp.csr_matrix) -> sp.csr_matrix:
    """Inverse-document-frequency column weighting: down-weights ubiquitous hubs (e.g. 甘草 47.8%)."""
    A = A.tocsr().astype(np.float32)
    df = np.asarray((A > 0).sum(axis=0)).ravel().astype(np.float32)
    idf = np.log((A.shape[0] + 1.0) / (df + 1.0)) + 1.0
    return A.multiply(idf[None, :]).tocsr()


def _row_topk_and_l1_norm(M: sp.csr_matrix, top_k: int = 0) -> sp.csr_matrix:
    M = M.tocsr().astype(np.float32)
    rows, cols, vals = [], [], []
    for r in range(M.shape[0]):
        start, end = M.indptr[r], M.indptr[r + 1]
        if start == end:
            continue
        c_idx = M.indices[start:end]
        v_arr = M.data[start:end]
        if top_k > 0 and len(v_arr) > top_k:
            keep = np.argpartition(-v_arr, top_k)[:top_k]
            c_idx = c_idx[keep]
            v_arr = v_arr[keep]
        s = float(v_arr.sum())
        if s > 1e-12:
            rows.append(np.full(len(c_idx), r, dtype=np.int32))
            cols.append(c_idx)
            vals.append(v_arr / s)
    if not rows:
        return sp.csr_matrix(M.shape, dtype=np.float32)
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=M.shape,
        dtype=np.float32,
    )


def _prune_ppi_top_k(
    ppi_edge_index: torch.Tensor, num_t: int, ppi_scores_df: pd.DataFrame, t_map: Dict[str, int], top_k: int = 12
) -> torch.Tensor:
    """
    Prune STRING PPI for HGT message passing to top-k highest-confidence neighbors per protein
    (prevents UBC/TP53 mega-hub over-smoothing and accelerates multi-head attention 4x).
    Full 184k PPI is still used in sparse PPI-diffused community matrices!
    """
    adj: Dict[int, List[Tuple[float, int]]] = {i: [] for i in range(num_t)}
    for r in ppi_scores_df.itertuples(index=False):
        u = t_map.get(r.gene_a)
        v = t_map.get(r.gene_b)
        if u is not None and v is not None:
            sc = float(r.combined_score)
            adj[u].append((sc, v))
            adj[v].append((sc, u))
    src_l, dst_l = [], []
    for u, nbrs in adj.items():
        if len(nbrs) > top_k:
            nbrs.sort(key=lambda x: -x[0])
            nbrs = nbrs[:top_k]
        for _, v in nbrs:
            src_l.append(u)
            dst_l.append(v)
    return torch.tensor([src_l, dst_l], dtype=torch.long)


def _build_bio_features(
    df_h: pd.DataFrame,
    df_i: pd.DataFrame,
    df_t: pd.DataFrame,
    df_d: pd.DataFrame,
    A_ph: sp.csr_matrix,
    A_hi: sp.csr_matrix,
    A_it: sp.csr_matrix,
    A_dt: sp.csr_matrix,
    A_ppi: sp.csr_matrix,
) -> Dict[str, torch.Tensor]:
    """
    Construct strictly leakage-free domain biological features:
      - Herb: SymMap v2.0 四气五味 (Properties) + 归经 (Meridians) + 功效分类 (Class) + log-degree
      - Ingredient: OB_score, log(MW), log-herb-deg, log-target-deg
      - Target: in_tcm_targets, log-I-deg, log-PPI-deg, log-D-deg
      - Disease: log-target-deg, has_mesh
      - Prescription: IDF-weighted average of herb bio-features (inductive anchor!)
    """
    # 1. Herb TCM properties multi-hot
    vocab_prop, vocab_mer, vocab_cls = {}, {}, {}

    def split_tokens(val):
        if pd.isna(val) or not str(val).strip():
            return []
        s = str(val).replace("，", ",").replace("、", ",").replace("；", ",")
        return [tok.strip() for tok in s.split(",") if tok.strip()]

    for col, vocab in [
        ("properties_cn", vocab_prop),
        ("meridians_cn", vocab_mer),
        ("class_cn", vocab_cls),
    ]:
        for v in df_h[col]:
            for tok in split_tokens(v):
                if tok not in vocab:
                    vocab[tok] = len(vocab)

    n_h = len(df_h)
    dim_h = len(vocab_prop) + len(vocab_mer) + len(vocab_cls) + 2
    X_h = np.zeros((n_h, dim_h), dtype=np.float32)
    h_deg_p = np.log1p(np.asarray(A_ph.sum(axis=0)).ravel())
    h_deg_i = np.log1p(np.asarray(A_hi.sum(axis=1)).ravel())
    o1 = len(vocab_prop)
    o2 = o1 + len(vocab_mer)
    o3 = o2 + len(vocab_cls)
    for idx, r in enumerate(df_h.itertuples(index=False)):
        for tok in split_tokens(r.properties_cn):
            X_h[idx, vocab_prop[tok]] = 1.0
        for tok in split_tokens(r.meridians_cn):
            X_h[idx, o1 + vocab_mer[tok]] = 1.0
        for tok in split_tokens(r.class_cn):
            X_h[idx, o2 + vocab_cls[tok]] = 1.0
        X_h[idx, o3] = h_deg_p[idx] / (h_deg_p.max() + 1e-6)
        X_h[idx, o3 + 1] = h_deg_i[idx] / (h_deg_i.max() + 1e-6)

    # 2. Prescription inductive bio-feature = IDF-weighted herb attribute profile + num_herbs
    M_ph_idf = _row_topk_and_l1_norm(_idf_weight_csr(A_ph))
    p_bio = M_ph_idf @ X_h
    p_deg = np.log1p(np.asarray(A_ph.sum(axis=1)).ravel())[:, None]
    X_p = np.hstack([p_bio, p_deg / (p_deg.max() + 1e-6)]).astype(np.float32)

    # 3. Ingredient bio-features
    ob = df_i["ob_score"].fillna(df_i["ob_score"].median()).to_numpy(dtype=np.float32) / 100.0
    mw = np.log1p(df_i["mol_weight"].fillna(df_i["mol_weight"].median()).to_numpy(dtype=np.float32))
    mw = mw / (mw.max() + 1e-6)
    i_deg_h = np.log1p(np.asarray(A_hi.sum(axis=0)).ravel())
    i_deg_t = np.log1p(np.asarray(A_it.sum(axis=1)).ravel())
    X_i = np.stack(
        [
            ob,
            mw,
            df_i["ob_score"].notna().to_numpy(dtype=np.float32),
            i_deg_h / (i_deg_h.max() + 1e-6),
            i_deg_t / (i_deg_t.max() + 1e-6),
        ],
        axis=1,
    ).astype(np.float32)

    # 4. Target bio-features
    t_deg_i = np.log1p(np.asarray(A_it.sum(axis=0)).ravel())
    t_deg_ppi = np.log1p(np.asarray(A_ppi.sum(axis=1)).ravel())
    t_deg_d = np.log1p(np.asarray(A_dt.sum(axis=0)).ravel())
    X_t = np.stack(
        [
            df_t["in_tcm_targets"].to_numpy(dtype=np.float32),
            t_deg_i / (t_deg_i.max() + 1e-6),
            t_deg_ppi / (t_deg_ppi.max() + 1e-6),
            t_deg_d / (t_deg_d.max() + 1e-6),
        ],
        axis=1,
    ).astype(np.float32)

    # 5. Disease bio-features
    d_deg_t = np.log1p(np.asarray(A_dt.sum(axis=1)).ravel())
    has_mesh = (df_d["mesh_ids"].fillna("").astype(str) != "").to_numpy(dtype=np.float32)
    X_d = np.stack([d_deg_t / (d_deg_t.max() + 1e-6), has_mesh], axis=1).astype(np.float32)

    return {
        "p": torch.tensor(X_p, dtype=torch.float32),
        "h": torch.tensor(X_h, dtype=torch.float32),
        "i": torch.tensor(X_i, dtype=torch.float32),
        "t": torch.tensor(X_t, dtype=torch.float32),
        "d": torch.tensor(X_d, dtype=torch.float32),
    }


def load_real_tcm_benchmark(ppi_top_k_hgt: int = 12) -> RealTCMBenchmark:
    g = torch.load(f"{PROC_DIR}/benchmark_graph_compact.pt", weights_only=False)
    num_nodes = g["num_nodes"]
    n_p, n_h, n_i, n_t, n_d = (
        num_nodes["p"],
        num_nodes["h"],
        num_nodes["i"],
        num_nodes["t"],
        num_nodes["d"],
    )

    df_h = pd.read_csv(f"{PROC_DIR}/herbs.tsv", sep="\t")
    df_i = pd.read_csv(f"{PROC_DIR}/ingredients.tsv", sep="\t")
    df_t_all = pd.read_csv(f"{PROC_DIR}/targets.tsv", sep="\t")
    df_t = df_t_all.set_index("gene_symbol").loc[g["t_symbols"]].reset_index()
    df_d = pd.read_csv(f"{PROC_DIR}/diseases.tsv", sep="\t")
    df_ppi = pd.read_csv(f"{PROC_DIR}/edges_target_ppi.tsv", sep="\t")

    ei = g["edge_index"]

    def ei_to_csr(key, rows, cols):
        arr = ei[key].numpy()
        return sp.csr_matrix((np.ones(arr.shape[1], dtype=np.float32), (arr[0], arr[1])), shape=(rows, cols))

    A_ph = ei_to_csr(("p", "has_h", "h"), n_p, n_h)
    A_hi = ei_to_csr(("h", "has_i", "i"), n_h, n_i)
    A_it = ei_to_csr(("i", "targets", "t"), n_i, n_t)
    A_dt = ei_to_csr(("d", "related_t", "t"), n_d, n_t)
    A_ppi = ei_to_csr(("t", "ppi", "t"), n_t, n_t)

    # Row-normalized transition matrices for multi-hop & PPI RWR diffusion
    def row_norm(A: sp.csr_matrix) -> sp.csr_matrix:
        deg = np.asarray(A.sum(axis=1)).ravel()
        inv_deg = np.where(deg > 0, 1.0 / deg, 0.0).astype(np.float32)
        return sp.diags(inv_deg) @ A

    # 1. Build IDF-weighted multi-hop prescription & disease communities (STRICTLY NO P-D!)
    W_ph = _idf_weight_csr(A_ph)
    M_ph = _row_topk_and_l1_norm(W_ph)

    W_pi = _idf_weight_csr(W_ph @ row_norm(A_hi))
    M_pi = _row_topk_and_l1_norm(W_pi, top_k=30)

    W_pt = _idf_weight_csr(M_pi @ row_norm(A_it))
    M_pt = _row_topk_and_l1_norm(W_pt, top_k=50)

    W_dt = _idf_weight_csr(A_dt)
    M_dt = _row_topk_and_l1_norm(W_dt, top_k=60)

    # 2. Barabasi Network Medicine PPI Diffusion (1-step RWR over full 184k STRING PPI!)
    A_ppi_norm = row_norm(A_ppi)
    M_pt_ppi = _row_topk_and_l1_norm(0.70 * M_pt + 0.30 * (M_pt @ A_ppi_norm), top_k=80)
    M_dt_ppi = _row_topk_and_l1_norm(0.70 * M_dt + 0.30 * (M_dt @ A_ppi_norm), top_k=80)

    # Unsupervised Network Proximity baseline: cosine similarity of PPI-diffused target modules
    def l2_norm_rows(M: sp.csr_matrix) -> sp.csr_matrix:
        norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        inv = np.where(norms > 1e-12, 1.0 / norms, 0.0).astype(np.float32)
        return sp.diags(inv) @ M

    netprox_scores = (l2_norm_rows(M_pt_ppi) @ l2_norm_rows(M_dt_ppi).T).toarray().astype(np.float32)

    comm_mats_no_ppi = {
        "M_ph": _scipy_to_torch_sparse(M_ph),
        "M_pi": _scipy_to_torch_sparse(M_pi),
        "M_pt": _scipy_to_torch_sparse(M_pt),
        "M_dt": _scipy_to_torch_sparse(M_dt),
    }
    comm_mats_with_ppi = {
        "M_ph": _scipy_to_torch_sparse(M_ph),
        "M_pi": _scipy_to_torch_sparse(M_pi),
        "M_pt": _scipy_to_torch_sparse(M_pt_ppi),
        "M_dt": _scipy_to_torch_sparse(M_dt_ppi),
    }

    # Pruned high-confidence PPI edges for efficient HGT attention message passing
    t_map = {sym: idx for idx, sym in enumerate(g["t_symbols"])}
    ppi_pruned = _prune_ppi_top_k(ei[("t", "ppi", "t")], n_t, df_ppi, t_map, top_k=ppi_top_k_hgt)

    edge_index_no_ppi = {k: v for k, v in ei.items() if k != ("t", "ppi", "t")}
    edge_index_with_ppi = dict(edge_index_no_ppi)
    edge_index_with_ppi[("t", "ppi", "t")] = ppi_pruned

    bio_feats = _build_bio_features(df_h, df_i, df_t, df_d, A_ph, A_hi, A_it, A_dt, A_ppi)

    # Load all 3 official leakage-free splits
    splits = {}
    for sp_name in ["warm", "cold_start", "temporal"]:
        raw = json.load(open(f"{PROC_DIR}/splits/{sp_name}.json"))
        splits[sp_name] = {
            part: {int(k): set(int(d) for d in v) for k, v in raw[part].items()}
            for part in ["train", "val", "test"]
        }

    return RealTCMBenchmark(
        num_nodes=num_nodes,
        edge_index_no_ppi=edge_index_no_ppi,
        edge_index_with_ppi=edge_index_with_ppi,
        bio_feats=bio_feats,
        comm_mats_no_ppi=comm_mats_no_ppi,
        comm_mats_with_ppi=comm_mats_with_ppi,
        netprox_scores=netprox_scores,
        p_names_cn=g["p_names_cn"],
        h_names_cn=g["h_names_cn"],
        d_names=g["d_names"],
        t_symbols=g["t_symbols"],
        splits=splits,
    )
