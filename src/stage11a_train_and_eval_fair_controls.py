"""
Stage 11A-2: Train & Evaluate ALL Guaranteed-0%-Missing-Herb Per-Herb Controls vs. Whole-Formula Semantics
             Across Warm, Cold-Start, Homology<0.35, and Temporal (3 seeds: 42, 100, 2024).

Controls compared on IDENTICAL backbones, splits, disease text (`macro_d`), and training budget:
  - C1_Graph_Only       : Herbs + molecular graph + log-IDF only (zero text)
  - A1_cov_mech         : 100% herb-covered per-herb concat calibrated to B1 length (0/1,294 missing)
  - A1_cov_full         : 100% herb-covered per-herb concat calibrated to B2 length (0/1,294 missing)
  - A1_cov_full_rand    : Randomized herb-order repeat of A1_cov_full (0/1,294 missing)
  - A1_untrunc          : Completely untruncated full per-herb concat (mean 219.5 chars > B2 192.4; 0/1,294 missing)
  - A2_MeanPool         : Isolated single-herb embeddings mean-pooled (0/1,294 missing)
  - A2_AttnPool         : Learnable gated attention set-pooling over isolated single-herb embeddings (0/1,294 missing)
  - B1_PureMech         : Pure whole-formula mechanism text (no role tags, no synergy pairs)
  - B2_WholeFull        : Full whole-formula compatibility + synergy + mechanism text
  - C3_Full             : B2_WholeFull + explicit LLM contextual roles (on CommTCM & 1L-Linear)

Also evaluates ALL 3 verification tiers (514 Text-Verified / 403 Dual-Empirical / 316 Unmodified-Original Empirical),
recognition stratification (Top-1 / Top-5), originally-complete vs originally-truncated twin-pair stratification,
and masked vs unmasked twin ranking sensitivity, saving 3-seed score matrices for Stage 11B/11C reuse!
"""

import json
import math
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
from stage2_eval_llm_commhgt import CommTCM_LLM, build_role_weighted_m_ph
from stage5a_benchmark_and_ablations import evaluate_comprehensive, split_dict_to_pairs
from stage6_unified_master_eval import (
    aggregate_seed_per_formula,
    build_homology_grouped_cold_start,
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
    compute_formula_families,
    eval_subset_excl,
    evaluate_twin_with_cluster_stats,
    paired_cluster_contrast,
)
from train_benchmark import sample_bpr_bce_batch, set_seed

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data/processed"
OUT_DIR = ROOT / "results/stage11_code_audit_revision"
MAT_DIR = OUT_DIR / "score_mats_3seed"
MAT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Learnable Gated Attention Set-Pooling over Isolated Single-Herb Embeddings (A2_AttnPool)
# ==============================================================================
class HerbAttnSetPool(nn.Module):
    """Permutation-invariant learnable gated attention pooling over isolated single-herb embeddings
    {e_h : h in H_p} (0% truncation, zero cross-herb LLM interaction)."""
    def __init__(self, in_dim: int = 1024, hidden_dim: int = 128, out_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.h_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())
        self.attn_v = nn.Linear(out_dim, hidden_dim)
        self.attn_u = nn.Linear(out_dim, hidden_dim)
        self.attn_w = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, emb_h_single: torch.Tensor, ei_hp: torch.Tensor, n_p: int) -> torch.Tensor:
        h_feat = self.h_proj(emb_h_single)  # [n_h, out_dim]
        h_idx, p_idx = ei_hp[0], ei_hp[1]
        eh = h_feat[h_idx]  # [E, out_dim]
        logits = self.attn_w(torch.tanh(self.attn_v(eh)) * torch.sigmoid(self.attn_u(eh))).squeeze(-1)
        # Numerically stable segment softmax per formula p
        max_per_p = torch.full((n_p,), -1e9, device=logits.device, dtype=logits.dtype)
        max_per_p.scatter_reduce_(0, p_idx, logits, reduce="amax", include_self=True)
        exp_l = torch.exp(logits - max_per_p[p_idx])
        denom = torch.zeros(n_p, device=logits.device, dtype=logits.dtype)
        denom.scatter_add_(0, p_idx, exp_l)
        alpha = exp_l / (denom[p_idx] + 1e-8)
        out = torch.zeros((n_p, h_feat.size(1)), device=h_feat.device, dtype=h_feat.dtype)
        out.scatter_add_(0, p_idx.unsqueeze(-1).expand_as(eh), eh * alpha.unsqueeze(-1))
        return out


class LinearHGTAttnPool(nn.Module):
    """Exact 1L-Linear HGT backbone using HerbAttnSetPool instead of fixed macro_p_proj."""
    def __init__(self, num_nodes, edge_types, bio_dims, herb_idf_prior, macro_dim=1024, dim=64, num_layers=2, num_heads=4, dropout=0.15):
        super().__init__()
        self.node_types = list(num_nodes.keys())
        self.n_p = num_nodes["p"]
        self.emb = nn.ModuleDict({nt: nn.Embedding(n, dim) for nt, n in num_nodes.items()})
        for e in self.emb.values():
            nn.init.xavier_uniform_(e.weight)
        self.bio_proj = nn.ModuleDict({nt: nn.Sequential(nn.Linear(bio_dims[nt], dim), nn.GELU()) for nt in self.node_types})
        self.herb_pool = HerbAttnSetPool(in_dim=macro_dim, hidden_dim=128, out_dim=dim, dropout=0.2)
        self.macro_d_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(macro_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.register_buffer("herb_idf_prior", herb_idf_prior)
        self.layers = nn.ModuleList([
            RoleGuidedHGTLayer(self.node_types, edge_types, dim, num_heads=num_heads, use_role_bias=True, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.d_bias = nn.Embedding(num_nodes["d"], 1)
        nn.init.zeros_(self.d_bias.weight)
        self.scale = 1.0 / math.sqrt(dim)

    def encode(self, edge_index, bio_feats, emb_h_single, macro_d):
        p_sem = self.herb_pool(emb_h_single, edge_index[("h", "in_p", "p")], self.n_p)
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
    def full_score_matrix(self, edge_index, bio_feats, emb_h_single, macro_d):
        pv, dv = self.encode(edge_index, bio_feats, emb_h_single, macro_d)
        return (pv @ dv.T) * self.scale + self.d_bias.weight.T


class CommTCMAttnPool(nn.Module):
    """Exact CommTCM_LLM backbone (use_llm_role=False, use_llm_macro=True) replacing static macro_p_proj
    with learnable permutation-invariant HerbAttnSetPool over isolated single-herb embeddings."""
    def __init__(self, base_model: CommTCM_LLM, macro_dim=1024, dim=64):
        super().__init__()
        self.core = base_model
        self.core.macro_p_proj = nn.Identity()
        self.herb_pool = HerbAttnSetPool(in_dim=macro_dim, hidden_dim=128, out_dim=dim, dropout=0.2)

    def encode_with_pool(self, edge_index, comm_mats, bio_feats, emb_h_single, macro_d):
        p_sem = self.herb_pool(emb_h_single, edge_index[("h", "in_p", "p")], self.core.emb["p"].num_embeddings)
        dummy_priors = {"macro_p": p_sem, "macro_d": macro_d, "role_edge_zscore": None}
        return self.core.encode(edge_index, comm_mats, bio_feats, dummy_priors)

    @torch.no_grad()
    def full_score_matrix(self, edge_index, comm_mats, bio_feats, emb_h_single, macro_d):
        p_sem = self.herb_pool(emb_h_single, edge_index[("h", "in_p", "p")], self.core.emb["p"].num_embeddings)
        dummy_priors = {"macro_p": p_sem, "macro_d": macro_d, "role_edge_zscore": None}
        return self.core.full_score_matrix(edge_index, comm_mats, bio_feats, dummy_priors)


def train_attn_pool(backbone: str, data, emb_h_single: torch.Tensor, macro_d: torch.Tensor, split: dict, seed: int, epochs: int = 90) -> np.ndarray:
    set_seed(seed)
    n_d = data.num_nodes["d"]
    edge_index = data.edge_index_with_ppi
    comm_mats = dict(data.comm_mats_with_ppi)
    bio_dims = {nt: data.bio_feats[nt].size(1) for nt in data.num_nodes}
    herb_idf = compute_herb_idf_prior(data)

    train_pos, val_pos = defaultdict(set), defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    for p, d in split_dict_to_pairs(split["val"]):
        val_pos[p].add(d)

    if backbone == "linear1l":
        model = LinearHGTAttnPool(data.num_nodes, list(edge_index.keys()), bio_dims, herb_idf, macro_dim=emb_h_single.size(1))
    else:
        base = CommTCM_LLM(
            num_nodes=data.num_nodes, edge_types=list(edge_index.keys()), bio_dims=bio_dims,
            herb_idf_prior=herb_idf, macro_dim=emb_h_single.size(1), dim=64, num_layers=2, num_heads=4,
            use_llm_role=False, use_llm_macro=True, id_dropout=0.35, dropout=0.15,
        )
        model = CommTCMAttnPool(base, macro_dim=emb_h_single.size(1), dim=64)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    neg_ratio = 8
    best_val, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        if backbone == "linear1l":
            pv, dv = model.encode(edge_index, data.bio_feats, emb_h_single, macro_d)
            pos_s = model.score_pairs(pv, dv, p_pos, d_pos)
            neg_s = model.score_pairs(pv, dv, p_neg, d_neg)
            aux_loss = 0.0
        else:
            x_dict, aux = model.encode_with_pool(edge_index, comm_mats, data.bio_feats, emb_h_single, macro_d)
            pos_s = model.core.score_pairs(x_dict, p_pos, d_pos)
            neg_s = model.core.score_pairs(x_dict, p_neg, d_neg)
            aux_loss = 0.02 * aux["infonce_loss"] + 0.02 * aux["macro_align_loss"]
        bpr = -F.logsigmoid(pos_s.repeat_interleave(neg_ratio) - neg_s).mean()
        all_s = torch.cat([pos_s, neg_s], dim=0)
        all_y = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)], dim=0)
        bce = F.binary_cross_entropy_with_logits(all_s, all_y)
        loss = 0.6 * bpr + 0.4 * bce + aux_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if ep % 15 == 0 or ep == epochs:
            model.eval()
            sc = (model.full_score_matrix(edge_index, data.bio_feats, emb_h_single, macro_d) if backbone == "linear1l"
                  else model.full_score_matrix(edge_index, comm_mats, data.bio_feats, emb_h_single, macro_d)).cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    sc = (model.full_score_matrix(edge_index, data.bio_feats, emb_h_single, macro_d) if backbone == "linear1l"
          else model.full_score_matrix(edge_index, comm_mats, data.bio_feats, emb_h_single, macro_d)).cpu().numpy()
    return sc


def evaluate_twin_masked_sensitivity(
    sc_list: List[np.ndarray],
    twin_triples: List[Tuple],
    p_herbs: Dict[int, Set[int]],
    mask_pos: Dict[int, Set[int]],
    allowed_pd: Set[Tuple[int, int]] = None,
) -> Dict:
    """Same as evaluate_twin_with_cluster_stats, EXCEPT masks train+val positives (-1e9) before
    computing per-formula disease ranks (directly answering reviewer comment on masked vs raw ranking)."""
    masked_list = []
    for sc in sc_list:
        m = sc.astype(np.float64).copy()
        for p, ds in mask_pos.items():
            for d in ds:
                m[p, d] = -1e9
        masked_list.append(m)
    return evaluate_twin_with_cluster_stats(masked_list, twin_triples, p_herbs, allowed_pd)


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    data = load_real_tcm_benchmark()
    base_priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s8 = torch.load(PROC_DIR / "stage8_holistic_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11 = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    p_herbs = get_formula_herb_sets(data)
    seeds = [42, 100, 2024]

    # Load 896 audit ledger and construct ALL 3 strict tiers:
    #   Tier A (514): text-verified (formula+disease primary, no substring collision)
    #   Tier B (403): dual-LLM consensus empirical (`has_results` from BOTH qwen4-max & deepseek-v3)
    #   Tier C (316): strict unmodified original formula + dual-LLM consensus empirical (`has_results`)
    audit_df = pd.read_csv(ROOT / "results/stage8_holistic_proof/verified_twin_audit_all896.tsv", sep="\t")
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
    print(f"[Stage 11A] Verification tiers: 514={len(tier_514)}, 403_emp={len(tier_403)}, 316_orig_emp={len(tier_316)}", flush=True)

    # Identify which formulas had >=1 missing herb in OLD A1-full / A1-mech (for originally-complete vs truncated stratification!)
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    h_names = g["h_names_cn"]
    old_a1_full_missing = {p: {h for h in p_herbs[p] if h_names[h] not in s8["herb_concat_matched_full_texts"][p]} for p in range(data.num_nodes["p"])}
    old_a1_mech_missing = {p: {h for h in p_herbs[p] if h_names[h] not in s8["herb_concat_matched_mech_texts"][p]} for p in range(data.num_nodes["p"])}

    # Build splits (including Homology < 0.35!)
    splits = {
        "warm": json.load(open(PROC_DIR / "splits/warm.json")),
        "cold_start": json.load(open(PROC_DIR / "splits/cold_start.json")),
        "temporal": json.load(open(PROC_DIR / "splits/temporal.json")),
        "homology_035": build_homology_grouped_cold_start(data, jaccard_thresh=0.35, seed=42),
    }

    # Conditions to run (all 100% fair zero-drop controls + reference anchors)
    def make_priors(key: str):
        p = dict(base_priors)
        if key == "B2_WholeFull":
            pass
        elif key == "B1_PureMech":
            p["macro_p"] = s8["macro_p_pure_mech"].clone()
        elif key == "A2_MeanPool":
            p["macro_p"] = s8["macro_p_herb_pool_mean"].clone()
        elif key == "A1_cov_mech":
            p["macro_p"] = s11["macro_p_a1_cov_mech"].clone()
        elif key == "A1_cov_full":
            p["macro_p"] = s11["macro_p_a1_cov_full"].clone()
        elif key == "A1_cov_full_rand":
            p["macro_p"] = s11["macro_p_a1_cov_full_rand"].clone()
        elif key == "A1_untrunc":
            p["macro_p"] = s11["macro_p_a1_untrunc"].clone()
        elif key == "Old_A1_full":
            p["macro_p"] = s8["macro_p_herb_concat_full"].clone()
        return p

    # Experiments grid: exact paper settings + Homology<0.35 B2 fill-in!
    exp_grid = [
        ("commtcm_warm",          "commtcm",  "warm",         ["C1_Graph_Only", "A1_cov_mech", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        ("commtcm_cold_start",    "commtcm",  "cold_start",   ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        ("linear1l_cold_start",   "linear1l", "cold_start",   ["C1_Graph_Only", "A1_cov_mech", "A1_cov_full", "A1_cov_full_rand", "A1_untrunc", "A2_MeanPool", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        ("linear1l_temporal",     "linear1l", "temporal",     ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
        ("linear1l_homology_035", "linear1l", "homology_035", ["C1_Graph_Only", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "B1_PureMech", "B2_WholeFull"]),
    ]

    summary = {"seeds": seeds, "experiments": {}}

    for exp_name, backbone, sp_name, cond_list in exp_grid:
        sp = splits[sp_name]
        mask_pos = defaultdict(set)
        for p, d in split_dict_to_pairs(sp["train"]) + split_dict_to_pairs(sp["val"]):
            mask_pos[p].add(d)
        test_pos = defaultdict(set)
        for p, d in split_dict_to_pairs(sp["test"]):
            test_pos[p].add(d)
        excl_pos, twin_triples = build_similar_herb_divergent_indication_benchmark(data, sp)
        train_fn = train_linear1l_condition if backbone == "linear1l" else train_commtcm_condition

        print(f"\n================ {exp_name} ({backbone} | {sp_name}) ================", flush=True)
        exp_out = {"conditions": {}, "contrasts": {}}
        ov_pfs = {}
        tw_514, tw_403, tw_316, tw_514_masked = {}, {}, {}, {}
        ex_514_pf, ex_403_pf, ex_316_pf = {}, {}, {}
        sc_cache = {}

        for cname in cond_list:
            tc = time.time()
            mat_path = MAT_DIR / f"{exp_name}__{cname}.npy"
            if mat_path.exists():
                sc_arr = np.load(mat_path)
                sc_list = [sc_arr[i] for i in range(len(seeds))]
            else:
                sc_list = []
                for sd in seeds:
                    if cname == "C1_Graph_Only":
                        sc = train_fn(data, base_priors, sp, use_llm_macro=False, use_llm_role=False, seed=sd, epochs=90)
                    elif cname == "A2_AttnPool":
                        sc = train_attn_pool(backbone, data, s8["emb_h_single"], base_priors["macro_d"], sp, seed=sd, epochs=90)
                    else:
                        pr = make_priors(cname)
                        sc = train_fn(data, pr, sp, use_llm_macro=True, use_llm_role=False, seed=sd, epochs=90)
                    sc_list.append(sc)
                np.save(mat_path, np.stack(sc_list, axis=0).astype(np.float32))
            sc_cache[cname] = sc_list

            ov_seed_pfs = [evaluate_comprehensive(sc, mask_pos, test_pos, seed=sd)[1] for sc, sd in zip(sc_list, seeds)]
            ov_mean, ov_sd, ov_pf = aggregate_seed_per_formula(ov_seed_pfs)
            ov_pfs[cname] = ov_pf

            t514 = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, tier_514) if sp_name != "homology_035" else {}
            t403 = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, tier_403) if sp_name != "homology_035" else {}
            t316 = evaluate_twin_with_cluster_stats(sc_list, twin_triples, p_herbs, tier_316) if sp_name != "homology_035" else {}
            t514_m = evaluate_twin_masked_sensitivity(sc_list, twin_triples, p_herbs, mask_pos, tier_514) if sp_name != "homology_035" else {}
            tw_514[cname], tw_403[cname], tw_316[cname], tw_514_masked[cname] = t514, t403, t316, t514_m

            e514, pf514 = eval_subset_excl(sc_list, mask_pos, excl_pos, tier_514) if sp_name != "homology_035" else ({}, {})
            e403, pf403 = eval_subset_excl(sc_list, mask_pos, excl_pos, tier_403) if sp_name != "homology_035" else ({}, {})
            e316, pf316 = eval_subset_excl(sc_list, mask_pos, excl_pos, tier_316) if sp_name != "homology_035" else ({}, {})
            ex_514_pf[cname], ex_403_pf[cname], ex_316_pf[cname] = pf514, pf403, pf316

            def strip(d):
                return {k: v for k, v in d.items() if not k.startswith("per_")}

            exp_out["conditions"][cname] = {
                "overall_mean": ov_mean,
                "overall_sd": ov_sd,
                "excl_514": e514,
                "excl_403_emp": e403,
                "excl_316_orig_emp": e316,
                "twin_514": strip(t514),
                "twin_403_emp": strip(t403),
                "twin_316_orig_emp": strip(t316),
                "twin_514_masked": strip(t514_m),
            }
            print(
                f"  {cname:18s} | OV NDCG={ov_mean['NDCG@10']:.4f} AUC={ov_mean['AUROC']:.4f}"
                + (f" | T514={t514.get('pair_macro_acc',0)*100:.2f}% T403={t403.get('pair_macro_acc',0)*100:.2f}% T316={t316.get('pair_macro_acc',0)*100:.2f}% (Mask={t514_m.get('pair_macro_acc',0)*100:.2f}%)" if t514 else "")
                + f" ({time.time()-tc:.1f}s)",
                flush=True,
            )

        # Pairwise contrasts against ALL fair per-herb controls!
        pairs_to_test = [
            ("B1_vs_A1covMech",    "B1_PureMech",  "A1_cov_mech"),
            ("B2_vs_A1covFull",    "B2_WholeFull", "A1_cov_full"),
            ("B2_vs_A1covRand",    "B2_WholeFull", "A1_cov_full_rand"),
            ("B2_vs_A1untrunc",    "B2_WholeFull", "A1_untrunc"),
            ("B2_vs_A2AttnPool",   "B2_WholeFull", "A2_AttnPool"),
            ("B2_vs_A2MeanPool",   "B2_WholeFull", "A2_MeanPool"),
            ("B1_vs_A1untrunc",    "B1_PureMech",  "A1_untrunc"),
            ("B1_vs_A2AttnPool",   "B1_PureMech",  "A2_AttnPool"),
            ("A1covFull_vs_C1",    "A1_cov_full",  "C1_Graph_Only"),
            ("A1untrunc_vs_C1",    "A1_untrunc",   "C1_Graph_Only"),
        ]
        for lbl, ca, cb in pairs_to_test:
            if ca not in ov_pfs or cb not in ov_pfs:
                continue
            cdict = {
                "overall_ndcg10": paired_wilcoxon_unit_formula(ov_pfs[ca], ov_pfs[cb], "NDCG@10"),
                "overall_auroc": paired_wilcoxon_unit_formula(ov_pfs[ca], ov_pfs[cb], "AUROC"),
            }
            if sp_name != "homology_035":
                cdict["excl_514_ndcg10"] = paired_wilcoxon_unit_formula(ex_514_pf[ca], ex_514_pf[cb], "NDCG@10")
                cdict["excl_403_ndcg10"] = paired_wilcoxon_unit_formula(ex_403_pf[ca], ex_403_pf[cb], "NDCG@10")
                cdict["excl_316_ndcg10"] = paired_wilcoxon_unit_formula(ex_316_pf[ca], ex_316_pf[cb], "NDCG@10")
                cdict["twin_514_pair"] = paired_cluster_contrast(tw_514[ca].get("per_pair", {}), tw_514[cb].get("per_pair", {}))
                cdict["twin_514_family"] = paired_cluster_contrast(tw_514[ca].get("per_family", {}), tw_514[cb].get("per_family", {}))
                cdict["twin_403_pair"] = paired_cluster_contrast(tw_403[ca].get("per_pair", {}), tw_403[cb].get("per_pair", {}))
                cdict["twin_403_family"] = paired_cluster_contrast(tw_403[ca].get("per_family", {}), tw_403[cb].get("per_family", {}))
                cdict["twin_316_pair"] = paired_cluster_contrast(tw_316[ca].get("per_pair", {}), tw_316[cb].get("per_pair", {}))
                cdict["twin_316_family"] = paired_cluster_contrast(tw_316[ca].get("per_family", {}), tw_316[cb].get("per_family", {}))
                cdict["twin_514_masked_pair"] = paired_cluster_contrast(tw_514_masked[ca].get("per_pair", {}), tw_514_masked[cb].get("per_pair", {}))
            exp_out["contrasts"][lbl] = cdict

        # Stratify B2 vs A1_cov_full & B2 vs A1_untrunc by whether the twin pair was ORIGINALLY complete vs truncated in old A1-full!
        if sp_name != "homology_035" and "B2_WholeFull" in tw_514 and "A1_cov_full" in tw_514:
            strat = {}
            for cmp_lbl, ca, cb, old_miss_map in [
                ("B2_vs_A1covFull", "B2_WholeFull", "A1_cov_full", old_a1_full_missing),
                ("B2_vs_A1untrunc", "B2_WholeFull", "A1_untrunc", old_a1_full_missing),
                ("B1_vs_A1covMech", "B1_PureMech",  "A1_cov_mech", old_a1_mech_missing),
            ]:
                if ca not in tw_514 or cb not in tw_514:
                    continue
                pa, pb = tw_514[ca]["per_pair"], tw_514[cb]["per_pair"]
                comp_keys, trunc_keys = [], []
                for pk in sorted(set(pa) & set(pb)):
                    i_str, j_str = pk.split("_")
                    pi, pj = int(i_str), int(j_str)
                    if old_miss_map[pi] or old_miss_map[pj]:
                        trunc_keys.append(pk)
                    else:
                        comp_keys.append(pk)
                strat[cmp_lbl] = {
                    "originally_complete_pairs": paired_cluster_contrast({k: pa[k] for k in comp_keys}, {k: pb[k] for k in comp_keys}),
                    "originally_truncated_pairs": paired_cluster_contrast({k: pa[k] for k in trunc_keys}, {k: pb[k] for k in trunc_keys}),
                }
            exp_out["truncation_stratification"] = strat

        # Flagship case anatomy (Shenqi Wan 494 vs Qiju Dihuang Wan 455 -> CKD 54) on linear1l_cold_start!
        if exp_name == "linear1l_cold_start":
            def rank_of(sc_l, p_i, d_i):
                sc_m = np.mean(sc_l, axis=0)
                return int(np.sum(sc_m[p_i] > sc_m[p_i, d_i]) + 1)
            # Find CKD disease idx
            d_names = g["d_names"]
            ckd_idx = next((i for i, n in enumerate(d_names) if n.lower() == "chronic kidney disease"), None)
            if ckd_idx is not None:
                exp_out["shenqi_vs_qiju_ckd"] = {
                    cname: {"shenqi_rank": rank_of(sc_cache[cname], 494, ckd_idx), "qiju_rank": rank_of(sc_cache[cname], 455, ckd_idx)}
                    for cname in cond_list
                }
                print("  [Fig 4A Shenqi vs Qiju -> CKD]", exp_out["shenqi_vs_qiju_ckd"], flush=True)

        summary["experiments"][exp_name] = exp_out

    # Recognition-stratified analysis on linear1l_cold_start (B2 vs A1_cov_full, A1_untrunc, A2_AttnPool)
    recog_path = ROOT / "results/stage5_unified_benchmark/stage5d_formula_recognition_qwen4_max.json"
    if recog_path.exists():
        rec_raw = json.load(open(recog_path))
        rec_list = rec_raw.get("per_formula", rec_raw.get("records", []))
        top1_rec = {int(r["p_idx"]) for r in rec_list if r.get("top1_hit") or r.get("recognized_top1")}
        top5_rec = {int(r["p_idx"]) for r in rec_list if r.get("top5_hit") or r.get("recognized_top5")}
        sp_cs = splits["cold_start"]
        mask_cs = defaultdict(set)
        for p, d in split_dict_to_pairs(sp_cs["train"]) + split_dict_to_pairs(sp_cs["val"]):
            mask_cs[p].add(d)
        test_cs = defaultdict(set)
        for p, d in split_dict_to_pairs(sp_cs["test"]):
            test_cs[p].add(d)
        _, twin_cs = build_similar_herb_divergent_indication_benchmark(data, sp_cs)

        rec_strat = {}
        for cmp_name, cb in [("B2_vs_A1covFull", "A1_cov_full"), ("B2_vs_A1untrunc", "A1_untrunc"), ("B2_vs_A2AttnPool", "A2_AttnPool")]:
            sc_b2 = [np.load(MAT_DIR / "linear1l_cold_start__B2_WholeFull.npy")[i] for i in range(len(seeds))]
            sc_cb = [np.load(MAT_DIR / f"linear1l_cold_start__{cb}.npy")[i] for i in range(len(seeds))]
            _, _, pf_b2 = aggregate_seed_per_formula([evaluate_comprehensive(sc, mask_cs, test_cs, seed=sd)[1] for sc, sd in zip(sc_b2, seeds)])
            _, _, pf_cb = aggregate_seed_per_formula([evaluate_comprehensive(sc, mask_cs, test_cs, seed=sd)[1] for sc, sd in zip(sc_cb, seeds)])
            t_b2_514 = evaluate_twin_with_cluster_stats(sc_b2, twin_cs, p_herbs, tier_514)
            t_cb_514 = evaluate_twin_with_cluster_stats(sc_cb, twin_cs, p_herbs, tier_514)
            t_b2_316 = evaluate_twin_with_cluster_stats(sc_b2, twin_cs, p_herbs, tier_316)
            t_cb_316 = evaluate_twin_with_cluster_stats(sc_cb, twin_cs, p_herbs, tier_316)

            sub = {}
            for grp_name, pset in [
                ("Top1_Unrecognized", set(test_cs.keys()) - top1_rec),
                ("Top1_Recognized",   set(test_cs.keys()) & top1_rec),
                ("Top5_Unrecognized", set(test_cs.keys()) - top5_rec),
                ("Top5_Recognized",   set(test_cs.keys()) & top5_rec),
            ]:
                # Filter twin triples whose test formula pt is in pset
                tri_sub = [t for t in twin_cs if t[0] in pset]
                tb514 = evaluate_twin_with_cluster_stats(sc_b2, tri_sub, p_herbs, tier_514)
                tc514 = evaluate_twin_with_cluster_stats(sc_cb, tri_sub, p_herbs, tier_514)
                tb316 = evaluate_twin_with_cluster_stats(sc_b2, tri_sub, p_herbs, tier_316)
                tc316 = evaluate_twin_with_cluster_stats(sc_cb, tri_sub, p_herbs, tier_316)
                sub[grp_name] = {
                    "n_formulas": len(pset),
                    "overall_ndcg10": paired_wilcoxon_unit_formula({p: pf_b2[p] for p in pset if p in pf_b2}, {p: pf_cb[p] for p in pset if p in pf_cb}, "NDCG@10"),
                    "twin_514_pair": paired_cluster_contrast(tb514.get("per_pair", {}), tc514.get("per_pair", {})),
                    "twin_316_pair": paired_cluster_contrast(tb316.get("per_pair", {}), tc316.get("per_pair", {})),
                }
            rec_strat[cmp_name] = sub
        summary["recognition_stratified_cold_start"] = rec_strat

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = OUT_DIR / "stage11a_fair_controls_master.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Stage 11A-2 DONE] Saved {out_json} in {summary['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
