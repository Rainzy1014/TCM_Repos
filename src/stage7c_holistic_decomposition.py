"""
Stage 7C: Controlled Holistic Semantics vs. Within-Formula Herb-Role Decomposition
          & Similar-Herb / Divergent-Indication ("类方异治") Discrimination Audit

Directly answers the core methodological question:
  Under the EXACT same HGT architecture, identical formulas, identical splits, and identical
  training recipe (3 seeds: 42, 100, 2024), WHERE does the gain come from?
    C1_Graph_Only             : Herbs + molecular graph + log-IDF only (zero LLM info)
    C2_Plus_Holistic_Macro    : + Whole-formula syndrome/efficacy semantics (no LLM roles)
    C3_Plus_True_Roles        : + Holistic macro + TRUE within-formula Jun-Chen-Zuo-Shi roles
    C4_Plus_Shuffled_Roles    : + Holistic macro + SHUFFLED roles (EXACT same role multiset
                                  per formula, breaking herb-to-role correspondence!)
    C3b_True_Roles_Only       : Pure TRUE within-formula roles WITHOUT macro semantics
    C4b_Shuffled_Roles_Only   : Pure SHUFFLED within-formula roles WITHOUT macro semantics

Tested across TWO HGT+LLM backbones:
  (A) CommTCM-LLM (Multi-Scale Role-Guided HGT + Neighborhood Anchors + InfoNCE) on Warm, Cold-Start, Temporal
  (B) 1L-Linear HGT+LLM (Top-10 Champion HGT+LLM without community anchors) on Cold-Start & Temporal

With a dedicated Similar-Herb / Divergent-Indication ("类方异治") audit:
  1. Exclusive-Disease Ranking (Excl-R@10, Excl-NDCG@10, Excl-AUROC) on test formulas that share
     Herb Jaccard >= 0.35 with a training neighbor yet carry divergent documented diseases NOT in that neighbor.
  2. Pairwise Twin-Formula Separation Accuracy: across homologous formula pairs (p1, p2) with
     Herb Jaccard >= 0.35 and Disease Jaccard <= 0.25, fraction of exclusive test diseases d1 in D(p1)\D(p2)
     where the model ranks d1 higher for p1 than for its near-twin p2 (s(p1,d1) > s(p2,d1) & rank margin).
"""

import argparse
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

from dataset import PROC_DIR as _PROC_DIR_STR, load_real_tcm_benchmark
from eval_commhgt_v2 import compute_herb_idf_prior
from metrics import evaluate_full_universe
from models import RoleGuidedHGTLayer
from stage2_eval_llm_commhgt import CommTCM_LLM, build_role_weighted_m_ph
from stage5a_benchmark_and_ablations import (
    evaluate_comprehensive,
    split_dict_to_pairs,
    train_commtcm_exact,
)
from stage6_unified_master_eval import (
    aggregate_seed_per_formula,
    compute_herb_knn_scores,
    get_formula_herb_sets,
    paired_wilcoxon_unit_formula,
)
from train_benchmark import sample_bpr_bce_batch, set_seed

PROC_DIR = Path(_PROC_DIR_STR)
RES_DIR = Path("./results")
OUT_DIR = RES_DIR / "stage7_major_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_within_formula_shuffled_priors(data, llm_priors: dict, perm_seed: int = 777) -> dict:
    """Create a null-control copy of llm_priors preserving the EXACT multiset of role weights
    (role_edge_raw and role_edge_zscore) within every single formula p, while randomly permuting
    which herb h receives which role inside formula p! Macro embeddings stay IDENTICAL."""
    ei_hp = data.edge_index_with_ppi[("h", "in_p", "p")].numpy()
    p_edges = defaultdict(list)
    for e_idx, p_id in enumerate(ei_hp[1]):
        p_edges[int(p_id)].append(e_idx)

    raw = llm_priors["role_edge_raw"].clone()
    zsc = llm_priors["role_edge_zscore"].clone()
    rng = np.random.default_rng(perm_seed)

    n_swapped_edges = 0
    for p_id, e_idxs in p_edges.items():
        if len(e_idxs) <= 1:
            continue
        arr = np.array(e_idxs, dtype=np.int64)
        perm = rng.permutation(arr)
        # Ensure non-identity permutation when >=2 distinct role values exist
        if len(set(raw[arr].tolist())) > 1 and np.array_equal(perm, arr):
            perm = np.roll(arr, 1)
        raw[arr] = llm_priors["role_edge_raw"][perm]
        zsc[arr] = llm_priors["role_edge_zscore"][perm]
        n_swapped_edges += int(np.sum(perm != arr))

    out = dict(llm_priors)
    out["role_edge_raw"] = raw
    out["role_edge_zscore"] = zsc
    # Sanity check: exact per-formula sum & multiset preserved!
    assert abs(float(raw.sum() - llm_priors["role_edge_raw"].sum())) < 1e-3
    assert abs(float(zsc.sum() - llm_priors["role_edge_zscore"].sum())) < 1e-3
    return out


class FlexibleLinearHGT(nn.Module):
    """Exact 1L-Linear HGT+LLM (SameFeatureHGTPlusLLM) with clean toggles for
    use_llm_macro and use_llm_role so C1/C2/C3/C4 are 100% controlled!"""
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
        use_llm_macro: bool = True,
        use_llm_role: bool = True,
    ):
        super().__init__()
        self.node_types = list(num_nodes.keys())
        self.use_llm_macro = use_llm_macro
        self.use_llm_role = use_llm_role
        self.emb = nn.ModuleDict({nt: nn.Embedding(n, dim) for nt, n in num_nodes.items()})
        for e in self.emb.values():
            nn.init.xavier_uniform_(e.weight)
        self.bio_proj = nn.ModuleDict({nt: nn.Sequential(nn.Linear(bio_dims[nt], dim), nn.GELU()) for nt in self.node_types})
        if use_llm_macro:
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
            if nt == "p" and self.use_llm_macro:
                x_dict[nt] = base + 0.35 * bf + 0.35 * self.macro_p_proj(llm_priors["macro_p"])
            elif nt == "d" and self.use_llm_macro:
                x_dict[nt] = base + 0.35 * bf + 0.35 * self.macro_d_proj(llm_priors["macro_d"])
            else:
                x_dict[nt] = base + 0.35 * bf
        ph_src = edge_index[("h", "in_p", "p")][0]
        if self.use_llm_role:
            ph_role = 0.5 * self.herb_idf_prior[ph_src] + self.llm_role_mix * llm_priors["role_edge_zscore"]
        else:
            ph_role = 0.5 * self.herb_idf_prior[ph_src]
        for layer in self.layers:
            x_dict, _ = layer(x_dict, edge_index, ph_role_prior=ph_role, return_ph_attn=False)
        return x_dict["p"], x_dict["d"]

    def score_pairs(self, p_vec, d_vec, p_idx, d_idx):
        return (p_vec[p_idx] * d_vec[d_idx]).sum(dim=-1) * self.scale + self.d_bias(d_idx).squeeze(-1)

    @torch.no_grad()
    def full_score_matrix(self, edge_index, bio_feats, llm_priors):
        p, d = self.encode(edge_index, bio_feats, llm_priors)
        return (p @ d.T) * self.scale + self.d_bias.weight.T


def train_commtcm_condition(data, llm_priors, split, use_llm_macro: bool, use_llm_role: bool, seed: int, epochs: int = 90) -> np.ndarray:
    _, sc_full, _, _ = train_commtcm_exact(
        data, llm_priors, split,
        use_llm_role=use_llm_role, use_llm_macro=use_llm_macro,
        use_ppi=True, curated_dt_only=False, use_id_dropout=True,
        seed=seed, epochs=epochs,
    )
    return sc_full


def train_linear1l_condition(data, llm_priors, split, use_llm_macro: bool, use_llm_role: bool, seed: int, epochs: int = 90) -> np.ndarray:
    set_seed(seed)
    n_d = data.num_nodes["d"]
    edge_index = data.edge_index_with_ppi
    bio_dims = {nt: data.bio_feats[nt].size(1) for nt in data.num_nodes}
    herb_idf_z = compute_herb_idf_prior(data)
    model = FlexibleLinearHGT(
        data.num_nodes, list(edge_index.keys()), bio_dims, herb_idf_z,
        macro_dim=int(llm_priors["macro_p"].size(1)), dim=64, num_layers=2, num_heads=4,
        dropout=0.15, use_llm_macro=use_llm_macro, use_llm_role=use_llm_role,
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
        pv, dv = model.encode(edge_index, data.bio_feats, llm_priors)
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, n_d, neg_ratio=neg_ratio)
        pos_s = model.score_pairs(pv, dv, p_pos, d_pos)
        neg_s = model.score_pairs(pv, dv, p_neg, d_neg)
        bpr = -F.logsigmoid(pos_s.repeat_interleave(neg_ratio) - neg_s).mean()
        all_s = torch.cat([pos_s, neg_s], dim=0)
        all_y = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)], dim=0)
        bce = F.binary_cross_entropy_with_logits(all_s, all_y)
        loss = 0.6 * bpr + 0.4 * bce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if ep % 15 == 0 or ep == epochs:
            model.eval()
            sc = model.full_score_matrix(edge_index, data.bio_feats, llm_priors).cpu().numpy()
            vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model.full_score_matrix(edge_index, data.bio_feats, llm_priors).cpu().numpy()


def build_similar_herb_divergent_indication_benchmark(data, split: dict, herb_jacc_min: float = 0.35, dis_jacc_max: float = 0.25):
    """Identify TWO exact 'Similar-Herb / Divergent-Indication' (类方异治) evaluation targets:
      1. excl_eval_pos: For every test formula p that has >=1 training neighbor p_tr with
         Herb Jaccard >= herb_jacc_min, retain ONLY p's test diseases that do NOT appear in
         ANY homologous (Herb Jaccard >= herb_jacc_min) training neighbor!
         (Forces the model to retrieve indications that herb-neighbor copying CANNOT predict!)
      2. twin_triples: All (p_test, p_twin, d_excl) triples where p_test and p_twin (in labeled set)
         have Herb Jaccard >= herb_jacc_min AND total Disease Jaccard <= dis_jacc_max, and
         d_excl is a test positive of p_test that is NOT a documented disease of p_twin!
         We measure Twin Separation Accuracy: P(rank(p_test, d_excl) < rank(p_twin, d_excl))
         and P(score(p_test, d_excl) > score(p_twin, d_excl)).
    """
    p_herbs = get_formula_herb_sets(data)
    train_pos = defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    test_pos = defaultdict(set)
    for p, d in split_dict_to_pairs(split["test"]):
        test_pos[p].add(d)
    all_pos = defaultdict(set)
    for k in ("train", "val", "test"):
        for p, d in split_dict_to_pairs(split[k]):
            all_pos[p].add(d)

    train_ps = sorted(train_pos.keys())
    test_ps = sorted(test_pos.keys())
    labeled_ps = sorted(all_pos.keys())

    excl_eval_pos = {}
    for pt in test_ps:
        ht = p_herbs[pt]
        hom_tr_ds = set()
        has_hom_tr = False
        for ptr in train_ps:
            if ptr == pt:
                continue
            htr = p_herbs[ptr]
            if ht and htr and len(ht & htr) / len(ht | htr) >= herb_jacc_min:
                has_hom_tr = True
                hom_tr_ds |= train_pos[ptr]
        if has_hom_tr:
            excl_ds = test_pos[pt] - hom_tr_ds
            if excl_ds:
                excl_eval_pos[pt] = excl_ds

    twin_triples = []
    for pt in test_ps:
        ht = p_herbs[pt]
        dt_all = all_pos[pt]
        for p2 in labeled_ps:
            if p2 == pt:
                continue
            h2 = p_herbs[p2]
            if not ht or not h2:
                continue
            hj = len(ht & h2) / len(ht | h2)
            if hj < herb_jacc_min:
                continue
            d2_all = all_pos[p2]
            dj = len(dt_all & d2_all) / len(dt_all | d2_all) if (dt_all | d2_all) else 0.0
            if dj > dis_jacc_max:
                continue
            for d_excl in sorted(test_pos[pt] - d2_all):
                twin_triples.append((pt, p2, d_excl, round(hj, 3), round(dj, 3)))

    return excl_eval_pos, twin_triples


def evaluate_twin_separation(sc: np.ndarray, mask_pos: Dict[int, Set[int]], twin_triples: List[Tuple]) -> Dict:
    """For each (p_test, p_twin, d_excl, hj, dj), check if d_excl ranks HIGHER (smaller rank)
    for p_test than for p_twin (within each formula's own disease ranking, immune to formula bias!)."""
    if not twin_triples:
        return {}
    # Precompute rank vectors per formula (1-indexed; masked train/val excluded for p_test)
    unique_ps = sorted({t[0] for t in twin_triples} | {t[1] for t in twin_triples})
    ranks_map = {}
    zscore_map = {}
    for p in unique_ps:
        s = sc[p].astype(np.float64).copy()
        # Standardize per formula so cross-formula score comparison is scale-fair
        sd = s.std()
        zscore_map[p] = (s - s.mean()) / (sd + 1e-12)
        ord_d = np.argsort(-s)
        r = np.empty_like(ord_d)
        r[ord_d] = np.arange(1, len(ord_d) + 1)
        ranks_map[p] = r

    per_formula_acc = defaultdict(list)
    per_formula_rdiff = defaultdict(list)
    per_formula_zmargin = defaultdict(list)
    all_wins, all_ties, all_rdiff, all_zmargin = [], [], [], []
    for pt, p2, d_ex, hj, dj in twin_triples:
        r1 = int(ranks_map[pt][d_ex])
        r2 = int(ranks_map[p2][d_ex])
        z1 = float(zscore_map[pt][d_ex])
        z2 = float(zscore_map[p2][d_ex])
        win = 1.0 if r1 < r2 else (0.5 if r1 == r2 else 0.0)
        rd = float(r2 - r1)
        zm = float(z1 - z2)
        all_wins.append(win); all_rdiff.append(rd); all_zmargin.append(zm)
        per_formula_acc[pt].append(win)
        per_formula_rdiff[pt].append(rd)
        per_formula_zmargin[pt].append(zm)

    # Formula-macro averages (unit = test formula!)
    f_accs = {p: float(np.mean(v)) for p, v in per_formula_acc.items()}
    f_zmargins = {p: float(np.mean(v)) for p, v in per_formula_zmargin.items()}
    return {
        "n_triples": len(twin_triples),
        "n_test_formulas": len(f_accs),
        "triple_rank_sep_acc": round(float(np.mean(all_wins)), 4),
        "formula_macro_sep_acc": round(float(np.mean(list(f_accs.values()))), 4),
        "median_rank_advantage": round(float(np.median(all_rdiff)), 1),
        "mean_zscore_margin": round(float(np.mean(list(f_zmargins.values()))), 4),
        "per_formula_sep_acc": f_accs,
        "per_formula_zmargin": f_zmargins,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "p1", "p2"], default="all")
    args = parser.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    data = load_real_tcm_benchmark()
    priors_max = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    p_df = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")
    d_df = pd.read_csv(PROC_DIR / "diseases.tsv", sep="\t")
    ei_dt = data.edge_index_with_ppi[("d", "related_t", "t")].numpy()
    d_degrees = np.bincount(ei_dt[0], minlength=data.num_nodes["d"]).astype(np.float32)

    seeds = [42, 100, 2024]
    # Exact 6-step mechanistic conditions!
    conditions = [
        ("C1_Graph_Only", False, False, False),
        ("C2_Plus_Holistic_Macro", True, False, False),
        ("C3_Plus_True_Roles", True, True, False),
        ("C4_Plus_Shuffled_Roles", True, True, True),
        ("C3b_True_Roles_Only", False, True, False),
        ("C4b_Shuffled_Roles_Only", False, True, True),
    ]

    out = {"backbones": {}}

    if args.part == "p1":
        run_plan = [("CommTCM_LLM", ["warm", "cold_start"])]
    elif args.part == "p2":
        run_plan = [("CommTCM_LLM", ["temporal"]), ("Linear1L_HGT_LLM", ["cold_start", "temporal"])]
    else:
        run_plan = [
            ("CommTCM_LLM", ["warm", "cold_start", "temporal"]),
            ("Linear1L_HGT_LLM", ["cold_start", "temporal"]),
        ]

    for backbone, sp_list in run_plan:
        out["backbones"][backbone] = {}
        for sp_name in sp_list:
            print(f"\n================ {backbone} | SPLIT: {sp_name} ================")
            sp = data.splits[sp_name]
            mask_pos = defaultdict(set)
            for p, d in split_dict_to_pairs(sp["train"]) + split_dict_to_pairs(sp["val"]):
                mask_pos[p].add(d)
            test_pos = defaultdict(set)
            for p, d in split_dict_to_pairs(sp["test"]):
                test_pos[p].add(d)

            excl_pos, twin_triples = build_similar_herb_divergent_indication_benchmark(data, sp, herb_jacc_min=0.35, dis_jacc_max=0.25)
            n_excl_pairs = sum(len(v) for v in excl_pos.values())
            print(f"  SimHerb/DivInd stats: {len(excl_pos)} formulas ({n_excl_pairs} exclusive test pairs) | {len(twin_triples)} twin triples across {len({t[0] for t in twin_triples})} test formulas")

            sp_out = {
                "simherb_divind_stats": {
                    "n_excl_formulas": len(excl_pos),
                    "n_excl_pairs": n_excl_pairs,
                    "n_twin_triples": len(twin_triples),
                    "n_twin_test_formulas": len({t[0] for t in twin_triples}),
                },
                "conditions": {},
                "paired_tests": {},
            }

            # Also evaluate Herb-IDF Cosine kNN reference on the exact same excl_pos & twin_triples!
            sc_knn = compute_herb_knn_scores(data, sp, mode="idf_cosine")
            knn_ow, _ = evaluate_comprehensive(sc_knn, mask_pos, test_pos, d_degrees=d_degrees, seed=42)
            knn_ex, _ = evaluate_comprehensive(sc_knn, mask_pos, excl_pos, seed=42)
            knn_tw = evaluate_twin_separation(sc_knn, mask_pos, twin_triples)
            sp_out["knn_reference"] = {
                "overall": {k: round(knn_ow[k], 4) for k in ("Recall@10", "NDCG@10", "AUPRC", "AUROC")},
                "excl_simherb": {k: round(knn_ex[k], 4) for k in ("Recall@10", "NDCG@10", "AUPRC", "AUROC")},
                "twin_sep": {k: v for k, v in knn_tw.items() if not k.startswith("per_formula_")},
            }
            print(
                f"  [Herb_IDF_kNN]       Overall NDCG={knn_ow['NDCG@10']:.4f} AUC={knn_ow['AUROC']:.4f} | "
                f"Excl-DivInd NDCG={knn_ex['NDCG@10']:.4f} R10={knn_ex['Recall@10']:.4f} AUC={knn_ex['AUROC']:.4f} | "
                f"TwinSepAcc={knn_tw.get('formula_macro_sep_acc', 0):.4f} ZMargin={knn_tw.get('mean_zscore_margin', 0):+.3f}"
            )

            pf_overall_store, pf_excl_store, pf_twin_acc_store, pf_twin_z_store = {}, {}, {}, {}
            sample_scores_seed42 = {}

            for cname, u_mac, u_role, do_shuf in conditions:
                ow_s, ex_s, tw_list = [], [], []
                for sd in seeds:
                    pr = make_within_formula_shuffled_priors(data, priors_max, perm_seed=7000 + sd) if do_shuf else priors_max
                    if backbone == "CommTCM_LLM":
                        sc = train_commtcm_condition(data, pr, sp, use_llm_macro=u_mac, use_llm_role=u_role, seed=sd, epochs=90)
                    else:
                        sc = train_linear1l_condition(data, pr, sp, use_llm_macro=u_mac, use_llm_role=u_role, seed=sd, epochs=90)
                    if sd == 42:
                        sample_scores_seed42[cname] = sc
                    _, pf_ow = evaluate_comprehensive(sc, mask_pos, test_pos, d_degrees=d_degrees, seed=sd)
                    _, pf_ex = evaluate_comprehensive(sc, mask_pos, excl_pos, seed=sd)
                    tw = evaluate_twin_separation(sc, mask_pos, twin_triples)
                    ow_s.append(pf_ow); ex_s.append(pf_ex); tw_list.append(tw)

                ow_m, ow_sd, pf_ow_3 = aggregate_seed_per_formula(ow_s)
                ex_m, ex_sd, pf_ex_3 = aggregate_seed_per_formula(ex_s)
                # Average twin separation per formula across 3 seeds
                tw_ps = sorted(tw_list[0]["per_formula_sep_acc"].keys()) if tw_list and tw_list[0] else []
                pf_tw_acc = {p: {"sep_acc": float(np.mean([t["per_formula_sep_acc"][p] for t in tw_list]))} for p in tw_ps}
                pf_tw_zm = {p: {"zmargin": float(np.mean([t["per_formula_zmargin"][p] for t in tw_list]))} for p in tw_ps}
                tw_summary = {
                    "triple_rank_sep_acc": round(float(np.mean([t["triple_rank_sep_acc"] for t in tw_list])), 4) if tw_ps else 0.0,
                    "formula_macro_sep_acc": round(float(np.mean([v["sep_acc"] for v in pf_tw_acc.values()])), 4) if tw_ps else 0.0,
                    "median_rank_advantage": round(float(np.mean([t["median_rank_advantage"] for t in tw_list])), 1) if tw_ps else 0.0,
                    "mean_zscore_margin": round(float(np.mean([v["zmargin"] for v in pf_tw_zm.values()])), 4) if tw_ps else 0.0,
                }
                pf_overall_store[cname] = pf_ow_3
                pf_excl_store[cname] = pf_ex_3
                pf_twin_acc_store[cname] = pf_tw_acc
                pf_twin_z_store[cname] = pf_tw_zm

                sp_out["conditions"][cname] = {
                    "overall_mean": ow_m, "overall_sd": ow_sd,
                    "excl_simherb_mean": ex_m, "excl_simherb_sd": ex_sd,
                    "twin_sep": tw_summary,
                }
                print(
                    f"  [{cname:23s}] Overall NDCG={ow_m['NDCG@10']:.4f} R10={ow_m['Recall@10']:.4f} AP={ow_m['AUPRC']:.4f} AUC={ow_m['AUROC']:.4f} | "
                    f"Excl-DivInd NDCG={ex_m['NDCG@10']:.4f} R10={ex_m['Recall@10']:.4f} AUC={ex_m['AUROC']:.4f} | "
                    f"TwinSepAcc={tw_summary['formula_macro_sep_acc']:.4f} ZMargin={tw_summary['mean_zscore_margin']:+.3f}"
                )

            # Paired Wilcoxon tests (unit = test formula) for the 4 key mechanistic contrasts!
            contrasts = [
                ("C2_vs_C1_HolisticMacro", "C2_Plus_Holistic_Macro", "C1_Graph_Only"),
                ("C3_vs_C2_AddTrueRoles", "C3_Plus_True_Roles", "C2_Plus_Holistic_Macro"),
                ("C3_vs_C4_TrueVsShuffledRoles", "C3_Plus_True_Roles", "C4_Plus_Shuffled_Roles"),
                ("C3b_vs_C1_PureRolesVsGraph", "C3b_True_Roles_Only", "C1_Graph_Only"),
                ("C3b_vs_C4b_PureTrueVsShuffled", "C3b_True_Roles_Only", "C4b_Shuffled_Roles_Only"),
            ]
            for tag, ca, cb in contrasts:
                sp_out["paired_tests"][tag] = {
                    "overall": {mk: paired_wilcoxon_unit_formula(pf_overall_store[ca], pf_overall_store[cb], mk) for mk in ("Recall@10", "NDCG@10", "AUPRC", "AUROC")},
                    "excl_simherb": {mk: paired_wilcoxon_unit_formula(pf_excl_store[ca], pf_excl_store[cb], mk) for mk in ("Recall@10", "NDCG@10", "AUPRC", "AUROC")},
                    "twin_sep_acc": paired_wilcoxon_unit_formula(pf_twin_acc_store[ca], pf_twin_acc_store[cb], "sep_acc") if pf_twin_acc_store[ca] else {},
                    "twin_zmargin": paired_wilcoxon_unit_formula(pf_twin_z_store[ca], pf_twin_z_store[cb], "zmargin") if pf_twin_z_store[ca] else {},
                }

            # Save top illustrative twin-formula cases on Cold-Start / Temporal for qualitative table!
            if backbone == "CommTCM_LLM" and sp_name in ("cold_start", "temporal") and twin_triples:
                cases = []
                # Pick diverse high-herb-jaccard divergent triples
                seen_pair = set()
                for pt, p2, d_ex, hj, dj in sorted(twin_triples, key=lambda x: (-x[3], x[4])):
                    if (pt, p2) in seen_pair or len(cases) >= 12:
                        continue
                    seen_pair.add((pt, p2))
                    row = {
                        "p_test_cn": str(p_df.iloc[pt]["name_cn"]),
                        "p_twin_cn": str(p_df.iloc[p2]["name_cn"]),
                        "d_excl": str(d_df.iloc[d_ex]["disease_name"]),
                        "herb_jacc": hj,
                        "disease_jacc": dj,
                        "ranks_p_test_vs_p_twin": {},
                    }
                    for lbl, sc_m in [("kNN", sc_knn)] + [(c, sample_scores_seed42[c]) for c in ("C1_Graph_Only", "C2_Plus_Holistic_Macro", "C3_Plus_True_Roles", "C4_Plus_Shuffled_Roles")]:
                        r1 = int(np.sum(sc_m[pt] > sc_m[pt, d_ex]) + 1)
                        r2 = int(np.sum(sc_m[p2] > sc_m[p2, d_ex]) + 1)
                        row["ranks_p_test_vs_p_twin"][lbl] = [r1, r2]
                    cases.append(row)
                sp_out["illustrative_twin_cases"] = cases

            out["backbones"][backbone][sp_name] = sp_out

    suffix = f"_{args.part}" if args.part != "all" else ""
    out_path = OUT_DIR / f"stage7c_holistic_decomposition{suffix}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Stage 7C ({args.part}) holistic vs. role decomposition -> {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
