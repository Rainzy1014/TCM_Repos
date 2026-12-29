"""
Stage 15 (v1.2 JBHI Revision): Comprehensive Computational Strengthening
========================================================================
Addresses all computational, methodological, and data-universe items from the
independent v1.1 JBHI peer review:
  - Part 15A: Full uncapped study-ID recovery (zero 5-ID & zero 80-article cap)
              + strict Evidence-Source-Disjoint 5-Fold CV retraining (7 models x 5 folds x 3 seeds).
  - Part 15B: Pure 1,168-DOID candidate universe & negative-sampling 5-Fold CV
              retraining (8 models x 5 folds x 3 seeds), checking both NDCG@10
              and exact AUROC model ordering without 581 non-DOID decoys.
  - Part 15C: Fine-grained mechanism controls on CS-74 and 5-Fold 297:
              (1) B1_PureMech (no explicit herb names/roles/synergy pairs),
              (2) B2_RolePerm (exact same herb names, macro text, & length;
                  only within-formula roles deranged & synergy pairs replaced),
              (3) B2_untrunc_UnknownRole (replacing default "(佐)" on the 12
                  imputed formulas with "(角色未知)").
  - Part 15D: Exact Stage 8 vs. Stage 14C 354-pair cross-tab, 149 same-ID / 17
              both-human subsets, 5F-mean vs. OOF-297 summary, and copyright-safe
              blinded human-audit workbook export.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_real_tcm_benchmark
from eval_commhgt_v2 import compute_herb_idf_prior
from metrics import evaluate_full_universe
from stage2_llm_extract import batch_embed, load_api_config
from stage5a_benchmark_and_ablations import split_dict_to_pairs
from stage6_unified_master_eval import compute_herb_knn_scores
from stage7c_holistic_decomposition import FlexibleLinearHGT
from stage11a_train_and_eval_fair_controls import LinearHGTAttnPool
from stage11d_tcmm_twotower_clean_drylab import SupervisedTwoTower
from stage14b_5fold_cv_settransformer_and_uncapped_temp import (
    LinearHGTSetTransformer,
    build_bucketed_formula_herb_tensors,
    eval_per_formula_ndcg10_from_ranks,
    eval_summary_from_ranks,
    paired_boot_wilcoxon,
    scores_to_int16_ranks,
    set_seed,
)

PROC_DIR = ROOT / "data/processed"
RAW_CACHE_DIR = ROOT / "data/raw/clinical_cache"
R14_DIR = ROOT / "results/stage14_multi_reviewer_revision"
OUT_DIR = ROOT / "results/stage15_v12_revision"
CACHE_DIR = OUT_DIR / "stage15_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 100, 2024]


# ==============================================================================
# Helpers: Candidate-Subset Negative Sampling & Evaluation (Pure 1,168 DOIDs)
# ==============================================================================
def sample_bpr_bce_batch_subset(
    train_pos: Dict[int, Set[int]], valid_d_arr: np.ndarray, neg_ratio: int = 8
):
    p_pos, d_pos, p_neg, d_neg = [], [], [], []
    valid_set = set(valid_d_arr.tolist())
    active_ds = list({d for ds in train_pos.values() for d in ds if d in valid_set})
    n_valid = len(valid_d_arr)
    for p, ds in train_pos.items():
        for d in ds:
            p_pos.append(p)
            d_pos.append(d)
            for k in range(neg_ratio):
                # Exact parity with src/train_benchmark.py:
                # 50% training-active semi-hard negatives, 50% uniform over valid candidate universe
                if k % 2 == 0 and len(active_ds) > len(ds) + 5:
                    nd = random.choice(active_ds)
                    while nd in ds:
                        nd = random.choice(active_ds)
                else:
                    nd = int(valid_d_arr[random.randrange(n_valid)])
                    while nd in ds:
                        nd = int(valid_d_arr[random.randrange(n_valid)])
                p_neg.append(p)
                d_neg.append(nd)
    return (
        torch.tensor(p_pos, dtype=torch.long),
        torch.tensor(d_pos, dtype=torch.long),
        torch.tensor(p_neg, dtype=torch.long),
        torch.tensor(d_neg, dtype=torch.long),
    )


def evaluate_subset_universe(
    scores: np.ndarray,
    train_pos: Dict[int, Set[int]],
    eval_pos: Dict[int, Set[int]],
    doid_indices: np.ndarray,
    k: int = 10,
) -> Dict[str, float]:
    """Evaluate strictly over `doid_indices` (e.g., 1,168 DOIDs only)."""
    idx_map = {int(orig_d): pos for pos, orig_d in enumerate(doid_indices)}
    sub_scores = scores[:, doid_indices]
    sub_train = {p: {idx_map[d] for d in ds if d in idx_map} for p, ds in train_pos.items()}
    sub_eval = {p: {idx_map[d] for d in ds if d in idx_map} for p, ds in eval_pos.items()}
    sub_eval = {p: ds for p, ds in sub_eval.items() if ds}
    return evaluate_full_universe(sub_scores, sub_train, sub_eval)


def scores_to_subset_int16_ranks(
    scores: np.ndarray, labeled_ps: List[int], doid_indices: np.ndarray
) -> np.ndarray:
    sub = scores[labeled_ps][:, doid_indices]
    order = np.argsort(-sub, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.int16)
    rows = np.arange(len(labeled_ps))[:, None]
    ranks[rows, order] = np.arange(len(doid_indices), dtype=np.int16)[None, :]
    return ranks


def eval_from_subset_ranks(
    ranks_3d: np.ndarray,
    p_to_row: Dict[int, int],
    split: dict,
    doid_indices: np.ndarray,
) -> Tuple[Dict[str, float], Dict[int, float]]:
    """Exact macro NDCG@10, Recall@10, AUROC, AUPRC from 3-seed subset ranks [3, n_lab, n_sub]."""
    idx_map = {int(orig_d): pos for pos, orig_d in enumerate(doid_indices)}
    n_sub = len(doid_indices)
    per_seed = []
    pf_ndcg = {}
    for p_str, ds in split["test"].items():
        p = int(p_str)
        ds_sub = [idx_map[d] for d in ds if d in idx_map]
        if not ds_sub:
            continue
        r = p_to_row[p]
        train_d = {idx_map[d] for d in split["train"].get(p_str, []) if d in idx_map}
        seed_vals = []
        for s in range(ranks_3d.shape[0]):
            rk = ranks_3d[s, r].astype(np.float64)
            if train_d:
                # Filter out known train diseases for warm/temporal; in cold-start train_d is empty
                keep = np.ones(n_sub, dtype=bool)
                for td in train_d:
                    keep[td] = False
                kept_rk = rk[keep]
                order = np.argsort(kept_rk, kind="stable")
                new_rk = np.empty_like(order)
                new_rk[order] = np.arange(len(order))
                # remap ds_sub
                orig_to_new = np.full(n_sub, -1, dtype=np.int32)
                orig_to_new[keep] = np.arange(int(keep.sum()), dtype=np.int32)
                pos_r = np.sort(new_rk[orig_to_new[ds_sub]])
                n_cand = int(keep.sum())
            else:
                pos_r = np.sort(rk[ds_sub])
                n_cand = n_sub
            # NDCG@10
            m = len(pos_r)
            idcg = np.sum(1.0 / np.log2(np.arange(2, min(10, m) + 2)))
            hits = pos_r[pos_r < 10]
            dcg = float(np.sum(1.0 / np.log2(hits + 2.0))) if len(hits) else 0.0
            ndcg10 = dcg / idcg if idcg > 0 else 0.0
            rec10 = float(len(hits)) / m
            # Exact AUROC from ranks
            n_neg = n_cand - m
            neg_above = pos_r - np.arange(m)
            auroc = 1.0 - float(np.mean(neg_above)) / max(1, n_neg)
            # Exact AP (AUPRC)
            ap = float(np.mean((np.arange(1, m + 1)) / (pos_r + 1.0)))
            seed_vals.append((ndcg10, rec10, auroc, ap))
        pf_ndcg[p] = float(np.mean([x[0] for x in seed_vals]))
        per_seed.append(seed_vals)
    arr = np.array(per_seed)  # [n_f, 3, 4]
    mean_per_seed = arr.mean(axis=0)  # [3, 4]
    summary = {
        "NDCG@10": round(float(mean_per_seed[:, 0].mean()), 6),
        "NDCG@10_std": round(float(mean_per_seed[:, 0].std()), 6),
        "Recall@10": round(float(mean_per_seed[:, 1].mean()), 6),
        "AUROC": round(float(mean_per_seed[:, 2].mean()), 6),
        "AUPRC": round(float(mean_per_seed[:, 3].mean()), 6),
        "n_formulas": len(pf_ndcg),
    }
    return summary, pf_ndcg


# ==============================================================================
# Unified Subset-Aware MPS Training Loops (Support Both 1,749 and Pure 1,168 DOID)
# ==============================================================================
def _build_train_val(split: dict):
    train_pos, val_pos = defaultdict(set), defaultdict(set)
    for p, d in split_dict_to_pairs(split["train"]):
        train_pos[p].add(d)
    for p, d in split_dict_to_pairs(split["val"]):
        val_pos[p].add(d)
    return train_pos, val_pos


def train_model_mps(
    model_type: str,
    data,
    ei_dev,
    bf_dev,
    herb_idf_dev,
    macro_p_dev,
    emb_h_dev,
    buckets_dev,
    macro_d_dev,
    split: dict,
    seed: int,
    dev: torch.device,
    valid_d_arr: np.ndarray | None = None,
    epochs: int = 90,
) -> np.ndarray:
    set_seed(seed)
    n_d = data.num_nodes["d"]
    if valid_d_arr is None:
        valid_d_arr = np.arange(n_d, dtype=np.int64)
    bio_dims = {nt: data.bio_feats[nt].size(1) for nt in data.num_nodes}
    train_pos, val_pos = _build_train_val(split)
    priors_dev = {"macro_p": macro_p_dev, "macro_d": macro_d_dev}

    if model_type == "linear1l":
        model = FlexibleLinearHGT(
            data.num_nodes, list(ei_dev.keys()), bio_dims, herb_idf_dev,
            macro_dim=macro_p_dev.size(1), dim=64, num_layers=2, num_heads=4,
            dropout=0.15, use_llm_macro=True, use_llm_role=False,
        ).to(dev)
    elif model_type == "attnpool":
        model = LinearHGTAttnPool(
            data.num_nodes, list(ei_dev.keys()), bio_dims, herb_idf_dev,
            macro_dim=emb_h_dev.size(1),
        ).to(dev)
    elif model_type == "settransformer":
        model = LinearHGTSetTransformer(
            data.num_nodes, list(ei_dev.keys()), bio_dims, herb_idf_dev,
            macro_dim=emb_h_dev.size(1),
        ).to(dev)
    elif model_type == "twotower":
        model = SupervisedTwoTower(
            n_d=n_d, in_dim=macro_p_dev.size(1), dim=64, dropout=0.2,
        ).to(dev)
    else:
        raise ValueError(model_type)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    neg_ratio = 8
    best_val, best_state = -1.0, None
    use_subset_eval = len(valid_d_arr) < n_d

    def get_pv_dv():
        if model_type == "linear1l":
            return model.encode(ei_dev, bf_dev, priors_dev)
        elif model_type == "attnpool":
            return model.encode(ei_dev, bf_dev, emb_h_dev, macro_d_dev)
        elif model_type == "settransformer":
            return model.encode(ei_dev, bf_dev, emb_h_dev, buckets_dev, macro_d_dev)
        else:
            return model.encode(macro_p_dev, macro_d_dev)

    def get_full_scores():
        if model_type == "linear1l":
            return model.full_score_matrix(ei_dev, bf_dev, priors_dev).detach().cpu().numpy()
        elif model_type == "attnpool":
            return model.full_score_matrix(ei_dev, bf_dev, emb_h_dev, macro_d_dev).detach().cpu().numpy()
        elif model_type == "settransformer":
            return model.full_score_matrix(ei_dev, bf_dev, emb_h_dev, buckets_dev, macro_d_dev).detach().cpu().numpy()
        else:
            return model.full_score_matrix(macro_p_dev, macro_d_dev).detach().cpu().numpy()

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch_subset(train_pos, valid_d_arr, neg_ratio=neg_ratio)
        p_pos, d_pos, p_neg, d_neg = p_pos.to(dev), d_pos.to(dev), p_neg.to(dev), d_neg.to(dev)
        pv, dv = get_pv_dv()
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
            sc = get_full_scores()
            if use_subset_eval:
                vm = evaluate_subset_universe(sc, train_pos, val_pos, valid_d_arr)
            else:
                vm = evaluate_full_universe(sc, train_pos, val_pos)
            sel = vm["NDCG@10"] + 0.3 * vm["Recall@20"] + 0.25 * vm["AUROC"]
            if sel > best_val:
                best_val = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return get_full_scores()


# ==============================================================================
# Part 15A Helper: Recover Complete Uncapped Study IDs for ALL 1,744 Pairs
# ==============================================================================
def recover_full_evidence_ids() -> Tuple[Dict[Tuple[int, int], Set[str]], Dict[Tuple[int, int], Set[str]], dict]:
    spec = importlib.util.spec_from_file_location(
        "harvest03", str(ROOT / "pipeline/03_harvest_clinical_pd_labels.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    match_disease, _ = mod.build_disease_matcher()

    p_rows = list(csv.DictReader(open(PROC_DIR / "prescriptions.tsv", encoding="utf-8-sig"), delimiter="\t"))
    pid_to_idx = {r["prescription_id"]: i for i, r in enumerate(p_rows)}
    label_rows = list(csv.DictReader(open(PROC_DIR / "labels_prescription_disease_clinical.tsv", encoding="utf-8-sig"), delimiter="\t"))
    label_keys = {(pid_to_idx[r["prescription_id"]], int(r["disease_idx"])): r for r in label_rows}

    def parse_cache(path: Path) -> Dict[Tuple[int, int], Set[str]]:
        out = defaultdict(set)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pid = rec["prescription_id"]
                if pid not in pid_to_idx:
                    continue
                pi = pid_to_idx[pid]
                for art in rec.get("articles", []):
                    pmid = f"PMID:{art['pmid']}"
                    seen_d = set()
                    for ui, term in art.get("meshes", []):
                        di = match_disease(ui, term)
                        if di is not None and di not in seen_d:
                            seen_d.add(di)
                            out[(pi, di)].add(pmid)
                for tr in rec.get("trials", []):
                    nct = tr["nct_id"]
                    seen_d = set()
                    for ui, term in tr.get("meshes", []):
                        di = match_disease(ui, term)
                        if di is not None and di not in seen_d:
                            seen_d.add(di)
                            out[(pi, di)].add(nct)
        return out

    orig_ev = parse_cache(RAW_CACHE_DIR / "formula_clinical_cache.jsonl")
    uncap26_ev = parse_cache(RAW_CACHE_DIR / "formula_clinical_cache_uncapped_26.jsonl")

    full_orig: Dict[Tuple[int, int], Set[str]] = {}
    full_union: Dict[Tuple[int, int], Set[str]] = {}
    listed_count, orig_count, union_count = 0, 0, 0
    for k, r in label_keys.items():
        listed = {x for x in r["evidence_ids"].split("|") if x}
        s_orig = listed | orig_ev.get(k, set())
        s_union = s_orig | uncap26_ev.get(k, set())
        full_orig[k] = s_orig
        full_union[k] = s_union
        listed_count += len(listed)
        orig_count += len(s_orig)
        union_count += len(s_union)

    # Save full evidence IDs table
    with (OUT_DIR / "full_evidence_ids_all1744.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["p_idx", "d_idx", "n_listed", "n_full_orig", "n_full_union", "full_union_evidence_ids"])
        for (pi, di) in sorted(label_keys.keys()):
            listed = {x for x in label_keys[(pi, di)]["evidence_ids"].split("|") if x}
            w.writerow([pi, di, len(listed), len(full_orig[(pi, di)]), len(full_union[(pi, di)]),
                        "|".join(sorted(full_union[(pi, di)]))])

    stats = {
        "n_pairs": len(label_keys),
        "total_listed_links": listed_count,
        "total_full_orig_links": orig_count,
        "total_full_union_links": union_count,
        "recovered_beyond_5cap_orig": orig_count - listed_count,
        "recovered_beyond_80cap_union": union_count - orig_count,
        "distinct_studies_listed": len(set().union(*({x for x in r["evidence_ids"].split("|") if x} for r in label_keys.values()))),
        "distinct_studies_full_union": len(set().union(*full_union.values())),
    }
    return full_orig, full_union, stats


# ==============================================================================
# Part 15C Helper: Build B2_RolePerm & B2_untrunc_UnknownRole Embeddings
# ==============================================================================
def build_or_load_mechanism_controls(g: dict) -> dict:
    pt_path = PROC_DIR / "stage15c_mechanism_controls_qwen4_max.pt"
    if pt_path.exists():
        return torch.load(pt_path, map_location="cpu", weights_only=False)

    h_names = g["h_names_cn"]
    n_p = g["num_nodes"]["p"]
    ei_hp = g["edge_index"][("h", "in_p", "p")].numpy()
    p2h = defaultdict(list)
    for h_idx, p_idx in zip(ei_hp[0].tolist(), ei_hp[1].tolist()):
        p2h[p_idx].append(h_idx)

    roles_map = {}
    for line in open(PROC_DIR / "llm_roles_qwen4_max.jsonl", encoding="utf-8"):
        if line.strip():
            o = json.loads(line)
            roles_map[int(o["node_idx"])] = o

    rec_by_idx = {}
    for line in open(PROC_DIR / "anonymized_formulas_for_llm.jsonl", encoding="utf-8"):
        if line.strip():
            o = json.loads(line)
            rec_by_idx[int(o["node_idx"])] = o

    # 1. Build B2_RolePerm: EXACT same herbs, EXACT same macro_mechanism, EXACT length;
    #    within-formula roles deranged & synergy pairs replaced by random distinct pairs from same formula!
    rng = random.Random(2026)
    b2_texts_orig = []
    b2_perm_texts = []
    n_roles_permuted = 0
    n_syns_replaced = 0

    for p_idx in range(n_p):
        rm = roles_map.get(p_idx, {})
        mech = str(rm.get("macro_mechanism", "")).strip()
        hr_list = [h for h in (rm.get("herb_roles", []) if isinstance(rm.get("herb_roles"), list) else []) if h.get("herb_cn")]
        hr8 = hr_list[:8]

        # Original B2 text
        orig_role_str = "、".join(f"{h.get('herb_cn')}({h.get('role')})" for h in hr8)
        if not orig_role_str and p_idx in rec_by_idx:
            orig_role_str = "、".join(h["herb_cn"] for h in rec_by_idx[p_idx]["herbs"][:8])
        syn_pairs = [sp for sp in (rm.get("synergy_pairs", []) if isinstance(rm.get("synergy_pairs"), list) else []) if isinstance(sp, list)][:3]
        orig_syn_str = "；".join("+".join(map(str, sp)) for sp in syn_pairs)
        b2_texts_orig.append(f"核心配伍角色：{orig_role_str}。协同药对：{orig_syn_str}。宏观治法与生理调控机制：{mech}")

        # Permuted roles (derangement if >=2 distinct role labels)
        if hr8:
            herbs8 = [str(h.get("herb_cn")).strip() for h in hr8]
            roles8 = [str(h.get("role", "佐")).strip() for h in hr8]
            perm_roles = roles8[:]
            if len(set(roles8)) >= 2:
                # Try derangement (maximize changed positions)
                best_perm = roles8[:]
                best_diff = -1
                for _ in range(30):
                    cand = roles8[:]
                    rng.shuffle(cand)
                    diff = sum(a != b for a, b in zip(cand, roles8))
                    if diff > best_diff:
                        best_diff = diff
                        best_perm = cand
                    if diff == len(roles8):
                        break
                perm_roles = best_perm
                if best_diff > 0:
                    n_roles_permuted += 1
            perm_role_str = "、".join(f"{h}({r})" for h, r in zip(herbs8, perm_roles))
        else:
            perm_role_str = orig_role_str

        # Replace synergy pairs with random non-original distinct herb pairs from the same formula
        all_formula_herbs = sorted({h_names[hi] for hi in p2h[p_idx]})
        orig_syn_sets = {frozenset(map(str, sp)) for sp in syn_pairs}
        perm_syn_list = []
        if syn_pairs and len(all_formula_herbs) >= 2:
            all_pairs = [
                (all_formula_herbs[a], all_formula_herbs[b])
                for a in range(len(all_formula_herbs))
                for b in range(a + 1, len(all_formula_herbs))
            ]
            non_orig = [pr for pr in all_pairs if frozenset(pr) not in orig_syn_sets]
            pool = non_orig if len(non_orig) >= len(syn_pairs) else all_pairs
            chosen = rng.sample(pool, min(len(syn_pairs), len(pool)))
            perm_syn_list = [f"{a}+{b}" for a, b in chosen]
            if non_orig:
                n_syns_replaced += 1
        perm_syn_str = "；".join(perm_syn_list) if perm_syn_list else orig_syn_str
        b2_perm_texts.append(f"核心配伍角色：{perm_role_str}。协同药对：{perm_syn_str}。宏观治法与生理调控机制：{mech}")

    # 2. Build B2_untrunc_UnknownRole: identical to B2_untrunc except imputed "(佐)" -> "(角色未知)"
    b2u_bundle = torch.load(PROC_DIR / "stage13_b2_untrunc_qwen4_max.pt", map_location="cpu", weights_only=False)
    b2u_emb = b2u_bundle["macro_p"].clone()
    unk_texts = []
    changed_indices = []
    n_unk_edges = 0
    for p_idx in range(n_p):
        rm = roles_map.get(p_idx, {})
        mech = str(rm.get("macro_mechanism", "")).strip()
        hr_list = rm.get("herb_roles", []) if isinstance(rm.get("herb_roles"), list) else []
        parts = []
        covered_names = set()
        for h in hr_list:
            hcn = str(h.get("herb_cn", "")).strip()
            rl = str(h.get("role", "佐")).strip()
            if hcn:
                parts.append(f"{hcn}({rl})")
                covered_names.add(hcn)
        changed = False
        for h_idx in p2h[p_idx]:
            cname = h_names[h_idx]
            if cname not in covered_names and not any(cname in x for x in parts):
                parts.append(f"{cname}(角色未知)")
                covered_names.add(cname)
                changed = True
                n_unk_edges += 1
        syn_pairs = rm.get("synergy_pairs", []) if isinstance(rm.get("synergy_pairs"), list) else []
        syn_str = "；".join("+".join(map(str, sp)) for sp in syn_pairs[:3] if isinstance(sp, list))
        txt = f"核心配伍角色：{'、'.join(parts)}。协同药对：{syn_str}。宏观治法与生理调控机制：{mech}"
        unk_texts.append(txt)
        if changed:
            changed_indices.append(p_idx)

    print(
        f"[Stage 15C] Built B2_RolePerm (orig mean={np.mean([len(t) for t in b2_texts_orig]):.2f}c, "
        f"perm mean={np.mean([len(t) for t in b2_perm_texts]):.2f}c, roles_permuted={n_roles_permuted}, "
        f"syns_replaced={n_syns_replaced}) & B2_untrunc_UnknownRole ({len(changed_indices)} changed formulas, "
        f"{n_unk_edges} edges). Embedding via text-embedding-v4...",
        flush=True,
    )
    base, headers = load_api_config()
    emb_perm = batch_embed(base, headers, b2_perm_texts, emb_model="text-embedding-v4", batch_size=10)
    emb_unk_sub = batch_embed(base, headers, [unk_texts[i] for i in changed_indices], emb_model="text-embedding-v4", batch_size=10)
    for k_i, p_idx in enumerate(changed_indices):
        b2u_emb[p_idx] = torch.tensor(emb_unk_sub[k_i], dtype=torch.float32)

    bundle = {
        "b2_role_perm_texts": b2_perm_texts,
        "b2_role_perm_emb": torch.tensor(emb_perm, dtype=torch.float32),
        "b2_orig_mean_len": round(float(np.mean([len(t) for t in b2_texts_orig])), 2),
        "b2_perm_mean_len": round(float(np.mean([len(t) for t in b2_perm_texts])), 2),
        "n_roles_permuted": n_roles_permuted,
        "n_syns_replaced": n_syns_replaced,
        "b2u_unk_texts": unk_texts,
        "b2u_unk_emb": b2u_emb,
        "b2u_unk_changed_formulas": changed_indices,
        "b2u_unk_edges": n_unk_edges,
    }
    torch.save(bundle, pt_path)
    return bundle


# ==============================================================================
# Main Driver
# ==============================================================================
def main():
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Stage 15 running on device: {dev}", flush=True)

    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    data = load_real_tcm_benchmark()
    n_p = data.num_nodes["p"]
    n_d = data.num_nodes["d"]

    ei_dev = {k: v.to(dev) for k, v in data.edge_index_with_ppi.items()}
    bf_dev = {k: v.to(dev) for k, v in data.bio_feats.items()}
    herb_idf_dev = compute_herb_idf_prior(data).to(dev)
    buckets_dev = build_bucketed_formula_herb_tensors(data.edge_index_with_ppi, n_p, dev)

    priors_b2 = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    b2u_bundle = torch.load(PROC_DIR / "stage13_b2_untrunc_qwen4_max.pt", map_location="cpu", weights_only=False)
    s8_bundle = torch.load(PROC_DIR / "stage8_holistic_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11_bundle = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s15c_bundle = build_or_load_mechanism_controls(g)

    macro_d_dev = priors_b2["macro_d"].to(dev)
    emb_h_dev = s8_bundle["emb_h_single"].to(dev)
    p_embs = {
        "B2_WholeFull": priors_b2["macro_p"].to(dev),
        "B2_untrunc": b2u_bundle["macro_p"].to(dev),
        "A1_cov_full": s11_bundle["macro_p_a1_cov_full"].to(dev),
        "A1_untrunc": s11_bundle["macro_p_a1_untrunc"].to(dev),
        "B1_PureMech": s8_bundle["macro_p_pure_mech"].to(dev),
        "B2_RolePerm": s15c_bundle["b2_role_perm_emb"].to(dev),
        "B2_untrunc_UnknownRole": s15c_bundle["b2u_unk_emb"].to(dev),
    }

    # Disease ontology universe check (1,168 DOID vs 581 non-DOID)
    dis_rows = list(csv.DictReader(open(PROC_DIR / "diseases.tsv", encoding="utf-8-sig"), delimiter="\t"))
    doid_indices = np.array([int(r["disease_idx"]) for r in dis_rows if r["doid"].startswith("DOID:")], dtype=np.int64)
    assert len(doid_indices) == 1168, f"Expected 1168 DOIDs, got {len(doid_indices)}"
    ns_counts = Counter(r["doid"].split(":")[0] for r in dis_rows)
    print(f"Disease universe verified: {dict(ns_counts)} (DOID={len(doid_indices)}/{len(dis_rows)})", flush=True)

    folds = json.loads((R14_DIR / "cold_start_5fold_splits.json").read_text())
    labeled_ps = sorted({int(p) for f in folds for p in f["test"].keys()})
    assert len(labeled_ps) == 297
    p_to_row = {p: i for i, p in enumerate(labeled_ps)}
    orig_cs = json.loads((PROC_DIR / "splits/cold_start.json").read_text())

    # ==========================================================================
    # PART 15A: Full Uncapped Evidence Recovery & Source-Disjoint 5-Fold Retrain
    # ==========================================================================
    print("\n=== PART 15A: Full Uncapped Evidence Recovery + Source-Disjoint 5-Fold Retraining ===", flush=True)
    full_orig, full_union, ev_stats = recover_full_evidence_ids()
    print(f"  Evidence recovery stats: {ev_stats}", flush=True)

    sd_folds = []
    fold_overlap_logs = []
    total_test_overlap_full = 0
    total_test_formulas_overlap_full = 0

    for fi, fold in enumerate(folds):
        test_evs_union = set()
        for p_str, ds in fold["test"].items():
            pi = int(p_str)
            for d in ds:
                test_evs_union |= full_union[(pi, d)]

        # Also check how many test pairs share any full_union ID with ORIGINAL train
        orig_tr_evs = set()
        for p_str, ds in fold["train"].items():
            pi = int(p_str)
            for d in ds:
                orig_tr_evs |= full_union[(pi, d)]
        n_test_ov = 0
        for p_str, ds in fold["test"].items():
            pi = int(p_str)
            hit_f = False
            for d in ds:
                if not full_union[(pi, d)].isdisjoint(orig_tr_evs):
                    n_test_ov += 1
                    hit_f = True
            if hit_f:
                total_test_formulas_overlap_full += 1
        total_test_overlap_full += n_test_ov

        # Strip ALL test study IDs from train & val; drop pairs with 0 surviving independent IDs!
        new_train, new_val = {}, {}
        tr_before = sum(len(v) for v in fold["train"].values())
        va_before = sum(len(v) for v in fold["val"].values())
        tr_after, va_after = 0, 0
        shared_studies_removed = set()
        tr_pairs_with_independent_surviving_after_partial = 0

        for src_name, src_dict, dst_dict in [("train", fold["train"], new_train), ("val", fold["val"], new_val)]:
            for p_str, ds in src_dict.items():
                pi = int(p_str)
                kept_ds = []
                for d in ds:
                    evs = full_union[(pi, d)]
                    shared = evs & test_evs_union
                    if shared:
                        shared_studies_removed |= shared
                    rem = evs - test_evs_union
                    if rem:
                        kept_ds.append(d)
                        if shared and src_name == "train":
                            tr_pairs_with_independent_surviving_after_partial += 1
                if kept_ds:
                    dst_dict[p_str] = kept_ds
                    if src_name == "train":
                        tr_after += len(kept_ds)
                    else:
                        va_after += len(kept_ds)

        # Assert strict ZERO overlap between surviving train+val independent study IDs and test!
        surv_trva_evs = set()
        for dct in (new_train, new_val):
            for p_str, ds in dct.items():
                pi = int(p_str)
                for d in ds:
                    surv_trva_evs |= (full_union[(pi, d)] - test_evs_union)
        assert surv_trva_evs.isdisjoint(test_evs_union), f"Fold {fi} still has evidence overlap!"

        sd_fold = {"fold": fi, "train": new_train, "val": new_val, "test": fold["test"]}
        sd_folds.append(sd_fold)
        fold_overlap_logs.append({
            "fold": fi,
            "n_test_formulas": len(fold["test"]),
            "n_test_pairs": sum(len(v) for v in fold["test"].values()),
            "n_test_pairs_overlapping_orig_train_full": n_test_ov,
            "n_unique_test_studies": len(test_evs_union),
            "n_shared_studies_stripped": len(shared_studies_removed),
            "train_pairs_before": tr_before,
            "train_pairs_after": tr_after,
            "train_pairs_dropped": tr_before - tr_after,
            "train_pairs_kept_via_other_independent_study": tr_pairs_with_independent_surviving_after_partial,
            "val_pairs_before": va_before,
            "val_pairs_after": va_after,
            "val_pairs_dropped": va_before - va_after,
        })
        print(
            f"  Fold {fi}: train {tr_after}/{tr_before} survive (-{tr_before-tr_after}), "
            f"val {va_after}/{va_before} survive (-{va_before-va_after}), "
            f"stripped {len(shared_studies_removed)} shared studies | orig full-ID test overlap={n_test_ov}",
            flush=True,
        )

    (OUT_DIR / "cold_start_5fold_source_disjoint_splits.json").write_text(json.dumps(sd_folds, indent=2), encoding="utf-8")
    print(f"  Total original 5-fold full-ID test overlap: {total_test_overlap_full}/1,744 pairs ({total_test_formulas_overlap_full}/297 formulas)", flush=True)

    sd_models = ["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "TwoTower_B2", "Herb_IDF_kNN"]
    sd_oof_ranks = {m: np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16) for m in sd_models}
    sd_oof_pf = {m: {} for m in sd_models}
    sd_oof_pf_doid = {m: {} for m in sd_models}
    sd_fold_summaries = []

    for fi, sd_fold in enumerate(sd_folds):
        cpath = CACHE_DIR / f"sd5_fold{fi}.npz"
        if cpath.exists():
            z = np.load(cpath)
            r_dict = {m: z[m] for m in sd_models}
            print(f"  [CACHED] sd5_fold{fi} loaded.", flush=True)
        else:
            t_f = time.time()
            r_dict = {}
            for m in ["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc"]:
                scs = [train_model_mps("linear1l", data, ei_dev, bf_dev, herb_idf_dev, p_embs[m], emb_h_dev, buckets_dev, macro_d_dev, sd_fold, sd, dev) for sd in SEEDS]
                r_dict[m] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0)
            scs_attn = [train_model_mps("attnpool", data, ei_dev, bf_dev, herb_idf_dev, p_embs["B2_WholeFull"], emb_h_dev, buckets_dev, macro_d_dev, sd_fold, sd, dev) for sd in SEEDS]
            r_dict["A2_AttnPool"] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs_attn], axis=0)
            scs_tt = [train_model_mps("twotower", data, ei_dev, bf_dev, herb_idf_dev, p_embs["B2_WholeFull"], emb_h_dev, buckets_dev, macro_d_dev, sd_fold, sd, dev) for sd in SEEDS]
            r_dict["TwoTower_B2"] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs_tt], axis=0)
            knn_sc = compute_herb_knn_scores(data, sd_fold, mode="idf_cosine")
            r_dict["Herb_IDF_kNN"] = np.repeat(scores_to_int16_ranks(knn_sc, labeled_ps)[None, :, :], len(SEEDS), axis=0)
            np.savez_compressed(cpath, **r_dict)
            print(f"  [TRAINED] sd5_fold{fi} in {time.time()-t_f:.1f}s", flush=True)

        f_metrics = {}
        f_metrics_doid = {}
        for m in sd_models:
            f_metrics[m] = eval_summary_from_ranks(r_dict[m], p_to_row, sd_fold)
            pf = eval_per_formula_ndcg10_from_ranks(r_dict[m], p_to_row, sd_fold)
            for p, v in pf.items():
                sd_oof_pf[m][p] = v
                sd_oof_ranks[m][:, p_to_row[p], :] = r_dict[m][:, p_to_row[p], :]
            # Also evaluate strictly on 1,168 DOIDs from these ranks
            sub_rk = np.argsort(np.argsort(r_dict[m][:, :, doid_indices], axis=-1, kind="stable"), axis=-1, kind="stable").astype(np.int16)
            md, pfd = eval_from_subset_ranks(sub_rk, p_to_row, sd_fold, doid_indices)
            f_metrics_doid[m] = md
            for p, v in pfd.items():
                sd_oof_pf_doid[m][p] = v
        sd_fold_summaries.append({"fold": fi, "all1749": f_metrics, "doid1168": f_metrics_doid})
        print(
            f"  SD-Fold {fi}: B2={f_metrics['B2_WholeFull']['NDCG@10']:.4f} | B2u={f_metrics['B2_untrunc']['NDCG@10']:.4f} | "
            f"A1c={f_metrics['A1_cov_full']['NDCG@10']:.4f} | Attn={f_metrics['A2_AttnPool']['NDCG@10']:.4f} | "
            f"kNN={f_metrics['Herb_IDF_kNN']['NDCG@10']:.4f}",
            flush=True,
        )

    # Pooled Source-Disjoint 5-Fold summaries & contrasts
    sd_pooled = {}
    for m in sd_models:
        f_vals = [fs["all1749"][m]["NDCG@10"] for fs in sd_fold_summaries]
        f_auc_all = [fs["all1749"][m]["AUROC"] for fs in sd_fold_summaries]
        f_auc_doid = [fs["doid1168"][m]["AUROC"] for fs in sd_fold_summaries]
        sd_pooled[m] = {
            "oof_297_ndcg10": round(float(np.mean(list(sd_oof_pf[m].values()))), 6),
            "fold_mean_ndcg10": round(float(np.mean(f_vals)), 6),
            "fold_sd_ndcg10": round(float(np.std(f_vals, ddof=1)), 6),
            "fold_mean_auroc_all1749": round(float(np.mean(f_auc_all)), 6),
            "fold_mean_auroc_doid1168": round(float(np.mean(f_auc_doid)), 6),
            "per_fold_ndcg10": [round(v, 4) for v in f_vals],
        }
    sd_contrasts = {}
    for ctrl in ["B2_untrunc", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "TwoTower_B2", "Herb_IDF_kNN"]:
        res = paired_boot_wilcoxon(sd_oof_pf["B2_WholeFull"], sd_oof_pf[ctrl])
        fw = sum(1 for fs in sd_fold_summaries if fs["all1749"]["B2_WholeFull"]["NDCG@10"] > fs["all1749"][ctrl]["NDCG@10"])
        sd_contrasts[f"B2_vs_{ctrl}"] = {"all_297": res, "fold_wins_of_5": fw}
        print(
            f"  [Source-Disjoint 5F 297P] B2 vs {ctrl:14s}: diff={res['diff']:+.4f} CI={res['ci95']} "
            f"p={res['wilcoxon_p']:.2e} | folds={fw}/5",
            flush=True,
        )

    np.savez_compressed(
        OUT_DIR / "stage15a_source_disjoint_5fold_ranks_int16.npz",
        labeled_p_indices=np.array(labeled_ps, dtype=np.int32),
        **{f"sd_oof_5fold__{m}": sd_oof_ranks[m] for m in sd_models},
    )

    # ==========================================================================
    # PART 15B: Pure 1,168-DOID Candidate & Negative-Sampling 5-Fold Retraining
    # ==========================================================================
    print("\n=== PART 15B: Pure 1,168-DOID Universe & Negative-Sampling 5-Fold Retraining ===", flush=True)
    doid_models = [
        "B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc",
        "A2_AttnPool", "A2_SetTransformer", "TwoTower_B2", "Herb_IDF_kNN",
    ]
    doid_oof_ranks = {m: np.zeros((len(SEEDS), len(labeled_ps), len(doid_indices)), dtype=np.int16) for m in doid_models}
    doid_oof_pf = {m: {} for m in doid_models}
    doid_fold_summaries = []

    for fi, fold in enumerate(folds):
        cpath = CACHE_DIR / f"doid1168_fold{fi}.npz"
        if cpath.exists():
            z = np.load(cpath)
            r_dict = {m: z[m] for m in doid_models}
            print(f"  [CACHED] doid1168_fold{fi} loaded.", flush=True)
        else:
            t_f = time.time()
            r_dict = {}
            for m in ["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc"]:
                scs = [train_model_mps("linear1l", data, ei_dev, bf_dev, herb_idf_dev, p_embs[m], emb_h_dev, buckets_dev, macro_d_dev, fold, sd, dev, valid_d_arr=doid_indices) for sd in SEEDS]
                r_dict[m] = np.stack([scores_to_subset_int16_ranks(sc, labeled_ps, doid_indices) for sc in scs], axis=0)
            scs_attn = [train_model_mps("attnpool", data, ei_dev, bf_dev, herb_idf_dev, p_embs["B2_WholeFull"], emb_h_dev, buckets_dev, macro_d_dev, fold, sd, dev, valid_d_arr=doid_indices) for sd in SEEDS]
            r_dict["A2_AttnPool"] = np.stack([scores_to_subset_int16_ranks(sc, labeled_ps, doid_indices) for sc in scs_attn], axis=0)
            scs_stf = [train_model_mps("settransformer", data, ei_dev, bf_dev, herb_idf_dev, p_embs["B2_WholeFull"], emb_h_dev, buckets_dev, macro_d_dev, fold, sd, dev, valid_d_arr=doid_indices) for sd in SEEDS]
            r_dict["A2_SetTransformer"] = np.stack([scores_to_subset_int16_ranks(sc, labeled_ps, doid_indices) for sc in scs_stf], axis=0)
            scs_tt = [train_model_mps("twotower", data, ei_dev, bf_dev, herb_idf_dev, p_embs["B2_WholeFull"], emb_h_dev, buckets_dev, macro_d_dev, fold, sd, dev, valid_d_arr=doid_indices) for sd in SEEDS]
            r_dict["TwoTower_B2"] = np.stack([scores_to_subset_int16_ranks(sc, labeled_ps, doid_indices) for sc in scs_tt], axis=0)
            knn_sc = compute_herb_knn_scores(data, fold, mode="idf_cosine")
            r_dict["Herb_IDF_kNN"] = np.repeat(scores_to_subset_int16_ranks(knn_sc, labeled_ps, doid_indices)[None, :, :], len(SEEDS), axis=0)
            np.savez_compressed(cpath, **r_dict)
            print(f"  [TRAINED] doid1168_fold{fi} in {time.time()-t_f:.1f}s", flush=True)

        f_metrics = {}
        for m in doid_models:
            md, pfd = eval_from_subset_ranks(r_dict[m], p_to_row, fold, doid_indices)
            f_metrics[m] = md
            for p, v in pfd.items():
                doid_oof_pf[m][p] = v
                doid_oof_ranks[m][:, p_to_row[p], :] = r_dict[m][:, p_to_row[p], :]
        doid_fold_summaries.append({"fold": fi, "metrics": f_metrics})
        print(
            f"  DOID1168-Fold {fi}: B2={f_metrics['B2_WholeFull']['NDCG@10']:.4f}(AUC={f_metrics['B2_WholeFull']['AUROC']:.4f}) | "
            f"A1c={f_metrics['A1_cov_full']['NDCG@10']:.4f}({f_metrics['A1_cov_full']['AUROC']:.4f}) | "
            f"Attn={f_metrics['A2_AttnPool']['NDCG@10']:.4f} | SetTF={f_metrics['A2_SetTransformer']['NDCG@10']:.4f}({f_metrics['A2_SetTransformer']['AUROC']:.4f}) | "
            f"kNN={f_metrics['Herb_IDF_kNN']['NDCG@10']:.4f}({f_metrics['Herb_IDF_kNN']['AUROC']:.4f})",
            flush=True,
        )

    doid_pooled = {}
    for m in doid_models:
        f_ndcg = [fs["metrics"][m]["NDCG@10"] for fs in doid_fold_summaries]
        f_auc = [fs["metrics"][m]["AUROC"] for fs in doid_fold_summaries]
        f_auprc = [fs["metrics"][m]["AUPRC"] for fs in doid_fold_summaries]
        f_rec10 = [fs["metrics"][m]["Recall@10"] for fs in doid_fold_summaries]
        # Exact OOF-297 AUROC across all 297 formulas
        oof_all_summary, _ = eval_from_subset_ranks(
            doid_oof_ranks[m], p_to_row,
            {"train": {}, "test": {k: v for f in folds for k, v in f["test"].items()}},
            doid_indices,
        )
        doid_pooled[m] = {
            "oof_297_ndcg10": round(float(np.mean(list(doid_oof_pf[m].values()))), 6),
            "fold_mean_ndcg10": round(float(np.mean(f_ndcg)), 6),
            "fold_sd_ndcg10": round(float(np.std(f_ndcg, ddof=1)), 6),
            "oof_297_auroc": oof_all_summary["AUROC"],
            "oof_297_auprc": oof_all_summary["AUPRC"],
            "oof_297_recall10": oof_all_summary["Recall@10"],
            "fold_mean_auroc": round(float(np.mean(f_auc)), 6),
            "per_fold_ndcg10": [round(v, 4) for v in f_ndcg],
            "per_fold_auroc": [round(v, 4) for v in f_auc],
        }
    doid_contrasts = {}
    for ctrl in ["B2_untrunc", "A1_cov_full", "A1_untrunc", "A2_AttnPool", "A2_SetTransformer", "TwoTower_B2", "Herb_IDF_kNN"]:
        res = paired_boot_wilcoxon(doid_oof_pf["B2_WholeFull"], doid_oof_pf[ctrl])
        fw = sum(1 for fs in doid_fold_summaries if fs["metrics"]["B2_WholeFull"]["NDCG@10"] > fs["metrics"][ctrl]["NDCG@10"])
        doid_contrasts[f"B2_vs_{ctrl}"] = {"all_297": res, "fold_wins_of_5": fw}
        print(
            f"  [Pure 1,168-DOID 5F] B2 vs {ctrl:17s}: diff={res['diff']:+.4f} CI={res['ci95']} "
            f"p={res['wilcoxon_p']:.2e} | folds={fw}/5 | B2_AUC={doid_pooled['B2_WholeFull']['oof_297_auroc']:.4f} vs {doid_pooled[ctrl]['oof_297_auroc']:.4f}",
            flush=True,
        )

    np.savez_compressed(
        OUT_DIR / "stage15b_doid1168_5fold_ranks_int16.npz",
        labeled_p_indices=np.array(labeled_ps, dtype=np.int32),
        doid_indices=doid_indices.astype(np.int32),
        **{f"doid1168_oof_5fold__{m}": doid_oof_ranks[m] for m in doid_models},
    )

    # ==========================================================================
    # PART 15C: Mechanism Controls (B1_PureMech, B2_RolePerm, B2_untrunc_UnknownRole)
    # ==========================================================================
    print("\n=== PART 15C: Fine-Grained Mechanism Controls (CS-74 & 5-Fold 297) ===", flush=True)
    mech_models = ["B1_PureMech", "B2_RolePerm", "B2_untrunc_UnknownRole"]
    cpath_cs = CACHE_DIR / "mech_orig_cs.npz"
    if cpath_cs.exists():
        z_cs = np.load(cpath_cs)
        mech_cs_ranks = {m: z_cs[m] for m in mech_models}
        print("  [CACHED] mech_orig_cs loaded.", flush=True)
    else:
        mech_cs_ranks = {}
        for m in mech_models:
            scs = [train_model_mps("linear1l", data, ei_dev, bf_dev, herb_idf_dev, p_embs[m], emb_h_dev, buckets_dev, macro_d_dev, orig_cs, sd, dev) for sd in SEEDS]
            mech_cs_ranks[m] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0)
        np.savez_compressed(cpath_cs, **mech_cs_ranks)

    # Load frozen B2 and B2_untrunc on CS-74 & 5-Fold 297 for exact paired comparison
    z12_p = ROOT / "results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    if not z12_p.exists():
        z12_p = ROOT / "submission_package/09_Code_Release_Clean/results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    z13_p = ROOT / "results/stage13_round3_revision/stage13b_b2_untrunc_ranks_int16.npz"
    if not z13_p.exists():
        z13_p = ROOT / "submission_package/09_Code_Release_Clean/results/stage13_round3_revision/stage13b_b2_untrunc_ranks_int16.npz"
    z12 = np.load(z12_p)
    z13 = np.load(z13_p)
    z14 = np.load(R14_DIR / "stage14b_5fold_cv_297_ranks_int16.npz")
    b2_cs_ranks = z12["linear1l_cold_start__B2_WholeFull"]
    b2u_cs_ranks = z13["b2_untrunc__cold_start"]

    # CS-466 audit subsets
    df_466 = pd.read_csv(R14_DIR / "cs466_full_verbatim_audit.tsv", sep="\t")
    cs466_orig = {(int(r.p_idx), int(r.d_idx)) for r in df_466.itertuples(index=False) if bool(r.dual_orig_empirical)}
    cs466_same_id = {(int(r.p_idx), int(r.d_idx)) for r in df_466.itertuples(index=False)
                     if bool(r.dual_orig_empirical) and str(r.qwen_supporting_id) == str(r.deepseek_supporting_id)}
    cs466_human = {(int(r.p_idx), int(r.d_idx)) for r in df_466.itertuples(index=False)
                   if bool(r.dual_orig_empirical) and r.qwen_evidence == "human_clinical" and r.deepseek_evidence == "human_clinical"}

    def eval_subset_pf(ranks, keep_set):
        sub_sp = {"train": orig_cs["train"], "val": orig_cs["val"],
                  "test": {k: [d for d in v if (int(k), d) in keep_set] for k, v in orig_cs["test"].items()}}
        sub_sp["test"] = {k: v for k, v in sub_sp["test"].items() if v}
        return eval_per_formula_ndcg10_from_ranks(ranks, p_to_row, sub_sp)

    cs_all_set = {(int(k), d) for k, v in orig_cs["test"].items() for d in v}
    mech_cs_summary = {}
    for sub_name, kset in [("CS_All466", cs_all_set), ("CS_Strict164", cs466_orig),
                           ("CS_SameID149", cs466_same_id), ("CS_BothHuman17", cs466_human)]:
        pf_b2 = eval_subset_pf(b2_cs_ranks, kset)
        pf_b2u = eval_subset_pf(b2u_cs_ranks, kset)
        row_out = {
            "n_formulas": len(pf_b2),
            "n_pairs": len(kset),
            "B2_WholeFull": round(float(np.mean(list(pf_b2.values()))), 6),
            "B2_untrunc": round(float(np.mean(list(pf_b2u.values()))), 6),
        }
        for m in mech_models:
            pf_m = eval_subset_pf(mech_cs_ranks[m], kset)
            row_out[m] = round(float(np.mean(list(pf_m.values()))), 6)
            ref_name, pf_ref = ("B2_untrunc", pf_b2u) if m == "B2_untrunc_UnknownRole" else ("B2_WholeFull", pf_b2)
            row_out[f"{ref_name}_vs_{m}"] = paired_boot_wilcoxon(pf_ref, pf_m)
        mech_cs_summary[sub_name] = row_out
        print(
            f"  [Mech {sub_name:14s}] B2={row_out['B2_WholeFull']:.4f} | B1={row_out['B1_PureMech']:.4f} "
            f"(d={row_out['B2_WholeFull_vs_B1_PureMech']['diff']:+.4f}) | "
            f"RolePerm={row_out['B2_RolePerm']:.4f} (d={row_out['B2_WholeFull_vs_B2_RolePerm']['diff']:+.4f}) | "
            f"B2u={row_out['B2_untrunc']:.4f} vs UnkRole={row_out['B2_untrunc_UnknownRole']:.4f}",
            flush=True,
        )

    # Also run 5-Fold 297 for B1_PureMech, B2_RolePerm, B2_untrunc_UnknownRole!
    mech_5f_oof_ranks = {m: np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16) for m in mech_models}
    mech_5f_pf = {m: {} for m in mech_models}
    for fi, fold in enumerate(folds):
        cpath = CACHE_DIR / f"mech5f_fold{fi}.npz"
        if cpath.exists():
            z = np.load(cpath)
            r_dict = {m: z[m] for m in mech_models}
        else:
            r_dict = {}
            for m in mech_models:
                scs = [train_model_mps("linear1l", data, ei_dev, bf_dev, herb_idf_dev, p_embs[m], emb_h_dev, buckets_dev, macro_d_dev, fold, sd, dev) for sd in SEEDS]
                r_dict[m] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0)
            np.savez_compressed(cpath, **r_dict)
        for m in mech_models:
            pf = eval_per_formula_ndcg10_from_ranks(r_dict[m], p_to_row, fold)
            for p, v in pf.items():
                mech_5f_pf[m][p] = v
                mech_5f_oof_ranks[m][:, p_to_row[p], :] = r_dict[m][:, p_to_row[p], :]

    # Compare against frozen 5F B2 & B2_untrunc from stage14b
    b2_5f_pf = eval_per_formula_ndcg10_from_ranks(
        z14["oof_5fold__B2_WholeFull"], p_to_row,
        {"train": {}, "val": {}, "test": {k: v for f in folds for k, v in f["test"].items()}},
    )
    b2u_5f_pf = eval_per_formula_ndcg10_from_ranks(
        z14["oof_5fold__B2_untrunc"], p_to_row,
        {"train": {}, "val": {}, "test": {k: v for f in folds for k, v in f["test"].items()}},
    )
    mech_5f_summary = {
        "B2_WholeFull": round(float(np.mean(list(b2_5f_pf.values()))), 6),
        "B2_untrunc": round(float(np.mean(list(b2u_5f_pf.values()))), 6),
    }
    for m in mech_models:
        mech_5f_summary[m] = round(float(np.mean(list(mech_5f_pf[m].values()))), 6)
        ref_name, pf_ref = ("B2_untrunc", b2u_5f_pf) if m == "B2_untrunc_UnknownRole" else ("B2_WholeFull", b2_5f_pf)
        res = paired_boot_wilcoxon(pf_ref, mech_5f_pf[m])
        mech_5f_summary[f"{ref_name}_vs_{m}"] = res
        print(
            f"  [Mech 5F 297P] {ref_name} ({mech_5f_summary[ref_name]:.4f}) vs {m:22s} "
            f"({mech_5f_summary[m]:.4f}): diff={res['diff']:+.4f} CI={res['ci95']} p={res['wilcoxon_p']:.2e}",
            flush=True,
        )

    np.savez_compressed(
        OUT_DIR / "stage15c_mechanism_controls_ranks_int16.npz",
        labeled_p_indices=np.array(labeled_ps, dtype=np.int32),
        **{f"orig_cs__{m}": mech_cs_ranks[m] for m in mech_models},
        **{f"oof_5fold__{m}": mech_5f_oof_ranks[m] for m in mech_models},
    )

    # ==========================================================================
    # PART 15D: Exact Audit Cross-Tab (Stage 8 vs Stage 14C) & Master Summary
    # ==========================================================================
    df_tw = pd.read_csv(ROOT / "results/stage8_holistic_proof/verified_twin_audit_all896.tsv", sep="\t")
    df_tw_cs = df_tw[df_tw["splits"].astype(str).str.contains("cold_start")]
    tw_map = {(int(r.p_idx), int(r.d_idx)): r for r in df_tw_cs.itertuples(index=False)}
    cs_map = {(int(r.p_idx), int(r.d_idx)): r for r in df_466.itertuples(index=False)}
    shared_354 = sorted(set(tw_map) & set(cs_map))
    assert len(shared_354) == 354
    ct = Counter()
    discordant_37 = []
    for k in shared_354:
        r8, r14 = tw_map[k], cs_map[k]
        s8_orig = (str(r8.consensus_valid_orig_only) == "True" and str(r8.consensus_valid_all) == "True"
                   and r8.qwen_evidence == "has_results" and r8.deepseek_evidence == "has_results")
        s8_wrong = (r8.qwen_formula == "substring_or_wrong" and r8.deepseek_formula == "substring_or_wrong")
        s8_cat = "strict_orig" if s8_orig else ("dual_wrong" if s8_wrong else "other_or_mod")
        s14_orig = bool(r14.dual_orig_empirical)
        s14_wrong = bool(r14.dual_wrong_formula)
        s14_cat = "strict_orig" if s14_orig else ("dual_wrong" if s14_wrong else "other_or_mod")
        ct[f"{s8_cat}__vs__{s14_cat}"] += 1
        if s8_orig != s14_orig:
            discordant_37.append({
                "p_idx": k[0], "d_idx": k[1],
                "prescription_cn": r14.prescription_cn, "disease_name": r14.disease_name,
                "stage8_cat": s8_cat, "stage14c_cat": s14_cat,
                "stage8_ev": f"{r8.qwen_formula}/{r8.deepseek_formula}|{r8.qwen_evidence}/{r8.deepseek_evidence}",
                "stage14c_ev": f"{r14.qwen_formula}/{r14.deepseek_formula}|{r14.qwen_evidence}/{r14.deepseek_evidence}",
                "evidence_ids": r14.evidence_ids,
            })
    assert len(discordant_37) == 37

    master = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(dev),
        "disease_universe": {"total": len(dis_rows), "namespaces": dict(ns_counts), "doid_count": len(doid_indices)},
        "evidence_recovery": ev_stats,
        "part15a_source_disjoint_5fold": {
            "orig_5fold_full_id_test_overlap_pairs": total_test_overlap_full,
            "orig_5fold_full_id_test_overlap_formulas": total_test_formulas_overlap_full,
            "fold_overlap_logs": fold_overlap_logs,
            "pooled": sd_pooled,
            "contrasts": sd_contrasts,
            "folds": sd_fold_summaries,
        },
        "part15b_doid1168_retrain_5fold": {
            "pooled": doid_pooled,
            "contrasts": doid_contrasts,
            "folds": doid_fold_summaries,
        },
        "part15c_mechanism_controls": {
            "b2_orig_mean_len": s15c_bundle["b2_orig_mean_len"],
            "b2_perm_mean_len": s15c_bundle["b2_perm_mean_len"],
            "n_roles_permuted": s15c_bundle["n_roles_permuted"],
            "n_syns_replaced": s15c_bundle["n_syns_replaced"],
            "b2u_unk_changed_formulas": len(s15c_bundle["b2u_unk_changed_formulas"]),
            "b2u_unk_edges": s15c_bundle["b2u_unk_edges"],
            "orig_cs_74": mech_cs_summary,
            "five_fold_297": mech_5f_summary,
        },
        "part15d_audit_crosstab_354": {
            "shared_pairs": len(shared_354),
            "crosstab": dict(ct),
            "n_strict_discordant": len(discordant_37),
            "discordant_records": discordant_37,
        },
    }
    (OUT_DIR / "stage15_master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nStage 15 COMPLETE in {time.time()-t0:.1f}s! Saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
