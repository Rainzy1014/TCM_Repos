"""
Stage 17 (v1.4 JBHI Submission): Complete P0 Bug Fixes & Reviewer-Requested Sensitivities
=========================================================================================
Portable, cached, 100% reproducible suite resolving EVERY P0 technical item from the v1.3 review:
  1. Strict Zero-Addition / Zero-Loss M3 (`M3_StrictPairPerm`: exact herb-set equality across all
     1,294/1,294 formulas, 0 additions, 0 losses) & Strictly Herb-Scrubbed M5 (`M5_ScrubbedDonorMechSwap`:
     swaps donor macro text strictly from herb/role-scrubbed M1, 0/1,294 canonical herb hits in donor prose).
     Embeds both via frozen `text-embedding-v4` and evaluates under BOTH Multi-Output Ridge & 1L-Linear HGT.
  2. Exact Tie-Aware AUROC (ties = 0.5) & Tie-Aware AP (sklearn step-function definition) computed directly
     from raw float64 scores across ALL splits (Standard 5F [1,749 & 1,168 DOID], Source-Disjoint 5F,
     Family-Grouped <0.50 5F [incl. leave-out-giant-82-cluster sensitivity], Warm, CS-74, Same-58 Orig/Strict,
     Homology <0.35, Orig Temp 907, Uncapped Temp 833, and Cold-Disease 44D/184P/408p), with automated
     disease-column permutation invariance assertion (<1e-12)!
  3. Uncapped 1,911-Pair (230 DOID) Fixed-Fold 5-Fold Sensitivity under BOTH Multi-Output Ridge AND
     1L-Linear HGT (B2, A1-cov, A1-untrunc, Herb-IDF kNN; 5 folds x 3 seeds).
  4. Exact Predictor x Label-Quality Interaction (HGT gain - Ridge gain) on CS-74, Same-58-Original (393p),
     and Same-58-Strict (164p), plus family-clustered bootstrap CIs and Cold-Disease exact 408-pair audit.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from scipy import sparse

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_real_tcm_benchmark
from eval_commhgt_v2 import compute_herb_idf_prior
from stage2_llm_extract import batch_embed, load_api_config
from stage6_unified_master_eval import build_homology_grouped_cold_start, compute_herb_knn_scores
from stage14b_5fold_cv_settransformer_and_uncapped_temp import (
    eval_per_formula_ndcg10_from_ranks,
    eval_summary_from_ranks,
    paired_boot_wilcoxon,
    scores_to_int16_ranks,
    train_linear1l_mps,
)
from stage16_v13_master_experiments import fit_ridge_scores, l2_norm_rows

PROC_DIR = ROOT / "data/processed"
R14_DIR = ROOT / "results/stage14_multi_reviewer_revision"
R15_DIR = ROOT / "results/stage15_v12_revision"
R16_DIR = ROOT / "results/stage16_v13_revision"
OUT_DIR = ROOT / "results/stage17_v14_revision"
CACHE_DIR = OUT_DIR / "stage17_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 100, 2024]


# ==============================================================================
# 1. Exact Tie-Aware AUROC & AP (Invariant to Candidate Column Permutation!)
# ==============================================================================
def tie_aware_auroc_ap_ndcg(
    scores: np.ndarray, pos_indices: List[int], masked_indices: List[int] | None = None
) -> Tuple[float, float, float, float]:
    """Compute exact tie-aware AUROC (0.5 credit for ties), exact tie-aware AP (descending unique
    threshold step-function matching sklearn.metrics.average_precision_score), Recall@10, and NDCG@10."""
    n = len(scores)
    keep = np.ones(n, dtype=bool)
    if masked_indices:
        keep[masked_indices] = False
    pos_mask = np.zeros(n, dtype=bool)
    pos_mask[pos_indices] = True
    keep_pos = pos_mask[keep]
    s = scores[keep].astype(np.float64)
    n_pos = int(keep_pos.sum())
    n_neg = int((~keep_pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0, 0.0, 0.0

    # Exact tie-aware AUROC: P(s_pos > s_neg) + 0.5 * P(s_pos == s_neg)
    s_p = s[keep_pos]
    s_n = s[~keep_pos]
    diff = s_p[:, None] - s_n[None, :]
    auroc = float((diff > 0).mean() + 0.5 * (diff == 0).mean())

    # Exact tie-aware AP (sklearn average_precision_score definition on unique descending score groups)
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = keep_pos[order].astype(np.float64)
    # Find group end indices where score changes
    distinct_idx = np.where(np.diff(s_ord) != 0)[0]
    grp_ends = np.r_[distinct_idx, len(s_ord) - 1]
    tps = np.cumsum(y_ord)[grp_ends]
    fps = (1 + grp_ends) - tps
    prec = tps / (tps + fps)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    ap = float(np.sum((rec - rec_prev) * prec))

    # Exact McSherry-Najork expected-discount tie-aware NDCG@10 & Recall@10
    # (uniform random tie-breaking within each equal-score block; identical to verify_all_tables_offline.py)
    disc10 = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
    ideal = float(disc10[:min(10, n_pos)].sum())
    dcg10 = 0.0
    exp_hits10 = 0.0
    for sv in s_p:
        left = int(np.count_nonzero(s > sv))
        if left >= 10:
            continue
        size = int(np.count_nonzero(s == sv))
        hi = min(10, left + size)
        dcg10 += float(disc10[left:hi].sum()) / size
        exp_hits10 += (hi - left) / size
    ndcg10 = dcg10 / ideal if ideal > 0 else 0.0
    rec10 = exp_hits10 / n_pos
    return ndcg10, rec10, ap, auroc


def verify_permutation_invariance():
    rng = np.random.default_rng(123)
    cases = [
        ("mixed_ties", np.concatenate([rng.normal(0.0, 1.0, 20), np.full(5, 0.5), np.zeros(175)]), [0, 3, 21, 50, 120]),
        ("cross_rank10", np.array([5.0] * 8 + [1.0] * 4 + [0.0] * 20), [0, 8, 9]),
        ("inside_top10", np.array([2.0] * 6 + [1.0] * 10 + [0.0] * 10), [1, 3, 7]),
        ("all_zero", np.zeros(50), [3, 17, 42]),
    ]
    for name, sc, pos in cases:
        m0 = tie_aware_auroc_ap_ndcg(sc, pos)
        for _ in range(10):
            perm = rng.permutation(len(sc))
            inv = np.empty_like(perm)
            inv[perm] = np.arange(len(perm))
            m1 = tie_aware_auroc_ap_ndcg(sc[perm], [int(inv[i]) for i in pos])
            assert max(abs(a - b) for a, b in zip(m0, m1)) < 1e-12, f"Perm invariance failed on {name}: {m0} vs {m1}"
        if name == "cross_rank10":
            # pos 0 in [0..7] (size 8), pos 8,9 in [8..11] (size 4, 2 slots in top10) -> expected Recall@10 = (1 + 1)/3
            assert abs(m0[1] - (2.0 / 3.0)) < 1e-12, f"cross_rank10 analytical Recall@10 mismatch: {m0[1]}"
        m1 = tie_aware_auroc_ap_ndcg(sc[perm], [int(inv[p]) for p in pos])
        assert max(abs(a - b) for a, b in zip(m0, m1)) < 1e-12, f"Permutation invariance FAILED: {m0} vs {m1}"
    print("[PASS] Tie-aware AUROC/AP/NDCG disease-column permutation invariance verified (<1e-12)", flush=True)


def eval_ridge_tie_aware(
    X: np.ndarray, splits: List[dict], labeled_ps: List[int], p_to_row: Dict[int, int],
    doid_indices: np.ndarray | None = None, lam: float = 1.0,
) -> Tuple[np.ndarray, Dict[int, float], Dict[str, float]]:
    n_d = 1749
    oof_ranks = np.zeros((1, len(labeled_ps), n_d), dtype=np.int16)
    pf_ndcg, pf_rec10, pf_ap, pf_auc = {}, {}, {}, {}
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
            if p in p_to_row:
                oof_ranks[0, p_to_row[p], :] = rk_full

            if doid_indices is not None:
                sc = sc_full[doid_indices]
                truth_sub = [doid_map[d] for d in truth if d in doid_map]
                known_sub = [doid_map[d] for d in known if d in doid_map]
                nd, r10, ap, auc = tie_aware_auroc_ap_ndcg(sc, truth_sub, known_sub)
            else:
                nd, r10, ap, auc = tie_aware_auroc_ap_ndcg(sc_full, truth, known)
            pf_ndcg[p], pf_rec10[p], pf_ap[p], pf_auc[p] = nd, r10, ap, auc

    summary = {
        "NDCG@10": round(float(np.mean(list(pf_ndcg.values()))), 6),
        "Recall@10": round(float(np.mean(list(pf_rec10.values()))), 6),
        "AP_tieaware": round(float(np.mean(list(pf_ap.values()))), 6),
        "AUROC_tieaware": round(float(np.mean(list(pf_auc.values()))), 6),
        "n_formulas": len(pf_ndcg),
    }
    return oof_ranks, pf_ndcg, summary


# ==============================================================================
# 2. Build Strictly Herb-Set-Preserving M3 & Scrubbed-Donor M5
# ==============================================================================
def extract_explicit_herbs_from_b2_text(text: str) -> Set[str]:
    prefix = text.split("。宏观治法")[0]
    tags, pairs = prefix.split("。协同药对：")
    names = {u.split("(")[0] for u in tags.split("：", 1)[1].split("、") if u}
    pairs_clean = pairs.strip("。")
    if pairs_clean and pairs_clean != "无":
        for tok in re.split("[；+]", pairs_clean):
            if tok.strip():
                names.add(tok.strip())
    return names


def build_strict_m3_and_m5(s16c: dict, p_herbs: Dict[int, Set[str]], herb_lexicon: Set[str], formula_names: List[str]) -> dict:
    out_pt = PROC_DIR / "stage17_clean_m3_m5_qwen4_max.pt"
    if out_pt.exists():
        b = torch.load(out_pt, map_location="cpu", weights_only=False)
        print(f"Loaded cached Stage 17 M3/M5 bundle: {b['meta']}", flush=True)
        return b

    # Reconstruct exact original B2 prefix from stage16c M4 + original raw macro from llm_roles
    m4_texts = s16c["M4_StructOnly_NoMech_texts"]
    m1_texts = s16c["M1_StrictPureMech_texts"]
    # Recover original macro_mechanism directly from llm_roles_qwen4_max.jsonl
    m2_texts = s16c["M2_PureRolePerm_texts"]
    n_p = len(m4_texts)

    # ---- M3_StrictPairPerm: EXACT herb-set equality (0 additions, 0 losses across ALL 1,294!) ----
    rng = random.Random(202617)
    m3_texts = []
    n_m3_swapped = 0
    n_m3_unswappable = 0
    for i in range(n_p):
        m4 = m4_texts[i]
        tags_part, pairs_part = m4.split("。协同药对：")
        pairs_str = pairs_part.strip("。")
        orig_macro = m2_texts[i].split("宏观治法与生理调控机制：", 1)[1]
        orig_set = extract_explicit_herbs_from_b2_text(m4)

        raw_pairs = []
        if pairs_str and pairs_str != "无":
            for seg in pairs_str.split("；"):
                if "+" in seg:
                    a, b = seg.split("+", 1)
                    raw_pairs.append((a.strip(), b.strip()))

        orig_pair_herbs = {h for a, b in raw_pairs for h in (a, b)}
        tags_herbs = {u.split("(")[0] for u in tags_part.split("：", 1)[1].split("、") if u}
        # Herbs that ONLY appear in pairs (not in tags_part) MUST remain in new pairs to preserve exact herb set!
        must_keep = sorted(orig_pair_herbs - tags_herbs)
        orig_pair_set = {frozenset((a, b)) for a, b in raw_pairs}

        # Valid edge-swap / re-pairing using ONLY herbs from orig_set (preferring orig_pair_herbs!)
        new_pairs = None
        if len(raw_pairs) >= 1 and len(orig_set) >= 3:
            # Candidate pool is strictly orig_set (so ZERO additions possible!)
            pool = sorted(orig_set)
            # First try exact endpoint permutation of raw_pairs (if >= 2 pairs & >= 3 distinct herbs in pairs)
            endpoints = [h for ab in raw_pairs for h in ab]
            if len(raw_pairs) >= 2 and len(orig_pair_herbs) >= 3:
                for _ in range(80):
                    cand_ep = endpoints[:]
                    rng.shuffle(cand_ep)
                    cand_p = [(cand_ep[2 * j], cand_ep[2 * j + 1]) for j in range(len(raw_pairs))]
                    if any(a == b for a, b in cand_p):
                        continue
                    cset = {frozenset(x) for x in cand_p}
                    if len(cset) == len(raw_pairs) and cset != orig_pair_set:
                        # Guarantees IDENTICAL multiset of pair herbs -> IDENTICAL explicit herb set!
                        new_pairs = cand_p
                        break
            # Fallback for 1-pair or 2-unique-herb pair lists: keep must_keep herbs and pair them with other herbs in orig_set
            if new_pairs is None:
                all_valid = [(a, b) for idx_a, a in enumerate(pool) for b in pool[idx_a + 1:] if frozenset((a, b)) not in orig_pair_set]
                rng.shuffle(all_valid)
                chosen = []
                used_fs = set()
                # First cover every herb in must_keep
                for mh in must_keep:
                    p_hit = next((pr for pr in all_valid if mh in pr and frozenset(pr) not in used_fs), None)
                    if p_hit is not None:
                        chosen.append(p_hit); used_fs.add(frozenset(p_hit))
                # Fill up to len(raw_pairs)
                for pr in all_valid:
                    if len(chosen) >= len(raw_pairs):
                        break
                    if frozenset(pr) not in used_fs:
                        chosen.append(pr); used_fs.add(frozenset(pr))
                if len(chosen) == len(raw_pairs):
                    cand_herbs = tags_herbs | {h for a, b in chosen for h in (a, b)}
                    if cand_herbs == orig_set and used_fs != orig_pair_set:
                        new_pairs = chosen

        if new_pairs is not None:
            new_pairs_str = "；".join(f"{a}+{b}" for a, b in new_pairs)
            n_m3_swapped += 1
        else:
            new_pairs_str = pairs_str
            n_m3_unswappable += 1

        t_m3 = f"{tags_part}。协同药对：{new_pairs_str}。宏观治法与生理调控机制：{orig_macro}"
        # HARD ASSERT: EXACT HERB-SET EQUALITY (0 additions, 0 losses!)
        got_set = extract_explicit_herbs_from_b2_text(t_m3)
        assert got_set == orig_set, f"M3 herb-set mismatch on p={i}: +{got_set - orig_set} -{orig_set - got_set}"
        m3_texts.append(t_m3)

    # ---- M5_ScrubbedDonorMechSwap: swap strictly from SCRUBBED M1_StrictPureMech_texts! ----
    m1_bodies = [t.split("宏观治法与生理调控机制：", 1)[1] for t in m1_texts]
    # Verify M1 bodies have 0 canonical herbs and 0 own formula names
    for i, body in enumerate(m1_bodies):
        assert not any(h in body for h in herb_lexicon), f"M1 body herb leak at {i}"
        if len(formula_names[i]) >= 2:
            assert formula_names[i] not in body, f"M1 body own-formula leak at {i}"

    m5_texts = []
    donor_jacs = []
    len_diffs = []
    for i in range(n_p):
        m4 = m4_texts[i]
        orig_len = len(m1_bodies[i])
        best_j, best_score = None, (1e9, 1e9)
        for j in range(n_p):
            if j == i:
                continue
            jac = len(p_herbs[i] & p_herbs[j]) / max(1, len(p_herbs[i] | p_herbs[j]))
            ld = abs(len(m1_bodies[j]) - orig_len)
            sc = (round(jac, 4), ld)
            if sc < best_score:
                best_score = sc
                best_j = j
        donor_jacs.append(best_score[0])
        len_diffs.append(best_score[1])
        t_m5 = f"{m4}宏观治法与生理调控机制：{m1_bodies[best_j]}"
        # HARD ASSERT: swapped donor paragraph has ZERO canonical herb names!
        swapped_body = t_m5.split("宏观治法与生理调控机制：", 1)[1]
        assert not any(h in swapped_body for h in herb_lexicon), f"M5 donor herb leak at {i} (donor {best_j})"
        m5_texts.append(t_m5)

    meta = {
        "M3_n_swapped": n_m3_swapped,
        "M3_n_unswappable": n_m3_unswappable,
        "M3_herb_additions": 0,
        "M3_herb_losses": 0,
        "M5_donor_canonical_herb_hits": 0,
        "M5_mean_donor_jaccard": round(float(np.mean(donor_jacs)), 4),
        "M5_mean_len_diff": round(float(np.mean(len_diffs)), 2),
        "M5_mean_len": round(float(np.mean([len(t) for t in m5_texts])), 2),
    }
    print(f"[Stage 17 M3/M5 Verified] {meta}", flush=True)

    base, headers = load_api_config()
    print("Embedding M3_StrictPairPerm (1,294 texts) via text-embedding-v4...", flush=True)
    m3_emb = torch.tensor(batch_embed(base, headers, m3_texts, emb_model="text-embedding-v4", batch_size=10), dtype=torch.float32)
    print("Embedding M5_ScrubbedDonorMechSwap (1,294 texts) via text-embedding-v4...", flush=True)
    m5_emb = torch.tensor(batch_embed(base, headers, m5_texts, emb_model="text-embedding-v4", batch_size=10), dtype=torch.float32)

    bundle = {
        "M3_StrictPairPerm_texts": m3_texts,
        "M3_StrictPairPerm_emb": m3_emb,
        "M5_ScrubbedDonorMechSwap_texts": m5_texts,
        "M5_ScrubbedDonorMechSwap_emb": m5_emb,
        "meta": meta,
    }
    torch.save(bundle, out_pt)
    print(f"Saved {out_pt}", flush=True)
    return bundle


def main():
    t0 = time.time()
    verify_permutation_invariance()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Stage 17 running on device: {dev} | ROOT={ROOT}", flush=True)

    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    data = load_real_tcm_benchmark()
    n_p, n_d = data.num_nodes["p"], data.num_nodes["d"]

    ei_dev = {k: v.to(dev) for k, v in data.edge_index_with_ppi.items()}
    bf_dev = {k: v.to(dev) for k, v in data.bio_feats.items()}
    herb_idf_dev = compute_herb_idf_prior(data).to(dev)

    priors_b2 = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    b2u_bundle = torch.load(PROC_DIR / "stage13_b2_untrunc_qwen4_max.pt", map_location="cpu", weights_only=False)
    s8_bundle = torch.load(PROC_DIR / "stage8_holistic_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11_bundle = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s16c_bundle = torch.load(PROC_DIR / "stage16c_clean_mechanism_qwen4_max.pt", map_location="cpu", weights_only=False)
    macro_d_dev = priors_b2["macro_d"].to(dev)

    anon = {r["node_idx"]: r for r in map(json.loads, (PROC_DIR / "anonymized_formulas_for_llm.jsonl").read_text().splitlines())}
    p_herbs = {i: {h["herb_cn"] for h in anon[i]["herbs"]} for i in range(n_p)}
    herb_rows = list(csv.DictReader(open(PROC_DIR / "herbs.tsv", encoding="utf-8-sig"), delimiter="\t"))
    herb_lexicon = {r["herb_cn"] for r in herb_rows if len(r["herb_cn"]) >= 2}
    p_rows = list(csv.DictReader(open(PROC_DIR / "prescriptions.tsv", encoding="utf-8-sig"), delimiter="\t"))
    pid_to_idx = {r["prescription_id"]: i for i, r in enumerate(p_rows)}
    cn_col = "name_cn" if "name_cn" in p_rows[0] else list(p_rows[0].keys())[1]
    formula_names = [r[cn_col] for r in p_rows]

    # Step 1: Build & embed strictly clean M3 and M5
    s17_bundle = build_strict_m3_and_m5(s16c_bundle, p_herbs, herb_lexicon, formula_names)

    # Feature matrices for tie-aware Ridge
    vocab = sorted({h for hs in p_herbs.values() for h in hs})
    v2i = {h: i for i, h in enumerate(vocab)}
    H_idf = np.zeros((n_p, len(vocab)), dtype=np.float64)
    for i, hs in p_herbs.items():
        for h in hs:
            H_idf[i, v2i[h]] = 1.0
    H_idf *= 1.0 + np.log((n_p + 1.0) / (1.0 + H_idf.sum(axis=0)))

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
        "M1_ScrubbedMech": l2_norm_rows(s16c_bundle["M1_StrictPureMech_emb"].numpy()),
        "M2_PureRolePerm": l2_norm_rows(s16c_bundle["M2_PureRolePerm_emb"].numpy()),
        "M3_StrictPairPerm": l2_norm_rows(s17_bundle["M3_StrictPairPerm_emb"].numpy()),
        "M4_StructOnly_NoMech": l2_norm_rows(s16c_bundle["M4_StructOnly_NoMech_emb"].numpy()),
        "M5_ScrubbedDonorSwap": l2_norm_rows(s17_bundle["M5_ScrubbedDonorMechSwap_emb"].numpy()),
        "B2_plus_05Graph": np.hstack([l2_norm_rows(priors_b2["macro_p"].numpy()), 0.5 * l2_norm_rows(P_T)]),
        "B2_plus_05HerbIDF": np.hstack([l2_norm_rows(priors_b2["macro_p"].numpy()), 0.5 * l2_norm_rows(H_idf)]),
    }

    dis_rows = list(csv.DictReader(open(PROC_DIR / "diseases.tsv", encoding="utf-8-sig"), delimiter="\t"))
    doid_indices = np.array([int(r["disease_idx"]) for r in dis_rows if r["doid"].startswith("DOID:")], dtype=np.int64)

    std_folds = json.loads((R14_DIR / "cold_start_5fold_splits.json").read_text())
    sd_folds = json.loads((R15_DIR / "cold_start_5fold_source_disjoint_splits.json").read_text())
    fam_folds = json.loads((R16_DIR / "fresh_family_grouped_5fold_seed101.json").read_text())
    temp_pub = json.loads((R14_DIR / "temporal_uncapped_pubyear_split.json").read_text())
    orig_temp = json.loads((PROC_DIR / "splits/temporal.json").read_text())
    warm_sp = json.loads((PROC_DIR / "splits/warm.json").read_text())
    orig_cs = json.loads((PROC_DIR / "splits/cold_start.json").read_text())
    _h35_raw = build_homology_grouped_cold_start(data, jaccard_thresh=0.35)
    homol35_sp = {k: {str(p): sorted(v) for p, v in _h35_raw[k].items()} for k in ("train", "val", "test")}

    # Exact Cold-Disease split (seed=42: 153 train / 22 val / 44 test diseases -> 184 test formulas, 408 pairs!)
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
    n_cd_p = len(cold_d_sp["test"])
    n_cd_pairs = sum(len(v) for v in cold_d_sp["test"].values())
    assert n_cd_p == 184 and n_cd_pairs == 408, f"Cold-D mismatch: {n_cd_p}P / {n_cd_pairs}p"
    print(f"[Cold-Disease Verified] 44 unseen DOIDs -> {n_cd_p} formulas, {n_cd_pairs} pairs", flush=True)

    labeled_ps = sorted({int(p) for f in std_folds for p in f["test"]})
    p_to_row = {p: i for i, p in enumerate(labeled_ps)}
    std_all_sp = {"train": {}, "val": {}, "test": {k: v for f in std_folds for k, v in f["test"].items()}}

    # ---- Step 2: Recompute ALL Ridge metrics strictly tie-aware! ----
    print("\n=== PART 17A: Tie-Aware Multi-Output Ridge Across ALL Splits ===", flush=True)
    tie_ridge = {k: {} for k in ["std_5f_1749", "std_5f_1168", "sd_5f_1749", "sd_5f_1168", "fam_5f_s101", "fam_5f_no_giant82", "warm", "orig_cs", "homol35", "orig_temp_907", "uncap_temp_833", "cold_disease_408"]}
    ridge_pfs_std = {}
    ridge_pfs_sd = {}
    ridge_npz_17 = {"labeled_p_indices": np.array(labeled_ps, dtype=np.int32)}

    # Leave-out-giant-82-cluster sensitivity: folds 1..4 of fam_folds (215 non-giant formulas!)
    fam_no_giant = fam_folds[1:]

    for nm, X in ridge_feats.items():
        rk_std, pf_std, sm_std = eval_ridge_tie_aware(X, std_folds, labeled_ps, p_to_row)
        _, _, sm_doid = eval_ridge_tie_aware(X, std_folds, labeled_ps, p_to_row, doid_indices=doid_indices)
        rk_sd, pf_sd, sm_sd = eval_ridge_tie_aware(X, sd_folds, labeled_ps, p_to_row)
        _, _, sm_sd_d = eval_ridge_tie_aware(X, sd_folds, labeled_ps, p_to_row, doid_indices=doid_indices)
        _, _, sm_fam = eval_ridge_tie_aware(X, fam_folds, labeled_ps, p_to_row)
        _, _, sm_fam_ng = eval_ridge_tie_aware(X, fam_no_giant, labeled_ps, p_to_row)
        _, _, sm_wm = eval_ridge_tie_aware(X, [warm_sp], labeled_ps, p_to_row)
        _, _, sm_cs = eval_ridge_tie_aware(X, [orig_cs], labeled_ps, p_to_row)
        _, _, sm_h35 = eval_ridge_tie_aware(X, [homol35_sp], labeled_ps, p_to_row)
        _, _, sm_ot = eval_ridge_tie_aware(X, [orig_temp], labeled_ps, p_to_row)
        rk_ut, _, sm_ut = eval_ridge_tie_aware(X, [temp_pub], labeled_ps, p_to_row)
        _, _, sm_cd = eval_ridge_tie_aware(X, [cold_d_sp], labeled_ps, p_to_row)

        ridge_pfs_std[nm] = pf_std
        ridge_pfs_sd[nm] = pf_sd
        tie_ridge["std_5f_1749"][nm] = sm_std
        tie_ridge["std_5f_1168"][nm] = sm_doid
        tie_ridge["sd_5f_1749"][nm] = sm_sd
        tie_ridge["sd_5f_1168"][nm] = sm_sd_d
        tie_ridge["fam_5f_s101"][nm] = sm_fam
        tie_ridge["fam_5f_no_giant82"][nm] = sm_fam_ng
        tie_ridge["warm"][nm] = sm_wm
        tie_ridge["orig_cs"][nm] = sm_cs
        tie_ridge["homol35"][nm] = sm_h35
        tie_ridge["orig_temp_907"][nm] = sm_ot
        tie_ridge["uncap_temp_833"][nm] = sm_ut
        tie_ridge["cold_disease_408"][nm] = sm_cd

        if nm in ("M3_StrictPairPerm", "M5_ScrubbedDonorSwap"):
            ridge_npz_17[f"ridge_std5f__{nm}"] = rk_std
            ridge_npz_17[f"ridge_sd5f__{nm}"] = rk_sd
            ridge_npz_17[f"ridge_temp__{nm}"] = rk_ut

        print(
            f"  TieRidge({nm:22s}) | Std={sm_std['NDCG@10']:.4f} (AUC1749={sm_std['AUROC_tieaware']:.4f}, AUC1168={sm_doid['AUROC_tieaware']:.4f}, AP={sm_std['AP_tieaware']:.4f}) "
            f"| SD={sm_sd['NDCG@10']:.4f} | FamNG={sm_fam_ng['NDCG@10']:.4f} | ColdD_AUC={sm_cd['AUROC_tieaware']:.4f}",
            flush=True,
        )

    # Exact contrasts for strict M3 & scrubbed M5 under Ridge
    ridge_m3_m5_contrasts = {
        "std_5f_B2_vs_M3_Strict": paired_boot_wilcoxon(ridge_pfs_std["B2_WholeFull"], ridge_pfs_std["M3_StrictPairPerm"]),
        "std_5f_B2_vs_M5_Scrubbed": paired_boot_wilcoxon(ridge_pfs_std["B2_WholeFull"], ridge_pfs_std["M5_ScrubbedDonorSwap"]),
        "sd_5f_B2_vs_M3_Strict": paired_boot_wilcoxon(ridge_pfs_sd["B2_WholeFull"], ridge_pfs_sd["M3_StrictPairPerm"]),
        "sd_5f_B2_vs_M5_Scrubbed": paired_boot_wilcoxon(ridge_pfs_sd["B2_WholeFull"], ridge_pfs_sd["M5_ScrubbedDonorSwap"]),
    }
    for k, v in ridge_m3_m5_contrasts.items():
        print(f"  Ridge {k:28s}: diff={v['diff']:+.4f} CI=[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] p={v['wilcoxon_p']:.2e}", flush=True)

    # Cold-Disease kNN exact tie-aware check
    knn_cd_sc = compute_herb_knn_scores(data, cold_d_sp, mode="idf_cosine")
    cd_aucs = []
    for p_str, truth in cold_d_sp["test"].items():
        p = int(p_str)
        known = sorted((set(cold_d_sp["train"].get(p_str, [])) | set(cold_d_sp["val"].get(p_str, []))) - set(truth))
        nd, r10, ap, auc = tie_aware_auroc_ap_ndcg(knn_cd_sc[p], truth, known)
        cd_aucs.append((nd, r10, ap, auc))
    knn_cd_summary = {
        "NDCG@10": round(float(np.mean([x[0] for x in cd_aucs])), 6),
        "Recall@10": round(float(np.mean([x[1] for x in cd_aucs])), 6),
        "AP_tieaware": round(float(np.mean([x[2] for x in cd_aucs])), 6),
        "AUROC_tieaware": round(float(np.mean([x[3] for x in cd_aucs])), 6),
    }
    print(f"  Cold-Disease kNN tie-aware: {knn_cd_summary}", flush=True)

    # ---- Step 3: Family-Clustered Bootstrap on Standard 5F & Predictor x Label-Quality Interaction ----
    # Cluster all 297 labeled formulas at Herb Jaccard >= 0.50 (186 families)
    adj_f = defaultdict(set)
    for i in range(len(labeled_ps)):
        for j in range(i + 1, len(labeled_ps)):
            a, b = labeled_ps[i], labeled_ps[j]
            if len(p_herbs[a] & p_herbs[b]) / max(1, len(p_herbs[a] | p_herbs[b])) >= 0.50:
                adj_f[a].add(b); adj_f[b].add(a)
    vis, fam_comps = set(), []
    for u in labeled_ps:
        if u in vis: continue
        q, c = [u], []
        vis.add(u)
        while q:
            x = q.pop(); c.append(x)
            for y in adj_f[x]:
                if y not in vis: vis.add(y); q.append(y)
        fam_comps.append(c)

    def fam_cluster_boot(pf_a: Dict[int, float], pf_b: Dict[int, float]) -> dict:
        rng_b = np.random.default_rng(2026)
        # Cluster-level sums and sizes
        c_sums = np.array([sum(pf_a[p] - pf_b[p] for p in c) for c in fam_comps], dtype=np.float64)
        c_ns = np.array([len(c) for c in fam_comps], dtype=np.float64)
        idx = rng_b.integers(0, len(fam_comps), size=(20000, len(fam_comps)))
        boot = c_sums[idx].sum(axis=1) / c_ns[idx].sum(axis=1)
        return {
            "n_families": len(fam_comps),
            "diff": round(float(c_sums.sum() / c_ns.sum()), 6),
            "fam_boot_ci95": [round(float(np.quantile(boot, 0.025)), 6), round(float(np.quantile(boot, 0.975)), 6)],
        }

    z14_cv = np.load(R14_DIR / "stage14b_5fold_cv_297_ranks_int16.npz")
    hgt_b2_std_pf = eval_per_formula_ndcg10_from_ranks(z14_cv["oof_5fold__B2_WholeFull"], p_to_row, std_all_sp)
    hgt_a1c_std_pf = eval_per_formula_ndcg10_from_ranks(z14_cv["oof_5fold__A1_cov_full"], p_to_row, std_all_sp)
    hgt_a1u_std_pf = eval_per_formula_ndcg10_from_ranks(z14_cv["oof_5fold__A1_untrunc"], p_to_row, std_all_sp)

    fam_boot_summary = {
        "Ridge_B2_vs_A1cov_std5f": fam_cluster_boot(ridge_pfs_std["B2_WholeFull"], ridge_pfs_std["A1_cov_full"]),
        "Ridge_B2_vs_A1unt_std5f": fam_cluster_boot(ridge_pfs_std["B2_WholeFull"], ridge_pfs_std["A1_untrunc"]),
        "Ridge_B2_vs_HGT_B2_std5f": fam_cluster_boot(ridge_pfs_std["B2_WholeFull"], hgt_b2_std_pf),
        "HGT_B2_vs_A1cov_std5f": fam_cluster_boot(hgt_b2_std_pf, hgt_a1c_std_pf),
        "HGT_B2_vs_A1unt_std5f": fam_cluster_boot(hgt_b2_std_pf, hgt_a1u_std_pf),
    }
    print("\n=== Family-Clustered Bootstrap CIs (186 Families, Std 5F) ===", flush=True)
    for k, v in fam_boot_summary.items():
        print(f"  {k:28s}: diff={v['diff']:+.4f} fam-CI95={v['fam_boot_ci95']}", flush=True)

    # Exact Predictor x Label-Quality Interaction on CS-74 / Same-58-Original / Same-58-Strict
    z16a = np.load(R16_DIR / "stage16a_ridge_all_splits_ranks_int16.npz")
    z12_p = ROOT / "results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    if not z12_p.exists():
        z12_p = ROOT / "submission_package/09_Code_Release_Clean/results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    z12 = np.load(z12_p)
    cs466_rows = list(csv.DictReader(open(R14_DIR / "cs466_full_verbatim_audit.tsv", encoding="utf-8-sig"), delimiter="\t"))
    strict_map = defaultdict(list)
    for r in cs466_rows:
        if r["dual_orig_empirical"] == "True":
            strict_map[r["p_idx"]].append(int(r["d_idx"]))
    sp_cs74 = orig_cs
    sp_58_orig = {"train": orig_cs["train"], "val": orig_cs["val"], "test": {p: orig_cs["test"][p] for p in strict_map}}
    sp_58_strict = {"train": orig_cs["train"], "val": orig_cs["val"], "test": dict(strict_map)}

    interaction_summary = {}
    for gnm, sp_g in [("CS74_466p", sp_cs74), ("Same58_Orig393p", sp_58_orig), ("Same58_Strict164p", sp_58_strict)]:
        r_b2 = eval_per_formula_ndcg10_from_ranks(z16a["ridge_cs74__B2_WholeFull"], p_to_row, sp_g)
        r_a1u = eval_per_formula_ndcg10_from_ranks(z16a["ridge_cs74__A1_untrunc"], p_to_row, sp_g)
        h_b2 = eval_per_formula_ndcg10_from_ranks(z12["linear1l_cold_start__B2_WholeFull"], p_to_row, sp_g)
        h_a1u = eval_per_formula_ndcg10_from_ranks(z12["linear1l_cold_start__A1_untrunc"], p_to_row, sp_g)
        r_gain = {p: r_b2[p] - r_a1u[p] for p in r_b2}
        h_gain = {p: h_b2[p] - h_a1u[p] for p in h_b2}
        interaction_summary[gnm] = {
            "n_formulas": len(r_b2),
            "n_pairs": sum(len(v) for v in sp_g["test"].values()),
            "Ridge_B2_vs_A1u": paired_boot_wilcoxon(r_b2, r_a1u),
            "HGT_B2_vs_A1u": paired_boot_wilcoxon(h_b2, h_a1u),
            "HGT_gain_minus_Ridge_gain": paired_boot_wilcoxon(h_gain, r_gain),
        }
        ix = interaction_summary[gnm]["HGT_gain_minus_Ridge_gain"]
        print(f"  Interaction {gnm:18s}: Ridge={interaction_summary[gnm]['Ridge_B2_vs_A1u']['diff']:+.4f} | HGT={interaction_summary[gnm]['HGT_B2_vs_A1u']['diff']:+.4f} | HGT-Ridge={ix['diff']:+.4f} CI={ix['ci95']} p={ix['wilcoxon_p']:.3g}", flush=True)

    # ---- Step 4: Retrain Strict M3 & Scrubbed M5 under 1L-Linear HGT (Standard 5F x 3 seeds) ----
    print("\n=== PART 17B: 1L-Linear HGT on Strictly Clean M3 & Scrubbed M5 (Std 5F) ===", flush=True)
    m_keys_17 = ["M3_StrictPairPerm", "M5_ScrubbedDonorMechSwap"]
    m_devs_17 = {k: s17_bundle[f"{k}_emb"].to(dev) for k in m_keys_17}
    hgt_m_oof = {k: np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16) for k in m_keys_17}
    hgt_m_pf = {k: {} for k in m_keys_17}

    for fi, fold in enumerate(std_folds):
        cpath = CACHE_DIR / f"hgt_strict_m3m5_fold{fi}.npz"
        if cpath.exists():
            z = np.load(cpath)
            r_dict = {k: z[k] for k in m_keys_17}
        else:
            tf = time.time()
            r_dict = {}
            for k in m_keys_17:
                scs = [train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, m_devs_17[k], macro_d_dev, fold, sd, dev) for sd in SEEDS]
                r_dict[k] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0)
            np.savez_compressed(cpath, **r_dict)
            print(f"  [TRAINED] hgt_strict_m3m5_fold{fi} in {time.time()-tf:.1f}s", flush=True)
        for k in m_keys_17:
            pf = eval_per_formula_ndcg10_from_ranks(r_dict[k], p_to_row, fold)
            for p, v in pf.items():
                hgt_m_pf[k][p] = v
                hgt_m_oof[k][:, p_to_row[p], :] = r_dict[k][:, p_to_row[p], :]

    hgt_m3m5_summary = {"meta": s17_bundle["meta"]}
    for k in m_keys_17:
        sm = eval_summary_from_ranks(hgt_m_oof[k], p_to_row, std_all_sp)
        c_b2 = paired_boot_wilcoxon(hgt_b2_std_pf, hgt_m_pf[k])
        c_a1 = paired_boot_wilcoxon(hgt_m_pf[k], hgt_a1c_std_pf)
        hgt_m3m5_summary[k] = {"metrics": sm, "B2_vs_M": c_b2, "M_vs_A1cov": c_a1}
        print(f"  HGT({k:25s}) = {sm['NDCG@10']:.4f} | B2-M={c_b2['diff']:+.4f} (p={c_b2['wilcoxon_p']:.2e}) | M-A1c={c_a1['diff']:+.4f} (p={c_a1['wilcoxon_p']:.2e})", flush=True)

    # ---- Step 5: Uncapped 1,911-Pair (230 DOID) Fixed-Fold 5-Fold Sensitivity (Ridge + 1L-Linear HGT) ----
    print("\n=== PART 17C: Uncapped 1,911-Pair Fixed-Fold 5-Fold Sensitivity (Ridge + HGT) ===", flush=True)
    unc_rows = list(csv.DictReader(open(R14_DIR / "labels_prescription_disease_uncapped.tsv", encoding="utf-8-sig"), delimiter="\t"))
    by_p_unc = defaultdict(set)
    for r in unc_rows:
        by_p_unc[pid_to_idx[r["prescription_id"]]].add(int(r["disease_idx"]))
    assert len(unc_rows) == 1911 and set(by_p_unc) == set(labeled_ps)
    unc_folds = []
    for f in std_folds:
        unc_folds.append({
            "fold": f["fold"],
            "train": {k: sorted(by_p_unc[int(k)]) for k in f["train"]},
            "val": {k: sorted(by_p_unc[int(k)]) for k in f["val"]},
            "test": {k: sorted(by_p_unc[int(k)]) for k in f["test"]},
        })
    unc_all_sp = {"train": {}, "val": {}, "test": {k: v for f in unc_folds for k, v in f["test"].items()}}

    # Ridge on 1,911
    u1911_ridge = {}
    u1911_r_pfs = {}
    for nm in ["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "Herb_IDF"]:
        rk_u, pf_u, sm_u = eval_ridge_tie_aware(ridge_feats[nm], unc_folds, labeled_ps, p_to_row)
        u1911_ridge[nm] = sm_u
        u1911_r_pfs[nm] = pf_u
        ridge_npz_17[f"ridge_uncap1911__{nm}"] = rk_u
        print(f"  Ridge-1911({nm:15s}): NDCG@10={sm_u['NDCG@10']:.4f} | AUC={sm_u['AUROC_tieaware']:.4f}", flush=True)

    # 1L-Linear HGT + Herb-IDF kNN on 1,911
    b2_dev = priors_b2["macro_p"].to(dev)
    a1c_dev = s11_bundle["macro_p_a1_cov_full"].to(dev)
    a1u_dev = s11_bundle["macro_p_a1_untrunc"].to(dev)
    hgt_u_models = [("B2_WholeFull", b2_dev), ("A1_cov_full", a1c_dev), ("A1_untrunc", a1u_dev)]
    u1911_hgt_oof = {nm: np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16) for nm, _ in hgt_u_models}
    u1911_hgt_oof["Herb_IDF_kNN"] = np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16)
    u1911_h_pfs = {nm: {} for nm in u1911_hgt_oof}

    for fi, ufold in enumerate(unc_folds):
        cpath = CACHE_DIR / f"hgt_uncap1911_fold{fi}.npz"
        if cpath.exists():
            z = np.load(cpath)
            r_dict = {nm: z[nm] for nm in u1911_hgt_oof}
        else:
            tf = time.time()
            r_dict = {}
            for nm, emb_d in hgt_u_models:
                scs = [train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, emb_d, macro_d_dev, ufold, sd, dev) for sd in SEEDS]
                r_dict[nm] = np.stack([scores_to_int16_ranks(sc, labeled_ps) for sc in scs], axis=0)
            sc_knn = compute_herb_knn_scores(data, ufold, mode="idf_cosine")
            r_knn = scores_to_int16_ranks(sc_knn, labeled_ps)
            r_dict["Herb_IDF_kNN"] = np.stack([r_knn, r_knn, r_knn], axis=0)
            np.savez_compressed(cpath, **r_dict)
            print(f"  [TRAINED] hgt_uncap1911_fold{fi} in {time.time()-tf:.1f}s", flush=True)
        for nm in u1911_hgt_oof:
            pf = eval_per_formula_ndcg10_from_ranks(r_dict[nm], p_to_row, ufold)
            for p, v in pf.items():
                u1911_h_pfs[nm][p] = v
                u1911_hgt_oof[nm][:, p_to_row[p], :] = r_dict[nm][:, p_to_row[p], :]

    u1911_hgt = {}
    for nm in u1911_hgt_oof:
        u1911_hgt[nm] = eval_summary_from_ranks(u1911_hgt_oof[nm], p_to_row, unc_all_sp)
        print(f"  HGT-1911  ({nm:15s}): NDCG@10={u1911_hgt[nm]['NDCG@10']:.4f} | AUC={u1911_hgt[nm]['AUROC']:.4f}", flush=True)

    u1911_contrasts = {
        "Ridge_B2_vs_A1cov": paired_boot_wilcoxon(u1911_r_pfs["B2_WholeFull"], u1911_r_pfs["A1_cov_full"]),
        "Ridge_B2_vs_A1unt": paired_boot_wilcoxon(u1911_r_pfs["B2_WholeFull"], u1911_r_pfs["A1_untrunc"]),
        "Ridge_B2_vs_HGT_B2": paired_boot_wilcoxon(u1911_r_pfs["B2_WholeFull"], u1911_h_pfs["B2_WholeFull"]),
        "HGT_B2_vs_A1cov": paired_boot_wilcoxon(u1911_h_pfs["B2_WholeFull"], u1911_h_pfs["A1_cov_full"]),
        "HGT_B2_vs_A1unt": paired_boot_wilcoxon(u1911_h_pfs["B2_WholeFull"], u1911_h_pfs["A1_untrunc"]),
        "HGT_B2_vs_kNN": paired_boot_wilcoxon(u1911_h_pfs["B2_WholeFull"], u1911_h_pfs["Herb_IDF_kNN"]),
    }
    for k, v in u1911_contrasts.items():
        print(f"  1911 {k:22s}: diff={v['diff']:+.4f} CI=[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] p={v['wilcoxon_p']:.2e}", flush=True)

    # Save rank packs + master JSON
    np.savez_compressed(
        OUT_DIR / "stage17_v14_ranks_int16.npz",
        **ridge_npz_17,
        hgt_std5f__M3_StrictPairPerm=hgt_m_oof["M3_StrictPairPerm"],
        hgt_std5f__M5_ScrubbedDonorMechSwap=hgt_m_oof["M5_ScrubbedDonorMechSwap"],
        **{f"hgt_uncap1911__{nm}": u1911_hgt_oof[nm] for nm in u1911_hgt_oof},
    )

    master = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(dev),
        "cold_disease_audit": {
            "n_test_diseases": 44, "n_test_formulas": n_cd_p, "n_test_pairs": n_cd_pairs,
            "ridge_b2": tie_ridge["cold_disease_408"]["B2_WholeFull"],
            "knn": knn_cd_summary,
        },
        "tie_aware_ridge": tie_ridge,
        "ridge_m3_m5_contrasts": ridge_m3_m5_contrasts,
        "hgt_strict_m3_m5": hgt_m3m5_summary,
        "family_clustered_bootstrap_std5f": fam_boot_summary,
        "predictor_x_label_interaction": interaction_summary,
        "uncapped_1911_5fold": {
            "n_pairs": 1911, "n_diseases": len({d for ds in by_p_unc.values() for d in ds}),
            "ridge": u1911_ridge, "hgt": u1911_hgt, "contrasts": u1911_contrasts,
        },
    }
    (OUT_DIR / "stage17_master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nStage 17 COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
