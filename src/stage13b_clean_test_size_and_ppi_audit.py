"""
Stage 13B: Clean-Test Label Sensitivity, Unseen-Disease Generalization Boundary,
           Formula-Size Stratification (<=8 vs >8 Herbs) + Empirical B2-untrunc Control (R3-M2),
           and Disease-Clustered PPI & Graph-Component Reconciliation.

1. Clean-Test Sensitivity & Unseen-Disease Boundary (directly from bundled int16 rank packs):
   - All 466 DB labels (74/466)
   - Removing 102 dual-wrong/substring test labels (68/364) + exact 0.0432 / 14.3% B2 contribution
   - Strict T316 original-empirical (37/114) + 20,000-rep formula bootstrap 95% CIs
   - Strict Single-PMID (34/68) + 20,000-rep bootstrap CIs
   - No similar training neighbor (Jaccard < 0.35, 26/124)
   - Train-unseen diseases (24 formulas / 32 labels -> 0/32 Top-10 hits across all 5 models!)
2. Formula-Size Stratification (|H_p| <= 8 vs |H_p| > 8) + Empirical `B2-untrunc` Control (R3-M2):
   - Reports exact `|H_p| <= 8` vs `|H_p| > 8` formula counts & stratified B2 vs A1-cov / A1-untrunc /
     A2-AttnPool / kNN across Cold-Start, Warm, Homology <0.35, and Temporal.
   - Constructs `B2-untrunc`: removes the 8-herb cap in `B2` so ALL canonical herbs in every formula
     are explicitly role-tagged (0/1,294 missing canonical herbs!), embeds with identical
     `text-embedding-v4`, and trains identical 3-seed `1L-Linear` on Cold-Start, Warm, Homology<0.35,
     and Temporal — directly resolving Reviewer B R3-M2!
3. Disease-Clustered PPI Sensitivity & Undirected Formula-Comparison Graph Triangle Audit:
   - Recomputes exact 7-disease clustering on the 20 No-PPI-Clean pairs (formula-weighted flip p=0.03125,
     disease-equal-weight flip p=0.046875, top-3 diseases = 16/20, median raw linked targets 21 vs 7.5).
   - Verifies exact 48 triangles in the undirected T316 formula-comparison graph (non-bipartite!).
"""

import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from dataset import load_real_tcm_benchmark
from eval_commhgt_v2 import compute_herb_idf_prior
from stage2_llm_extract import batch_embed, load_api_config
from stage5a_benchmark_and_ablations import split_dict_to_pairs
from stage6_unified_master_eval import (
    build_homology_grouped_cold_start,
    compute_herb_knn_scores,
    get_formula_herb_sets,
)
from stage7c_holistic_decomposition import (
    build_similar_herb_divergent_indication_benchmark,
    train_commtcm_condition,
    train_linear1l_condition,
)
from stage8c_run_holistic_experiments import (
    compute_formula_families,
    evaluate_twin_with_cluster_stats,
    paired_cluster_contrast,
)

import os
ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parent.parent)))
PROC_DIR = ROOT / "data/processed"
RELEASE_DIR = ROOT / "submission_package/09_Code_Release_Clean"
if not (RELEASE_DIR / "results/stage12_round2_revision").exists():
    RELEASE_DIR = ROOT
OUT_DIR = ROOT / "results/stage13_round3_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)
B2_UNTRUNC_PT = PROC_DIR / "stage13_b2_untrunc_qwen4_max.pt"


def ndcg10_from_ranks_row(ranks_1based: np.ndarray, pos_set: Set[int], train_mask: Set[int]) -> float:
    """Compute filtered NDCG@10 from 1-based rank row (exact match to evaluate_full_universe)."""
    # Filtered ranking excludes train_mask diseases
    if not pos_set:
        return 0.0
    # Convert 1-based full-universe rank to filtered rank by counting how many non-masked items rank ahead
    # Fast exact computation: sort eligible indices by full rank
    n_d = len(ranks_1based)
    elig = np.ones(n_d, dtype=bool)
    for d in train_mask:
        if d not in pos_set:
            elig[d] = False
    elig_ids = np.where(elig)[0]
    order = elig_ids[np.argsort(ranks_1based[elig_ids], kind="mergesort")]
    top10 = order[:10]
    dcg = 0.0
    for k, d in enumerate(top10, 1):
        if int(d) in pos_set:
            dcg += 1.0 / np.log2(k + 1.0)
    k_ideal = min(10, len(pos_set))
    idcg = sum(1.0 / np.log2(k + 1.0) for k in range(1, k_ideal + 1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def macro_ndcg10_from_rank_pack(ranks_3seed: np.ndarray, train_pos: Dict[int, Set[int]], target_pos: Dict[int, Set[int]], p_to_row: Dict[int, int]) -> Dict[int, float]:
    out = {}
    for p, pset in sorted(target_pos.items()):
        if not pset:
            continue
        ridx = p_to_row[p]
        tmask = train_pos.get(p, set())
        vals = [ndcg10_from_ranks_row(ranks_3seed[s, ridx], pset, tmask) for s in range(ranks_3seed.shape[0])]
        out[p] = float(np.mean(vals))
    return out


def macro_ndcg10_from_scores_3seed(scores_3seed: np.ndarray, train_pos: Dict[int, Set[int]], target_pos: Dict[int, Set[int]]) -> Dict[int, float]:
    out = {}
    for p, pset in sorted(target_pos.items()):
        if not pset:
            continue
        tmask = train_pos.get(p, set())
        vals = []
        for s in range(scores_3seed.shape[0]):
            sc = scores_3seed[s, p].astype(np.float64).copy()
            for d in tmask:
                if d not in pset:
                    sc[d] = -1e18
            top10 = np.argsort(-sc)[:10]
            dcg = sum(1.0 / np.log2(k + 1.0) for k, d in enumerate(top10, 1) if int(d) in pset)
            k_ideal = min(10, len(pset))
            idcg = sum(1.0 / np.log2(k + 1.0) for k in range(1, k_ideal + 1))
            vals.append(dcg / idcg if idcg > 0 else 0.0)
        out[p] = float(np.mean(vals))
    return out


def paired_boot_ci(a_map: Dict[int, float], b_map: Dict[int, float], n_boot: int = 20000, seed: int = 2026) -> dict:
    ps = sorted(set(a_map.keys()) & set(b_map.keys()))
    diffs = np.array([a_map[p] - b_map[p] for p in ps], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nz = diffs[np.abs(diffs) > 1e-12]
    pw = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    return {
        "n": len(ps),
        "mean_a": round(float(np.mean([a_map[p] for p in ps])), 4),
        "mean_b": round(float(np.mean([b_map[p] for p in ps])), 4),
        "delta": round(float(diffs.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wilcoxon_p": pw,
    }


def exact_sign_flip_continuous(vals: List[float]) -> float:
    n = len(vals)
    arr = np.array(vals, dtype=np.float64)
    obs = abs(float(arr.sum()))
    cnt = 0
    total = 1 << n
    for mask in range(total):
        s = 0.0
        for i in range(n):
            s += arr[i] if (mask & (1 << i)) else -arr[i]
        if abs(s) >= obs - 1e-12:
            cnt += 1
    return float(cnt / total)


def build_or_load_b2_untrunc(g: dict) -> dict:
    """Build B2-untrunc: removes the 8-herb cap in B2 so ALL canonical herbs are role-tagged (0/1,294 missing!)."""
    if B2_UNTRUNC_PT.exists():
        return torch.load(B2_UNTRUNC_PT, map_location="cpu", weights_only=False)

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

    texts = []
    n_missing = 0
    for p_idx in range(n_p):
        rm = roles_map.get(p_idx, {})
        mech = str(rm.get("macro_mechanism", "")).strip()
        hr_list = rm.get("herb_roles", []) if isinstance(rm.get("herb_roles"), list) else []
        # Include ALL role-labeled herbs (NO [:8] cap!)
        parts = []
        covered_names = set()
        for h in hr_list:
            hcn = str(h.get("herb_cn", "")).strip()
            rl = str(h.get("role", "佐")).strip()
            if hcn:
                parts.append(f"{hcn}({rl})")
                covered_names.add(hcn)
        # Ensure 100.0% canonical graph herb coverage (append any remaining canonical herb!)
        for h_idx in p2h[p_idx]:
            cname = h_names[h_idx]
            if cname not in covered_names and not any(cname in x for x in parts):
                parts.append(f"{cname}(佐)")
                covered_names.add(cname)
        role_summary = "、".join(parts)
        syn_pairs = rm.get("synergy_pairs", []) if isinstance(rm.get("synergy_pairs"), list) else []
        syn_str = "；".join("+".join(map(str, sp)) for sp in syn_pairs[:3] if isinstance(sp, list))
        txt = f"核心配伍角色：{role_summary}。协同药对：{syn_str}。宏观治法与生理调控机制：{mech}"
        texts.append(txt)
        if any(h_names[h] not in txt for h in set(p2h[p_idx])):
            n_missing += 1

    assert n_missing == 0, f"B2-untrunc still missed herbs in {n_missing} formulas!"
    lens = [len(t) for t in texts]
    print(
        f"[Stage 13B] Built B2-untrunc (0/{n_p} missing herbs! mean={np.mean(lens):.1f}c, "
        f"median={np.median(lens):.1f}c, max={np.max(lens)}c). Embedding via text-embedding-v4...",
        flush=True,
    )
    base, headers = load_api_config()
    emb = batch_embed(base, headers, texts, emb_model="text-embedding-v4", batch_size=10)
    bundle = {
        "texts": texts,
        "macro_p": torch.tensor(emb, dtype=torch.float32),
        "n_missing": n_missing,
        "mean_len": round(float(np.mean(lens)), 2),
        "median_len": round(float(np.median(lens)), 2),
    }
    torch.save(bundle, B2_UNTRUNC_PT)
    return bundle


def main():
    t0 = time.time()
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    data = load_real_tcm_benchmark()
    p_herbs = get_formula_herb_sets(data)
    n_p = data.num_nodes["p"]
    n_d = data.num_nodes["d"]

    # Formula sizes
    p_sizes = {p: len(p_herbs[p]) for p in range(n_p)}
    n_gt8_all = sum(1 for s in p_sizes.values() if s > 8)

    # Load bundled int16 rank packs
    p1 = np.load(RELEASE_DIR / "results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz")
    p2 = np.load(RELEASE_DIR / "results/stage12_round2_revision/stage12_ranks_part2_temp_homol_tt_int16.npz")
    p_ids = p1["labeled_p_indices"].astype(int).tolist()
    p_to_row = {p: i for i, p in enumerate(p_ids)}

    sp_cs = json.loads((PROC_DIR / "splits/cold_start.json").read_text(encoding="utf-8"))
    sp_warm = json.loads((PROC_DIR / "splits/warm.json").read_text(encoding="utf-8"))
    sp_temp = json.loads((PROC_DIR / "splits/temporal.json").read_text(encoding="utf-8"))
    sp_hom = build_homology_grouped_cold_start(data, jaccard_thresh=0.35, seed=42)

    def to_pos_dict(d):
        return {int(p): set(int(x) for x in ds) for p, ds in d.items() if ds}

    cs_train = to_pos_dict(sp_cs["train"])
    cs_val = to_pos_dict(sp_cs["val"])
    cs_test = to_pos_dict(sp_cs["test"])
    cs_tv = {p: cs_train.get(p, set()) | cs_val.get(p, set()) for p in set(cs_train) | set(cs_val)}
    cs_test_ps = sorted(cs_test.keys())

    # ------------------------------------------------------------------
    # PART 1: Clean-Test Sensitivity & Unseen-Disease Boundary (Cold-Start)
    # ------------------------------------------------------------------
    audit_path = RELEASE_DIR / "results/stage8_holistic_proof/verified_twin_audit_all896.tsv"
    dual_wrong_cs = set()
    t316_cs = set()
    single_pmid_t316_cs = set()

    with open(audit_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pair = (int(r["p_idx"]), int(r["d_idx"]))
            if "cold_start" not in str(r.get("splits", "")):
                continue
            if pair[0] not in cs_test or pair[1] not in cs_test[pair[0]]:
                continue
            q_fm = str(r.get("qwen_formula", ""))
            d_fm = str(r.get("deepseek_formula", ""))
            if q_fm == "substring_or_wrong" and d_fm == "substring_or_wrong":
                dual_wrong_cs.add(pair)
            if str(r.get("consensus_valid_orig_only", "")) == "True" and str(r.get("qwen_evidence", "")) == "has_results" and str(r.get("deepseek_evidence", "")) == "has_results":
                t316_cs.add(pair)
                if "|" not in str(r.get("record_ids", "")):
                    single_pmid_t316_cs.add(pair)

    # Also build Herb-IDF kNN scores on Cold-Start identically (0-based ranks)
    knn_cs = compute_herb_knn_scores(data, sp_cs, mode="idf_cosine")
    knn_cs_ranks = np.empty((1, len(p_ids), n_d), dtype=np.int16)
    for row_i, p in enumerate(p_ids):
        order = np.argsort(-knn_cs[p], kind="stable")
        r0 = np.empty(n_d, dtype=np.int16)
        r0[order] = np.arange(n_d, dtype=np.int16)
        knn_cs_ranks[0, row_i] = r0

    # No-similar-training-neighbor subset (max Jaccard < 0.35 to train)
    train_ps_cs = sorted(cs_train.keys())
    no_sim_ps = set()
    for p in cs_test_ps:
        hp = p_herbs[p]
        max_j = max((len(hp & p_herbs[q]) / max(1, len(hp | p_herbs[q])) for q in train_ps_cs), default=0.0)
        if max_j < 0.35:
            no_sim_ps.add(p)

    # Train-unseen diseases in Cold-Start test
    seen_train_d = {d for ds in cs_train.values() for d in ds}
    unseen_d_test = defaultdict(set)
    for p, ds in cs_test.items():
        for d in ds:
            if d not in seen_train_d:
                unseen_d_test[p].add(d)

    # Build target label dicts
    def pairs_to_dict(pairs):
        d = defaultdict(set)
        for p, x in pairs:
            d[p].add(x)
        return d

    all_466_pairs = {(p, d) for p, ds in cs_test.items() for d in ds}
    drop_102_dict = pairs_to_dict(all_466_pairs - dual_wrong_cs)
    t316_dict = pairs_to_dict(t316_cs)
    spmid_dict = pairs_to_dict(single_pmid_t316_cs)
    nosim_dict = {p: cs_test[p] for p in sorted(no_sim_ps)}

    models_cs = {
        "B2": p1["linear1l_cold_start__B2_WholeFull"],
        "A1_cov_full": p1["linear1l_cold_start__A1_cov_full"],
        "A1_untrunc": p1["linear1l_cold_start__A1_untrunc"],
        "A2_AttnPool": p1["linear1l_cold_start__A2_AttnPool"],
        "Herb_IDF_kNN": knn_cs_ranks,
    }

    clean_test_table = {}
    for s_name, t_dict in [
        ("All_466", cs_test),
        ("Drop_102_DualWrong", drop_102_dict),
        ("Strict_T316_OrigEmp", t316_dict),
        ("Strict_SinglePMID_T316", spmid_dict),
        ("No_Sim_Neighbor_JaccLt035", nosim_dict),
    ]:
        m_maps = {m: macro_ndcg10_from_rank_pack(rk, cs_tv, t_dict, p_to_row) for m, rk in models_cs.items()}
        entry = {
            "n_formulas": len(t_dict),
            "n_labels": sum(len(v) for v in t_dict.values()),
            "ndcg10": {m: round(float(np.mean(list(mp.values()))), 4) for m, mp in m_maps.items()},
            "b2_vs_contrasts": {
                m: paired_boot_ci(m_maps["B2"], m_maps[m])
                for m in ("A1_cov_full", "A1_untrunc", "A2_AttnPool", "Herb_IDF_kNN")
            },
        }
        clean_test_table[s_name] = entry

    # Exact Top-10 hit count on the 32 train-unseen-disease labels across all 5 models (0-based rank < 10!)
    unseen_top10_hits = {}
    for m, rk in models_cs.items():
        tot_hits = 0.0
        for s in range(rk.shape[0]):
            h_s = 0
            for p, ds in unseen_d_test.items():
                r_row = rk[s, p_to_row[p]]
                for d in ds:
                    if int(r_row[d]) < 10:
                        h_s += 1
            tot_hits += h_s
        unseen_top10_hits[m] = tot_hits / rk.shape[0]

    # Exact B2 NDCG contribution of the 102 dual-wrong labels inside the original 466 evaluation (0-based ranks!)
    contrib_102 = []
    for p, pset in sorted(cs_test.items()):
        ridx = p_to_row[p]
        k_ideal = min(10, len(pset))
        idcg = sum(1.0 / np.log2(k + 1.0) for k in range(1, k_ideal + 1))
        c_seeds = []
        for s in range(3):
            r_row = models_cs["B2"][s, ridx]
            dcg_wrong = sum(1.0 / np.log2(int(r_row[d]) + 2.0) for d in pset if (p, d) in dual_wrong_cs and int(r_row[d]) < 10)
            c_seeds.append(dcg_wrong / idcg)
        contrib_102.append(np.mean(c_seeds))
    b2_wrong_contrib = float(np.mean(contrib_102))

    print("\n=== PART 1: CLEAN-TEST SENSITIVITY (COLD-START) ===")
    print(f"  Dual-wrong CS labels={len(dual_wrong_cs)}, B2 NDCG contrib={b2_wrong_contrib:.4f} ({100*b2_wrong_contrib/clean_test_table['All_466']['ndcg10']['B2']:.1f}%)")
    print(f"  Train-unseen diseases: {len(unseen_d_test)} formulas / {sum(len(v) for v in unseen_d_test.values())} labels -> Top-10 hits={unseen_top10_hits}")
    for k, v in clean_test_table.items():
        nd = v["ndcg10"]
        print(f"  {k:26s} ({v['n_formulas']:2d}/{v['n_labels']:3d}): B2={nd['B2']:.4f} | A1cov={nd['A1_cov_full']:.4f} | A1unt={nd['A1_untrunc']:.4f} | A2Attn={nd['A2_AttnPool']:.4f} | kNN={nd['Herb_IDF_kNN']:.4f}")

    # ------------------------------------------------------------------
    # PART 2: Formula-Size Stratification (<=8 vs >8 Herbs) + B2-untrunc (R3-M2)
    # ------------------------------------------------------------------
    b2_untrunc_bundle = build_or_load_b2_untrunc(g)
    llm_priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    priors_b2_unt = dict(llm_priors)
    priors_b2_unt["macro_p"] = b2_untrunc_bundle["macro_p"]
    herb_idf = compute_herb_idf_prior(data)

    # Train identical 3-seed matched-backbone B2-untrunc on Cold-Start (1L), Warm (CommTCM), Homology<0.35 (1L), Temporal (1L)!
    b2_unt_scores_path = OUT_DIR / "stage13b_b2_untrunc_3seed_scores.npz"
    if b2_unt_scores_path.exists():
        b2_unt_npz = np.load(b2_unt_scores_path)
        b2_unt_scores = {k: b2_unt_npz[k] for k in b2_unt_npz.files}
    else:
        b2_unt_scores = {}
        seeds = [42, 100, 2024]
        for sp_name, sp_obj, fn in [
            ("cold_start", sp_cs, train_linear1l_condition),
            ("warm", sp_warm, train_commtcm_condition),
            ("homology", sp_hom, train_linear1l_condition),
            ("temporal", sp_temp, train_linear1l_condition),
        ]:
            t_sp = time.time()
            mats = []
            for sd in seeds:
                sc = fn(
                    data, priors_b2_unt, sp_obj,
                    use_llm_macro=True, use_llm_role=False, seed=sd, epochs=90,
                )
                mats.append(sc.astype(np.float32))
            b2_unt_scores[sp_name] = np.stack(mats, axis=0)
            print(f"  [B2-untrunc] Trained {sp_name} (3 seeds) in {time.time()-t_sp:.1f}s", flush=True)
        np.savez_compressed(b2_unt_scores_path, **b2_unt_scores)

    # Evaluate B2-untrunc & Formula-Size Stratification (<=8 vs >8) across ALL 4 splits!
    size_strat = {"corpus_gt8_count": n_gt8_all, "corpus_total": n_p, "splits": {}}
    split_specs = [
        ("cold_start", sp_cs, p1, "linear1l_cold_start"),
        ("warm", sp_warm, p1, "commtcm_warm"),
        ("homology", sp_hom, p2, "linear1l_homology_035"),
        ("temporal", sp_temp, p2, "linear1l_temporal"),
    ]
    for sp_name, sp_obj, npz_pack, pref in split_specs:
        tr = to_pos_dict(sp_obj["train"])
        va = to_pos_dict(sp_obj["val"])
        te = to_pos_dict(sp_obj["test"])
        tv = {p: tr.get(p, set()) | va.get(p, set()) for p in set(tr) | set(va)}

        m_maps = {}
        for m_short, key in [
            ("B2", f"{pref}__B2_WholeFull"),
            ("A1_cov_full", f"{pref}__A1_cov_full"),
            ("A1_untrunc", f"{pref}__A1_untrunc"),
            ("A2_AttnPool", f"{pref}__A2_AttnPool"),
        ]:
            if key in npz_pack.files:
                m_maps[m_short] = macro_ndcg10_from_rank_pack(npz_pack[key], tv, te, p_to_row)
        m_maps["B2_untrunc"] = macro_ndcg10_from_scores_3seed(b2_unt_scores[sp_name], tv, te)

        ps_all = sorted(te.keys())
        ps_le8 = [p for p in ps_all if p_sizes[p] <= 8]
        ps_gt8 = [p for p in ps_all if p_sizes[p] > 8]

        sp_res = {"n_total": len(ps_all), "n_le8": len(ps_le8), "n_gt8": len(ps_gt8), "strata": {}}
        for grp_name, grp_ps in [("all", ps_all), ("le8", ps_le8), ("gt8", ps_gt8)]:
            gset = set(grp_ps)
            sub_maps = {m: {p: v for p, v in mp.items() if p in gset} for m, mp in m_maps.items()}
            sp_res["strata"][grp_name] = {
                "n": len(grp_ps),
                "ndcg10": {m: round(float(np.mean(list(mp.values()))), 4) for m, mp in sub_maps.items() if mp},
                "b2_vs_a1_untrunc": paired_boot_ci(sub_maps["B2"], sub_maps["A1_untrunc"]),
                "b2_untrunc_vs_a1_untrunc": paired_boot_ci(sub_maps["B2_untrunc"], sub_maps["A1_untrunc"]),
                "b2_untrunc_vs_b2": paired_boot_ci(sub_maps["B2_untrunc"], sub_maps["B2"]),
                "b2_untrunc_vs_a2_attn": paired_boot_ci(sub_maps["B2_untrunc"], sub_maps["A2_AttnPool"]),
            }
        size_strat["splits"][sp_name] = sp_res

    # Also compute B2-untrunc T514 & T316 Twin Pair/Family accuracy on Cold-Start!
    _, twin_triples_cs = build_similar_herb_divergent_indication_benchmark(data, sp_cs)
    t514_valid, t316_valid = set(), set()
    with open(audit_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pair = (int(r["p_idx"]), int(r["d_idx"]))
            if str(r.get("consensus_valid_all", "")) == "True":
                t514_valid.add(pair)
            if str(r.get("consensus_valid_orig_only", "")) == "True" and str(r.get("qwen_evidence", "")) == "has_results" and str(r.get("deepseek_evidence", "")) == "has_results":
                t316_valid.add(pair)

    b2_unt_list = [b2_unt_scores["cold_start"][s] for s in range(3)]
    b2_unt_twin = {}
    for tier_lbl, vset in [("T514", t514_valid), ("T316", t316_valid)]:
        res_tw = evaluate_twin_with_cluster_stats(b2_unt_list, twin_triples_cs, p_herbs, vset)
        b2_unt_twin[tier_lbl] = {
            "pair_acc": round(float(res_tw["pair_macro_acc"]) * 100, 2),
            "family_acc": round(float(res_tw["family_macro_acc"]) * 100, 2),
            "n_pairs": int(res_tw["n_unique_pairs"]),
            "n_families": int(res_tw["n_families_j50"]),
        }

    print("\n=== PART 2: FORMULA-SIZE STRATIFICATION (<=8 vs >8 HERBS) + B2-UNTRUNC ===")
    print(f"  Corpus >8 herbs: {n_gt8_all}/{n_p} ({100*n_gt8_all/n_p:.1f}%) | B2-untrunc len={b2_untrunc_bundle['mean_len']}c (0 missing)")
    for sp_name, sp_res in size_strat["splits"].items():
        print(f"  [{sp_name:10s}] total={sp_res['n_total']} (<=8: {sp_res['n_le8']}, >8: {sp_res['n_gt8']})")
        for grp in ("all", "le8", "gt8"):
            st = sp_res["strata"][grp]
            nd = st["ndcg10"]
            c1 = st["b2_vs_a1_untrunc"]
            c2 = st["b2_untrunc_vs_a1_untrunc"]
            print(
                f"    {grp:3s} (n={st['n']:3d}): B2={nd['B2']:.4f} | B2-unt={nd['B2_untrunc']:.4f} | "
                f"A1-cov={nd['A1_cov_full']:.4f} | A1-unt={nd['A1_untrunc']:.4f} | A2-Attn={nd['A2_AttnPool']:.4f} | "
                f"d(B2-A1unt)={c1['delta']:+.4f} (p={c1['wilcoxon_p']:.4g}) | "
                f"d(B2unt-A1unt)={c2['delta']:+.4f} (p={c2['wilcoxon_p']:.4g})"
            )
    print(f"  [B2-untrunc Cold-Start Twin Acc] T514: {b2_unt_twin['T514']} | T316: {b2_unt_twin['T316']}")

    # ------------------------------------------------------------------
    # PART 3: Disease-Clustered PPI Sensitivity & Undirected Graph Triangles
    # ------------------------------------------------------------------
    s12a = json.loads((ROOT / "results/stage12_round2_revision/stage12a_round2_master_reconciliation.json").read_text(encoding="utf-8"))
    ppi_block = s12a["drylab_paired_and_matched_stat"]["NoPPI_Clean_STRING_v12_Paired"]
    ppi_pairs = ppi_block["matched_pairs_20"]
    by_dis = defaultdict(list)
    for row in ppi_pairs:
        by_dis[row["top_disease"]].append(float(row["delta_z"]))

    dis_counts = Counter({d: len(v) for d, v in by_dis.items()})
    dis_sums = [sum(v) for v in by_dis.values()]
    dis_means = [float(np.mean(v)) for v in by_dis.values()]
    p_dis_weighted = exact_sign_flip_continuous(dis_sums)
    p_dis_equal = exact_sign_flip_continuous(dis_means)

    # Median raw disease-linked targets for Top-1 vs Bottom-half control
    df_dt = pd.read_csv(PROC_DIR / "edges_disease_target.tsv", sep="\t")
    dt_deg = df_dt.groupby("disease_idx")["gene_symbol"].nunique().to_dict()
    top_degs = [dt_deg.get(int(r["top_d_idx"]), 0) for r in ppi_pairs]
    ctrl_degs = [dt_deg.get(int(r["ctrl_d_idx"]), 0) for r in ppi_pairs]

    # Count triangles in T316 undirected formula-comparison graph (Cold-Start)
    adj = defaultdict(set)
    for tup in twin_triples_cs:
        p1_i, p2_i, d_i = int(tup[0]), int(tup[1]), int(tup[2])
        if (p1_i, d_i) in t316_valid:
            adj[p1_i].add(p2_i)
            adj[p2_i].add(p1_i)
    nodes = sorted(adj.keys())
    n_triangles = 0
    for i, u in enumerate(nodes):
        for v in adj[u]:
            if v > u:
                for w in (adj[u] & adj[v]):
                    if w > v:
                        n_triangles += 1

    ppi_audit = {
        "n_matched_formulas": len(ppi_pairs),
        "n_unique_top_diseases": len(by_dis),
        "top_disease_counts": dict(dis_counts.most_common()),
        "top3_disease_share": f"{sum(v for _, v in dis_counts.most_common(3))}/{len(ppi_pairs)}",
        "median_raw_targets_top1": float(np.median(top_degs)),
        "median_raw_targets_ctrl": float(np.median(ctrl_degs)),
        "formula_paired_flip_p": ppi_block["paired_sign_flip_p_two_sided"],
        "disease_clustered_formula_weighted_flip_p": round(p_dis_weighted, 6),
        "disease_clustered_equal_weight_flip_p": round(p_dis_equal, 6),
        "t316_undirected_graph_triangles": n_triangles,
    }
    print("\n=== PART 3: PPI DISEASE-CLUSTERED SENSITIVITY & GRAPH TRIANGLES ===")
    print(" ", ppi_audit)

    summary = {
        "clean_test_sensitivity": clean_test_table,
        "b2_102_dual_wrong_ndcg_contrib": round(b2_wrong_contrib, 4),
        "train_unseen_diseases": {
            "n_formulas": len(unseen_d_test),
            "n_labels": sum(len(v) for v in unseen_d_test.values()),
            "top10_hits_by_model": unseen_top10_hits,
        },
        "formula_size_stratification": size_strat,
        "b2_untrunc_meta": {
            "n_missing": b2_untrunc_bundle["n_missing"],
            "mean_len": b2_untrunc_bundle["mean_len"],
            "median_len": b2_untrunc_bundle["median_len"],
            "cold_start_twin_acc": b2_unt_twin,
        },
        "ppi_disease_clustered_and_graph_audit": ppi_audit,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "stage13b_clean_test_size_ppi_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[Stage 13B DONE in {summary['elapsed_sec']}s]", flush=True)


if __name__ == "__main__":
    main()
