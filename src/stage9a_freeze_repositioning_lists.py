"""
Stage 9A: Freeze Equal-Budget Top-10 External Repositioning Candidate Lists (N=30 Established Formulas)

Directly implements Reviewer Round-4's single most decisive study:
  1. Pre-specified cohort (zero cherry-picking): Top N=30 established unambiguous formulas from the
     297 labeled formulas ranked by number of known benchmark associations, excluding stems that are
     proper substrings of >=1 other formula name in our 1,294-formula corpus (eliminating substring
     ambiguity before nomination).
  2. Pre-specified known-use & same-disease-family exclusion:
     - Mask ALL 1,744 documented benchmark (P,D) pairs (train + val + test — zero benchmark overlap!)
     - Mask ALL DOID ontology relatives of each formula's known diseases (all descendants, <=2-hop
       ancestors excluding root, and immediate siblings sharing a parent at depth >= 3 in doid.obo)
     - Restrict candidate universe to specific named human DOID diseases (doid.startswith("DOID:")
       and depth >= 2 from DOID:4; excluding opaque AmyCo codes & top-level category roots).
  3. Equal-budget Top-K=10 nomination (30 x 10 = 300 candidate slots per method) from 4 arms trained
     under identical 3-seed (42, 100, 2024) knowledge of all 1,744 known pairs:
     - Arm 1 (WholeFormula_1L): 1L-Linear HGT+LLM with Whole-Formula compatibility+syndrome text (B2, 194c)
     - Arm 2 (PerHerb_1L):      1L-Linear HGT+LLM with Matched-Length Per-Herb additive text (A1-full, 195c)
     - Arm 3 (CommTCM_Full):    Full multi-scale CommTCM-LLM (qwen4-max)
     - Arm 4 (HerbIDF_kNN):     Zero-training Herb-IDF Cosine kNN using all 1,744 known pairs
  4. Freeze per-arm Top-10 rankings AND output a deduplicated, shuffled, source-stripped blinded union
     queue for Stage 9B external independent adjudication.
"""

import json
import random
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch

from dataset import PROC_DIR as _PROC_DIR_STR, load_real_tcm_benchmark
from stage6_unified_master_eval import compute_herb_knn_scores
from stage7c_holistic_decomposition import train_commtcm_condition, train_linear1l_condition

PROC_DIR = Path(_PROC_DIR_STR)
RAW_DOID = Path("./data/raw/diseases_db/doid.obo")
OUT_DIR = Path("./results/stage9_blinded_repositioning")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_doid_hierarchy():
    parents = defaultdict(set)
    children = defaultdict(set)
    cur = None
    for line in open(RAW_DOID, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: DOID:"):
            cur = line.split("id: ", 1)[1].strip()
        elif cur and line.startswith("is_a: DOID:"):
            par = line.split("is_a: ", 1)[1].split("!")[0].strip()
            parents[cur].add(par)
            children[par].add(cur)

    depth = {"DOID:4": 0}
    q = deque(["DOID:4"])
    while q:
        u = q.popleft()
        for c in children[u]:
            if c not in depth:
                depth[c] = depth[u] + 1
                q.append(c)
    return parents, children, depth


def get_related_doids(doid: str, parents: dict, children: dict, depth: dict) -> Set[str]:
    """Return same-disease-family DOIDs to exclude as known-branch uses:
       - self
       - ALL descendants (more specific subtypes, e.g., colitis -> ulcerative colitis)
       - <=2-hop ancestors at depth >= 2 (broader parent disease, e.g., ulcerative colitis -> colitis / IBD)
       - immediate siblings sharing a specific parent at depth >= 3 (e.g., Crohn's <-> ulcerative colitis under IBD)
    """
    rel = {doid}
    # All descendants
    q = deque([doid])
    while q:
        u = q.popleft()
        for c in children.get(u, ()):
            if c not in rel:
                rel.add(c)
                q.append(c)
    # <=2-hop ancestors (depth >= 2)
    cur_lvl = {doid}
    for _ in range(2):
        nxt = set()
        for u in cur_lvl:
            for par in parents.get(u, ()):
                if depth.get(par, 0) >= 2:
                    rel.add(par)
                    nxt.add(par)
        cur_lvl = nxt
    # Immediate siblings under a specific parent (depth >= 3)
    for par in parents.get(doid, ()):
        if depth.get(par, 0) >= 3:
            for sib in children.get(par, ()):
                rel.add(sib)
    return rel


def build_full_known_split(all_known_pos: Dict[int, Set[int]], val_seed: int = 2026) -> dict:
    """Build a deterministic 90%/10% train/val split over ALL 1,744 known pairs for checkpointing
    while exposing 100% of known pairs to kNN (and 90% train + 10% early-stop val to neural arms)."""
    rng = random.Random(val_seed)
    all_pairs = sorted((p, d) for p, ds in all_known_pos.items() for d in ds)
    rng.shuffle(all_pairs)
    n_val = max(1, int(0.10 * len(all_pairs)))
    val_pairs = all_pairs[:n_val]
    tr_pairs = all_pairs[n_val:]

    def to_dict(pairs):
        mp = defaultdict(list)
        for p, d in pairs:
            mp[str(p)].append(int(d))
        return {k: sorted(v) for k, v in mp.items()}

    return {"train": to_dict(tr_pairs), "val": to_dict(val_pairs), "test": to_dict(val_pairs)}


def main():
    t0 = time.time()
    torch.set_num_threads(6)
    data = load_real_tcm_benchmark()
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    base_priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s8a = torch.load(PROC_DIR / "stage8_holistic_controls_qwen4_max.pt", map_location="cpu", weights_only=False)

    p_ids = g["p_ids"]
    p_names_cn = g["p_names_cn"]
    d_names = g["d_names"]
    pid2idx = {pid: i for i, pid in enumerate(p_ids)}

    df_p = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t").fillna("")
    df_d = pd.read_csv(PROC_DIR / "diseases.tsv", sep="\t").fillna("")
    df_l = pd.read_csv(PROC_DIR / "labels_prescription_disease_clinical.tsv", sep="\t")

    p_pinyin = dict(zip(df_p["prescription_id"], df_p["name_pinyin"]))
    d_idx_to_doid = dict(zip(df_d["disease_idx"].astype(int), df_d["doid"].astype(str)))
    doid_to_d_idx = {v: k for k, v in d_idx_to_doid.items()}
    d_idx_to_syns = dict(zip(df_d["disease_idx"].astype(int), df_d["synonyms"].astype(str)))

    # 1. Pre-specified cohort: Top 30 established unambiguous formulas (superstrings == 0 in 1,294 corpus)
    all_cn = set(df_p["name_cn"].astype(str))
    cnts = df_l.groupby(["prescription_id", "prescription_cn"]).size().reset_index(name="n_known")
    cnts = cnts.sort_values(["n_known", "prescription_id"], ascending=[False, True])

    cohort = []
    for _, r in cnts.iterrows():
        cn = str(r["prescription_cn"])
        pid = str(r["prescription_id"])
        if pid not in pid2idx:
            continue
        n_super = sum(1 for o in all_cn if o != cn and cn in o)
        if n_super > 0:
            continue
        cohort.append({
            "p_idx": int(pid2idx[pid]),
            "prescription_id": pid,
            "formula_cn": cn,
            "formula_pinyin": str(p_pinyin.get(pid, "")),
            "n_known_benchmark": int(r["n_known"]),
        })
        if len(cohort) == 30:
            break

    print(f"[Stage 9A] Selected N={len(cohort)} unambiguous established formulas (known uses: {cohort[-1]['n_known_benchmark']}..{cohort[0]['n_known_benchmark']}):")
    for i, c in enumerate(cohort, 1):
        print(f"  {i:2d}. {c['formula_cn']:8s} ({c['formula_pinyin']}, n_known={c['n_known_benchmark']})")

    # 2. Build ALL 1,744 known (P,D) map & DOID ontology family exclusion masks
    all_known_pos = defaultdict(set)
    for _, r in df_l.iterrows():
        p = pid2idx.get(str(r["prescription_id"]), -1)
        if p >= 0:
            all_known_pos[p].add(int(r["disease_idx"]))

    parents, children, depth = load_doid_hierarchy()

    # Valid specific candidate disease universe (exclude non-DOID codes & overly broad top-level roots)
    generic_umbrellas = {
        "disease", "syndrome", "disease of anatomical entity", "disease of cellular proliferation",
        "disease of mental health", "disease of metabolism", "genetic disease", "physical disorder",
        "disease by infectious agent", "cancer", "organ system cancer", "cell type cancer",
        "benign neoplasm", "gastrointestinal system disease", "cardiovascular system disease",
        "nervous system disease", "respiratory system disease", "immune system disease",
        "urinary system disease", "reproductive system disease", "musculoskeletal system disease",
        "endocrine system disease", "integumentary system disease", "hematopoietic system disease",
        "monogenic disease", "autosomal recessive disease", "autosomal dominant disease",
    }
    eligible_d_mask = np.zeros(len(d_names), dtype=bool)
    for d_idx in range(len(d_names)):
        doid = d_idx_to_doid.get(d_idx, "")
        nm = str(d_names[d_idx]).strip().lower()
        if doid.startswith("DOID:") and depth.get(doid, 99) >= 2 and nm not in generic_umbrellas:
            eligible_d_mask[d_idx] = True
    print(f"Eligible specific human DOID candidate diseases: {int(eligible_d_mask.sum())}/{len(d_names)}")

    # Per-formula exclusion mask (known benchmark pairs + DOID ontology family relatives!)
    formula_excl_masks = {}
    for c in cohort:
        p = c["p_idx"]
        excl = set(all_known_pos[p])
        for d_known in list(all_known_pos[p]):
            doid = d_idx_to_doid.get(d_known, "")
            if doid.startswith("DOID:"):
                for rel_doid in get_related_doids(doid, parents, children, depth):
                    if rel_doid in doid_to_d_idx:
                        excl.add(doid_to_d_idx[rel_doid])
        c["n_excluded_known_plus_doid_family"] = len(excl)
        formula_excl_masks[p] = excl

    # 3. Train all 4 competing arms under identical 3-seed protocol (42, 100, 2024)
    full_split = build_full_known_split(all_known_pos, val_seed=2026)
    # For kNN, expose 100% of ALL 1,744 known pairs (maximally strong neighbor lookup!)
    knn_split = {
        "train": {str(p): sorted(ds) for p, ds in all_known_pos.items()},
        "val": {},
        "test": {},
    }
    sc_knn = compute_herb_knn_scores(data, knn_split, mode="idf_cosine")

    seeds = [42, 100, 2024]
    priors_perherb = dict(base_priors)
    priors_perherb["macro_p"] = s8a["macro_p_herb_concat_full"].clone()

    print("\nTraining Arm 1: WholeFormula_1L (1L-Linear HGT+LLM, WholeFull B2, 194 chars) [3 seeds]...", flush=True)
    sc_wf = np.mean([
        train_linear1l_condition(data, base_priors, full_split, use_llm_macro=True, use_llm_role=False, seed=sd, epochs=90)
        for sd in seeds
    ], axis=0)

    print("Training Arm 2: PerHerb_1L (1L-Linear HGT+LLM, Matched-Length Per-Herb A1-full, 195 chars) [3 seeds]...", flush=True)
    sc_ph = np.mean([
        train_linear1l_condition(data, priors_perherb, full_split, use_llm_macro=True, use_llm_role=False, seed=sd, epochs=90)
        for sd in seeds
    ], axis=0)

    print("Training Arm 3: CommTCM_Full (Multi-Scale Role-Guided CommTCM-LLM, qwen4-max) [3 seeds]...", flush=True)
    sc_ct = np.mean([
        train_commtcm_condition(data, base_priors, full_split, use_llm_macro=True, use_llm_role=True, seed=sd, epochs=90)
        for sd in seeds
    ], axis=0)

    arms = {
        "WholeFormula_1L": sc_wf,
        "PerHerb_1L": sc_ph,
        "CommTCM_Full": sc_ct,
        "HerbIDF_kNN": sc_knn,
    }

    # 4. Freeze exact Top-K=10 unseen non-branch candidate lists per formula for every arm
    K = 10
    frozen = {
        "metadata": {
            "n_formulas": len(cohort),
            "budget_K": K,
            "n_eligible_diseases": int(eligible_d_mask.sum()),
            "seeds": seeds,
            "arms": list(arms.keys()),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "cohort": cohort,
        "nominations": {arm: {} for arm in arms},
    }

    union_map: Dict[Tuple[int, int], Dict] = {}
    for c in cohort:
        p = c["p_idx"]
        excl = formula_excl_masks[p]
        for arm_name, sc_mat in arms.items():
            scores = sc_mat[p].astype(np.float64).copy()
            scores[~eligible_d_mask] = -1e18
            for d_ex in excl:
                scores[d_ex] = -1e18
            top_ds = np.argsort(-scores)[:K].tolist()
            frozen["nominations"][arm_name][str(p)] = [
                {
                    "rank": r_i + 1,
                    "d_idx": int(d_i),
                    "doid": d_idx_to_doid[int(d_i)],
                    "disease_name": str(d_names[int(d_i)]),
                    "score": round(float(scores[int(d_i)]), 5),
                }
                for r_i, d_i in enumerate(top_ds)
            ]
            for r_i, d_i in enumerate(top_ds):
                key = (p, int(d_i))
                if key not in union_map:
                    union_map[key] = {
                        "p_idx": p,
                        "prescription_id": c["prescription_id"],
                        "formula_cn": c["formula_cn"],
                        "formula_pinyin": c["formula_pinyin"],
                        "d_idx": int(d_i),
                        "doid": d_idx_to_doid[int(d_i)],
                        "disease_name": str(d_names[int(d_i)]),
                        "disease_synonyms": str(d_idx_to_syns.get(int(d_i), "")),
                    }

    # Verify zero overlap with all 1,744 benchmark pairs!
    for p, d in union_map:
        assert d not in all_known_pos[p], f"LEAK! ({p},{d}) in known benchmark!"

    # Overlap statistics across arms (for transparency)
    arm_sets = {
        arm: {(int(p_str), item["d_idx"]) for p_str, items in frozen["nominations"][arm].items() for item in items}
        for arm in arms
    }
    print("\n=== Frozen Equal-Budget Top-10 Nomination Summary (300 slots/arm) ===")
    for arm, s in arm_sets.items():
        print(f"  {arm:18s}: {len(s)} nominations")
    print(f"  Pairwise overlaps (out of 300):")
    print(f"    WholeFormula_1L ∩ PerHerb_1L  = {len(arm_sets['WholeFormula_1L'] & arm_sets['PerHerb_1L'])}")
    print(f"    WholeFormula_1L ∩ HerbIDF_kNN = {len(arm_sets['WholeFormula_1L'] & arm_sets['HerbIDF_kNN'])}")
    print(f"    PerHerb_1L      ∩ HerbIDF_kNN = {len(arm_sets['PerHerb_1L'] & arm_sets['HerbIDF_kNN'])}")
    print(f"    WholeFormula_1L ∩ CommTCM     = {len(arm_sets['WholeFormula_1L'] & arm_sets['CommTCM_Full'])}")
    print(f"  Deduplicated blinded union (ALL 4 arms): {len(union_map)} unique (P,D) pairs")
    union_3 = arm_sets["WholeFormula_1L"] | arm_sets["PerHerb_1L"] | arm_sets["HerbIDF_kNN"]
    print(f"  Deduplicated blinded union (3 primary arms): {len(union_3)} unique (P,D) pairs")

    # Save frozen arm lists + shuffled, source-stripped blinded adjudication queue!
    json.dump(frozen, open(OUT_DIR / "frozen_nominations_top10.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    blinded_list = list(union_map.values())
    rng_shuf = random.Random(20261225)
    rng_shuf.shuffle(blinded_list)
    for idx_b, item in enumerate(blinded_list, 1):
        item["blinded_id"] = f"CAND_{idx_b:04d}"
    json.dump(blinded_list, open(OUT_DIR / "blinded_union_queue.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nSaved frozen_nominations_top10.json & blinded_union_queue.json ({len(blinded_list)} shuffled blinded pairs) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
