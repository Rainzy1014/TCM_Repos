"""
Stage 19A (v1.6 JBHI Submission):
  1. Formula Identity Table (297 formulas) + Composition-Aware, Superstring-Rejecting Dual-LLM
     Entity Disambiguation across ALL 203 CN-Substring Risk Pairs in 1,911 (and 158+ in 1,744),
     generating Entity-Cleaned 1,744 & 1,911 label tables and rebuilt Std/Source-Disjoint/Family/Temporal splits.
  2. New Style- & Length-Matched Per-Herb Cohesive Prose Control (`M6`, 1,294 formulas,
     compressed strictly from A1-untrunc per-herb summaries while forbidding formula naming/synergy/disease inference,
     embedded via frozen `text-embedding-v4`).
  3. Full Cross-Architecture Re-Evaluation (Tie-Aware Multi-Output Ridge lambda=1.0, 3-seed 1L-Linear HGT,
     & Herb-IDF kNN) with BOTH formula-level AND 186-family-clustered bootstrap 95% CIs across:
     - Entity-Cleaned 1,744 & 1,911 5F CV (Std, Source-Disjoint, Family-Grouped <0.50);
     - Strict 26-Risk-Formula Exclusion (271P train & test) for BOTH Ridge & 3-seed HGT;
     - Complete Original 1,744 HGT Family-Grouped <0.50 (closing B2u, A1u, A2-AttnPool cells);
     - M6 Style-Matched Per-Herb Control under BOTH Ridge & 3-seed HGT (original & cleaned 5F);
     - Strict-58 (164 frozen & 166 updated) + Full CS-74 fixed-budget Top-10 hits across all 4 splits
       for both B2 vs A1u and symmetric B2-untrunc vs A1-untrunc.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import requests
import torch
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parent.parent)))
sys.path.insert(0, str(ROOT / "src"))

from dataset import load_real_tcm_benchmark
from stage2_llm_extract import batch_embed, load_api_config, parse_json_robust
from stage7a_label_and_disagreement_audit import cohens_kappa
from stage14c_audit_all466_coldstart_and_blind_sheet import fetch_ctgov_study, fetch_pubmed_abstracts
from stage16_v13_master_experiments import fit_ridge_scores, l2_norm_rows
from stage17_v14_p0_fixes import (
    compute_herb_idf_prior,
    compute_herb_knn_scores,
    eval_per_formula_ndcg10_from_ranks,
    paired_boot_wilcoxon,
    scores_to_int16_ranks,
    tie_aware_auroc_ap_ndcg,
    train_linear1l_mps,
    verify_permutation_invariance,
)
from stage18a_strict58_coldd_and_raw_scores import (
    eval_per_formula_ndcg_and_hits_from_ranks,
    eval_per_formula_ndcg_and_hits_from_raw,
    fit_ridge_raw_matrix,
)

PROC_DIR = ROOT / "data/processed"
R12_DIR = ROOT / "results/stage12_round2_revision"
R14_DIR = ROOT / "results/stage14_multi_reviewer_revision"
R15_DIR = ROOT / "results/stage15_v12_revision"
R16_DIR = ROOT / "results/stage16_v13_revision"
R17_DIR = ROOT / "results/stage17_v14_revision"
R18_DIR = ROOT / "results/stage18_v15_revision"
OUT_DIR = ROOT / "results/stage19_v16_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 100, 2024]


def family_clustered_boot(
    a_pf: Dict[int, float],
    b_pf: Dict[int, float],
    comp_map: Dict[int, int],
    n_boot: int = 20000,
    seed: int = 2026,
) -> dict:
    ps = sorted(set(a_pf) & set(b_pf))
    by_fam = defaultdict(list)
    for p in ps:
        by_fam[comp_map[p]].append(a_pf[p] - b_pf[p])
    fams = sorted(by_fam)
    fam_sums = np.array([sum(by_fam[f]) for f in fams], dtype=np.float64)
    fam_cnts = np.array([len(by_fam[f]) for f in fams], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fams), size=(n_boot, len(fams)))
    boot = fam_sums[idx].sum(axis=1) / fam_cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    base = paired_boot_wilcoxon({p: a_pf[p] for p in ps}, {p: b_pf[p] for p in ps}, seed=seed)
    base["n_families"] = len(fams)
    base["family_ci95"] = [round(float(lo), 6), round(float(hi), 6)]
    return base


def build_herb_components(ps: List[int], herb_sets: Dict[int, Set[str]], thr: float = 0.50) -> Dict[int, int]:
    adj = defaultdict(set)
    for i, p in enumerate(ps):
        for q in ps[i + 1 :]:
            if len(herb_sets[p] & herb_sets[q]) / max(1, len(herb_sets[p] | herb_sets[q])) >= thr:
                adj[p].add(q)
                adj[q].add(p)
    comp_id, cid = {}, 0
    for p in ps:
        if p in comp_id:
            continue
        st = [p]
        while st:
            cur = st.pop()
            if cur in comp_id:
                continue
            comp_id[cur] = cid
            st.extend(adj[cur])
        cid += 1
    return comp_id


def call_disambig_judge(base: str, headers: dict, model: str, user_msg: str, retries: int = 5) -> dict:
    sys_prompt = (
        "You are an expert Traditional Chinese Medicine (TCM) pharmacologist auditing formula-name substring collisions "
        "in biomedical literature databases.\n"
        "You are given:\n"
        "1. A TARGET shorter-name formula with its exact canonical herb composition.\n"
        "2. One or more COMPETING longer-name formulas whose names contain the target name as a substring, with their herb compositions.\n"
        "3. Supporting PubMed/ClinicalTrials titles and abstracts retrieved for the target formula.\n"
        "CRITICAL RULES:\n"
        "- Classify verdict='substring_collision' if ALL provided studies actually investigate a competing longer/prefixed formula "
        "(e.g., Danggui Buxue Tang [Astragalus+Angelica] instead of Buxue Tang [Salvia+Angelica+8 herbs]; Longdan Xiegan Tang instead of Xiegan Tang; "
        "Taohong Siwu Tang instead of Siwu Tang; Fangji Huangqi Tang instead of Huangqi Tang; Huanglian Wendan Tang instead of Wendan Tang; "
        "Jiawei/Modified compounds) and NONE genuinely investigates the standalone TARGET formula matching its composition.\n"
        "- Classify verdict='confirmed_target_formula' ONLY if at least ONE provided study genuinely investigates the standalone TARGET formula "
        "itself (matching the standalone name without a competing prefix and compatible with its composition, e.g., not contradicting its herbs).\n"
        "- Classify verdict='ambiguous_or_modified' if evidence is genuinely ambiguous, modified/combined, or lacks sufficient text.\n"
        'Return STRICT JSON ONLY: {"verdict": "confirmed_target_formula"|"substring_collision"|"ambiguous_or_modified", '
        '"matched_competing_formula": "name or none", "supporting_study_id": "id or none", "reason": "brief <=25 words"}'
    )
    last_err = ""
    for attempt in range(1, retries + 3):
        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
                "max_tokens": 260,
            }
            if attempt <= 3:
                payload["response_format"] = {"type": "json_object"}
            r = requests.post(
                f"{base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"].strip()
            js = parse_json_robust(txt) or {}
            v = str(js.get("verdict", "")).strip().lower()
            if v not in ("confirmed_target_formula", "substring_collision", "ambiguous_or_modified"):
                for cand in ("substring_collision", "confirmed_target_formula", "ambiguous_or_modified"):
                    if cand in txt.lower():
                        v = cand
                        break
            if v in ("confirmed_target_formula", "substring_collision", "ambiguous_or_modified"):
                return {
                    "verdict": v,
                    "matched_competing_formula": str(js.get("matched_competing_formula", "none")).strip()[:80],
                    "supporting_study_id": str(js.get("supporting_study_id", "none")).strip()[:40],
                    "reason": str(js.get("reason", "")).strip()[:160],
                }
            last_err = f"bad_verdict:{txt[:80]}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}:{str(exc)[:80]}"
        time.sleep(1.0 * attempt)
    return {"verdict": "api_error", "matched_competing_formula": "", "supporting_study_id": "", "reason": last_err}


def build_m6_style_matched_per_herb(base: str, headers: dict, a1_untrunc_texts: List[str], p_names_cn: List[str]) -> dict:
    """Compress A1-untrunc per-herb summaries into equal-length (~120c) cohesive prose without naming formulas/diseases."""
    out_pt = OUT_DIR / "stage19a_m6_embeddings.pt"
    out_jsonl = OUT_DIR / "stage19a_m6_style_matched_per_herb_texts.jsonl"
    if out_pt.exists() and out_jsonl.exists():
        print(f"  Loaded cached M6 from {out_pt}", flush=True)
        return torch.load(out_pt, map_location="cpu", weights_only=False)

    cached = {}
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                cached[int(o["p_idx"])] = o["m6_text"]

    sys_prompt = (
        "你是中药药性文本整理员。用户提供某匿名编号处方内各单味药的独立功效摘要。"
        "请严格仅基于下方给出的单味药功效文本，将其整合改写为一段约110–135字、行文流畅连贯的中文汇总段落"
        "（使语言风格与长度接近常规机理综述段落），且严格遵守三条禁令：\n"
        "1. 严禁猜测、推断或提及任何经典方剂名称；\n"
        "2. 严禁引入单味药原文之外的君臣佐使角色、配伍协同解释、经典证候名或现代疾病名称；\n"
        "3. 尽量保留所给单味药的核心功效词，不得编造新内容。\n"
        "请仅输出改写后的单段纯中文文本，不要加标题或项目符号。"
    )

    def gen_one(idx: int) -> Tuple[int, str]:
        src_txt = a1_untrunc_texts[idx]
        user_msg = f"匿名编号: FORMULA_{idx:04d}\n单味药原始功效列表:\n{src_txt}\n请输出约115-130字连贯中文汇总段落："
        for attempt in range(1, 5):
            try:
                r = requests.post(
                    f"{base}/chat/completions",
                    headers=headers,
                    json={
                        "model": "qwen4-max",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_msg},
                        ],
                        "temperature": 0.1,
                        "max_tokens": 260,
                    },
                    timeout=45,
                )
                r.raise_for_status()
                txt = re.sub(r"\s+", " ", r.json()["choices"][0]["message"]["content"]).strip()
                # Strip accidental formula name mention if any
                fn = p_names_cn[idx]
                if fn and fn in txt:
                    txt = txt.replace(fn, "该组药味")
                if len(txt) >= 35:
                    return idx, txt
            except Exception:
                time.sleep(0.8 * attempt)
        return idx, src_txt[:135]

    todo = [i for i in range(len(a1_untrunc_texts)) if i not in cached]
    if todo:
        print(f"  Generating M6 style-matched per-herb prose for {len(todo)}/1,294 formulas (20 workers)...", flush=True)
        with ThreadPoolExecutor(max_workers=20) as ex:
            futs = [ex.submit(gen_one, i) for i in todo]
            done = 0
            for f in as_completed(futs):
                i, txt = f.result()
                cached[i] = txt
                done += 1
                if done % 250 == 0 or done == len(todo):
                    print(f"    M6 generated {done}/{len(todo)}", flush=True)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for i in range(len(a1_untrunc_texts)):
                f.write(json.dumps({"p_idx": i, "anon_id": f"FORMULA_{i:04d}", "m6_text": cached[i]}, ensure_ascii=False) + "\n")

    m6_texts = [cached[i] for i in range(len(a1_untrunc_texts))]
    lens = [len(t) for t in m6_texts]
    fn_hits = sum(1 for i, t in enumerate(m6_texts) if p_names_cn[i] in t)
    print(f"  M6 texts ready: n={len(m6_texts)}, mean_len={np.mean(lens):.2f}c, formula_name_hits={fn_hits}/1,294", flush=True)
    print("  Embedding M6 (1,294 texts) via text-embedding-v4...", flush=True)
    m6_emb = torch.tensor(batch_embed(base, headers, m6_texts, emb_model="text-embedding-v4", batch_size=10), dtype=torch.float32)
    bundle = {
        "M6_StyleMatchedPerHerb_texts": m6_texts,
        "M6_StyleMatchedPerHerb_emb": m6_emb,
        "meta": {"n": len(m6_texts), "mean_len": round(float(np.mean(lens)), 2), "formula_name_hits": fn_hits},
    }
    torch.save(bundle, out_pt)
    return bundle


def train_5fold_hgt_3seed(
    data,
    ei_dev,
    bf_dev,
    herb_idf_dev,
    macro_p: torch.Tensor,
    macro_d_dev: torch.Tensor,
    folds: List[dict],
    labeled_ps: List[int],
    p_to_row: Dict[int, int],
    dev: torch.device,
    tag: str,
) -> Tuple[np.ndarray, Dict[int, float]]:
    """Train 3-seed 1L-Linear HGT across 5 folds, returning (3, 297, 1749) int16 OOF ranks and per-formula NDCG@10."""
    cache_p = OUT_DIR / "hgt_cache" / f"{tag}.npz"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    if cache_p.exists():
        z = np.load(cache_p)
        rk = z["ranks"]
    else:
        n_d = data.num_nodes["d"]
        rk = np.zeros((len(SEEDS), len(labeled_ps), n_d), dtype=np.int16)
        mp_dev = macro_p.to(dev)
        t_s = time.time()
        for fi, sp in enumerate(folds):
            te_ps = sorted(int(k) for k, v in sp["test"].items() if v)
            if not te_ps:
                continue
            for si, seed in enumerate(SEEDS):
                sc = train_linear1l_mps(data, ei_dev, bf_dev, herb_idf_dev, mp_dev, macro_d_dev, sp, seed, dev, epochs=90)
                r_all = scores_to_int16_ranks(sc, labeled_ps)
                for p in te_ps:
                    rk[si, p_to_row[p]] = r_all[p_to_row[p]]
        np.savez_compressed(cache_p, ranks=rk, labeled_p_indices=np.array(labeled_ps, dtype=np.int32))
        print(f"    [HGT 3-seed 5F] {tag} trained in {time.time()-t_s:.1f}s", flush=True)
    pf = {}
    for sp in folds:
        pf.update(eval_per_formula_ndcg10_from_ranks(rk, p_to_row, sp))
    return rk, pf


def eval_knn_5fold(data, folds: List[dict]) -> Dict[int, float]:
    out = {}
    for sp in folds:
        sc = compute_herb_knn_scores(data, sp, mode="idf_cosine")
        for p_str, ds in sp["test"].items():
            if not ds:
                continue
            p = int(p_str)
            nd, _, _, _ = tie_aware_auroc_ap_ndcg(sc[p], sorted(set(ds)))
            out[p] = float(nd)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-hgt", action="store_true", help="Run disambiguation, M6, Ridge/kNN, and Strict-58 only (fast)")
    args = ap.parse_args()
    t0 = time.time()
    verify_permutation_invariance()
    base, headers = load_api_config()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Stage 19A starting on {dev} (skip_hgt={args.skip_hgt})", flush=True)

    data = load_real_tcm_benchmark(ppi_top_k_hgt=12)
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    p_names_cn = g["p_names_cn"]
    p_rows = list(csv.DictReader(open(PROC_DIR / "prescriptions.tsv", encoding="utf-8-sig"), delimiter="\t"))
    pid_to_idx = {r["prescription_id"]: i for i, r in enumerate(p_rows)}
    idx_to_pid = {i: r["prescription_id"] for i, r in enumerate(p_rows)}
    p_pinyin = {i: r.get("name_pinyin", "") for i, r in enumerate(p_rows)}
    d_rows = list(csv.DictReader(open(PROC_DIR / "diseases.tsv", encoding="utf-8-sig"), delimiter="\t"))
    d_names = {int(r["disease_idx"]): r["disease_name"] for r in d_rows}
    d_doids = {int(r["disease_idx"]): r["doid"] for r in d_rows}

    anon = {r["node_idx"]: r for r in map(json.loads, (PROC_DIR / "anonymized_formulas_for_llm.jsonl").read_text().splitlines())}
    p_herbs = {i: [h["herb_cn"] for h in anon[i]["herbs"]] for i in range(len(p_names_cn))}
    p_herb_sets = {i: set(hs) for i, hs in p_herbs.items()}
    n_p = len(p_names_cn)

    l1744 = list(csv.DictReader(open(PROC_DIR / "labels_prescription_disease_clinical.tsv", encoding="utf-8-sig"), delimiter="\t"))
    l1911 = list(csv.DictReader(open(R14_DIR / "labels_prescription_disease_uncapped.tsv", encoding="utf-8-sig"), delimiter="\t"))
    fsrc_rows = list(csv.DictReader(open(R15_DIR / "full_evidence_ids_all1744.tsv", encoding="utf-8-sig"), delimiter="\t"))
    std_folds = json.loads((R14_DIR / "cold_start_5fold_splits.json").read_text())
    sd_folds = json.loads((R15_DIR / "cold_start_5fold_source_disjoint_splits.json").read_text())
    fam_folds = json.loads((R16_DIR / "fresh_family_grouped_5fold_seed101.json").read_text())
    sp_cs = json.loads((PROC_DIR / "splits/cold_start.json").read_text())

    labeled_ps = sorted({int(p) for f in std_folds for p in f["test"]})
    p_to_row = {p: i for i, p in enumerate(labeled_ps)}
    comp_map = build_herb_components(labeled_ps, p_herb_sets, thr=0.50)

    # =========================================================================
    # PART 19A-1: Formula Identity Table & Substring Collision Disambiguation
    # =========================================================================
    print("\n=== PART 19A-1: Formula Identity Table & Composition-Aware Substring Disambiguation ===", flush=True)
    d1744 = defaultdict(set)
    d1911 = defaultdict(set)
    src_all = defaultdict(set)
    for r in l1744:
        pi, di = pid_to_idx[r["prescription_id"]], int(r["disease_idx"])
        d1744[pi].add(di)
        for tok in str(r.get("evidence_ids", "")).replace(";", "|").split("|"):
            if tok.strip():
                src_all[(pi, di)].add(tok.strip())
    for r in l1911:
        pi, di = pid_to_idx[r["prescription_id"]], int(r["disease_idx"])
        d1911[pi].add(di)
        for tok in str(r.get("evidence_ids", "")).replace(";", "|").split("|"):
            if tok.strip():
                src_all[(pi, di)].add(tok.strip())
    for r in fsrc_rows:
        pi, di = int(r["p_idx"]), int(r["d_idx"])
        for tok in str(r.get("full_union_evidence_ids", "")).split("|"):
            if tok.strip():
                src_all[(pi, di)].add(tok.strip())

    # Identify all proper CN superstrings for every labeled formula
    superstrings = defaultdict(list)
    for p, q in itertools.permutations(labeled_ps, 2):
        if p_names_cn[p] != p_names_cn[q] and p_names_cn[p] in p_names_cn[q]:
            superstrings[p].append(q)

    # Archive canonical Formula Identity Table (297 labeled formulas)
    id_tsv = OUT_DIR / "formula_identity_table_297.tsv"
    with id_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["p_idx", "prescription_id", "name_cn", "name_pinyin", "n_herbs", "herbs_cn", "n_1744", "n_1911", "superstring_formulas_cn", "family_comp_50"])
        for p in labeled_ps:
            w.writerow([
                p, idx_to_pid[p], p_names_cn[p], p_pinyin[p], len(p_herbs[p]),
                "|".join(p_herbs[p]), len(d1744[p]), len(d1911[p]),
                "|".join(p_names_cn[q] for q in superstrings[p]), comp_map[p],
            ])

    # Identify ALL CN-substring same-disease risk pairs in 1,911 (203 pairs) + flag26
    risk_pairs = defaultdict(list)  # (short_p, d) -> list of (long_q, shared_ids)
    flag26 = set()
    for p in sorted(superstrings):
        for q in superstrings[p]:
            for d in sorted(d1911[p] & d1911[q]):
                sh = sorted(src_all[(p, d)] & src_all[(q, d)])
                risk_pairs[(p, d)].append((q, sh))
                if sh:
                    flag26.add(p)
    print(f"  Identified {len(flag26)} short-name formulas with shared-ID collisions; {len(risk_pairs)} total CN-substring same-disease (p,d) pairs in 1,911.", flush=True)

    # Collect study IDs to fetch (prioritizing non-shared IDs first so if ANY independent study exists we see it!)
    pair_study_ids = {}
    all_pmids, all_ncts = set(), set()
    for (p, d), comps in sorted(risk_pairs.items()):
        shared_union = set()
        for _, sh in comps:
            shared_union.update(sh)
        non_shared = sorted(src_all[(p, d)] - shared_union)
        shared_list = sorted(shared_union)
        chosen = (non_shared[:4] + shared_list[:4])[:6]
        pair_study_ids[(p, d)] = chosen
        for sid in chosen:
            if sid.startswith("PMID:"):
                all_pmids.add(sid.split(":", 1)[1])
            elif sid.startswith("NCT"):
                all_ncts.add(sid)

    study_cache_p = OUT_DIR / "stage19a_substring_study_cache.json"
    if study_cache_p.exists():
        study_cache = json.loads(study_cache_p.read_text(encoding="utf-8"))
    else:
        study_cache = {"pmids": {}, "ncts": {}}
    miss_pmids = sorted(x for x in all_pmids if f"PMID:{x}" not in study_cache["pmids"] and x not in study_cache["pmids"])
    miss_ncts = sorted(x for x in all_ncts if x not in study_cache["ncts"])
    if miss_pmids:
        print(f"  Fetching {len(miss_pmids)} PubMed abstracts via EFetch...", flush=True)
        fetched = fetch_pubmed_abstracts(miss_pmids, batch_size=100)
        study_cache["pmids"].update(fetched)
    if miss_ncts:
        print(f"  Fetching {len(miss_ncts)} ClinicalTrials.gov records...", flush=True)
        for nid in miss_ncts:
            study_cache["ncts"][nid] = fetch_ctgov_study(nid)
    study_cache_p.write_text(json.dumps(study_cache, ensure_ascii=False), encoding="utf-8")

    # Verify non-empty title coverage across study cache!
    n_ok_pm = sum(1 for x in all_pmids if (study_cache["pmids"].get(f"PMID:{x}") or study_cache["pmids"].get(x) or {}).get("title"))
    print(f"  Study cache verified: {n_ok_pm}/{len(all_pmids)} PMIDs have non-empty titles; {len(study_cache['ncts'])} NCTs.", flush=True)
    assert n_ok_pm >= int(0.95 * len(all_pmids)), f"Too few non-empty PubMed titles: {n_ok_pm}/{len(all_pmids)}"

    # Dual-LLM Composition-Aware Disambiguation on all 203 pairs
    judge_cache_p = OUT_DIR / "stage19a_substring_disambig_judge_cache.jsonl"
    j_cached = {}
    if judge_cache_p.exists():
        for ln in judge_cache_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o["qwen"]["verdict"] != "api_error" and o["deepseek"]["verdict"] != "api_error":
                    j_cached[(int(o["p_idx"]), int(o["d_idx"]))] = o

    todo_pairs = [k for k in sorted(risk_pairs) if k not in j_cached]
    if todo_pairs:
        print(f"  Running composition-aware dual-LLM disambiguation on {len(todo_pairs)}/{len(risk_pairs)} substring-risk pairs (16 workers)...", flush=True)

        def eval_one_pair(k: Tuple[int, int]) -> dict:
            p, d = k
            comps = risk_pairs[k]
            comp_desc = "; ".join(
                f"{p_names_cn[q]} ({p_pinyin[q]}; herbs: {', '.join(p_herbs[q])})"
                for q, _ in comps[:4]
            )
            st_blocks = []
            for sid in pair_study_ids[k]:
                if sid.startswith("PMID:"):
                    rec = study_cache["pmids"].get(sid) or study_cache["pmids"].get(sid.split(":", 1)[1], {})
                    st_blocks.append(f"[{sid}] Title: {rec.get('title','')}\nAbstract: {rec.get('abstract','')[:1200]}")
                elif sid.startswith("NCT"):
                    rec = study_cache["ncts"].get(sid, {})
                    st_blocks.append(f"[{sid}] Title: {rec.get('title','')}\nSummary: {rec.get('abstract','')[:1200]}")
            user_msg = (
                f"TARGET FORMULA: {p_names_cn[p]} (Pinyin: {p_pinyin[p]})\n"
                f"TARGET HERBS ({len(p_herbs[p])}): {', '.join(p_herbs[p])}\n"
                f"COMPETING LONGER FORMULA(S): {comp_desc}\n"
                f"DISEASE: {d_names[d]} ({d_doids[d]})\n\n"
                f"SUPPORTING STUDIES ({len(st_blocks)}):\n" + "\n---\n".join(st_blocks)
            )
            jq = call_disambig_judge(base, headers, "qwen4-max", user_msg)
            jd = call_disambig_judge(base, headers, "deepseek-v3", user_msg)
            return {
                "p_idx": p,
                "d_idx": d,
                "formula_cn": p_names_cn[p],
                "competing_cn": "|".join(p_names_cn[q] for q, _ in comps),
                "disease_name": d_names[d],
                "n_studies_checked": len(st_blocks),
                "study_ids": "|".join(pair_study_ids[k]),
                "in_1744": d in d1744[p],
                "qwen": jq,
                "deepseek": jd,
            }

        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(eval_one_pair, k) for k in todo_pairs]
            for f in as_completed(futs):
                res = f.result()
                j_cached[(res["p_idx"], res["d_idx"])] = res
        with judge_cache_p.open("w", encoding="utf-8") as f:
            for k in sorted(risk_pairs):
                f.write(json.dumps(j_cached[k], ensure_ascii=False) + "\n")

    # Tally disambiguation outcomes + assert 0 API errors
    q_col, d_col = [], []
    removed_pairs = set()
    ambig_pairs = set()
    confirmed_pairs = set()
    ledger_tsv = OUT_DIR / "stage19a_substring_disambiguation_ledger.tsv"
    with ledger_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["p_idx", "d_idx", "formula_cn", "competing_cn", "disease_name", "in_1744", "study_ids", "qwen_verdict", "deepseek_verdict", "dual_collision_removed", "qwen_reason", "deepseek_reason"])
        for k in sorted(risk_pairs):
            o = j_cached[k]
            qv, dv = o["qwen"]["verdict"], o["deepseek"]["verdict"]
            assert qv != "api_error" and dv != "api_error", f"API error on {k}: {qv}, {dv}"
            q_col.append(qv == "substring_collision")
            d_col.append(dv == "substring_collision")
            is_rem = (qv == "substring_collision" and dv == "substring_collision")
            if is_rem:
                removed_pairs.add(k)
            elif qv == "confirmed_target_formula" and dv == "confirmed_target_formula":
                confirmed_pairs.add(k)
            else:
                ambig_pairs.add(k)
            w.writerow([
                o["p_idx"], o["d_idx"], o["formula_cn"], o["competing_cn"], o["disease_name"],
                o["in_1744"], o["study_ids"], qv, dv, is_rem,
                o["qwen"]["reason"], o["deepseek"]["reason"],
            ])

    kappa_col = cohens_kappa(q_col, d_col)
    rem_1744 = {k for k in removed_pairs if k[1] in d1744[k[0]]}
    rem_1066 = {k for k in removed_pairs if k[0] == 1066}
    print(
        f"  [Disambiguation Done] audited={len(risk_pairs)} pairs | kappa_collision={kappa_col:.4f} | "
        f"dual_substring_collision={len(removed_pairs)} (in 1,744: {len(rem_1744)}; p=1066 Buxue Tang removed: {len(rem_1066)}/{len(d1911[1066])}) | "
        f"dual_confirmed_target={len(confirmed_pairs)} | ambiguous/discordant={len(ambig_pairs)}",
        flush=True,
    )

    # Save cleaned entity-disambiguated label tables!
    clean1744_rows = [r for r in l1744 if (pid_to_idx[r["prescription_id"]], int(r["disease_idx"])) not in removed_pairs]
    clean1911_rows = [r for r in l1911 if (pid_to_idx[r["prescription_id"]], int(r["disease_idx"])) not in removed_pairs]
    for path_out, src_rows in [
        (OUT_DIR / "labels_1744_entity_cleaned.tsv", clean1744_rows),
        (OUT_DIR / "labels_1911_entity_cleaned.tsv", clean1911_rows),
    ]:
        with path_out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(src_rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(src_rows)

    by_p_c1744 = defaultdict(set)
    for r in clean1744_rows:
        by_p_c1744[pid_to_idx[r["prescription_id"]]].add(int(r["disease_idx"]))
    by_p_c1911 = defaultdict(set)
    for r in clean1911_rows:
        by_p_c1911[pid_to_idx[r["prescription_id"]]].add(int(r["disease_idx"]))
    n_p_c1744 = sum(1 for p in labeled_ps if by_p_c1744[p])
    n_p_c1911 = sum(1 for p in labeled_ps if by_p_c1911[p])
    print(f"  Cleaned corpora: 1,744 -> {len(clean1744_rows)} pairs ({n_p_c1744}P) | 1,911 -> {len(clean1911_rows)} pairs ({n_p_c1911}P)", flush=True)

    # Helper to filter splits by cleaned label map or excluded formula set
    def filter_folds(orig_folds: List[dict], label_map: Dict[int, Set[int]], drop_ps: Set[int] | None = None) -> List[dict]:
        drop_ps = drop_ps or set()
        out_f = []
        for sp in orig_folds:
            nf = {"fold": sp.get("fold", 0)}
            for part in ("train", "val", "test"):
                nf[part] = {}
                for k, ds in sp[part].items():
                    pi = int(k)
                    if pi in drop_ps:
                        continue
                    kept = sorted(set(ds) & label_map[pi]) if part != "test" or label_map is not None else sorted(set(ds))
                    # For uncapped 1911, take directly from label_map[pi]
                    if kept:
                        nf[part][str(pi)] = kept
            out_f.append(nf)
        return out_f

    def rebuild_folds_from_map(orig_folds: List[dict], label_map: Dict[int, Set[int]], drop_ps: Set[int] | None = None) -> List[dict]:
        drop_ps = drop_ps or set()
        out_f = []
        for sp in orig_folds:
            nf = {"fold": sp.get("fold", 0)}
            for part in ("train", "val", "test"):
                nf[part] = {}
                for k in sp[part]:
                    pi = int(k)
                    if pi in drop_ps:
                        continue
                    ds = sorted(label_map[pi])
                    if ds:
                        nf[part][str(pi)] = ds
            out_f.append(nf)
        return out_f

    # Exact folds for all cleaned & 26-excluded evaluations!
    c1744_std_folds = rebuild_folds_from_map(std_folds, by_p_c1744)
    c1744_sd_folds = filter_folds(sd_folds, by_p_c1744)
    c1744_fam_folds = rebuild_folds_from_map(fam_folds, by_p_c1744)
    c1911_std_folds = rebuild_folds_from_map(std_folds, by_p_c1911)
    by_p_orig1911 = {p: set(d1911[p]) for p in labeled_ps}
    orig1911_std_folds = rebuild_folds_from_map(std_folds, by_p_orig1911)
    drop26_1744_folds = rebuild_folds_from_map(std_folds, {p: set(d1744[p]) for p in labeled_ps}, drop_ps=flag26)
    drop26_1911_folds = rebuild_folds_from_map(std_folds, by_p_orig1911, drop_ps=flag26)

    # Also build Entity-Cleaned Temporal split (<=2021 train, 2022 val, >=2023 test) for Stage 19C Gen-4!
    c_temp = {"train": defaultdict(list), "val": defaultdict(list), "test": defaultdict(list)}
    for r in clean1911_rows:
        pi, di, yr = pid_to_idx[r["prescription_id"]], int(r["disease_idx"]), int(r["first_year"])
        if yr <= 2021:
            c_temp["train"][str(pi)].append(di)
        elif yr == 2022:
            c_temp["val"][str(pi)].append(di)
        else:
            c_temp["test"][str(pi)].append(di)
    c_temp_out = {k: {p: sorted(set(v)) for p, v in d.items()} for k, d in c_temp.items()}
    (OUT_DIR / "temporal_entity_cleaned_pubyear_split.json").write_text(json.dumps(c_temp_out, indent=2), encoding="utf-8")

    # =========================================================================
    # PART 19A-2: Build & Embed M6 (Style- & Length-Matched Per-Herb Control)
    # =========================================================================
    print("\n=== PART 19A-2: Build & Embed M6 (Style- & Length-Matched Per-Herb Cohesive Prose) ===", flush=True)
    priors_b2 = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    s11_bundle = torch.load(PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt", map_location="cpu", weights_only=False)
    s13_b2u = torch.load(PROC_DIR / "stage13_b2_untrunc_qwen4_max.pt", map_location="cpu", weights_only=False)
    s16c_bundle = torch.load(PROC_DIR / "stage16c_clean_mechanism_qwen4_max.pt", map_location="cpu", weights_only=False)

    # Extract A1-untrunc texts from s11_bundle
    a1u_texts = s11_bundle["a1_untrunc_texts"]
    m6_bundle = build_m6_style_matched_per_herb(base, headers, a1u_texts, p_names_cn)

    # Prepare normalized feature matrices for Ridge & tensors for HGT
    feats_np = {
        "B2_WholeFull": l2_norm_rows(priors_b2["macro_p"].numpy()),
        "B2_untrunc": l2_norm_rows(s13_b2u["macro_p"].numpy()),
        "A1_cov_full": l2_norm_rows(s11_bundle["macro_p_a1_cov_full"].numpy()),
        "A1_untrunc": l2_norm_rows(s11_bundle["macro_p_a1_untrunc"].numpy()),
        "M1_ScrubbedMech": l2_norm_rows(s16c_bundle["M1_StrictPureMech_emb"].numpy()),
        "M6_StylePerHerb": l2_norm_rows(m6_bundle["M6_StyleMatchedPerHerb_emb"].numpy()),
    }
    feats_pt = {
        "B2_WholeFull": priors_b2["macro_p"].float(),
        "B2_untrunc": s13_b2u["macro_p"].float(),
        "A1_cov_full": s11_bundle["macro_p_a1_cov_full"].float(),
        "A1_untrunc": s11_bundle["macro_p_a1_untrunc"].float(),
        "M6_StylePerHerb": m6_bundle["M6_StyleMatchedPerHerb_emb"].float(),
    }

    ei_dev = {k: v.to(dev) for k, v in data.edge_index_with_ppi.items()}
    bf_dev = {k: v.to(dev) for k, v in data.bio_feats.items()}
    herb_idf_dev = compute_herb_idf_prior(data).to(dev)
    macro_d_dev = priors_b2["macro_d"].float().to(dev)

    # =========================================================================
    # PART 19A-3: Cross-Architecture Re-Evaluation (Ridge + 3-Seed HGT + kNN)
    # =========================================================================
    print("\n=== PART 19A-3: Cross-Architecture Re-Evaluation (Cleaned, Drop-26, Fam5F Complete, M6) ===", flush=True)
    raw_f32_store = {"labeled_p_indices": np.array(labeled_ps, dtype=np.int32)}
    hgt_rk_store = {"labeled_p_indices": np.array(labeled_ps, dtype=np.int32)}
    all_res = {}

    def eval_suite(suite_name: str, sp_list: List[dict], hgt_keys: List[str], ridge_keys: List[str]):
        print(f"  --- Suite: {suite_name} ---", flush=True)
        r_pf, h_pf = {}, {}
        r_summ, h_summ = {}, {}
        for rk_name in ridge_keys:
            sc_mat, sm = fit_ridge_raw_matrix(feats_np[rk_name], sp_list, labeled_ps, p_to_row)
            raw_f32_store[f"{suite_name}__{rk_name}"] = sc_mat.astype(np.float32)
            r_summ[rk_name] = sm
            pf = {}
            for sp in sp_list:
                for p_s, ds in sp["test"].items():
                    if ds:
                        nd, _, _, _ = tie_aware_auroc_ap_ndcg(sc_mat[p_to_row[int(p_s)]], sorted(set(ds)))
                        pf[int(p_s)] = float(nd)
            r_pf[rk_name] = pf

        knn_pf = eval_knn_5fold(data, sp_list)
        r_summ["Herb_IDF_kNN"] = {"NDCG@10": round(float(np.mean(list(knn_pf.values()))), 6), "n_formulas": len(knn_pf)}

        for hk_name in ([] if args.skip_hgt else hgt_keys):
            rk_arr, pf = train_5fold_hgt_3seed(
                data, ei_dev, bf_dev, herb_idf_dev, feats_pt[hk_name], macro_d_dev,
                sp_list, labeled_ps, p_to_row, dev, tag=f"{suite_name}__{hk_name}"
            )
            hgt_rk_store[f"{suite_name}__{hk_name}"] = rk_arr
            h_pf[hk_name] = pf
            h_summ[hk_name] = {"NDCG@10": round(float(np.mean(list(pf.values()))), 6), "n_formulas": len(pf)}

        contrasts = {}
        if "B2_WholeFull" in r_pf and "A1_untrunc" in r_pf:
            contrasts["Ridge_B2_vs_A1u"] = family_clustered_boot(r_pf["B2_WholeFull"], r_pf["A1_untrunc"], comp_map)
        if "B2_untrunc" in r_pf and "A1_untrunc" in r_pf:
            contrasts["Ridge_B2u_vs_A1u"] = family_clustered_boot(r_pf["B2_untrunc"], r_pf["A1_untrunc"], comp_map)
        if "B2_WholeFull" in r_pf and "M6_StylePerHerb" in r_pf:
            contrasts["Ridge_B2_vs_M6"] = family_clustered_boot(r_pf["B2_WholeFull"], r_pf["M6_StylePerHerb"], comp_map)
            contrasts["Ridge_M6_vs_A1u"] = family_clustered_boot(r_pf["M6_StylePerHerb"], r_pf["A1_untrunc"], comp_map)
        if "B2_WholeFull" in h_pf and "A1_untrunc" in h_pf:
            contrasts["HGT_B2_vs_A1u"] = family_clustered_boot(h_pf["B2_WholeFull"], h_pf["A1_untrunc"], comp_map)
        if "B2_untrunc" in h_pf and "A1_untrunc" in h_pf:
            contrasts["HGT_B2u_vs_A1u"] = family_clustered_boot(h_pf["B2_untrunc"], h_pf["A1_untrunc"], comp_map)
        if "B2_WholeFull" in h_pf and "M6_StylePerHerb" in h_pf:
            contrasts["HGT_B2_vs_M6"] = family_clustered_boot(h_pf["B2_WholeFull"], h_pf["M6_StylePerHerb"], comp_map)
            contrasts["HGT_M6_vs_A1u"] = family_clustered_boot(h_pf["M6_StylePerHerb"], h_pf["A1_untrunc"], comp_map)

        for cname, st in contrasts.items():
            print(f"    {cname}: {st['a_mean']:.4f} vs {st['b_mean']:.4f} | diff={st['diff']:+.4f} CI={st['ci95']} FamCI={st['family_ci95']} p={st['wilcoxon_p']:.4g}", flush=True)
        all_res[suite_name] = {"ridge": r_summ, "hgt": h_summ, "contrasts": contrasts}

    # 1. Entity-Cleaned 1,744 Std 5F (Ridge + HGT + M6)
    eval_suite(
        "Clean1744_Std5F", c1744_std_folds,
        hgt_keys=["B2_WholeFull", "A1_untrunc", "M6_StylePerHerb"],
        ridge_keys=["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "M1_ScrubbedMech", "M6_StylePerHerb"],
    )
    # 2. Entity-Cleaned 1,744 Source-Disjoint 5F
    eval_suite(
        "Clean1744_SrcDisj5F", c1744_sd_folds,
        hgt_keys=["B2_WholeFull", "A1_untrunc"],
        ridge_keys=["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "M6_StylePerHerb"],
    )
    # 3. Entity-Cleaned 1,744 Family-Grouped <0.50 5F
    eval_suite(
        "Clean1744_Fam5F", c1744_fam_folds,
        hgt_keys=["B2_WholeFull", "A1_untrunc"],
        ridge_keys=["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "M6_StylePerHerb"],
    )
    # 4. Entity-Cleaned 1,911 Std 5F
    eval_suite(
        "Clean1911_Std5F", c1911_std_folds,
        hgt_keys=["B2_WholeFull", "A1_untrunc"],
        ridge_keys=["B2_WholeFull", "B2_untrunc", "A1_cov_full", "A1_untrunc", "M1_ScrubbedMech", "M6_StylePerHerb"],
    )
    # 5. Strict 26-Risk-Formula Exclusion (271P train & test) on BOTH 1,744 & 1,911!
    eval_suite(
        "Drop26_1744_271P", drop26_1744_folds,
        hgt_keys=[],
        ridge_keys=["B2_WholeFull", "B2_untrunc", "A1_untrunc"],
    )
    eval_suite(
        "Drop26_1911_271P", drop26_1911_folds,
        hgt_keys=["B2_WholeFull", "A1_untrunc"],
        ridge_keys=["B2_WholeFull", "B2_untrunc", "A1_untrunc"],
    )
    # 6. Original 1,744 Std 5F M6 Control + Complete Original 1,744 HGT Family <0.50 (B2u, A1u)!
    print("  --- Suite: Orig1744_M6_and_Fam5F_Complete ---", flush=True)
    eval_suite("Orig1744_Std5F_M6", std_folds, hgt_keys=["M6_StylePerHerb"], ridge_keys=["B2_WholeFull", "A1_untrunc", "M6_StylePerHerb"])
    eval_suite("Orig1911_Std5F_M6", orig1911_std_folds, hgt_keys=[], ridge_keys=["B2_WholeFull", "A1_untrunc", "M6_StylePerHerb"])
    fam_extra_keys = ["B2_untrunc", "A1_untrunc"]
    eval_suite("Orig1744_Fam5F_CompleteHGT", fam_folds, hgt_keys=fam_extra_keys, ridge_keys=["B2_WholeFull", "B2_untrunc", "A1_untrunc"])

    # Also compute Orig1744 M6 vs existing B2/A1u for HGT using Stage 14B frozen ranks!
    z14_cv = np.load(R14_DIR / "stage14b_5fold_cv_297_ranks_int16.npz")
    p2r14 = {int(p): i for i, p in enumerate(z14_cv["labeled_p_indices"])}
    if not args.skip_hgt:
        hgt14_b2 = {}
        hgt14_a1u = {}
        for sp in std_folds:
            hgt14_b2.update(eval_per_formula_ndcg10_from_ranks(z14_cv["oof_5fold__B2_WholeFull"], p2r14, sp))
            hgt14_a1u.update(eval_per_formula_ndcg10_from_ranks(z14_cv["oof_5fold__A1_untrunc"], p2r14, sp))
        hgt_m6_pf = {}
        for sp in std_folds:
            hgt_m6_pf.update(eval_per_formula_ndcg10_from_ranks(hgt_rk_store["Orig1744_Std5F_M6__M6_StylePerHerb"], p_to_row, sp))
        all_res["Orig1744_HGT_M6_contrasts"] = {
            "HGT_B2_vs_M6": family_clustered_boot(hgt14_b2, hgt_m6_pf, comp_map),
            "HGT_M6_vs_A1u": family_clustered_boot(hgt_m6_pf, hgt14_a1u, comp_map),
        }
        print(f"    [Orig1744 HGT M6] B2 vs M6: {all_res['Orig1744_HGT_M6_contrasts']['HGT_B2_vs_M6']['a_mean']:.4f} vs {all_res['Orig1744_HGT_M6_contrasts']['HGT_B2_vs_M6']['b_mean']:.4f} | M6 vs A1u: {all_res['Orig1744_HGT_M6_contrasts']['HGT_M6_vs_A1u']['diff']:+.4f}", flush=True)

    # =========================================================================
    # PART 19A-4: Strict-58 (164 frozen & 166 updated) + Full CS-74 Budget Hits
    # =========================================================================
    print("\n=== PART 19A-4: Strict-58 (164 & 166) + Full CS-74 Fixed-Budget Hits (B2 vs A1u & B2u vs A1u) ===", flush=True)
    cs466_rows = list(csv.DictReader(open(R14_DIR / "cs466_full_verbatim_audit.tsv", encoding="utf-8-sig"), delimiter="\t"))
    s18b_res = json.loads((R18_DIR / "stage18b_results.json").read_text())
    up2 = {(int(x["p_idx"]), int(x["d_idx"])) for x in s18b_res["extra_23_cs466_audit"]["upgraded_pairs"]}

    lbl_164 = defaultdict(list)
    lbl_166 = defaultdict(list)
    for r in cs466_rows:
        p, d = int(r["p_idx"]), int(r["d_idx"])
        if r["dual_orig_empirical"] == "True":
            lbl_164[p].append(d)
            lbl_166[p].append(d)
        elif (p, d) in up2:
            lbl_166[p].append(d)
    cs74_ps = sorted(int(k) for k in sp_cs["test"])

    z18_raw = np.load(R18_DIR / "stage18a_ridge_raw_scores_f32.npz")
    p2r18 = {int(p): i for i, p in enumerate(z18_raw["labeled_p_indices"])}
    p_z12 = R12_DIR / "stage12_ranks_part1_cs_warm_int16.npz"
    if not p_z12.exists():
        p_z12 = ROOT / "submission_package/09_Code_Release_Clean/results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz"
    z12_p1 = np.load(p_z12)
    z13_b2u = np.load(ROOT / "results/stage13_round3_revision/stage13b_b2_untrunc_ranks_int16.npz")
    z15_sd = np.load(R15_DIR / "stage15a_source_disjoint_5fold_ranks_int16.npz")
    z17 = np.load(R17_DIR / "stage17_v14_ranks_int16.npz")

    strict_sens = {}
    for tier_name, lmap in [("strict164_58P", lbl_164), ("strict166_updated", lbl_166)]:
        strict_sens[tier_name] = {}
        for sp_tag, r_pref, h_b2, h_b2u, h_a1u in [
            ("Single_CS", "raw_CS", z12_p1["linear1l_cold_start__B2_WholeFull"], z13_b2u["b2_untrunc__cold_start"], z12_p1["linear1l_cold_start__A1_untrunc"]),
            ("Std_5F", "raw_Std5F", z14_cv["oof_5fold__B2_WholeFull"], z14_cv["oof_5fold__B2_untrunc"], z14_cv["oof_5fold__A1_untrunc"]),
            ("SourceDisj_5F", "raw_SourceDisj5F", z15_sd["sd_oof_5fold__B2_WholeFull"], z15_sd["sd_oof_5fold__B2_untrunc"], z15_sd["sd_oof_5fold__A1_untrunc"]),
            ("Uncap1911_5F", "raw_Uncapped1911_5F", z17["hgt_uncap1911__B2_WholeFull"], None, z17["hgt_uncap1911__A1_untrunc"]),
        ]:
            rb2_nd, rb2_h = eval_per_formula_ndcg_and_hits_from_raw(z18_raw[f"{r_pref}__B2_WholeFull"], p2r18, lmap)
            rb2u_nd, rb2u_h = eval_per_formula_ndcg_and_hits_from_raw(z18_raw[f"{r_pref}__B2_untrunc"], p2r18, lmap)
            ra1_nd, ra1_h = eval_per_formula_ndcg_and_hits_from_raw(z18_raw[f"{r_pref}__A1_untrunc"], p2r18, lmap)
            hb2_nd, hb2_h = eval_per_formula_ndcg_and_hits_from_ranks(h_b2, p2r14, lmap)
            ha1_nd, ha1_h = eval_per_formula_ndcg_and_hits_from_ranks(h_a1u, p2r14, lmap)

            # Full CS-74 fixed-budget hits (all 74 formulas = 740 slots, 0 for the 16 formulas without strict labels)
            full74_rb2 = sum(rb2_h.get(p, 0.0) for p in cs74_ps)
            full74_rb2u = sum(rb2u_h.get(p, 0.0) for p in cs74_ps)
            full74_ra1 = sum(ra1_h.get(p, 0.0) for p in cs74_ps)
            full74_hb2 = sum(hb2_h.get(p, 0.0) for p in cs74_ps)
            full74_ha1 = sum(ha1_h.get(p, 0.0) for p in cs74_ps)
            entry = {
                "n_formulas_with_pos": len(lmap),
                "n_pairs": sum(len(v) for v in lmap.values()),
                "ridge_b2_vs_a1u": paired_boot_wilcoxon(rb2_nd, ra1_nd),
                "ridge_b2u_vs_a1u": paired_boot_wilcoxon(rb2u_nd, ra1_nd),
                "hgt_b2_vs_a1u": paired_boot_wilcoxon(hb2_nd, ha1_nd),
                "full74_hits_of_740": {
                    "Ridge_B2": round(full74_rb2, 2),
                    "Ridge_B2u": round(full74_rb2u, 2),
                    "Ridge_A1u": round(full74_ra1, 2),
                    "HGT_B2": round(full74_hb2, 2),
                    "HGT_A1u": round(full74_ha1, 2),
                },
            }
            if h_b2u is not None:
                hb2u_nd, _ = eval_per_formula_ndcg_and_hits_from_ranks(h_b2u, p2r14, lmap)
                entry["hgt_b2u_vs_a1u"] = paired_boot_wilcoxon(hb2u_nd, ha1_nd)
            strict_sens[tier_name][sp_tag] = entry
            print(
                f"  [{tier_name} | {sp_tag}] Ridge B2-A1u {entry['ridge_b2_vs_a1u']['diff']:+.4f} {entry['ridge_b2_vs_a1u']['ci95']} | "
                f"B2u-A1u {entry['ridge_b2u_vs_a1u']['diff']:+.4f} {entry['ridge_b2u_vs_a1u']['ci95']} | "
                f"HGT B2-A1u {entry['hgt_b2_vs_a1u']['diff']:+.4f} {entry['hgt_b2_vs_a1u']['ci95']} | "
                f"Full-74 hits(740): RB2={full74_rb2:.0f}, RB2u={full74_rb2u:.0f}, RA1u={full74_ra1:.0f}, HB2={full74_hb2:.1f}, HA1u={full74_ha1:.1f}",
                flush=True,
            )

    np.savez_compressed(OUT_DIR / "stage19a_cleaned_ridge_raw_f32.npz", **raw_f32_store)
    np.savez_compressed(OUT_DIR / "stage19a_cleaned_hgt_ranks_int16.npz", **hgt_rk_store)

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "entity_disambiguation": {
            "n_short_formulas_with_shared_id": len(flag26),
            "flag26_p_indices": sorted(flag26),
            "n_cn_substring_risk_pairs_1911": len(risk_pairs),
            "kappa_collision": round(float(kappa_col), 6),
            "n_dual_substring_collision_removed_1911": len(removed_pairs),
            "n_dual_substring_collision_removed_1744": len(rem_1744),
            "n_p1066_buxue_removed": len(rem_1066),
            "n_p1066_buxue_total_1911": len(d1911[1066]),
            "n_dual_confirmed_target": len(confirmed_pairs),
            "n_ambiguous_or_discordant": len(ambig_pairs),
            "cleaned_1744_pairs": len(clean1744_rows),
            "cleaned_1744_formulas": n_p_c1744,
            "cleaned_1911_pairs": len(clean1911_rows),
            "cleaned_1911_formulas": n_p_c1911,
        },
        "m6_meta": m6_bundle["meta"],
        "cross_arch_suites": all_res,
        "strict_164_166_and_full74": strict_sens,
    }
    (OUT_DIR / "stage19a_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nStage 19A COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR / 'stage19a_results.json'}", flush=True)


if __name__ == "__main__":
    main()
