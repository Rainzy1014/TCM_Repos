"""
Stage 11A-1: Construct Guaranteed 100%-Herb-Covered Fair Per-Herb Controls (Zero Dropped Herbs!)
             & Embed with Exact Same `text-embedding-v4`.

Fixes Peer Review P0 #1 (A1 right-truncation dropped canonical herb names in 778/1,294 A1-mech
and 449/1,294 A1-full formulas, including Fuzi in Shenqi Wan and Juhua in Qiju Dihuang Wan).

Builds 4 strictly zero-missing-herb per-herb text variants (verified 0/1,294 missing canonical names):
  1. A1_cov_mech      : 100% herb coverage, length-calibrated to B1 PureMech (~124-135 chars);
                        every herb keeps its canonical name + first core efficacy clause;
                        budget dynamically allocated across all herbs BEFORE joining (NO tail truncation!).
  2. A1_cov_full      : 100% herb coverage, length-calibrated to B2 Full (~194-205 chars);
                        every herb keeps its canonical name + core efficacy clause (NO tail truncation!).
  3. A1_cov_full_rand : Identical per-herb segments as A1_cov_full in randomized per-formula herb order
                        (seed=2026) to test order invariance.
  4. A1_untrunc       : Completely untruncated full per-herb concatenation (every herb's full
                        `short_summary` concatenated with ZERO char cap) — upper-bound per-herb text control!

Also logs exact canonical herb-name coverage of B2 itself (role_summary[:8] + synergy_pairs[:3] + macro_mechanism)
for full transparency across both channels.
"""

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from stage2_llm_extract import batch_embed, load_api_config

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data/processed"
HERB_CACHE = PROC_DIR / "llm_single_herb_summaries_qwen4_max.jsonl"
S8_PT = PROC_DIR / "stage8_holistic_controls_qwen4_max.pt"
OUT_PT = PROC_DIR / "stage11_fair_per_herb_controls_qwen4_max.pt"
OUT_AUDIT = ROOT / "results/stage11_code_audit_revision/stage11a_text_coverage_audit.json"
OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)


def extract_core_clause(summary: str, max_chars: int) -> str:
    """Return a clean core efficacy snippet (preferring complete phrase boundaries) of <= max_chars."""
    s = summary.strip()
    if max_chars <= 0:
        return ""
    if len(s) <= max_chars:
        return s
    # Try splitting on Chinese commas/semicolons/periods and keeping complete clauses that fit
    parts = [p.strip() for p in re.split(r"[，,；;。]", s) if p.strip()]
    acc = ""
    for p in parts:
        cand = p if not acc else f"{acc}，{p}"
        if len(cand) <= max_chars:
            acc = cand
        else:
            break
    if acc and len(acc) >= min(4, max_chars):
        return acc
    return s[:max_chars]


def build_zero_drop_concat(
    hs: List[int],
    h_names: List[str],
    cached: Dict[str, dict],
    target_total_len: int,
    use_full_when_small: bool = False,
    min_trait_chars: int = 4,
) -> tuple[str, bool]:
    """
    Build a per-herb concatenated string that GUARANTEES every single canonical herb name
    in `hs` appears verbatim together with >= min_trait_chars of its efficacy trait.
    Returns (text, exceeded_target_due_to_large_formula).
    """
    prefix = "单味药功效汇总："
    n_h = max(1, len(hs))
    # Reserve exact overhead for prefix + herb names + colons + semicolons
    name_overhead = len(prefix) + sum(len(h_names[h]) + 1 for h in hs) + (n_h - 1)
    avail_for_traits = target_total_len - name_overhead
    per_herb_trait = avail_for_traits // n_h
    exceeded = False
    if per_herb_trait < min_trait_chars:
        per_herb_trait = min_trait_chars
        exceeded = True

    # Distribute remainder evenly among herbs while keeping complete clauses
    rem = max(0, avail_for_traits - per_herb_trait * n_h) if not exceeded else 0

    segs = []
    for i, h_idx in enumerate(hs):
        h_cn = h_names[h_idx]
        rec = cached.get(h_cn, {})
        raw_txt = str(rec.get("full_summary" if (use_full_when_small and n_h <= 4) else "short_summary", "")).strip()
        if not raw_txt:
            raw_txt = str(rec.get("short_summary", "")).strip() or "调理脏腑气血"
        b = per_herb_trait + (1 if i < rem else 0)
        clause = extract_core_clause(raw_txt, b)
        segs.append(f"{h_cn}:{clause}")

    txt = prefix + "；".join(segs)
    return txt, exceeded


def build_untruncated_concat(hs: List[int], h_names: List[str], cached: Dict[str, dict]) -> str:
    prefix = "单味药功效汇总："
    segs = []
    for h_idx in hs:
        h_cn = h_names[h_idx]
        rec = cached.get(h_cn, {})
        ss = str(rec.get("short_summary", "")).strip() or "调理脏腑气血"
        segs.append(f"{h_cn}:{ss}")
    return prefix + "；".join(segs)


def audit_coverage(texts: List[str], p2h: Dict[int, List[int]], h_names: List[str]) -> Dict:
    n_missing_formulas = 0
    total_missing_mentions = 0
    lens = [len(t) for t in texts]
    for p_idx, t in enumerate(texts):
        miss = [h_names[h] for h in set(p2h[p_idx]) if h_names[h] not in t]
        if miss:
            n_missing_formulas += 1
            total_missing_mentions += len(miss)
    return {
        "n_formulas": len(texts),
        "n_missing_formulas": n_missing_formulas,
        "total_missing_mentions": total_missing_mentions,
        "mean_len": round(float(np.mean(lens)), 2),
        "median_len": round(float(np.median(lens)), 2),
        "p90_len": round(float(np.percentile(lens, 90)), 2),
        "max_len": int(np.max(lens)),
    }


def main():
    t0 = time.time()
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    s8 = torch.load(S8_PT, map_location="cpu", weights_only=False)
    h_names = g["h_names_cn"]
    p_names = g["p_names_cn"]
    n_p = g["num_nodes"]["p"]
    ei_hp = g["edge_index"][("h", "in_p", "p")].numpy()

    p2h = defaultdict(list)
    for h_idx, p_idx in zip(ei_hp[0].tolist(), ei_hp[1].tolist()):
        p2h[p_idx].append(h_idx)

    cached = {}
    for line in open(HERB_CACHE, encoding="utf-8"):
        if line.strip():
            obj = json.loads(line)
            cached[obj["herb_cn"]] = obj
    assert len(cached) == len(h_names), f"Expected {len(h_names)} cached herbs, got {len(cached)}"

    roles_map = {}
    for line in open(PROC_DIR / "llm_roles_qwen4_max.jsonl", encoding="utf-8"):
        if line.strip():
            obj = json.loads(line)
            roles_map[int(obj["node_idx"])] = obj

    b1_texts = s8["pure_mech_texts"]
    b2_texts = []
    a1_cov_mech_texts, a1_cov_full_texts, a1_cov_full_rand_texts, a1_untrunc_texts = [], [], [], []
    exceed_mech, exceed_full = 0, 0
    rng = np.random.default_rng(2026)

    for p_idx in range(n_p):
        rm = roles_map.get(p_idx, {})
        mech = str(rm.get("macro_mechanism", "")).strip()
        hr_list = rm.get("herb_roles", []) if isinstance(rm.get("herb_roles"), list) else []
        role_summary = "、".join(f"{h.get('herb_cn')}({h.get('role')})" for h in hr_list[:8] if h.get("herb_cn"))
        syn_pairs = rm.get("synergy_pairs", []) if isinstance(rm.get("synergy_pairs"), list) else []
        syn_str = "；".join("+".join(map(str, sp)) for sp in syn_pairs[:3] if isinstance(sp, list))
        full_ref_txt = f"核心配伍角色：{role_summary}。协同药对：{syn_str}。宏观治法与生理调控机制：{mech}"
        b2_texts.append(full_ref_txt)

        hs_sorted = sorted(set(p2h[p_idx]), key=lambda idx: h_names[idx])
        hs_rand = list(hs_sorted)
        rng.shuffle(hs_rand)

        t_m, ex_m = build_zero_drop_concat(hs_sorted, h_names, cached, target_total_len=max(60, len(b1_texts[p_idx])), use_full_when_small=False, min_trait_chars=4)
        t_f, ex_f = build_zero_drop_concat(hs_sorted, h_names, cached, target_total_len=max(110, len(full_ref_txt)), use_full_when_small=True, min_trait_chars=6)
        t_fr, _ = build_zero_drop_concat(hs_rand, h_names, cached, target_total_len=max(110, len(full_ref_txt)), use_full_when_small=True, min_trait_chars=6)
        t_u = build_untruncated_concat(hs_sorted, h_names, cached)

        exceed_mech += int(ex_m)
        exceed_full += int(ex_f)
        a1_cov_mech_texts.append(t_m)
        a1_cov_full_texts.append(t_f)
        a1_cov_full_rand_texts.append(t_fr)
        a1_untrunc_texts.append(t_u)

    audit = {
        "B1_PureMech": audit_coverage(b1_texts, p2h, h_names),
        "B2_WholeFull": audit_coverage(b2_texts, p2h, h_names),
        "Old_A1_mech": audit_coverage(s8["herb_concat_matched_mech_texts"], p2h, h_names),
        "Old_A1_full": audit_coverage(s8["herb_concat_matched_full_texts"], p2h, h_names),
        "New_A1_cov_mech": {**audit_coverage(a1_cov_mech_texts, p2h, h_names), "n_budget_expanded_large_formulas": exceed_mech},
        "New_A1_cov_full": {**audit_coverage(a1_cov_full_texts, p2h, h_names), "n_budget_expanded_large_formulas": exceed_full},
        "New_A1_cov_full_rand": audit_coverage(a1_cov_full_rand_texts, p2h, h_names),
        "New_A1_untrunc": audit_coverage(a1_untrunc_texts, p2h, h_names),
        "flagship_examples": {
            p_names[494]: {
                "herbs": sorted([h_names[h] for h in set(p2h[494])]),
                "A1_cov_mech": a1_cov_mech_texts[494],
                "A1_cov_full": a1_cov_full_texts[494],
                "A1_untrunc_len": len(a1_untrunc_texts[494]),
            },
            p_names[455]: {
                "herbs": sorted([h_names[h] for h in set(p2h[455])]),
                "A1_cov_mech": a1_cov_mech_texts[455],
                "A1_cov_full": a1_cov_full_texts[455],
                "A1_untrunc_len": len(a1_untrunc_texts[455]),
            },
        },
    }

    # STRICT ASSERTIONS: ZERO dropped canonical herb names in all 4 new controls!
    for k in ("New_A1_cov_mech", "New_A1_cov_full", "New_A1_cov_full_rand", "New_A1_untrunc"):
        assert audit[k]["n_missing_formulas"] == 0, f"FAILED 0-drop assertion on {k}: {audit[k]}"
        print(f"  VERIFIED {k:22s}: missing=0/{n_p}, mean_len={audit[k]['mean_len']}, med={audit[k]['median_len']}", flush=True)
    print(f"  Transparency B2_WholeFull : missing_explicit_name={audit['B2_WholeFull']['n_missing_formulas']}/{n_p}, mean_len={audit['B2_WholeFull']['mean_len']}", flush=True)
    print(f"  Shenqi Wan A1_cov_mech    : {a1_cov_mech_texts[494]}", flush=True)
    print(f"  Qiju Dihuang A1_cov_mech  : {a1_cov_mech_texts[455]}", flush=True)

    # Embed all 4 new text corpora with EXACT SAME text-embedding-v4!
    base, headers = load_api_config()
    emb_model = "text-embedding-v4"
    print("\n[Embed 1/4] Embedding A1_cov_mech (1,294 formulas)...", flush=True)
    emb_cov_mech = batch_embed(base, headers, a1_cov_mech_texts, emb_model=emb_model, batch_size=10)
    print("[Embed 2/4] Embedding A1_cov_full (1,294 formulas)...", flush=True)
    emb_cov_full = batch_embed(base, headers, a1_cov_full_texts, emb_model=emb_model, batch_size=10)
    print("[Embed 3/4] Embedding A1_cov_full_rand (1,294 formulas)...", flush=True)
    emb_cov_full_rand = batch_embed(base, headers, a1_cov_full_rand_texts, emb_model=emb_model, batch_size=10)
    print("[Embed 4/4] Embedding A1_untrunc (1,294 formulas)...", flush=True)
    emb_untrunc = batch_embed(base, headers, a1_untrunc_texts, emb_model=emb_model, batch_size=10)

    torch.save({
        "macro_p_a1_cov_mech": torch.tensor(emb_cov_mech, dtype=torch.float32),
        "macro_p_a1_cov_full": torch.tensor(emb_cov_full, dtype=torch.float32),
        "macro_p_a1_cov_full_rand": torch.tensor(emb_cov_full_rand, dtype=torch.float32),
        "macro_p_a1_untrunc": torch.tensor(emb_untrunc, dtype=torch.float32),
        "a1_cov_mech_texts": a1_cov_mech_texts,
        "a1_cov_full_texts": a1_cov_full_texts,
        "a1_cov_full_rand_texts": a1_cov_full_rand_texts,
        "a1_untrunc_texts": a1_untrunc_texts,
        "b2_texts": b2_texts,
        "coverage_audit": audit,
    }, OUT_PT)

    OUT_AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PT} & {OUT_AUDIT} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
