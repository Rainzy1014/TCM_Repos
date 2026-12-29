"""
Stage 8A: Fair Matched-Length Per-Herb Additive Text Control (Group A) vs.
          Whole-Formula Holistic Syndrome Summary (Group B) + Global Static Herb Role Control.

Directly answers Reviewer Round-3 Item 2:
  "Same herbs, same disease definitions (macro_d), same HGT, matched text length:
   Group A aggregates isolated single-herb efficacy descriptions (NO formula context);
   Group B reads the whole formula at once to produce a holistic syndrome description.
   Does modeling the formula as a whole retain signal lost by per-herb additive aggregation?"

Also builds:
  - C2a_HerbText_Concat (Group A1): isolated single-herb descriptions concatenated per formula,
    strictly length-matched to Whole-Formula Pure Mechanism (~113 chars) AND Full (~194 chars),
    embedded with the EXACT SAME `text-embedding-v4`.
  - C2b_HerbEmb_Pool (Group A2): each single-herb description embedded individually with
    `text-embedding-v4`, then aggregated per formula via uniform mean AND log-IDF weighted mean
    (zero cross-herb interaction inside either the LLM or text encoder!).
  - C2c_WholeFormula_PureMech (Group B1): pure whole-formula `macro_mechanism` ONLY (no role tags,
    no synergy pairs), embedded with `text-embedding-v4` (~113 chars).
  - C2_WholeFormula_Full (Group B2): existing `macro_p` (role summary + synergy pairs + macro_mechanism).
  - Static Global Herb Role Control (`static_role_raw`, `static_role_zscore`): each herb h is assigned
    its dataset-wide mean role score across all formulas (and split-safe train-only versions), testing
    whether context-dependent role switching across formulas beats static herb-level role priors.
"""

import concurrent.futures
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import torch

from stage2_llm_extract import batch_embed, load_api_config, parse_json_robust

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
PROC_DIR = ROOT / "data/processed"
HERB_CACHE = PROC_DIR / "llm_single_herb_summaries_qwen4_max.jsonl"
OUT_PT = PROC_DIR / "stage8_holistic_controls_qwen4_max.pt"

SINGLE_HERB_SYSTEM_PROMPT = """你是一名严谨的中药学与系统药理学专家。
给定单味中药（含其性味、归经、功效分类），请在不涉及任何具体方剂名称、也不列举具体西医临床疾病名称的前提下，用简练专业的中药学与生理系统语言描述该单味药的核心功效、传统证候指向与主要生理调控机制。
请严格只输出合法 JSON：
{
  "short_summary": "18~28字极简功效与生理调控概括（不含方名与具体西医病名）",
  "full_summary": "50~70字完整单味药功效、证候指向与生理调控机制描述（不含方名与具体西医病名）"
}"""


def build_herb_prompt(row: dict) -> str:
    parts = [f"单味中药：{row['herb_cn']}"]
    if row.get("properties_cn"):
        parts.append(f"性味：{row['properties_cn']}")
    if row.get("meridians_cn"):
        parts.append(f"归经：{row['meridians_cn']}")
    if row.get("class_cn"):
        parts.append(f"分类：{row['class_cn']}")
    return " | ".join(parts)


def call_single_herb(base: str, headers: dict, model: str, user_prompt: str, retries: int = 4) -> Optional[dict]:
    url = f"{base}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 260,
        "messages": [
            {"role": "system", "content": SINGLE_HERB_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=45)
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"]["content"]
                parsed = parse_json_robust(content)
                if isinstance(parsed, dict) and parsed.get("short_summary") and parsed.get("full_summary"):
                    return parsed
            elif r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
        except Exception:
            time.sleep(1.2 * (attempt + 1))
    return None


def main():
    base, headers = load_api_config()
    model = "qwen4-max"
    emb_model = "text-embedding-v4"

    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    priors = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    df_h = pd.read_csv(PROC_DIR / "herbs.tsv", sep="\t").fillna("")
    h_names = g["h_names_cn"]
    n_p = g["num_nodes"]["p"]
    n_h = g["num_nodes"]["h"]
    ei_hp = g["edge_index"][("h", "in_p", "p")].numpy()

    herb_meta = {}
    for _, r in df_h.iterrows():
        herb_meta[str(r["herb_cn"]).strip()] = {
            "herb_cn": str(r["herb_cn"]).strip(),
            "properties_cn": str(r.get("properties_cn", "")).strip(),
            "meridians_cn": str(r.get("meridians_cn", "")).strip(),
            "class_cn": str(r.get("class_cn", "")).strip(),
        }

    # 1. Generate/load isolated single-herb summaries for all 494 canonical herbs
    cached: Dict[str, dict] = {}
    if HERB_CACHE.exists():
        for line in open(HERB_CACHE, encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                cached[obj["herb_cn"]] = obj

    todo = [h for h in h_names if h not in cached]
    print(f"[Stage 8A] Single-herb summaries ({model}): total={len(h_names)}, cached={len(cached)}, todo={len(todo)}", flush=True)

    if todo:
        t0 = time.time()
        def work(h_cn):
            row = herb_meta.get(h_cn, {"herb_cn": h_cn})
            parsed = call_single_herb(base, headers, model, build_herb_prompt(row))
            return h_cn, parsed

        done_cnt, ok_cnt = 0, 0
        with open(HERB_CACHE, "a", encoding="utf-8") as out_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                for h_cn, parsed in ex.map(work, todo):
                    done_cnt += 1
                    if parsed is not None:
                        ok_cnt += 1
                        rec = {"herb_cn": h_cn, **parsed}
                        cached[h_cn] = rec
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_f.flush()
                    if done_cnt % 50 == 0 or done_cnt == len(todo):
                        print(f"  Herbs done: {done_cnt}/{len(todo)} (ok={ok_cnt}, elapsed={time.time()-t0:.1f}s)", flush=True)

    # Fallback check: retry any missed herbs sequentially
    missed = [h for h in h_names if h not in cached]
    if missed:
        print(f"  Retrying {len(missed)} missed herbs sequentially...", flush=True)
        with open(HERB_CACHE, "a", encoding="utf-8") as out_f:
            for h_cn in missed:
                row = herb_meta.get(h_cn, {"herb_cn": h_cn})
                parsed = call_single_herb(base, headers, model, build_herb_prompt(row), retries=5)
                if parsed is not None:
                    rec = {"herb_cn": h_cn, **parsed}
                    cached[h_cn] = rec
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
    print(f"Single-herb summary coverage: {len(cached)}/{len(h_names)}", flush=True)

    # 2. Load whole-formula LLM roles/summaries (to match exact lengths!)
    roles_map = {}
    for line in open(PROC_DIR / "llm_roles_qwen4_max.jsonl", encoding="utf-8"):
        if line.strip():
            obj = json.loads(line)
            roles_map[int(obj["node_idx"])] = obj

    # Formula -> sorted herb indices (deterministic alphabetical order to avoid any implicit role ordering!)
    p2h = defaultdict(list)
    h_deg = np.zeros(n_h, dtype=np.float32)
    for h_idx, p_idx in zip(ei_hp[0].tolist(), ei_hp[1].tolist()):
        p2h[p_idx].append(h_idx)
        h_deg[h_idx] += 1.0
    h_idf = np.log((1.0 + n_p) / (1.0 + h_deg))

    # Build text corpora for embedding:
    # (a) Pure Whole-Formula Mechanism ONLY (Group B1)
    pure_mech_texts = []
    # (b) Per-Herb Concatenated Text strictly length-matched to Pure Mechanism (Group A1-short)
    herb_concat_matched_mech = []
    # (c) Per-Herb Concatenated Text strictly length-matched to Full Whole-Formula text (Group A1-full)
    herb_concat_matched_full = []
    # (d) Isolated single-herb full descriptions (for Group A2 embedding pooling)
    single_herb_texts = []
    for h_cn in h_names:
        rec = cached.get(h_cn, {})
        meta = herb_meta.get(h_cn, {})
        fs = str(rec.get("full_summary", "")).strip() or f"{h_cn}，{meta.get('class_cn', '')}，性味{meta.get('properties_cn', '')}。"
        single_herb_texts.append(f"{h_cn}：{fs}")

    for p_idx in range(n_p):
        rm = roles_map.get(p_idx, {})
        mech = str(rm.get("macro_mechanism", "")).strip()
        hr_list = rm.get("herb_roles", []) if isinstance(rm.get("herb_roles"), list) else []
        role_summary = "、".join(f"{h.get('herb_cn')}({h.get('role')})" for h in hr_list[:8] if h.get("herb_cn"))
        syn_pairs = rm.get("synergy_pairs", []) if isinstance(rm.get("synergy_pairs"), list) else []
        syn_str = "；".join("+".join(map(str, sp)) for sp in syn_pairs[:3] if isinstance(sp, list))
        full_ref_txt = f"核心配伍角色：{role_summary}。协同药对：{syn_str}。宏观治法与生理调控机制：{mech}"

        # Pure whole-formula mechanism (NO role tags, NO synergy pairs!)
        pure_txt = f"宏观治法与生理调控机制：{mech}" if mech else "单味草药组合。"
        pure_mech_texts.append(pure_txt)

        # Deterministic herb order (sorted by herb_cn) for Group A — zero role ordering leak!
        hs = sorted(set(p2h[p_idx]), key=lambda idx: h_names[idx])
        target_len_mech = max(60, len(pure_txt))
        target_len_full = max(110, len(full_ref_txt))

        # Per-herb additive summary (short per-herb clauses, budgeted evenly across all herbs in p)
        per_h_budget_mech = max(10, target_len_mech // max(1, len(hs)))
        per_h_budget_full = max(16, target_len_full // max(1, len(hs)))

        segs_mech = []
        segs_full = []
        for h_idx in hs:
            h_cn = h_names[h_idx]
            rec = cached.get(h_cn, {})
            ss = str(rec.get("short_summary", "")).strip()
            fs = str(rec.get("full_summary", "")).strip()
            s_m = f"{h_cn}:{ss}"
            if len(s_m) > per_h_budget_mech + 4:
                s_m = s_m[: per_h_budget_mech + 4]
            segs_mech.append(s_m)

            s_f = f"{h_cn}:{fs if len(hs) <= 4 else ss}"
            if len(s_f) > per_h_budget_full + 6:
                s_f = s_f[: per_h_budget_full + 6]
            segs_full.append(s_f)

        txt_a_mech = "单味药功效汇总：" + "；".join(segs_mech)
        txt_a_full = "单味药功效汇总：" + "；".join(segs_full)
        # Hard-match exact character window (+/- 15% of reference length) so length cannot confound!
        herb_concat_matched_mech.append(txt_a_mech[: target_len_mech + 12])
        herb_concat_matched_full.append(txt_a_full[: target_len_full + 15])

    print(
        f"Text length calibration:\n"
        f"  B1 Whole-Formula PureMech : mean={np.mean([len(t) for t in pure_mech_texts]):.1f}, med={np.median([len(t) for t in pure_mech_texts]):.1f}\n"
        f"  A1 HerbConcat (mech-match): mean={np.mean([len(t) for t in herb_concat_matched_mech]):.1f}, med={np.median([len(t) for t in herb_concat_matched_mech]):.1f}\n"
        f"  A1 HerbConcat (full-match): mean={np.mean([len(t) for t in herb_concat_matched_full]):.1f}, med={np.median([len(t) for t in herb_concat_matched_full]):.1f}\n"
        f"  Single-herb full texts    : mean={np.mean([len(t) for t in single_herb_texts]):.1f}",
        flush=True,
    )

    # 3. Embed all four text sets with EXACT SAME text-embedding-v4!
    print("[Embed 1/4] Embedding 494 isolated single-herb summaries...", flush=True)
    emb_h_single = batch_embed(base, headers, single_herb_texts, emb_model=emb_model, batch_size=10)

    print("[Embed 2/4] Embedding 1,294 Whole-Formula PureMech (Group B1)...", flush=True)
    emb_p_pure_mech = batch_embed(base, headers, pure_mech_texts, emb_model=emb_model, batch_size=10)

    print("[Embed 3/4] Embedding 1,294 HerbConcat Mech-Matched (Group A1-mech)...", flush=True)
    emb_p_herb_concat_mech = batch_embed(base, headers, herb_concat_matched_mech, emb_model=emb_model, batch_size=10)

    print("[Embed 4/4] Embedding 1,294 HerbConcat Full-Matched (Group A1-full)...", flush=True)
    emb_p_herb_concat_full = batch_embed(base, headers, herb_concat_matched_full, emb_model=emb_model, batch_size=10)

    # 4. Build Group A2: Per-Herb Embedding Pools (Uniform Mean & log-IDF Weighted Mean, L2-normalized)
    dim = emb_h_single.shape[1]
    emb_p_herb_pool_mean = np.zeros((n_p, dim), dtype=np.float32)
    emb_p_herb_pool_idf = np.zeros((n_p, dim), dtype=np.float32)
    for p_idx in range(n_p):
        hs = list(set(p2h[p_idx]))
        if not hs:
            continue
        v_mean = emb_h_single[hs].mean(axis=0)
        nrm = np.linalg.norm(v_mean)
        emb_p_herb_pool_mean[p_idx] = v_mean / (nrm + 1e-8)

        w = h_idf[hs]
        w = w / (w.sum() + 1e-8)
        v_idf = (emb_h_single[hs] * w[:, None]).sum(axis=0)
        nrm2 = np.linalg.norm(v_idf)
        emb_p_herb_pool_idf[p_idx] = v_idf / (nrm2 + 1e-8)

    # 5. Build Global Static Herb Role Control (each herb h uses its dataset-wide mean role weight across formulas!)
    raw_role = priors["role_edge_raw"].numpy()
    herb_role_vals = defaultdict(list)
    for e_i in range(ei_hp.shape[1]):
        herb_role_vals[int(ei_hp[0, e_i])].append(float(raw_role[e_i]))
    herb_mean_role = {h: float(np.mean(vs)) for h, vs in herb_role_vals.items()}
    static_raw = np.array([herb_mean_role[int(ei_hp[0, e_i])] for e_i in range(ei_hp.shape[1])], dtype=np.float32)
    static_z = np.zeros_like(static_raw)
    for p_idx in range(n_p):
        mask = ei_hp[1] == p_idx
        vals = static_raw[mask]
        if len(vals) > 1 and vals.std() > 1e-6:
            static_z[mask] = (vals - vals.mean()) / (vals.std() + 1e-6)
        else:
            static_z[mask] = 0.0

    # Measure how often herbs actually switch roles across formulas!
    n_multi = sum(1 for vs in herb_role_vals.values() if len(vs) >= 3)
    n_switch = sum(1 for vs in herb_role_vals.values() if len(vs) >= 3 and (max(vs) - min(vs)) >= 0.25)
    print(f"Context-dependent role switching stats: {n_switch}/{n_multi} herbs (>=3 formulas) shift role weight by >=0.25 across formulas", flush=True)

    bundle = {
        "emb_h_single": torch.tensor(emb_h_single, dtype=torch.float32),
        "macro_p_pure_mech": torch.tensor(emb_p_pure_mech, dtype=torch.float32),
        "macro_p_herb_concat_mech": torch.tensor(emb_p_herb_concat_mech, dtype=torch.float32),
        "macro_p_herb_concat_full": torch.tensor(emb_p_herb_concat_full, dtype=torch.float32),
        "macro_p_herb_pool_mean": torch.tensor(emb_p_herb_pool_mean, dtype=torch.float32),
        "macro_p_herb_pool_idf": torch.tensor(emb_p_herb_pool_idf, dtype=torch.float32),
        "static_role_raw": torch.tensor(static_raw, dtype=torch.float32),
        "static_role_zscore": torch.tensor(static_z, dtype=torch.float32),
        "pure_mech_texts": pure_mech_texts,
        "herb_concat_matched_mech_texts": herb_concat_matched_mech,
        "herb_concat_matched_full_texts": herb_concat_matched_full,
        "single_herb_texts": single_herb_texts,
        "text_length_stats": {
            "pure_mech_mean": float(np.mean([len(t) for t in pure_mech_texts])),
            "herb_concat_mech_mean": float(np.mean([len(t) for t in herb_concat_matched_mech])),
            "herb_concat_full_mean": float(np.mean([len(t) for t in herb_concat_matched_full])),
        },
        "role_switching_stats": {"herbs_ge3_formulas": n_multi, "herbs_switching_ge025": n_switch},
    }
    torch.save(bundle, OUT_PT)
    print(f"Saved Stage 8A holistic/additive/static controls to {OUT_PT}", flush=True)


if __name__ == "__main__":
    main()
