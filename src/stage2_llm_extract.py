"""
Stage 2A & 2B: Contamination-Free Masked-Name LLM Role Prior & Macro-Semantic Extractor.

Reads credentials from environment variables LLM_API_KEY and LLM_API_BASE (never hardcoded).
Uses:
  - Chat LLM (default: `qwen4-max`, configurable via `--model`) on MASKED formula herb-sets
    (`anonymized_formulas_for_llm.jsonl`, ZERO formula names & ZERO disease names!) to extract:
      1. Structured Jun-Chen-Zuo-Shi (君/臣/佐/使) roles + [0, 1] contribution weights
      2. Core herb synergy pairs
      3. Disease-free macroscopic TCM therapeutic & physiological mechanism description
  - Embedding LLM (`text-embedding-v4`, dim=1024) to project BOTH:
      - Formula macro-mechanism + role-structured composition -> `llm_macro_p.pt` [1294, 1024]
      - Disease ontology name + synonyms + biological pathways -> `llm_macro_d.pt` [1749, 1024]
    into a unified cross-scale semantic space.

Strictly resumable via JSONL caching.
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import argparse
import concurrent.futures
import json
import os
import re
import time
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import requests
import torch

PROC_DIR = os.path.join(_REPO_ROOT, "/data/processed".lstrip("/"))
ANON_PATH = f"{PROC_DIR}/anonymized_formulas_for_llm.jsonl"

ROLE_BASE_WEIGHT = {"君": 1.0, "臣": 0.68, "佐": 0.35, "使": 0.08}

SYSTEM_PROMPT = """你是一名严谨的中药方剂学与系统药理学专家。
给定一个【已匿名隐藏方名】的草药组合（含每味药的性味、归经、功效分类及可选剂量），请你严格基于中药配伍原理完成以下分析：
1. 判定每味草药在该整体配伍语境中的角色（严格从 "君"、"臣"、"佐"、"使" 中选一个）及 0.0~1.0 的核心主导权重（甘草、大枣、生姜等常见调和佐使药在无主攻作用时应归为"佐"或"使"且给较低权重；主攻核心药归为"君"且给高权重）。
2. 指出 1~3 对最关键的配伍协同药对（synergy_pairs）。
3. 用 60~100 字总结该配伍的宏观治法、证候针对性与潜在生理系统调控机制（例如免疫/炎症调控、循环微循环、神经内分泌、消化屏障、代谢调节等）。
【严格防泄露禁令】：严禁猜测或输出任何经典古方名称，也严禁列举具体西医临床疾病名称！
请严格只输出合法 JSON：
{
  "herb_roles": [{"herb_cn": "草药名", "role": "君|臣|佐|使", "weight": 0.9}],
  "synergy_pairs": [["草药A", "草药B"]],
  "macro_mechanism": "宏观治法与生理调控机制描述（不含古方名与具体疾病名）"
}"""


def load_api_config():
    key = os.getenv("LLM_API_KEY", "").strip()
    base = os.getenv("LLM_API_BASE", "").strip().rstrip("/")
    if not key or not base:
        raise RuntimeError(
            "Please set environment variables LLM_API_KEY and LLM_API_BASE "
            "(OpenAI-compatible endpoint, e.g., DashScope) before running upstream LLM extraction."
        )
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    return base, headers


def parse_json_robust(text: str) -> Optional[dict]:
    if not text:
        return None
    s = text.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", s, re.S)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            pass
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j > i:
        try:
            return json.loads(s[i : j + 1])
        except Exception:
            pass
    return None


def build_formula_prompt(rec: dict) -> str:
    lines = [f"匿名草药组合 {rec['anon_id']}（共 {rec['num_herbs']} 味药）："]
    for h in rec["herbs"]:
        parts = [h["herb_cn"]]
        if h.get("dosage"):
            parts.append(f"剂量:{h['dosage']}")
        if h.get("properties_cn"):
            parts.append(f"性味:{h['properties_cn']}")
        if h.get("meridians_cn"):
            parts.append(f"归经:{h['meridians_cn']}")
        if h.get("class_cn"):
            parts.append(f"分类:{h['class_cn']}")
        lines.append("- " + " | ".join(parts))
    return "\n".join(lines)


def call_chat(base: str, headers: dict, model: str, user_prompt: str, retries: int = 3) -> Optional[dict]:
    url = f"{base}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 700,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=45)
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"]["content"]
                parsed = parse_json_robust(content)
                if isinstance(parsed, dict) and "herb_roles" in parsed:
                    return parsed
            elif r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def batch_embed(base: str, headers: dict, texts: List[str], emb_model: str = "text-embedding-v4", batch_size: int = 20) -> np.ndarray:
    url = f"{base}/embeddings"
    all_vecs = []
    for i in range(0, len(texts), batch_size):
        chunk = [t[:1500] if t.strip() else "unknown" for t in texts[i : i + batch_size]]
        for attempt in range(4):
            try:
                r = requests.post(url, headers=headers, json={"model": emb_model, "input": chunk}, timeout=45)
                if r.status_code == 200:
                    data = sorted(r.json()["data"], key=lambda x: x["index"])
                    all_vecs.extend([d["embedding"] for d in data])
                    break
                time.sleep(1.5 * (attempt + 1))
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"Embedding batch {i} failed after retries")
        if (i // batch_size) % 20 == 0:
            print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return np.array(all_vecs, dtype=np.float32)


def build_and_save_tensors(records: List[dict], roles_map: Dict[int, dict], base: str, headers: dict, emb_model: str, tag: str):
    """Build aligned PyTorch tensors: role_edge_prior, role_ph_matrix, llm_macro_p, llm_macro_d."""
    g = torch.load(f"{PROC_DIR}/benchmark_graph_compact.pt", weights_only=False)
    n_p = g["num_nodes"]["p"]
    h_names = g["h_names_cn"]
    ei_hp = g["edge_index"][("h", "in_p", "p")].numpy()

    # 1. Edge-level LLM Role Prior on all ('h', 'in_p', 'p') edges
    edge_scores = np.zeros(ei_hp.shape[1], dtype=np.float32)
    edge_raw_w = np.full(ei_hp.shape[1], 0.45, dtype=np.float32)
    covered_edges = 0
    for e_i in range(ei_hp.shape[1]):
        h_idx, p_idx = int(ei_hp[0, e_i]), int(ei_hp[1, e_i])
        h_cn = h_names[h_idx]
        rec = roles_map.get(p_idx)
        if rec and isinstance(rec.get("herb_roles"), list):
            for hr in rec["herb_roles"]:
                if str(hr.get("herb_cn", "")).strip() == h_cn:
                    role_str = str(hr.get("role", "佐")).strip()
                    base_w = ROLE_BASE_WEIGHT.get(role_str, 0.35)
                    try:
                        w = float(hr.get("weight", base_w))
                        w = max(0.0, min(1.0, w))
                    except Exception:
                        w = base_w
                    # Combine categorical Jun/Chen/Zuo/Shi tier + continuous LLM weight
                    comb = 0.55 * base_w + 0.45 * w
                    edge_raw_w[e_i] = comb
                    covered_edges += 1
                    break

    # Standardize per-prescription so every formula has zero-mean role prior across its herbs
    for p_idx in range(n_p):
        mask = ei_hp[1] == p_idx
        vals = edge_raw_w[mask]
        if len(vals) > 1 and vals.std() > 1e-6:
            edge_scores[mask] = (vals - vals.mean()) / (vals.std() + 1e-6)
        else:
            edge_scores[mask] = 0.0

    print(
        f"Role edge coverage: {covered_edges}/{len(edge_raw_w)} "
        f"({100.0 * covered_edges / max(1, len(edge_raw_w)):.1f}%)"
    )

    # 2. Build Formula Macro-Mechanism Texts (STRICTLY NO formula names or disease labels!)
    rec_by_idx = {r["node_idx"]: r for r in records}
    p_texts = []
    for p_idx in range(n_p):
        rm = roles_map.get(p_idx, {})
        mech = str(rm.get("macro_mechanism", "")).strip()
        # Include top role-labeled herbs + properties for rich macro semantics
        hr_list = rm.get("herb_roles", []) if isinstance(rm.get("herb_roles"), list) else []
        role_summary = "、".join(
            f"{h.get('herb_cn')}({h.get('role')})" for h in hr_list[:8] if h.get("herb_cn")
        )
        if not role_summary and p_idx in rec_by_idx:
            role_summary = "、".join(h["herb_cn"] for h in rec_by_idx[p_idx]["herbs"][:8])
        syn_pairs = rm.get("synergy_pairs", []) if isinstance(rm.get("synergy_pairs"), list) else []
        syn_str = "；".join("+".join(map(str, sp)) for sp in syn_pairs[:3] if isinstance(sp, list))
        txt = f"核心配伍角色：{role_summary}。协同药对：{syn_str}。宏观治法与生理调控机制：{mech}"
        p_texts.append(txt)

    # 3. Build Disease Macro-Semantic Texts (DOID Name + Synonyms + Top Reactome Biological Pathways)
    df_d = pd.read_csv(f"{PROC_DIR}/diseases.tsv", sep="\t")
    df_dt = pd.read_csv(f"{PROC_DIR}/edges_disease_target.tsv", sep="\t")
    df_pw = pd.read_csv(f"{PROC_DIR}/edges_pathway_target.tsv", sep="\t")
    gene_to_pws = df_pw.groupby("gene_symbol")["pathway_name"].apply(list).to_dict()
    d_to_genes = df_dt.groupby("disease_idx")["gene_symbol"].apply(list).to_dict()

    d_texts = []
    for r in df_d.itertuples(index=False):
        syns = str(r.synonyms).replace("|", ", ") if pd.notna(r.synonyms) else ""
        # Top biological pathways enriched by this disease's known genes
        pw_counts: Dict[str, int] = {}
        for g_sym in d_to_genes.get(int(r.disease_idx), [])[:40]:
            for pw in gene_to_pws.get(g_sym, []):
                pw_counts[pw] = pw_counts.get(pw, 0) + 1
        top_pws = ", ".join(k for k, _ in sorted(pw_counts.items(), key=lambda x: -x[1])[:6])
        txt = f"Disease: {r.disease_name}. Synonyms: {syns}. Key biological pathways: {top_pws}."
        d_texts.append(txt)

    print(f"Embedding {len(p_texts)} masked-name formulas with {emb_model} ...")
    emb_p = batch_embed(base, headers, p_texts, emb_model=emb_model, batch_size=10)
    print(f"Embedding {len(d_texts)} DOID modern diseases with {emb_model} ...")
    emb_d = batch_embed(base, headers, d_texts, emb_model=emb_model, batch_size=10)

    out_pt = f"{PROC_DIR}/llm_priors_{tag}.pt"
    torch.save(
        {
            "model_tag": tag,
            "emb_model": emb_model,
            "role_edge_zscore": torch.tensor(edge_scores, dtype=torch.float32),
            "role_edge_raw": torch.tensor(edge_raw_w, dtype=torch.float32),
            "macro_p": torch.tensor(emb_p, dtype=torch.float32),
            "macro_d": torch.tensor(emb_d, dtype=torch.float32),
        },
        out_pt,
    )
    print(f"Saved Stage 2 LLM prior bundle to {out_pt}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen4-max")
    parser.add_argument("--emb_model", default="text-embedding-v4")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max_formulas", type=int, default=1294)
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    base, headers = load_api_config()
    tag = re.sub(r"[^a-zA-Z0-9_]+", "_", args.model).strip("_").lower()
    cache_jsonl = f"{PROC_DIR}/llm_roles_{tag}.jsonl"

    records = [json.loads(line) for line in open(ANON_PATH, "r", encoding="utf-8") if line.strip()]
    if args.smoke_test:
        # Test on 麻黄汤 (idx 0), 桂枝汤 (idx 1), 九味羌活汤 (idx 2)
        g = torch.load(f"{PROC_DIR}/benchmark_graph_compact.pt", weights_only=False)
        test_names = ["麻黄汤", "桂枝汤", "半夏泻心汤", "大青龙汤"]
        idxs = [g["p_names_cn"].index(nm) for nm in test_names if nm in g["p_names_cn"]]
        print(f"=== Smoke Test ({args.model}) on Masked Formulas: {test_names} ===")
        for nm, idx in zip(test_names, idxs):
            rec = records[idx]
            res = call_chat(base, headers, args.model, build_formula_prompt(rec))
            print(f"\n[True name hidden: {nm} | {rec['anon_id']}]")
            print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    roles_map: Dict[int, dict] = {}
    if os.path.exists(cache_jsonl):
        with open(cache_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    roles_map[int(obj["node_idx"])] = obj
    todo = [r for r in records[: args.max_formulas] if int(r["node_idx"]) not in roles_map]
    print(
        f"Stage 2 LLM Role Extraction ({args.model}): total={min(len(records), args.max_formulas)}, "
        f"cached={len(roles_map)}, remaining={len(todo)}, workers={args.workers}",
        flush=True,
    )

    if todo:
        t0 = time.time()
        done_cnt = 0
        ok_cnt = 0

        def work(rec):
            parsed = call_chat(base, headers, args.model, build_formula_prompt(rec))
            return rec["node_idx"], rec["anon_id"], parsed

        with open(cache_jsonl, "a", encoding="utf-8") as out_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for node_idx, anon_id, parsed in ex.map(work, todo):
                    done_cnt += 1
                    if parsed is not None:
                        ok_cnt += 1
                        row = {"node_idx": node_idx, "anon_id": anon_id, **parsed}
                        roles_map[int(node_idx)] = row
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out_f.flush()
                    if done_cnt % 50 == 0 or done_cnt == len(todo):
                        print(
                            f"  Progress: {done_cnt}/{len(todo)} (ok={ok_cnt}, elapsed={time.time()-t0:.1f}s)",
                            flush=True,
                        )

    build_and_save_tensors(records, roles_map, base, headers, args.emb_model, tag)


if __name__ == "__main__":
    main()
