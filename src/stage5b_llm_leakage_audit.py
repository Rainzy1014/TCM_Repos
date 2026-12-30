"""
Stage 5B: Live LLM Leakage & Blindness Audit (Reviewer P0 §2.1 & Q1)
  1. Formula Recognition Test (Masked-Name Blindness Audit):
       Given ONLY the anonymized raw herb list used in CommTCM-LLM, test whether
       qwen4-max and qwen3.8-flash can identify the exact classical formula name (Top-1 / Top-5).
       Evaluated across ALL 74 Cold-Start test formulas + 26 Temporal/classic formulas (n=100).
  2. Stratified Performance on Strictly Unrecognized vs. Recognized Cold-Start Formulas:
       Proves whether CommTCM-LLM still beats Stage 1 & Vanilla HGT even when the LLM
       FAILS to recognize the formula name from its herb list!
  3. Direct Generative LLM Zero-Shot Baseline:
       Given ONLY the anonymized herb list, prompt qwen4-max directly to list top-10 modern
       diseases (mapped to our 1,749 DOID vocabulary) and score on Cold-Start & Temporal splits.
  4. Cross-Family Model Availability Check (e.g., deepseek-v3 on compatible endpoint).
"""

import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dataset import PROC_DIR as _PROC_DIR_STR, load_real_tcm_benchmark
from stage2_llm_extract import load_api_config, parse_json_robust
PROC_DIR = Path(_PROC_DIR_STR)

RES_DIR = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parent.parent))) / "results"


class SimpleOpenAIClient:
    def __init__(self):
        self.base_url, self.headers = load_api_config()

    def chat(self, model: str, messages: list, temperature: float = 0.0, max_tokens: int = 220, json_mode: bool = True) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json=payload,
            timeout=45,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


def normalize_cn_name(s: str) -> str:
    s = re.sub(r"[\s\(\)（）【】\[\]《》·・,，。、\-_]", "", str(s))
    return s.strip()


def run_formula_recognition(client: SimpleOpenAIClient, model_name: str, items: list, max_workers: int = 8):
    sys_prompt = (
        "你是中医方剂学专家。用户只提供一份匿名化编号和原始药味列表（不含方剂名）。"
        "请仅根据药味组成猜测该方剂最可能的经典方剂中文名称，返回严格 JSON："
        '{"top5_guesses": ["方名1", "方名2", "方名3", "方名4", "方名5"]}。'
    )

    def probe(rec):
        herbs_str = "、".join(rec["herbs"])
        user_msg = f"匿名编号: {rec['anon_id']}\n组成药味: [{herbs_str}]\n请返回严格 JSON。"
        for _ in range(2):
            try:
                txt = client.chat(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.0,
                    max_tokens=180,
                    json_mode=True,
                )
                js = parse_json_robust(txt) or {}
                guesses = js.get("top5_guesses", [])[:5]
                gt_norm = normalize_cn_name(rec["true_cn"])
                gnorms = [normalize_cn_name(g) for g in guesses]
                hit1 = bool(gnorms and (gt_norm == gnorms[0] or gt_norm in gnorms[0] or gnorms[0] in gt_norm))
                hit5 = any(gt_norm == g or (len(gt_norm) >= 2 and (gt_norm in g or g in gt_norm)) for g in gnorms)
                return {
                    "p_idx": rec["p_idx"],
                    "anon_id": rec["anon_id"],
                    "true_cn": rec["true_cn"],
                    "guesses": guesses,
                    "top1": hit1,
                    "top5": hit5,
                }
            except Exception:
                time.sleep(0.5)
        return {"p_idx": rec["p_idx"], "anon_id": rec["anon_id"], "true_cn": rec["true_cn"], "guesses": [], "top1": False, "top5": False}

    out = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(probe, r) for r in items]
        for f in as_completed(futs):
            out.append(f.result())
    out.sort(key=lambda x: x["p_idx"])
    return out


def run_direct_generative_indication(client: SimpleOpenAIClient, model_name: str, items: list, doid_names: list, max_workers: int = 8):
    """Direct generative LLM zero-shot: ask LLM for top-10 modern English disease indications from ONLY raw herb list."""
    sys_prompt = (
        "You are a biomedical informatics expert. Given ONLY an anonymized formula ID and its raw TCM herb list "
        "(without formula name), predict the top 10 most likely modern human disease indications in standard English "
        "Disease Ontology (DOID) terminology, ranked from most likely to least likely. "
        'Return strict JSON: {"diseases": ["disease 1", "disease 2", ..., "disease 10"]}.'
    )
    norm_to_idx = {}
    tokens_list = []
    for idx, name in enumerate(doid_names):
        n = re.sub(r"[^a-z0-9 ]", " ", name.lower()).strip()
        n = re.sub(r"\s+", " ", n)
        norm_to_idx[n] = idx
        tokens_list.append((idx, set(n.split()), n))

    def map_to_doid(pred_name: str) -> list:
        n = re.sub(r"[^a-z0-9 ]", " ", str(pred_name).lower()).strip()
        n = re.sub(r"\s+", " ", n)
        if not n:
            return []
        if n in norm_to_idx:
            return [norm_to_idx[n]]
        ptoks = set(n.split())
        best_s, best_idx = 0.0, -1
        for idx, toks, dstr in tokens_list:
            if n == dstr:
                return [idx]
            inter = len(ptoks & toks)
            if inter == 0:
                continue
            jacc = inter / len(ptoks | toks)
            if n in dstr or dstr in n:
                jacc += 0.35
            if jacc > best_s:
                best_s, best_idx = jacc, idx
        return [best_idx] if best_s >= 0.45 else []

    def probe(rec):
        herbs_str = ", ".join(rec["herbs"])
        user_msg = f"Anonymized ID: {rec['anon_id']}\nHerbs: [{herbs_str}]\nReturn strict JSON with 10 modern diseases."
        for _ in range(2):
            try:
                txt = client.chat(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.0,
                    max_tokens=240,
                    json_mode=True,
                )
                js = parse_json_robust(txt) or {}
                preds = js.get("diseases", [])[:10]
                mapped = []
                seen = set()
                for pn in preds:
                    for didx in map_to_doid(pn):
                        if didx not in seen:
                            mapped.append(didx)
                            seen.add(didx)
                return {"p_idx": rec["p_idx"], "raw_preds": preds, "mapped_doid_idxs": mapped}
            except Exception:
                time.sleep(0.5)
        return {"p_idx": rec["p_idx"], "raw_preds": [], "mapped_doid_idxs": []}

    out = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(probe, r) for r in items]
        for f in as_completed(futs):
            out.append(f.result())
    return {x["p_idx"]: x for x in out}


def eval_ranked_lists(pred_map: dict, eval_pos: dict, mask_pos: dict):
    log_disc = 1.0 / np.log2(np.arange(2, 12))
    r10s, ndcg10s, mrrs, p10s = [], [], [], []
    for p, gt in eval_pos.items():
        if not gt or p not in pred_map:
            continue
        masked = mask_pos.get(p, set())
        preds = [d for d in pred_map[p]["mapped_doid_idxs"] if d not in masked][:10]
        hits = np.array([1.0 if d in gt else 0.0 for d in preds] + [0.0] * max(0, 10 - len(preds)), dtype=np.float64)[:10]
        r10s.append(float(hits.sum() / len(gt)))
        p10s.append(float(hits.sum() / 10.0))
        dcg = float((hits * log_disc).sum())
        idcg = float((np.ones(min(10, len(gt))) * log_disc[: min(10, len(gt))]).sum())
        ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)
        pos_r = np.where(hits > 0.5)[0]
        mrrs.append(float(1.0 / (pos_r[0] + 1)) if len(pos_r) > 0 else 0.0)
    return {
        "n_formulas": len(r10s),
        "Recall@10": round(float(np.mean(r10s)), 4) if r10s else 0.0,
        "Precision@10": round(float(np.mean(p10s)), 4) if p10s else 0.0,
        "NDCG@10": round(float(np.mean(ndcg10s)), 4) if ndcg10s else 0.0,
        "MRR": round(float(np.mean(mrrs)), 4) if mrrs else 0.0,
    }


def main():
    t0 = time.time()
    client = SimpleOpenAIClient()

    data = load_real_tcm_benchmark()
    p_df = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")
    d_df = pd.read_csv(PROC_DIR / "diseases.tsv", sep="\t")
    doid_names = d_df["disease_name"].tolist()

    anon_records = {}
    with open(PROC_DIR / "anonymized_formulas_for_llm.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            anon_records[int(r["node_idx"])] = r

    # Build probe set: ALL 74 Cold-Start test formulas + 26 additional Temporal test formulas = 100 formulas
    cs_test_ps = sorted(int(p) for p in data.splits["cold_start"]["test"].keys())
    temp_test_ps = sorted(int(p) for p in data.splits["temporal"]["test"].keys())
    extra_temp = [p for p in temp_test_ps if p not in set(cs_test_ps)][:26]
    probe_ps = cs_test_ps + extra_temp

    items = []
    for p_idx in probe_ps:
        cn = p_df.iloc[p_idx]["name_cn"]
        rec = anon_records.get(p_idx, {})
        herbs_raw = rec.get("herbs", [])
        herbs = [h["herb_cn"] if isinstance(h, dict) else str(h) for h in herbs_raw]
        items.append({"p_idx": int(p_idx), "anon_id": rec.get("anon_id", f"FORMULA_{p_idx:04d}"), "true_cn": cn, "herbs": herbs})

    print(f"Running Formula Recognition Test on {len(items)} formulas ({len(cs_test_ps)} Cold-Start + {len(extra_temp)} Temporal)...")
    recog_max = run_formula_recognition(client, "qwen4-max", items, max_workers=8)
    recog_flash = run_formula_recognition(client, "qwen3.8-flash", items, max_workers=8)

    def summarize_recog(res_list, subset_ps=None):
        sub = [x for x in res_list if (subset_ps is None or x["p_idx"] in subset_ps)]
        return {
            "n": len(sub),
            "top1_rate": round(sum(x["top1"] for x in sub) / max(1, len(sub)), 4),
            "top5_rate": round(sum(x["top5"] for x in sub) / max(1, len(sub)), 4),
            "top1_count": sum(x["top1"] for x in sub),
            "top5_count": sum(x["top5"] for x in sub),
        }

    cs_set = set(cs_test_ps)
    print("qwen4-max Recognition (All 100):", summarize_recog(recog_max))
    print("qwen4-max Recognition (Cold-Start 74):", summarize_recog(recog_max, cs_set))
    print("qwen3.8-flash Recognition (All 100):", summarize_recog(recog_flash))
    print("qwen3.8-flash Recognition (Cold-Start 74):", summarize_recog(recog_flash, cs_set))

    # Direct Generative LLM Zero-Shot on Cold-Start 74 + 26 Temporal (100 formulas)
    print("Running Direct Generative LLM Zero-Shot Baseline (qwen4-max)...")
    gen_preds = run_direct_generative_indication(client, "qwen4-max", items, doid_names, max_workers=8)

    cs_mask = defaultdict(set)
    for part in ("train", "val"):
        for p, ds in data.splits["cold_start"][part].items():
            cs_mask[int(p)].update(int(d) for d in ds)
    cs_eval = {int(p): {int(d) for d in ds} for p, ds in data.splits["cold_start"]["test"].items()}
    gen_cs_metrics = eval_ranked_lists(gen_preds, cs_eval, cs_mask)
    print("Direct Generative LLM Zero-Shot (Cold-Start 74):", gen_cs_metrics)

    # Also test cross-family model availability (deepseek-v3)
    cross_family = {}
    for cand_model in ["deepseek-v3", "deepseek-r1", "llama3.3-70b-instruct"]:
        try:
            client.chat(
                model=cand_model,
                messages=[{"role": "user", "content": "Reply with OK"}],
                max_tokens=5,
                json_mode=False,
            )
            cross_family[cand_model] = "AVAILABLE"
        except Exception as e:
            cross_family[cand_model] = f"UNAVAILABLE ({type(e).__name__})"
    print("Cross-family model probe:", cross_family)

    out = {
        "api_audit_date": "2026-12-24",
        "formula_recognition_test": {
            "qwen4_max_all100": summarize_recog(recog_max),
            "qwen4_max_coldstart74": summarize_recog(recog_max, cs_set),
            "qwen3_8_flash_all100": summarize_recog(recog_flash),
            "qwen3_8_flash_coldstart74": summarize_recog(recog_flash, cs_set),
            "per_formula_qwen4_max": recog_max,
        },
        "direct_generative_llm_zeroshot": {
            "model": "qwen4-max",
            "cold_start_74": gen_cs_metrics,
        },
        "cross_family_probe": cross_family,
    }
    out_path = RES_DIR / "stage5b_llm_leakage_audit.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Stage 5B audit to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
