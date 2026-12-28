"""
Stage 2 Ready: Masked-Name LLM Role Prior & Macro-Semantic Extractor.

Strict Anti-Contamination Design:
  - Reads ONLY `data/processed/anonymized_formulas_for_llm.jsonl`, where all
    classical formula names (e.g., 半夏泻心汤) and target diseases are MASKED.
  - Queries any OpenAI-compatible LLM endpoint (DeepSeek, Qwen/DashScope, OpenAI,
    local Ollama/vLLM/LM Studio) to extract:
      1. Structured Jun-Chen-Zuo-Shi (君臣佐使) role weights per herb in context
      2. Macroscopic TCM syndrome & pharmacological mechanism summary
  - Outputs resumable `data/processed/llm_formula_roles.jsonl` that plugs directly
    into `CommHGTv3(llm_role_edge_prior=..., llm_macro=...)`.

Usage example:
  export LLM_API_BASE="https://api.deepseek.com/v1"
  export LLM_API_KEY="sk-..."
  export LLM_MODEL="deepseek-chat"
  python src/llm_role_extractor.py --max_formulas 300
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import os
import time
import urllib.request

ANON_PATH = os.path.join(_REPO_ROOT, "/data/processed/anonymized_formulas_for_llm.jsonl".lstrip("/"))
OUT_PATH = os.path.join(_REPO_ROOT, "/data/processed/llm_formula_roles.jsonl".lstrip("/"))

ROLE_SCORE_MAP = {"君": 1.0, "臣": 0.65, "佐": 0.30, "使": 0.0}

SYSTEM_PROMPT = """你是一名严谨的中药方剂学与网络药理学专家。
给定一个【已隐藏方名】的草药组合（含每味药的性味、归经、功效分类及可选剂量），请你仅依据中药配伍理论分析：
1. 判断每味草药在该整体配伍中的相对角色（严格从 "君"、"臣"、"佐"、"使" 中选一个）及 0~1 的核心贡献权重；
2. 用简洁客观的生物医学与中医术语总结该配伍的宏观治法与潜在作用机制（严禁猜测或输出经典古方名称）。
严格只输出合法 JSON，格式如下：
{
  "herb_roles": [{"herb_cn": "...", "role": "君|臣|佐|使", "weight": 0.9}],
  "synergy_pairs": [["草药A", "草药B"]],
  "macro_mechanism": "80字以内的治法与宏观作用机理总结"
}"""


def call_openai_compatible(api_base: str, api_key: str, model: str, user_prompt: str) -> dict:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    content = res["choices"][0]["message"]["content"]
    return json.loads(content)


def build_user_prompt(rec: dict) -> str:
    lines = [f"匿名方剂编号: {rec['anon_id']}（共 {rec['num_herbs']} 味药）", "组成草药清单:"]
    for h in rec["herbs"]:
        dos = f"，剂量:{h['dosage']}" if h.get("dosage") else ""
        prop = f"，性味:{h['properties_cn']}" if h.get("properties_cn") else ""
        mer = f"，归经:{h['meridians_cn']}" if h.get("meridians_cn") else ""
        cls = f"，分类:{h['class_cn']}" if h.get("class_cn") else ""
        lines.append(f"- {h['herb_cn']}{dos}{prop}{mer}{cls}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_base", default=os.environ.get("LLM_API_BASE", "http://localhost:11434/v1"))
    parser.add_argument("--api_key", default=os.environ.get("LLM_API_KEY", "ollama"))
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen2.5:14b"))
    parser.add_argument("--max_formulas", type=int, default=300)
    args = parser.parse_args()

    done = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["node_idx"])
    print(f"Resuming from {len(done)} already extracted formulas -> {OUT_PATH}")

    records = [json.loads(line) for line in open(ANON_PATH, "r", encoding="utf-8") if line.strip()]
    todo = [r for r in records[: args.max_formulas] if r["node_idx"] not in done]
    print(f"Will extract {len(todo)} masked-name formulas via {args.model} @ {args.api_base}")

    with open(OUT_PATH, "a", encoding="utf-8") as out_f:
        for i, rec in enumerate(todo, 1):
            try:
                parsed = call_openai_compatible(args.api_base, args.api_key, args.model, build_user_prompt(rec))
                row = {"node_idx": rec["node_idx"], "anon_id": rec["anon_id"], **parsed}
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
            except Exception as e:
                print(f"  [ERR] {rec['anon_id']}: {e}")
            if i % 20 == 0 or i == len(todo):
                print(f"  Extracted {i}/{len(todo)}", flush=True)
            time.sleep(0.1)


if __name__ == "__main__":
    main()
