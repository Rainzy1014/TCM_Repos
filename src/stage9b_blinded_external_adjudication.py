"""
Stage 9B: Blinded External Retrospective Adjudication & Equal-Budget Unblinding (N=30 Formulas x Top-10)

Directly executes Reviewer Round-4's frozen equal-budget blinded external repositioning evaluation:
  1. Reads ONLY the deduplicated, shuffled, source-stripped `blinded_union_queue.json` (100% blind to
     which arm nominated each candidate!).
  2. Queries INDEPENDENT external evidence sources never used during benchmark construction/training:
       - Europe PMC REST API (full-text + MEDLINE + PMC + preprints + Kampo/orthographic pinyin
         variants + DOID disease synonyms; excluding pure in-silico/network-pharmacology/reviews)
       - ClinicalTrials.gov API v2 (with orthographic/Kampo intervention variants)
  3. Runs strictly blinded dual-model verbatim adjudication (`qwen4-max` + `deepseek-v3`, temp=0.0)
     on every candidate with >=1 retrieved external record, classifying:
       - formula_match: original | modified | combined | wrong_formula_or_absent
       - disease_match: primary_target | sequela_complication | background_or_absent
       - evidence_level: human_clinical | animal_invivo | trial_reg_only | insilico_or_review_only
       - verbatim_quote + best_record_id + pub_year
  4. ONLY AFTER all candidates are locked, unblinds `frozen_nominations_top10.json` and computes:
       - Verified Hits per 10 candidates reviewed (Hits@10 & Hits@5) per arm
       - Formula-paired differences (N=30), Wilcoxon p-values & 2,000-resample Bootstrap 95% CIs
       - Evidence-level & original-vs-modified breakdowns + explicitly separated unresolved candidates
       - Exclusive disagreement yield (Arm A Top-10 \ Arm B Top-10 vs. reverse, Fisher exact test)
"""

import json
import math
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.stats import fisher_exact, wilcoxon

from stage2_llm_extract import load_api_config, parse_json_robust
from stage7a_label_and_disagreement_audit import cohens_kappa, wilson_ci

OUT_DIR = Path("./results/stage9_blinded_repositioning")
QUEUE_PATH = OUT_DIR / "blinded_union_queue.json"
FROZEN_PATH = OUT_DIR / "frozen_nominations_top10.json"
SEARCH_CACHE = OUT_DIR / "external_search_cache.jsonl"
JUDGE_CACHE = OUT_DIR / "blinded_dual_judge_cache.jsonl"
LEDGER_TSV = OUT_DIR / "blinded_external_adjudication_ledger.tsv"
SUMMARY_JSON = OUT_DIR / "stage9_equal_budget_results.json"

HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "CommTCM-ExternalAudit/3.0 (mailto:research@example.org)"})

# Standard international romanization & Kampo aliases for unambiguous classical formulas
FORMULA_ALIASES = {
    "玉屏风散": ["Yupingfeng", "Yu-Ping-Feng", "Yu Ping Feng", "Jade Windscreen"],
    "小柴胡汤": ["Xiaochaihu", "Xiao-Chai-Hu", "Xiao Chai Hu", "Sho-saiko-to", "Shosaikoto"],
    "当归补血汤": ["Danggui Buxue", "Danggui-Buxue", "Dang-Gui-Bu-Xue"],
    "当归芍药散": ["Danggui Shaoyao", "Danggui-Shaoyao", "Toki-shakuyaku-san", "Tokishakuyakusan"],
    "桃红四物汤": ["Taohong Siwu", "Taohong-Siwu", "Tao-Hong-Si-Wu"],
    "芍药甘草汤": ["Shaoyao Gancao", "Shaoyao-Gancao", "Shakuyaku-kanzo-to", "Shakuyakukanzoto"],
    "桂枝茯苓丸": ["Guizhi Fuling", "Guizhi-Fuling", "Keishi-bukuryo-gan", "Keishibukuryogan"],
    "补中益气汤": ["Buzhong Yiqi", "Buzhong-Yiqi", "Hochu-ekki-to", "Hochuekkito"],
    "半夏泻心汤": ["Banxia Xiexin", "Banxia-Xiexin", "Hange-shashin-to", "Hangeshashinto"],
    "生脉散": ["Shengmai", "Sheng-Mai", "Sheng Mai"],
    "六味地黄丸": ["Liuwei Dihuang", "Liuwei-Dihuang", "Rokumigan", "Yukmijihwang"],
    "血府逐瘀汤": ["Xuefu Zhuyu", "Xuefu-Zhuyu", "Xue-Fu-Zhu-Yu"],
    "黄连解毒汤": ["Huanglian Jiedu", "Huanglian-Jiedu", "Oren-gedoku-to", "Orengedokuto", "Hwangryunhaedok"],
    "柴胡疏肝散": ["Chaihu Shugan", "Chaihu-Shugan", "Chai-Hu-Shu-Gan"],
    "犀黄丸": ["Xihuang", "Xi-Huang", "Xihuang Pill", "Xihuang Wan"],
    "龙胆泻肝汤": ["Longdan Xiegan", "Longdan-Xiegan", "Ryutan-shakan-to", "Yongdamsagan"],
    "真武汤": ["Zhenwu", "Zhen-Wu", "Shimbu-to", "Shinbuto"],
    "左归丸": ["Zuogui", "Zuo-Gui", "Zuo Gui"],
    "四逆散": ["Sini San", "Sini-San", "Si-Ni-San", "Shigyaku-san", "Shigyakusan"],
    "左金丸": ["Zuojin", "Zuo-Jin", "Zuo Jin"],
    "大黄蟅虫丸": ["Dahuang Zhechong", "Dahuang-Zhechong", "Dahuang-zhechong"],
    "抵当汤": ["Didang", "Di-Dang", "Didang Decoction", "Didang Tang"],
    "防己黄芪汤": ["Fangji Huangqi", "Fangji-Huangqi", "Boi-ogi-to", "Boiogito"],
    "黄连温胆汤": ["Huanglian Wendan", "Huanglian-Wendan"],
    "八宝丹": ["Babaodan", "Ba-Bao-Dan", "Ba Bao Dan"],
    "归脾汤": ["Guipi", "Gui-Pi", "Kihi-to", "Kihito", "Gwibi"],
    "酸枣仁汤": ["Suanzaoren", "Suan-Zao-Ren", "Sansonin-to", "Sansoninto"],
    "安宫牛黄丸": ["Angong Niuhuang", "Angong-Niuhuang", "An-Gong-Niu-Huang"],
    "茵陈蒿汤": ["Yinchenhao", "Yin-Chen-Hao", "Inchinko-to", "Inchin-ko-to", "Inchinkoto"],
    "洗心汤": ["Xixin Tang", "Xixin Decoction", "Xi-Xin-Tang"],
}

ADJUDICATOR_SYSTEM_PROMPT = """You are a strict biomedical & TCM repositioning evidence adjudicator. You are COMPLETELY BLIND to which model proposed this candidate pair.
Given a target TCM formula (Chinese name, Pinyin/Kampo aliases), a candidate modern disease (DOID name + synonyms), and up to 3 verbatim external records retrieved from Europe PMC / ClinicalTrials.gov, judge strictly from the provided verbatim titles and abstracts:

1. "formula_match": choose EXACTLY ONE:
   - "original": At least one record directly investigates the target formula itself (standard decoction/pill/granule/Kampo equivalent).
   - "modified": Investigates a modified/Jiajian/Jiawei variant of the target formula.
   - "combined": Investigates the target formula combined with another major formula or Western drug as a clinical/experimental co-intervention.
   - "wrong_formula_or_absent": The text actually studies a DIFFERENT named formula (substring collision or unrelated formula) or does not investigate the target formula.

2. "disease_match": choose EXACTLY ONE:
   - "primary_target": The candidate disease (or its direct clinical/experimental model) is a primary treated/studied disease in the matching record.
   - "sequela_complication": The record treats a side-effect or complication (e.g., cancer-related lymphedema/neuropathy) rather than the candidate disease itself.
   - "background_or_absent": The candidate disease is only mentioned in background/comorbidity or absent.

3. "evidence_level": choose EXACTLY ONE (for the STRONGEST qualifying matching record):
   - "human_clinical": Human RCT, controlled clinical trial, or human clinical cohort study reporting clinical outcomes/effects.
   - "animal_invivo": Animal in-vivo study (mouse/rat/rabbit/etc.) or primary wet-lab experimental pharmacology study reporting biological/therapeutic effects.
   - "trial_reg_only": Registered clinical trial protocol (NCT/ChiCTR/protocol) WITHOUT posted clinical outcome results.
   - "insilico_or_review_only": Pure in-silico / network pharmacology / molecular docking / bioinformatics prediction without wet-lab/clinical validation, OR pure review/commentary without primary data, OR no qualifying match.

4. "best_record_id": The exact ID (e.g. PMID:..., PMC..., NCT...) of the strongest qualifying record (or "" if none).
5. "best_year": Publication/registration year (e.g. "2024" or "").
6. "verbatim_quote": Copy an EXACT <=25-word verbatim phrase from the qualifying title/abstract supporting your verdict (or "" if rejected).

Return ONLY valid JSON:
{"formula_match": "...", "disease_match": "...", "evidence_level": "...", "best_record_id": "...", "best_year": "...", "verbatim_quote": "..."}"""


def build_formula_epmc_query(formula_cn: str, formula_pinyin: str) -> str:
    aliases = list(FORMULA_ALIASES.get(formula_cn, []))
    # Add compact & standard pinyin forms
    py = formula_pinyin.strip()
    if py:
        aliases.append(py)
        # Drop dosage suffix for stem matching (e.g. "Ban Xia Xie Xin Tang" -> "Banxia Xiexin")
        toks = py.split()
        if len(toks) >= 2 and toks[-1].lower() in ("tang", "san", "wan", "yin", "dan", "gao"):
            stem = " ".join(toks[:-1])
            compact = "".join(toks[:-1])
            if len(compact) >= 5:
                aliases.append(compact)
            if len(stem) >= 6:
                aliases.append(stem)
    aliases = list(dict.fromkeys(a.strip() for a in aliases if len(a.strip()) >= 5))[:6]
    quoted = [f'"{a}"' for a in aliases]
    return "(" + " OR ".join(quoted) + ")"


def build_disease_terms(disease_name: str, synonyms_str: str) -> List[str]:
    terms = [disease_name.strip()]
    if synonyms_str and str(synonyms_str).lower() != "nan":
        for s in re.split(r"[|;]+", str(synonyms_str)):
            s = s.strip()
            # Keep clean multi-letter non-acronym synonyms (avoid noisy 2-4 char acronyms like "AD", "MS", "RA")
            if len(s) >= 6 and len(s) <= 55 and not re.search(r"[\"():]", s):
                terms.append(s)
    # Deduplicate case-insensitively, cap at 4 cleanest terms
    seen, out = set(), []
    for t in terms:
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            out.append(t)
        if len(out) == 4:
            break
    return out


def search_external_records(item: dict) -> dict:
    """Query Europe PMC (primary literature + preprints) AND ClinicalTrials.gov v2 (blinded!)."""
    f_q = build_formula_epmc_query(item["formula_cn"], item["formula_pinyin"])
    d_terms = build_disease_terms(item["disease_name"], item.get("disease_synonyms", ""))
    d_q = "(" + " OR ".join(f'"{t}"' for t in d_terms) + ")"

    records = []
    seen_ids = set()

    # 1. Europe PMC TITLE_ABS query (high specificity, excluding pure in-silico/review titles)
    epmc_q = (
        f"({f_q}) AND ({d_q}) "
        f'AND NOT (TITLE:"network pharmacology" OR TITLE:"molecular docking" OR TITLE:"in silico" '
        f'OR TITLE:"systematic review" OR TITLE:"review")'
    )
    for attempt in range(3):
        try:
            r = HTTP.get(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={"query": epmc_q, "format": "json", "resultType": "core", "pageSize": 5, "sort": "CITED desc"},
                timeout=20,
            )
            if r.status_code == 200:
                res_list = r.json().get("resultList", {}).get("result", [])
                for res in res_list:
                    title = str(res.get("title", "")).strip()
                    abs_txt = str(res.get("abstractText", "")).strip()
                    if not title:
                        continue
                    rid = f"PMID:{res['pmid']}" if res.get("pmid") else (res.get("pmcid") or res.get("doi") or f"EPMC:{res.get('id','')}")
                    if rid in seen_ids:
                        continue
                    seen_ids.add(rid)
                    ptypes = res.get("pubTypeList", {}).get("pubType", [])
                    if isinstance(ptypes, str):
                        ptypes = [ptypes]
                    # Prefer records where formula or disease is actually in title/abstract (not just references!)
                    records.append({
                        "id": rid,
                        "source": "europepmc",
                        "year": str(res.get("pubYear", "")),
                        "pub_types": ptypes[:5],
                        "title": re.sub(r"<[^>]+>", "", title)[:300],
                        "text": re.sub(r"<[^>]+>", "", abs_txt)[:1600],
                    })
                break
            elif r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))

    # 2. ClinicalTrials.gov v2 check (especially if <3 records found, or to catch clinical trial registrations!)
    primary_alias = (FORMULA_ALIASES.get(item["formula_cn"], []) or [item["formula_pinyin"]])[0]
    try:
        r2 = HTTP.get(
            "https://clinicaltrials.gov/api/v2/studies",
            params={"query.intr": primary_alias, "query.cond": item["disease_name"], "pageSize": 3},
            timeout=15,
        )
        if r2.status_code == 200:
            for st in r2.json().get("studies", [])[:2]:
                ps = st.get("protocolSection", {})
                idm = ps.get("identificationModule", {})
                nid = idm.get("nctId", "")
                if not nid or nid in seen_ids:
                    continue
                seen_ids.add(nid)
                desc = ps.get("descriptionModule", {})
                cond = ps.get("conditionsModule", {})
                arms = ps.get("armsInterventionsModule", {})
                stat = ps.get("statusModule", {})
                has_res = bool(st.get("hasResults", False))
                title = idm.get("officialTitle") or idm.get("briefTitle") or ""
                intervs = [f"{x.get('type','')}: {x.get('name','')}" for x in arms.get("interventions", [])]
                summary = (
                    f"Conditions: {', '.join(cond.get('conditions', []))}. "
                    f"Interventions: {'; '.join(intervs)}. "
                    f"Status: {stat.get('overallStatus', '')}; HasPostedResults: {has_res}. "
                    f"BriefSummary: {desc.get('briefSummary', '')}"
                )
                records.append({
                    "id": nid,
                    "source": "ctgov",
                    "year": str(stat.get("startDateStruct", {}).get("date", ""))[:4],
                    "pub_types": ["ClinicalTrialRegistration"],
                    "title": title[:300],
                    "text": summary[:1600],
                })
    except Exception:
        pass

    # Rank candidate records prioritizing records that actually mention formula/disease in title or abstract
    aliases_low = [a.lower() for a in (FORMULA_ALIASES.get(item["formula_cn"], []) + [item["formula_pinyin"], item["formula_cn"]])]
    d_low = [t.lower() for t in d_terms]

    def rel_score(rec):
        blob = (rec["title"] + " " + rec["text"]).lower()
        t_low = rec["title"].lower()
        sc = 0
        if any(a in t_low for a in aliases_low if len(a) >= 4):
            sc += 5
        elif any(a in blob for a in aliases_low if len(a) >= 4):
            sc += 2
        if any(dt in t_low for dt in d_low):
            sc += 4
        elif any(dt in blob for dt in d_low):
            sc += 2
        if rec["text"]:
            sc += 1
        return sc

    records.sort(key=rel_score, reverse=True)
    # Keep ONLY records with at least weak textual relevance (rel_score >= 3) to avoid pure noise hits
    kept = [r for r in records if rel_score(r) >= 3][:3]
    return {
        "blinded_id": item["blinded_id"],
        "p_idx": item["p_idx"],
        "d_idx": item["d_idx"],
        "n_raw_hits": len(records),
        "records": kept,
    }


def call_adjudicator(base: str, headers: dict, model: str, user_prompt: str, retries: int = 4) -> Optional[dict]:
    url = f"{base}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 230,
        "messages": [
            {"role": "system", "content": ADJUDICATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    vf = {"original", "modified", "combined", "wrong_formula_or_absent"}
    vd = {"primary_target", "sequela_complication", "background_or_absent"}
    ve = {"human_clinical", "animal_invivo", "trial_reg_only", "insilico_or_review_only"}
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=45)
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"]["content"]
                parsed = parse_json_robust(content)
                if isinstance(parsed, dict) and parsed.get("formula_match") in vf and parsed.get("disease_match") in vd and parsed.get("evidence_level") in ve:
                    parsed["best_record_id"] = str(parsed.get("best_record_id", ""))[:60]
                    parsed["best_year"] = str(parsed.get("best_year", ""))[:10]
                    parsed["verbatim_quote"] = str(parsed.get("verbatim_quote", ""))[:220]
                    return parsed
            elif r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
        except Exception:
            time.sleep(1.2 * (attempt + 1))
    return None


def paired_formula_bootstrap(vec_a: List[float], vec_b: List[float], n_boot: int = 2000, seed: int = 2026) -> Dict:
    a = np.array(vec_a, dtype=np.float64)
    b = np.array(vec_b, dtype=np.float64)
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    if np.all(np.abs(diffs) < 1e-12):
        p = 1.0
    else:
        _, p = wilcoxon(a, b, zero_method="wilcox")
        p = float(p)
    return {
        "n_formulas": int(len(a)),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "diff": round(float(diffs.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wilcoxon_p": p,
        "wins_a": int(np.sum(diffs > 0)),
        "ties": int(np.sum(diffs == 0)),
        "wins_b": int(np.sum(diffs < 0)),
    }


def main():
    t0 = time.time()
    base, headers = load_api_config()
    queue = json.load(open(QUEUE_PATH, encoding="utf-8"))
    frozen = json.load(open(FROZEN_PATH, encoding="utf-8"))
    print(f"[Stage 9B] Loaded blinded union queue: {len(queue)} unique unseen (P,D) candidates", flush=True)

    # 1. External Evidence Search (Europe PMC + CT.gov v2), 100% blinded & resumable
    search_map: Dict[str, dict] = {}
    if SEARCH_CACHE.exists():
        for line in open(SEARCH_CACHE, encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                search_map[obj["blinded_id"]] = obj

    todo_search = [q for q in queue if q["blinded_id"] not in search_map]
    print(f"  External search remaining: {len(todo_search)} (cached: {len(search_map)})", flush=True)
    if todo_search:
        t_s = time.time()
        done_s, hit_s = 0, 0
        with open(SEARCH_CACHE, "a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(search_external_records, item) for item in todo_search]
                for fut in as_completed(futs):
                    res = fut.result()
                    search_map[res["blinded_id"]] = res
                    out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    out_f.flush()
                    done_s += 1
                    if res["records"]:
                        hit_s += 1
                    if done_s % 50 == 0 or done_s == len(todo_search):
                        print(f"    Searched {done_s}/{len(todo_search)} (with >=1 candidate record: {hit_s}, elapsed={time.time()-t_s:.1f}s)", flush=True)

    with_recs = [q for q in queue if search_map.get(q["blinded_id"], {}).get("records")]
    print(f"  Candidates with >=1 external candidate record to adjudicate: {len(with_recs)}/{len(queue)}", flush=True)

    # 2. Blinded Dual-Model Verbatim Adjudication (qwen4-max + deepseek-v3)
    judge_map: Dict[str, dict] = {}
    if JUDGE_CACHE.exists():
        for line in open(JUDGE_CACHE, encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                judge_map[f"{obj['blinded_id']}_{obj['judge_model']}"] = obj

    tasks = []
    for item in with_recs:
        bid = item["blinded_id"]
        recs = search_map[bid]["records"]
        aliases = FORMULA_ALIASES.get(item["formula_cn"], [])
        snippets = []
        for idx_r, r in enumerate(recs[:3], 1):
            snippets.append(
                f"[Record {idx_r} | {r['id']} | Source={r['source']} | Year={r['year']} | Types={','.join(r.get('pub_types', []))}]\n"
                f"Title: {r['title']}\nText: {r['text'][:1200]}"
            )
        up = (
            f"Candidate ID: {bid}\n"
            f"Target Formula: {item['formula_cn']} ({item['formula_pinyin']}; Aliases: {', '.join(aliases)})\n"
            f"Candidate Modern Disease (DOID): {item['disease_name']} (Synonyms: {item.get('disease_synonyms','')[:200]})\n\n"
            + "\n\n".join(snippets)
        )
        for jm in ("qwen4-max", "deepseek-v3"):
            if f"{bid}_{jm}" not in judge_map:
                tasks.append((bid, item["p_idx"], item["d_idx"], jm, up))

    print(f"  Blinded dual-model adjudication tasks remaining: {len(tasks)} (cached: {len(judge_map)})", flush=True)
    if tasks:
        t_j = time.time()
        done_j, ok_j = 0, 0
        def run_j(t):
            bid, p, d, jm, up = t
            res = call_adjudicator(base, headers, jm, up)
            return bid, p, d, jm, res

        with open(JUDGE_CACHE, "a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=12) as ex:
                futs = [ex.submit(run_j, t) for t in tasks]
                for fut in as_completed(futs):
                    bid, p, d, jm, res = fut.result()
                    done_j += 1
                    if res is not None:
                        ok_j += 1
                        row = {"blinded_id": bid, "p_idx": p, "d_idx": d, "judge_model": jm, **res}
                        judge_map[f"{bid}_{jm}"] = row
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out_f.flush()
                    if done_j % 50 == 0 or done_j == len(tasks):
                        print(f"    Adjudicated {done_j}/{len(tasks)} (ok={ok_j}, elapsed={time.time()-t_j:.1f}s)", flush=True)

    # Sequential retry for any transient API failure
    retry_j = [t for t in tasks if f"{t[0]}_{t[3]}" not in judge_map]
    if retry_j:
        print(f"  Retrying {len(retry_j)} failed adjudications sequentially...", flush=True)
        with open(JUDGE_CACHE, "a", encoding="utf-8") as out_f:
            for bid, p, d, jm, up in retry_j:
                res = call_adjudicator(base, headers, jm, up, retries=5)
                if res is not None:
                    row = {"blinded_id": bid, "p_idx": p, "d_idx": d, "judge_model": jm, **res}
                    judge_map[f"{bid}_{jm}"] = row
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_f.flush()

    # 3. Compile locked adjudication verdicts for EVERY candidate in the union BEFORE unblinding
    verdicts: Dict[Tuple[int, int], Dict] = {}
    q_bin, d_bin = [], []
    ledger_rows = []

    def is_hit(j, orig_only=False, empirical_only=False):
        if not j:
            return False
        f_ok = (j["formula_match"] == "original") if orig_only else (j["formula_match"] in ("original", "modified", "combined"))
        d_ok = j["disease_match"] == "primary_target"
        e_ok = (j["evidence_level"] in ("human_clinical", "animal_invivo")) if empirical_only else (j["evidence_level"] in ("human_clinical", "animal_invivo", "trial_reg_only"))
        return f_ok and d_ok and e_ok

    for item in queue:
        bid = item["blinded_id"]
        p, d = int(item["p_idx"]), int(item["d_idx"])
        recs = search_map.get(bid, {}).get("records", [])
        jq = judge_map.get(f"{bid}_qwen4-max")
        jd = judge_map.get(f"{bid}_deepseek-v3")

        if not recs:
            status = "unresolved_no_record"
            hit_all = hit_emp = hit_orig = False
            ev_tier = "unresolved"
            f_tier = "unresolved"
        else:
            vq = is_hit(jq)
            vd = is_hit(jd)
            if jq and jd:
                q_bin.append("hit" if vq else "no")
                d_bin.append("hit" if vd else "no")
            hit_all = vq and vd
            hit_emp = is_hit(jq, empirical_only=True) and is_hit(jd, empirical_only=True)
            hit_orig = is_hit(jq, orig_only=True) and is_hit(jd, orig_only=True)
            if hit_all:
                status = "verified_hit"
                # Conservative evidence level (human > animal > trial_reg)
                e_set = {jq["evidence_level"], jd["evidence_level"]}
                if "human_clinical" in e_set and "trial_reg_only" not in e_set and "animal_invivo" not in e_set:
                    ev_tier = "human_clinical"
                elif jq["evidence_level"] == "human_clinical" and jd["evidence_level"] == "human_clinical":
                    ev_tier = "human_clinical"
                elif "animal_invivo" in e_set:
                    ev_tier = "animal_invivo"
                elif "human_clinical" in e_set:
                    ev_tier = "human_clinical"
                else:
                    ev_tier = "trial_reg_only"
                f_tier = "original" if hit_orig else ("modified" if "modified" in {jq["formula_match"], jd["formula_match"]} else "combined")
            else:
                status = "unresolved_rejected_or_disagree"
                ev_tier = "unresolved"
                f_tier = "unresolved"

        best_rec_id = (jq.get("best_record_id") if jq and jq.get("best_record_id") else "") or (jd.get("best_record_id") if jd else "") or (recs[0]["id"] if recs else "")
        best_year = (jq.get("best_year") if jq and jq.get("best_year") else "") or (jd.get("best_year") if jd else "") or (recs[0]["year"] if recs else "")
        quote = (jq.get("verbatim_quote") if jq and jq.get("verbatim_quote") else "") or (jd.get("verbatim_quote") if jd else "")

        v_obj = {
            "blinded_id": bid,
            "p_idx": p,
            "d_idx": d,
            "formula_cn": item["formula_cn"],
            "formula_pinyin": item["formula_pinyin"],
            "disease_name": item["disease_name"],
            "doid": item["doid"],
            "n_external_recs": len(recs),
            "status": status,
            "verified_hit_all": hit_all,
            "verified_hit_empirical": hit_emp,
            "verified_hit_original": hit_orig,
            "evidence_tier": ev_tier,
            "formula_tier": f_tier,
            "qwen_verdict": f"{jq['formula_match']}/{jq['disease_match']}/{jq['evidence_level']}" if jq else "NO_REC",
            "deepseek_verdict": f"{jd['formula_match']}/{jd['disease_match']}/{jd['evidence_level']}" if jd else "NO_REC",
            "best_record_id": best_rec_id,
            "best_year": best_year,
            "verbatim_quote": quote,
        }
        verdicts[(p, d)] = v_obj
        ledger_rows.append(v_obj)

    # 4. UNBLIND ONLY NOW! Map locked verdicts back to frozen equal-budget Top-10 & Top-5 lists
    arms = list(frozen["nominations"].keys())
    cohort_ps = [c["p_idx"] for c in frozen["cohort"]]

    # Annotate which arms nominated each pair in ledger (post-unblinding transparency)
    arm_sets_k10 = {}
    arm_sets_k5 = {}
    for arm in arms:
        arm_sets_k10[arm] = {(int(ps), it["d_idx"]) for ps, items in frozen["nominations"][arm].items() for it in items[:10]}
        arm_sets_k5[arm] = {(int(ps), it["d_idx"]) for ps, items in frozen["nominations"][arm].items() for it in items[:5]}

    for row in ledger_rows:
        key = (row["p_idx"], row["d_idx"])
        row["nominated_by_top10"] = ",".join(a for a in arms if key in arm_sets_k10[a])
        row["nominated_by_top5"] = ",".join(a for a in arms if key in arm_sets_k5[a])

    pd.DataFrame(ledger_rows).to_csv(LEDGER_TSV, sep="\t", index=False)

    # Compute per-arm Hits@10, Hits@5, breakdowns, and per-formula vectors
    arm_summary = {}
    pf_vectors = {K: {tier: {} for tier in ("all", "empirical", "original")} for K in (10, 5)}

    for arm in arms:
        arm_summary[arm] = {}
        for K in (10, 5):
            pf_all, pf_emp, pf_orig = [], [], []
            c_human = c_animal = c_reg = c_orig = c_modcomb = c_unres_norec = c_unres_rej = 0
            for p in cohort_ps:
                items = frozen["nominations"][arm][str(p)][:K]
                ha = he = ho = 0
                for it in items:
                    v = verdicts[(p, it["d_idx"])]
                    if v["verified_hit_all"]:
                        ha += 1
                        if v["evidence_tier"] == "human_clinical": c_human += 1
                        elif v["evidence_tier"] == "animal_invivo": c_animal += 1
                        else: c_reg += 1
                        if v["verified_hit_original"]: c_orig += 1
                        else: c_modcomb += 1
                    else:
                        if v["status"] == "unresolved_no_record": c_unres_norec += 1
                        else: c_unres_rej += 1
                    if v["verified_hit_empirical"]: he += 1
                    if v["verified_hit_original"]: ho += 1
                pf_all.append(ha)
                pf_emp.append(he)
                pf_orig.append(ho)

            pf_vectors[K]["all"][arm] = pf_all
            pf_vectors[K]["empirical"][arm] = pf_emp
            pf_vectors[K]["original"][arm] = pf_orig
            tot_slots = len(cohort_ps) * K
            tot_hits = int(sum(pf_all))
            tot_emp = int(sum(pf_emp))
            tot_orig = int(sum(pf_orig))
            arm_summary[arm][f"top{K}"] = {
                "total_slots": tot_slots,
                "hits_all_total": tot_hits,
                "hits_per_10_all": round(10.0 * tot_hits / tot_slots, 3),
                "precision_all_pct": round(100.0 * tot_hits / tot_slots, 2),
                "precision_all_ci95": wilson_ci(tot_hits, tot_slots),
                "hits_empirical_total": tot_emp,
                "hits_per_10_empirical": round(10.0 * tot_emp / tot_slots, 3),
                "hits_original_total": tot_orig,
                "hits_per_10_original": round(10.0 * tot_orig / tot_slots, 3),
                "breakdown": {
                    "human_clinical": c_human,
                    "animal_invivo": c_animal,
                    "trial_reg_only": c_reg,
                    "original_formula": c_orig,
                    "modified_or_combined": c_modcomb,
                    "unresolved_no_external_record": c_unres_norec,
                    "unresolved_retrieved_not_qualifying": c_unres_rej,
                },
            }

    # Formula-paired statistical contrasts (N=30 formulas, exact paired Wilcoxon & Bootstrap 95% CI!)
    pairs_to_test = [
        ("WholeFormula_1L_vs_PerHerb_1L",  "WholeFormula_1L", "PerHerb_1L"),
        ("WholeFormula_1L_vs_HerbIDF_kNN", "WholeFormula_1L", "HerbIDF_kNN"),
        ("CommTCM_Full_vs_CommTCM_PerHerb","CommTCM_Full",    "CommTCM_PerHerb"),
        ("CommTCM_Full_vs_PerHerb_1L",     "CommTCM_Full",    "PerHerb_1L"),
        ("CommTCM_Full_vs_HerbIDF_kNN",    "CommTCM_Full",    "HerbIDF_kNN"),
        ("WholeFormula_1L_vs_CommTCM",     "WholeFormula_1L", "CommTCM_Full"),
        ("PerHerb_1L_vs_HerbIDF_kNN",      "PerHerb_1L",      "HerbIDF_kNN"),
    ]
    paired_tests = {}
    for label, a1, a2 in pairs_to_test:
        if a1 not in arms or a2 not in arms:
            continue
        paired_tests[label] = {
            f"top{K}_{tier}": paired_formula_bootstrap(pf_vectors[K][tier][a1], pf_vectors[K][tier][a2])
            for K in (10, 5) for tier in ("all", "empirical", "original")
        }

    # Head-to-head EXCLUSIVE disagreement yield (candidates in Arm A Top-10 \ Arm B Top-10 vs reverse!)
    disagreement_tests = {}
    for label, a1, a2 in [
        ("WholeFormula_1L_vs_PerHerb_1L",  "WholeFormula_1L", "PerHerb_1L"),
        ("WholeFormula_1L_vs_HerbIDF_kNN", "WholeFormula_1L", "HerbIDF_kNN"),
        ("CommTCM_Full_vs_CommTCM_PerHerb","CommTCM_Full",    "CommTCM_PerHerb"),
        ("CommTCM_Full_vs_HerbIDF_kNN",    "CommTCM_Full",    "HerbIDF_kNN"),
    ]:
        if a1 not in arms or a2 not in arms:
            continue
        ex1 = arm_sets_k10[a1] - arm_sets_k10[a2]
        ex2 = arm_sets_k10[a2] - arm_sets_k10[a1]
        h1 = sum(1 for k in ex1 if verdicts[k]["verified_hit_all"])
        h2 = sum(1 for k in ex2 if verdicts[k]["verified_hit_all"])
        _, fp_all = fisher_exact([[h1, len(ex1) - h1], [h2, len(ex2) - h2]])
        h1e = sum(1 for k in ex1 if verdicts[k]["verified_hit_empirical"])
        h2e = sum(1 for k in ex2 if verdicts[k]["verified_hit_empirical"])
        _, fp_emp = fisher_exact([[h1e, len(ex1) - h1e], [h2e, len(ex2) - h2e]])
        h1o = sum(1 for k in ex1 if verdicts[k]["verified_hit_original"])
        h2o = sum(1 for k in ex2 if verdicts[k]["verified_hit_original"])
        _, fp_orig = fisher_exact([[h1o, len(ex1) - h1o], [h2o, len(ex2) - h2o]])
        disagreement_tests[label] = {
            "n_exclusive_each": len(ex1),
            "hits_all_a": h1, "rate_all_a_pct": round(100.0 * h1 / max(1, len(ex1)), 2),
            "hits_all_b": h2, "rate_all_b_pct": round(100.0 * h2 / max(1, len(ex2)), 2),
            "fisher_p_all": float(fp_all),
            "hits_emp_a": h1e, "hits_emp_b": h2e, "fisher_p_emp": float(fp_emp),
            "hits_orig_a": h1o, "hits_orig_b": h2o, "fisher_p_orig": float(fp_orig),
        }

    # Sample verified WholeFormula-exclusive hits (found by WholeFormula Top-10, missed by PerHerb & kNN!)
    wf_excl_hits = [
        verdicts[k] for k in sorted(arm_sets_k10["WholeFormula_1L"] - arm_sets_k10["PerHerb_1L"] - arm_sets_k10["HerbIDF_kNN"])
        if verdicts[k]["verified_hit_all"]
    ]
    wf_excl_hits.sort(key=lambda x: (0 if x["evidence_tier"] == "human_clinical" else 1, 0 if x["verified_hit_original"] else 1))

    agree_j = sum(1 for a, b in zip(q_bin, d_bin) if a == b) / max(1, len(q_bin))
    kappa_j = cohens_kappa(q_bin, d_bin)

    summary = {
        "audit_meta": {
            "n_formulas": len(cohort_ps),
            "budget_K": 10,
            "total_blinded_union_candidates": len(queue),
            "candidates_with_external_records": len(with_recs),
            "candidates_unresolved_no_record": len(queue) - len(with_recs),
            "dual_judge_pairs": len(q_bin),
            "dual_judge_agreement": round(agree_j, 4),
            "dual_judge_kappa": kappa_j,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "arm_results": arm_summary,
        "paired_formula_tests": paired_tests,
        "exclusive_disagreement_tests": disagreement_tests,
        "sample_wf_exclusive_verified_hits": wf_excl_hits[:15],
    }
    json.dump(summary, open(SUMMARY_JSON, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print("\n================ STAGE 9 EQUAL-BUDGET BLINDED EXTERNAL RESULTS ================", flush=True)
    print(f"Blinded union: {len(queue)} unique unseen (P,D) | External records found: {len(with_recs)} | Dual-judge agree={agree_j*100:.1f}%, kappa={kappa_j:.3f}")
    print("\n--- Verified Hits per 10 Candidates Reviewed (N=30 Formulas x Top-10 = 300 slots/arm) ---")
    for arm in arms:
        r10 = arm_summary[arm]["top10"]
        r5 = arm_summary[arm]["top5"]
        bd = r10["breakdown"]
        print(
            f"  {arm:16s} | Top-10: {r10['hits_per_10_all']:.2f}/10 ({r10['hits_all_total']:3d}/300, Emp={r10['hits_empirical_total']:3d}, Orig={r10['hits_original_total']:3d}) "
            f"[Hum={bd['human_clinical']}, Ani={bd['animal_invivo']}, Reg={bd['trial_reg_only']} | Unres={bd['unresolved_no_external_record']}+{bd['unresolved_retrieved_not_qualifying']}] "
            f"| Top-5: {r5['hits_all_total']:2d}/150 ({r5['hits_per_10_all']:.2f}/10)"
        )
    print("\n--- Formula-Paired Differences (N=30, Hits@10) ---")
    for lbl, obj in paired_tests.items():
        t10 = obj["top10_all"]
        t10e = obj["top10_empirical"]
        t10o = obj["top10_original"]
        print(f"  {lbl:30s} | All: {t10['diff']:+.3f}/10 CI{t10['ci95']} (p={t10['wilcoxon_p']:.4g}, W/T/L={t10['wins_a']}/{t10['ties']}/{t10['wins_b']}) | Emp: {t10e['diff']:+.3f}(p={t10e['wilcoxon_p']:.4g}) | Orig: {t10o['diff']:+.3f}(p={t10o['wilcoxon_p']:.4g})")
    print("\n--- Exclusive Disagreement Yield (Top-10 A \\ B vs B \\ A) ---")
    for lbl, d in disagreement_tests.items():
        print(f"  {lbl:30s} | n={d['n_exclusive_each']:3d} each | All: {d['hits_all_a']:2d} ({d['rate_all_a_pct']:.1f}%) vs {d['hits_all_b']:2d} ({d['rate_all_b_pct']:.1f}%) Fisher p={d['fisher_p_all']:.4g} | Orig: {d['hits_orig_a']} vs {d['hits_orig_b']} (p={d['fisher_p_orig']:.4g})")


if __name__ == "__main__":
    main()
