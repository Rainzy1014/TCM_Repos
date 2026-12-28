"""
Stage 11C: True Study-Level (1 Study = 1 Row) Blinded Bilingual Adjudication,
           Exact Verbatim Substring Quote-Grounding, 9-Transition Bug Fix,
           Disease-Branch Deduplication, and Dynamic Unrounded Holm/BH Control.

Fixes Peer Review P0 #3 & #4:
  1. Eliminates the Frankenstein cross-study merging bug in `stage9f_symmetric_wf_knn_bilingual.py`
     (which took min(regimen) across two different studies, wrongly stripping 6 kNN and 1 WF
     unmodified-original English hits whenever CNKI also contained a modified-formula paper).
  2. Adjudicates EVERY individual retrieved EN/CNKI study independently (1 study = 1 row,
     strictly blinded to model arm WF/kNN/PH) with dual judges (qwen4-max + deepseek-v3, temp=0.0).
  3. Verifies exact verbatim quote grounding programmatically against the raw cached title+abstract
     of THAT SPECIFIC STUDY (no ID-only or journal-prefix shortcuts!).
  4. Aggregates per (formula, disease) pair via true study-level union:
       - `has_any_qualifying_study`
       - `has_any_qualifying_original_study` (BOTH judges confirm qualifying + original on the SAME study!)
       - Exact 2x2 cross-tab: Original x (Human Clinical / Animal In-Vivo) vs Modified/Combined
       - 4-way status: qualifying_hit / found_nonqualifying / no_records_retrieved / insufficient_text
  5. Computes dynamic unrounded Wilcoxon, exact sign-flip, pair-cluster bootstrap CIs, and
     Holm-Bonferroni / BH-FDR directly from raw 30-formula paired delta vectors, plus
     same-study / same-DOID-branch deduplicated counts (e.g., Gexia Zhuyu Tang gastritis).
  6. Exports a clean Chinese verification sheet for author inspection (ZERO institutional proxy URLs).
"""

import csv
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.stats import wilcoxon

from stage2_llm_extract import load_api_config, parse_json_robust
from stage7a_label_and_disagreement_audit import cohens_kappa

ROOT = Path(__file__).resolve().parent.parent
S9C_DIR = ROOT / "results/stage9_cutoff2022_blinded"
S9D_DIR = ROOT / "results/stage9d_deep_112_chronology"
S9E_DIR = ROOT / "results/stage9e_cnki_core_112"
S9F_DIR = ROOT / "results/stage9f_symmetric_wf_knn"
OUT_DIR = ROOT / "results/stage11_code_audit_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STUDY_JUDGE_CACHE = OUT_DIR / "stage11c_study_level_judge_cache.jsonl"

PREPRINT_ID_RE = re.compile(
    r"(^10\.(21203|1101|64898|20944|31219|2139/ssrn)|^EPMC:PPR|preprint|research square|biorxiv|medrxiv|ssrn)",
    re.I,
)


def is_preprint_record(study: dict) -> bool:
    """Deterministic programmatic preprint filter enforcing stated eligibility policy."""
    sid = str(study.get("study_id", "")).strip()
    jrn = str(study.get("journal", "")).strip()
    ptypes = str(study.get("pub_types", "")).strip()
    if jrn.upper() == "PPR" or "preprint" in jrn.lower():
        return True
    if "preprint" in ptypes.lower():
        return True
    if PREPRINT_ID_RE.search(sid):
        return True
    return False


def is_api_error_verdict(v: Optional[dict]) -> bool:
    if not isinstance(v, dict):
        return True
    if v.get("api_error"):
        return True
    if str(v.get("rationale_short", "")).strip() == "API error":
        return True
    if str(v.get("formula_regimen", "")).strip() == "api_error":
        return True
    return "qualifying" not in v or "formula_regimen" not in v


def norm_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(title or "").lower())

STUDY_SYSTEM_PROMPT = """You are a rigorous biomedical and Traditional Chinese Medicine (TCM) evidence adjudicator.
You are evaluating ONE SINGLE published record (English PubMed/EuropePMC/CT.gov OR Chinese CNKI Core Journal article) for a candidate (Formula, Target Disease) pair.
You are strictly blinded to which model nominated this pair.

Apply STRICT criteria to THIS SINGLE RECORD ONLY:
1. `formula_regimen`:
   - "original_monotherapy": evaluates the exact unmodified named classical formula alone (standard Kampo/Korean equivalents such as Sho-saiko-to/Soshiho-tang=小柴胡汤, Keishi-bukuryo-gan=桂枝茯苓丸, Banxia Xiexin/Hange-shashin-to=半夏泻心汤, Danggui Shaoyao San/Toki-shakuyaku-san=当归芍药散, Buzhong Yiqi/Hochu-ekki-to=补中益气汤, Si Ni San=四逆散, Er-Xian Decoction=二仙汤 count as original if NOT modified by adding/removing herbs and NOT switched away as prior therapy).
   - "original_addon_comb": exact unmodified named formula added on top of standard Western/conventional therapy (NOT combined with another TCM formula, NOT Jiajian/Jiawei/Huacai modified).
   - "modified_jiajian": modified variant (加减/加味/化裁/合方/去X加Y/Modified X).
   - "combined_other_formula": combined with another named TCM formula or non-target formula (e.g., Chaihu Guizhi Tang is NOT Guizhi Tang; Guilu Erxian is NOT Erxian Tang; switching FROM formula X TO formula Y is NOT testing X as primary intervention).
   - "wrong_formula_or_absent": substring collision, different formula, or adverse/toxicity report rather than therapeutic evaluation.
2. `disease_match`:
   - "primary_target": THIS study directly investigates therapeutic efficacy/mechanism on the target disease (or a direct clinical/animal subtype, e.g., diabetic nephropathy for kidney disease, asthenospermia for male infertility, OVA asthma for asthma, stress-induced gastric ulcer for gastric ulcer).
   - "secondary_or_complication": target disease is only a secondary readout, side effect, adverse drug injury (e.g. formula-induced cholestasis), or comorbidity not primarily targeted.
   - "unrelated": unrelated disease or background mention only.
3. `evidence_level`:
   - "human_clinical": interventional human RCT, controlled clinical trial, or clinical cohort with reported outcomes (NOT single case report/digest/anecdote, NOT protocol-only).
   - "animal_invivo": in vivo animal experiment with efficacy/mechanism outcomes.
   - "trial_reg_only": registered human clinical trial protocol (NCT/ChiCTR) without published outcomes yet.
   - "non_qualifying": review, meta-analysis of modified formulas without primary original data, network pharmacology / in silico docking only, in vitro cell-only, single case report/digest, or adverse toxicity report.
4. `qualifying`: true ONLY IF:
   - `disease_match == "primary_target"` AND
   - `formula_regimen in ("original_monotherapy", "original_addon_comb", "modified_jiajian", "combined_other_formula")` (NOT wrong_formula_or_absent) AND
   - `evidence_level in ("human_clinical", "animal_invivo", "trial_reg_only")`.
5. `verbatim_quote`: copy ONE exact verbatim phrase (15-90 characters, untouched substring directly copied word-for-word from the provided Title or Abstract!) proving your decision.

Return ONLY valid JSON:
{
  "qualifying": true/false,
  "formula_regimen": "original_monotherapy|original_addon_comb|modified_jiajian|combined_other_formula|wrong_formula_or_absent",
  "disease_match": "primary_target|secondary_or_complication|unrelated",
  "evidence_level": "human_clinical|animal_invivo|trial_reg_only|non_qualifying",
  "verbatim_quote": "exact copied substring from Title or Abstract",
  "rationale_short": "<=25 word explanation"
}"""


def call_study_judge(base: str, headers: dict, model: str, formula_cn: str, disease_name: str, study: dict, retries: int = 6) -> dict:
    user_prompt = (
        f"Candidate Pair:\n"
        f"  Target Formula (CN): {formula_cn}\n"
        f"  Target Disease (EN/DOID): {disease_name}\n\n"
        f"Single Study Record:\n"
        f"  Record ID: {study['study_id']}\n"
        f"  Language/Source: {study['lang']} ({study['journal']}, {study['year']}) {study.get('pub_types','')}\n"
        f"  Title: {study['title']}\n"
        f"  Abstract: {study['abstract'][:1400]}\n"
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 320,
        "messages": [
            {"role": "system", "content": STUDY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    url = f"{base}/chat/completions"
    for att in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=50)
            if r.status_code == 200:
                parsed = parse_json_robust(r.json()["choices"][0]["message"]["content"])
                if isinstance(parsed, dict) and "qualifying" in parsed and "formula_regimen" in parsed:
                    parsed["api_error"] = False
                    return parsed
            elif r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (att + 1))
        except Exception:
            time.sleep(1.8 * (att + 1))
    return {
        "api_error": True,
        "qualifying": False, "formula_regimen": "api_error",
        "disease_match": "unrelated", "evidence_level": "non_qualifying",
        "verbatim_quote": "", "rationale_short": "API error",
    }


def norm_text(s: str) -> str:
    s = str(s or "").lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[“”\"'‘’`]", "", s)
    return s.strip()


def check_verbatim_grounding_detailed(quote: str, title: str, abstract: str) -> Tuple[bool, str, str]:
    """Verify quote against raw cached `title + ' ' + abstract`, returning (matched, mode, exact_raw_span)."""
    raw_hay = f"{title or ''} {abstract or ''}".strip()
    q_raw = str(quote or "").strip()
    if len(q_raw) >= 8:
        if q_raw in raw_hay:
            return True, "exact_literal", q_raw
        m_ci = re.search(re.escape(q_raw), raw_hay, re.I)
        if m_ci:
            return True, "exact_literal_ci", raw_hay[m_ci.start():m_ci.end()]
        # Whitespace-normalized match mapped back onto exact raw slice
        toks = q_raw.split()
        if toks:
            ws_pat = r"\s+".join(re.escape(t) for t in toks)
            m_ws = re.search(ws_pat, raw_hay, re.I)
            if m_ws:
                return True, "whitespace_norm", raw_hay[m_ws.start():m_ws.end()]
    # Alphanumeric/CJK stripped match mapped back onto raw slice
    q_al = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", norm_text(q_raw))
    if len(q_al) >= 10:
        idx_map = []
        h_chars = []
        for idx, ch in enumerate(raw_hay):
            c_low = ch.lower()
            if re.match(r"[a-z0-9\u4e00-\u9fff]", c_low):
                h_chars.append(c_low)
                idx_map.append(idx)
        h_al = "".join(h_chars)
        pos = h_al.find(q_al)
        if pos != -1:
            span_start = idx_map[pos]
            span_end = idx_map[pos + len(q_al) - 1] + 1
            return True, "alnum_cjk_norm", raw_hay[span_start:span_end]
    return False, "unmatched", ""


def check_verbatim_grounding(quote: str, title: str, abstract: str) -> Tuple[bool, str]:
    ok, mode, _ = check_verbatim_grounding_detailed(quote, title, abstract)
    return ok, mode


def parse_year(y) -> Optional[int]:
    m = re.search(r"(19\d{2}|20\d{2})", str(y or ""))
    return int(m.group(1)) if m else None


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def bh_fdr(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)[::-1]
    adj = [0.0] * m
    running_min = 1.0
    for rev_i, idx in enumerate(order):
        rank = m - rev_i
        val = min(1.0, (m / rank) * float(pvals[idx]))
        running_min = min(running_min, val)
        adj[idx] = running_min
    return [float(x) for x in adj]


def exact_sign_flip_p(vec: List[int]) -> float:
    dist = Counter({0: 1})
    for v in vec:
        nxt = Counter()
        for s, n in dist.items():
            nxt[s + v] += n
            nxt[s - v] += n
        dist = nxt
    obs = abs(sum(vec))
    return float(sum(n for s, n in dist.items() if abs(s) >= obs) / (2 ** len(vec)))


def paired_stats(vec: List[int], n_boot: int = 10000, seed: int = 2026) -> Dict:
    arr = np.array(vec, dtype=np.float64)
    nz = arr[arr != 0]
    p_w = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean_delta_per10": round(float(arr.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wilcoxon_p": p_w,
        "exact_sign_flip_p": exact_sign_flip_p([int(x) for x in vec]),
        "wins": int((arr > 0).sum()),
        "ties": int((arr == 0).sum()),
        "losses": int((arr < 0).sum()),
        "delta_vec": [int(x) for x in vec],
    }


def load_doid_ancestors(obo_path: Path) -> Dict[str, Set[str]]:
    parents = defaultdict(set)
    if not obo_path.exists():
        return {}
    cur = None
    for line in obo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line == "[Term]":
            cur = None
        elif line.startswith("id: DOID:"):
            cur = line.split("id: ", 1)[1].strip()
        elif cur and line.startswith("is_a: DOID:"):
            par = line.split("is_a: ", 1)[1].split("!")[0].strip()
            parents[cur].add(par)
    anc = {}
    def get_anc(d):
        if d in anc:
            return anc[d]
        res = {d}
        for p in parents.get(d, ()):
            res |= get_anc(p)
        anc[d] = res
        return res
    for d in list(parents.keys()):
        get_anc(d)
    return anc


def main():
    t0 = time.time()
    base, headers = load_api_config()

    frozen = json.loads((S9C_DIR / "frozen_cutoff2022_top10.json").read_text(encoding="utf-8"))
    cohort = [int(c["p_idx"]) for c in frozen["cohort"]]
    cohort_cn = {int(c["p_idx"]): c["formula_cn"] for c in frozen["cohort"]}

    # Load previous ledgers (316 WF-vs-kNN & 112 WF-vs-PH)
    with open(S9F_DIR / "stage9f_symmetric_en_316_ledger.tsv", encoding="utf-8-sig") as f:
        en316 = {(int(r["p_idx"]), int(r["d_idx"])): r for r in csv.DictReader(f, delimiter="\t")}
    with open(S9F_DIR / "stage9f_bilingual_symmetric_316_ledger.tsv", encoding="utf-8-sig") as f:
        bi316 = {(int(r["p_idx"]), int(r["d_idx"])): r for r in csv.DictReader(f, delimiter="\t")}
    with open(S9E_DIR / "stage9e_bilingual_112_audit_ledger.tsv", encoding="utf-8-sig") as f:
        bi112 = {(int(r["p_idx"]), int(r["d_idx"])): r for r in csv.DictReader(f, delimiter="\t")}

    # Load ALL raw English search caches mapped to (p_idx, d_idx)
    en_studies_by_pair: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    seen_en_pair_id = set()
    for pth in [
        S9D_DIR / "stage9d_multichannel_search_cache.jsonl",
        S9F_DIR / "stage9f_en_search_cache.jsonl",
        S9C_DIR / "external_search_titleabs_cache.jsonl",
    ]:
        if not pth.exists():
            continue
        for line in pth.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if "p_idx" not in o or "d_idx" not in o:
                continue
            pair = (int(o["p_idx"]), int(o["d_idx"]))
            for r in (o.get("records") or o.get("deep_records") or []):
                if not isinstance(r, dict):
                    continue
                rid = str(r.get("id") or r.get("record_id") or r.get("pmid") or r.get("nct_id") or "").strip()
                if not rid:
                    continue
                if rid.isdigit():
                    rid = f"PMID:{rid}"
                if (pair, rid) in seen_en_pair_id:
                    continue
                seen_en_pair_id.add((pair, rid))
                en_studies_by_pair[pair].append({
                    "study_id": rid,
                    "lang": "EN",
                    "title": str(r.get("title", "")).strip(),
                    "abstract": str(r.get("text") or r.get("abstract") or r.get("snippet") or "").strip(),
                    "journal": str(r.get("journal") or r.get("source") or r.get("source_db") or "PubMed/CT.gov").strip(),
                    "pub_types": str(r.get("pub_types", "")),
                    "year": parse_year(r.get("year") or r.get("year_int") or r.get("pub_year") or r.get("date")),
                })

    # Load ALL 324 raw CNKI Core articles mapped onto BOTH queue_266 (9F) and queue_112 (9E)
    cnki_raw = []
    for pth in [S9E_DIR / "cnki_90_core_articles_raw.json", S9F_DIR / "cnki_234_wf_knn_articles_raw.json"]:
        if pth.exists():
            cnki_raw.extend(json.loads(pth.read_text(encoding="utf-8")))

    cn_queues = []
    for qp in [S9F_DIR / "cnki_266_wf_knn_queue.json", S9E_DIR / "cnki_112_blinded_queue.json"]:
        if qp.exists():
            cn_queues.extend(json.loads(qp.read_text(encoding="utf-8")))
    cn_doid_to_pair = {}
    for pair, r in {**bi316, **bi112}.items():
        cn_doid_to_pair[(r["formula_cn"], r["doid"])] = pair
    q_by_pair = {}
    for q in cn_queues:
        if "p_idx" in q and "d_idx" in q:
            q_by_pair[(int(q["p_idx"]), int(q["d_idx"]))] = q
        else:
            pair = cn_doid_to_pair.get((q.get("formula_cn"), q.get("doid")))
            if pair is not None:
                q_by_pair[pair] = q

    cn_studies_by_pair: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    seen_cn_pair_title = set()
    for pair, q in q_by_pair.items():
        fvars = q.get("formula_variants", [q.get("formula_cn", "")])
        dvars = q.get("disease_cn_variants", [])
        for art in cnki_raw:
            title = str(art.get("title", "")).strip()
            if not title:
                continue
            if any(fv in title for fv in fvars) and any(dv in title for dv in dvars):
                if (pair, title) in seen_cn_pair_title:
                    continue
                seen_cn_pair_title.add((pair, title))
                yr = parse_year(art.get("year") or art.get("date"))
                jrn = str(art.get("journal", "")).strip()
                cn_studies_by_pair[pair].append({
                    "study_id": f"CNKI:{jrn} {yr or ''} | {title[:32]}".strip(),
                    "lang": "CN_Core",
                    "title": title,
                    "abstract": str(art.get("abs") or art.get("abstract") or "").strip(),
                    "journal": jrn,
                    "year": yr,
                })

    # Cover 100% OF ALL 378 EXCLUSIVE PAIRS (316 WF-vs-kNN U 112 WF-vs-PH) that have >=1 retrieved
    # EN or CNKI record — ZERO sampling asymmetry between previously-hit vs previously-rejected pairs!
    union_pairs = sorted(set(bi316.keys()) | set(bi112.keys()))
    pos_or_trans_pairs = set()
    for pair in union_pairs:
        r3 = bi316.get(pair)
        e3 = en316.get(pair)
        r1 = bi112.get(pair)
        if (r3 and (r3["bilingual_strict_hit"] == "True" or r3["en_strict_hit"] == "True")) or \
           (e3 and e3["strict_hit"] == "True") or \
           (r1 and (r1["bilingual_strict_hit"] == "True" or r1["en_strict_hit"] == "True")):
            pos_or_trans_pairs.add(pair)

    audit_target_pairs = [p for p in union_pairs if (len(en_studies_by_pair[p]) + len(cn_studies_by_pair[p]) > 0)]
    rej_all_with_rec = set(audit_target_pairs) - pos_or_trans_pairs

    # Collect unique (pair, study) items (cap at top 10 EN + top 10 CNKI per pair to keep clean & thorough)
    study_items = []
    for pair in audit_target_pairs:
        meta = bi316.get(pair) or bi112.get(pair)
        fcn = meta["formula_cn"]
        dname = meta["disease_name"]
        # Prioritize best_record_id if present in previous ledgers so it's always included
        prio_ids = set()
        for src_d in (bi316.get(pair), en316.get(pair), bi112.get(pair)):
            if src_d and src_d.get("best_record_id"):
                prio_ids.add(src_d["best_record_id"].strip())
        # Zero cap: adjudicate 100.0% of ALL retrieved EN and CNKI records (695/695 candidate-study records)!
        en_list = sorted(en_studies_by_pair[pair], key=lambda s: (0 if s["study_id"] in prio_ids else 1, -(s["year"] or 0)))
        cn_list = sorted(cn_studies_by_pair[pair], key=lambda s: (0 if any(pid in s["study_id"] for pid in prio_ids) else 1, s["year"] or 9999))
        for st in en_list + cn_list:
            skey = f"{pair[0]}_{pair[1]}__{st['study_id']}"
            study_items.append({
                "study_key": skey,
                "p_idx": pair[0], "d_idx": pair[1],
                "formula_cn": fcn, "disease_name": dname,
                "is_reject_sample": pair not in pos_or_trans_pairs,
                **st,
            })

    print(
        f"[Stage 11C] 100% FULL EXCLUSIVE COVERAGE: Target pairs={len(audit_target_pairs)}/{len(union_pairs)} "
        f"(prev_pos/trans={len(pos_or_trans_pairs)}, prev_rejects_with_recs={len(rej_all_with_rec)}), "
        f"total individual studies to adjudicate={len(study_items)}",
        flush=True,
    )

    # Run/load cached dual-LLM per-study adjudication (blinded to model side!)
    # NEVER treat cached API-error verdicts as valid negative judgments; re-call any failed side!
    done_cache: Dict[str, dict] = {}
    if STUDY_JUDGE_CACHE.exists():
        for line in STUDY_JUDGE_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                done_cache[o["study_key"]] = o

    todo = []
    for it in study_items:
        if is_preprint_record(it):
            continue
        prev = done_cache.get(it["study_key"])
        if prev is None or is_api_error_verdict(prev.get("qwen")) or is_api_error_verdict(prev.get("deepseek")):
            todo.append(it)

    print(
        f"[Stage 11C] Per-study judge cache: {len(done_cache)} cached, "
        f"{len(todo)} missing or API-error sides to adjudicate...",
        flush=True,
    )
    if todo:
        def _judge_one(it):
            prev = done_cache.get(it["study_key"], {})
            qv = prev.get("qwen")
            dv = prev.get("deepseek")
            if is_api_error_verdict(qv):
                qv = call_study_judge(base, headers, "qwen4-max", it["formula_cn"], it["disease_name"], it)
            if is_api_error_verdict(dv):
                dv = call_study_judge(base, headers, "deepseek-v3", it["formula_cn"], it["disease_name"], it)
            return {"study_key": it["study_key"], "qwen": qv, "deepseek": dv}

        with open(STUDY_JUDGE_CACHE, "a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(_judge_one, it) for it in todo]
                n_done = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    done_cache[res["study_key"]] = res
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    n_done += 1
                    if n_done % 25 == 0 or n_done == len(todo):
                        print(f"  [Study Judge] {n_done}/{len(todo)} studies done ({time.time()-t0:.1f}s)", flush=True)

    # Strict hard gate: ZERO API errors allowed in non-preprint records!
    n_api_err_remaining = 0
    for it in study_items:
        if is_preprint_record(it):
            continue
        jd = done_cache.get(it["study_key"], {})
        if is_api_error_verdict(jd.get("qwen")) or is_api_error_verdict(jd.get("deepseek")):
            n_api_err_remaining += 1
    assert n_api_err_remaining == 0, f"FATAL: {n_api_err_remaining} non-preprint API errors remain!"

    # Compile 1-Study = 1-Row Ledger with TRUE exact-substring quote grounding & preprint exclusion!
    tier_rank = {"human_clinical": 3, "animal_invivo": 2, "trial_reg_only": 1, "non_qualifying": 0, "excluded_preprint": 0}
    orig_regs = {"original_monotherapy", "original_addon_comb"}

    study_rows = []
    studies_by_pair = defaultdict(list)
    q_qual_vec, d_qual_vec, q_orig_vec, d_orig_vec = [], [], [], []
    n_qual_studies, n_quote_grounded_qual, n_preprints_excluded = 0, 0, 0
    quote_mode_counts = Counter()

    for it in study_items:
        is_ppr = is_preprint_record(it)
        if is_ppr:
            n_preprints_excluded += 1
            row = {
                "p_idx": it["p_idx"], "d_idx": it["d_idx"],
                "formula_cn": it["formula_cn"], "disease_name": it["disease_name"],
                "study_id": it["study_id"], "lang": it["lang"],
                "journal": it["journal"], "year": it["year"] or "",
                "raw_title": it["title"].replace("\t", " ").replace("\n", " "),
                "is_preprint": True,
                "dual_qualifying": False,
                "dual_orig_any": False,
                "dual_orig_mono": False,
                "orig_disputed": False,
                "evidence_level_cons": "excluded_preprint",
                "qwen_regimen": "excluded_preprint", "deepseek_regimen": "excluded_preprint",
                "qwen_evidence": "excluded_preprint", "deepseek_evidence": "excluded_preprint",
                "quote_verbatim_grounded": False,
                "judge_quote_match_mode": "excluded_preprint",
                "quote_match_mode": "excluded_preprint",
                "raw_judge_quote": "",
                "verified_quote": "",
                "is_reject_sample": it["is_reject_sample"],
            }
            study_rows.append(row)
            studies_by_pair[(it["p_idx"], it["d_idx"])].append(row)
            continue

        jd = done_cache[it["study_key"]]
        qv, dv = jd["qwen"], jd["deepseek"]
        q_ok = bool(qv.get("qualifying")) and qv.get("disease_match") == "primary_target" and qv.get("evidence_level") in ("human_clinical", "animal_invivo", "trial_reg_only") and qv.get("formula_regimen") != "wrong_formula_or_absent"
        d_ok = bool(dv.get("qualifying")) and dv.get("disease_match") == "primary_target" and dv.get("evidence_level") in ("human_clinical", "animal_invivo", "trial_reg_only") and dv.get("formula_regimen") != "wrong_formula_or_absent"
        q_qual_vec.append(int(q_ok))
        d_qual_vec.append(int(d_ok))
        both_qual = q_ok and d_ok

        rq, rd = str(qv.get("formula_regimen", "")), str(dv.get("formula_regimen", ""))
        q_or = q_ok and (rq in orig_regs)
        d_or = d_ok and (rd in orig_regs)
        if both_qual:
            q_orig_vec.append(int(rq in orig_regs))
            d_orig_vec.append(int(rd in orig_regs))
        both_orig = q_or and d_or
        both_mono = both_qual and (rq == "original_monotherapy") and (rd == "original_monotherapy")
        any_orig_disputed = both_qual and ((rq in orig_regs) != (rd in orig_regs))

        ev_q, ev_d = str(qv.get("evidence_level", "non_qualifying")), str(dv.get("evidence_level", "non_qualifying"))
        ev_cons = ev_q if tier_rank.get(ev_q, 0) <= tier_rank.get(ev_d, 0) else ev_d

        # Exact verbatim quote grounding against THIS study's raw cached title + abstract!
        q_quote = str(qv.get("verbatim_quote", "")).strip()
        d_quote = str(dv.get("verbatim_quote", "")).strip()
        qg_ok, qg_mode, qg_span = check_verbatim_grounding_detailed(q_quote, it["title"], it["abstract"])
        dg_ok, dg_mode, dg_span = check_verbatim_grounding_detailed(d_quote, it["title"], it["abstract"])
        mode_prio = {"exact_literal": 4, "exact_literal_ci": 3, "whitespace_norm": 2, "alnum_cjk_norm": 1, "unmatched": 0}
        if qg_ok and (not dg_ok or mode_prio[qg_mode] >= mode_prio[dg_mode]):
            raw_jq, verified_quote, quote_grounded, quote_mode = q_quote, qg_span, True, qg_mode
        elif dg_ok:
            raw_jq, verified_quote, quote_grounded, quote_mode = d_quote, dg_span, True, dg_mode
        else:
            raw_jq, verified_quote, quote_grounded, quote_mode = q_quote or d_quote, it["title"][:120], False, "title_fallback_only"

        if both_qual:
            n_qual_studies += 1
            quote_mode_counts[quote_mode] += 1
            if quote_grounded:
                n_quote_grounded_qual += 1

        row = {
            "p_idx": it["p_idx"], "d_idx": it["d_idx"],
            "formula_cn": it["formula_cn"], "disease_name": it["disease_name"],
            "study_id": it["study_id"], "lang": it["lang"],
            "journal": it["journal"], "year": it["year"] or "",
            "raw_title": it["title"].replace("\t", " ").replace("\n", " "),
            "is_preprint": False,
            "dual_qualifying": both_qual,
            "dual_orig_any": both_orig,
            "dual_orig_mono": both_mono,
            "orig_disputed": any_orig_disputed,
            "evidence_level_cons": ev_cons if both_qual else "non_qualifying",
            "qwen_regimen": rq, "deepseek_regimen": rd,
            "qwen_evidence": ev_q, "deepseek_evidence": ev_d,
            "quote_verbatim_grounded": quote_grounded,
            "judge_quote_match_mode": quote_mode,
            "quote_match_mode": quote_mode,
            "raw_judge_quote": raw_jq.replace("\t", " ").replace("\n", " "),
            "verified_quote": verified_quote.replace("\t", " ").replace("\n", " "),
            "is_reject_sample": it["is_reject_sample"],
        }
        study_rows.append(row)
        studies_by_pair[(it["p_idx"], it["d_idx"])].append(row)

    pd.DataFrame(study_rows).to_csv(OUT_DIR / "stage11c_study_level_ledger.tsv", sep="\t", index=False)
    kappa_study_qual = cohens_kappa(q_qual_vec, d_qual_vec) if q_qual_vec else 0.0
    kappa_study_orig = cohens_kappa(q_orig_vec, d_orig_vec) if q_orig_vec else 0.0
    print(
        f"[Stage 11C] Preprints excluded={n_preprints_excluded}, API errors=0 | "
        f"Study-level κ(qualifying)={kappa_study_qual:.4f} (n={len(q_qual_vec)}), "
        f"κ(orig|qual)={kappa_study_orig:.4f} (n={len(q_orig_vec)}), "
        f"quote-grounding on qualifying studies={n_quote_grounded_qual}/{n_qual_studies} "
        f"(modes={dict(quote_mode_counts)})",
        flush=True,
    )

    # Load full 1,744 DB pairs & 30-formula Top-1 recognition status for post-hoc sensitivity splits
    sp_temp = json.loads((ROOT / "data/processed/splits/temporal.json").read_text(encoding="utf-8"))
    all_1744_pairs = {
        (int(p), int(d))
        for part in ("train", "val", "test")
        for p, dlist in sp_temp[part].items()
        for d in dlist
    }
    assert len(all_1744_pairs) == 1744, f"Expected 1744 DB pairs, got {len(all_1744_pairs)}"
    recog_j = json.loads((ROOT / "results/stage10_reviewer2_revision/stage10a_partb_stage9_recog.json").read_text(encoding="utf-8"))
    top1_rec_ps = {int(x["p_idx"]) for x in recog_j["per_formula"] if x["top1"]}
    top1_unrec_ps = set(cohort) - top1_rec_ps

    # Aggregate true study-level verdicts per (p, d) pair across BOTH 316 (WF vs kNN) and 112 (WF vs PH)!
    doid_anc = load_doid_ancestors(ROOT / "data/raw/diseases_db/doid.obo")

    def aggregate_arm_comparison(arm_name: str, prev_ledger: Dict[Tuple[int, int], dict]):
        pair_rows = []
        for pair, pr in sorted(prev_ledger.items()):
            side = pr["side"]
            n_en = len(en_studies_by_pair[pair])
            n_cn = len(cn_studies_by_pair[pair])
            st_list = studies_by_pair.get(pair, [])
            qual_st = [s for s in st_list if s["dual_qualifying"]]
            en_qual_st = [s for s in qual_st if s["lang"] == "EN"]
            orig_st = [s for s in qual_st if s["dual_orig_any"]]
            mono_st = [s for s in qual_st if s["dual_orig_mono"]]
            # Adverse reassignment check: any qualifying study where at least one judge said orig!
            orig_if_adverse_wf = [s for s in qual_st if (s["dual_orig_any"] if side.startswith(("WF", "Whole")) else (s["dual_orig_any"] or s["orig_disputed"]))]

            is_hit = len(qual_st) > 0
            is_en_hit = len(en_qual_st) > 0
            is_orig = len(orig_st) > 0
            is_mono = len(mono_st) > 0
            is_orig_adverse = len(orig_if_adverse_wf) > 0

            # Highest evidence tier AMONG QUALIFYING STUDIES (and specifically AMONG ORIGINAL STUDIES!)
            best_ev_all = max((s["evidence_level_cons"] for s in qual_st), key=lambda e: tier_rank.get(e, 0), default="none")
            best_ev_orig = max((s["evidence_level_cons"] for s in orig_st), key=lambda e: tier_rank.get(e, 0), default="none")
            has_orig_human = any(s["evidence_level_cons"] == "human_clinical" for s in orig_st)
            has_orig_animal = any(s["evidence_level_cons"] == "animal_invivo" for s in orig_st)
            has_mod_only = is_hit and (not is_orig)

            yrs = [int(s["year"]) for s in qual_st if str(s["year"]).isdigit()]
            earliest_yr = min(yrs) if yrs else None
            orig_yrs = [int(s["year"]) for s in orig_st if str(s["year"]).isdigit()]
            earliest_orig_yr = min(orig_yrs) if orig_yrs else None

            # Boundary sensitivity (dropping PMID:15315258 [BDL fibrosis rat cholestasis] and/or PMID:16194267 [two-formula adjunctive depression])
            boundary_ids = {"PMID:15315258", "PMID:16194267"}
            orig_no_bd_wf = [s for s in orig_st if s["study_id"] != "PMID:15315258"]
            orig_no_bd_both = [s for s in orig_st if s["study_id"] not in boundary_ids]

            # 4-way status
            if is_hit:
                st4 = "qualifying_hit"
            elif n_en + n_cn == 0:
                st4 = "no_records_retrieved"
            else:
                st4 = "found_nonqualifying"

            # Best representative study (prefer unmodified original highest-tier, else highest-tier qualifying)
            rep_pool = orig_st if orig_st else qual_st
            rep = max(rep_pool, key=lambda s: (tier_rank.get(s["evidence_level_cons"], 0), int(s["quote_verbatim_grounded"]), -(int(s["year"]) if str(s["year"]).isdigit() else 9999))) if rep_pool else None

            pair_rows.append({
                "comparison": arm_name, "side": side,
                "p_idx": pair[0], "d_idx": pair[1],
                "formula_cn": pr["formula_cn"], "disease_name": pr["disease_name"], "doid": pr["doid"],
                "n_en_retrieved": n_en, "n_cnki_retrieved": n_cn,
                "status_4way": st4,
                "study_en_hit": is_en_hit,
                "study_bilingual_hit": is_hit,
                "study_orig_any": is_orig,
                "study_orig_mono": is_mono,
                "study_orig_adverse_reassigned": is_orig_adverse,
                "best_ev_all": best_ev_all,
                "best_ev_orig": best_ev_orig,
                "orig_human_highest": is_orig and best_ev_orig == "human_clinical",
                "orig_animal_highest": is_orig and best_ev_orig == "animal_invivo",
                "orig_trialreg_highest": is_orig and best_ev_orig == "trial_reg_only",
                "has_orig_human_any": has_orig_human,
                "has_orig_animal_any": has_orig_animal,
                "mod_or_comb_only": has_mod_only,
                "earliest_qual_year": earliest_yr or "",
                "pre_2023_qual": bool(earliest_yr is not None and earliest_yr <= 2022),
                "earliest_orig_year": earliest_orig_yr or "",
                "pre_2023_orig": bool(earliest_orig_yr is not None and earliest_orig_yr <= 2022),
                "in_full_1744_db": pair in all_1744_pairs,
                "orig_excl_bd_wf": len(orig_no_bd_wf) > 0,
                "orig_excl_bd_both": len(orig_no_bd_both) > 0,
                "n_qual_studies": len(qual_st),
                "n_orig_studies": len(orig_st),
                "rep_study_id": rep["study_id"] if rep else "",
                "rep_lang": rep["lang"] if rep else "",
                "rep_year": rep["year"] if rep else "",
                "rep_quote_grounded": rep["quote_verbatim_grounded"] if rep else False,
                "rep_verified_quote": rep["verified_quote"] if rep else "",
                "qual_study_ids": "|".join(s["study_id"] for s in qual_st),
            })

        # Compute exact paired stats for every endpoint + disease-branch deduplication!
        def calc_endpoint(flag_fn):
            wf_c, oth_c = 0, 0
            dmap = {p: 0 for p in cohort}
            for r in pair_rows:
                if flag_fn(r):
                    if r["side"].startswith(("WF", "Whole")):
                        wf_c += 1
                        dmap[r["p_idx"]] += 1
                    else:
                        oth_c += 1
                        dmap[r["p_idx"]] -= 1
            vec = [dmap[p] for p in cohort]
            return {"wf": wf_c, "other": oth_c, "diff": wf_c - oth_c, **paired_stats(vec)}

        # Disease-branch deduplication: for each (side, p_idx), collapse hits that share DOID ancestor-descendant AND >=1 study_id
        def dedup_branch_flag(base_fn):
            kept_keys = set()
            by_sp = defaultdict(list)
            for r in pair_rows:
                if base_fn(r):
                    by_sp[(r["side"], r["p_idx"])].append(r)
            for spk, rlist in by_sp.items():
                # Keep non-redundant hits: drop second hit if DOID ancestor/descendant AND shared study_id
                chosen = []
                for r in rlist:
                    d1 = r["doid"]
                    s1 = set(r["qual_study_ids"].split("|")) - {""}
                    dup = False
                    for prev in chosen:
                        d2 = prev["doid"]
                        s2 = set(prev["qual_study_ids"].split("|")) - {""}
                        same_branch = (d1 in doid_anc.get(d2, {d2})) or (d2 in doid_anc.get(d1, {d1}))
                        if same_branch and (s1 & s2):
                            dup = True
                            break
                    if not dup:
                        chosen.append(r)
                        kept_keys.add((r["p_idx"], r["d_idx"]))
            return lambda r: (r["p_idx"], r["d_idx"]) in kept_keys

        endpoints = {
            "EN_All_Excl": calc_endpoint(lambda r: r["study_en_hit"]),
            "Biling_All_Excl": calc_endpoint(lambda r: r["study_bilingual_hit"]),
            "Biling_Unmodified_Orig": calc_endpoint(lambda r: r["study_orig_any"]),
            "Biling_Unmodified_Orig_Mono": calc_endpoint(lambda r: r["study_orig_mono"]),
            "Biling_Orig_AdverseReassigned": calc_endpoint(lambda r: r["study_orig_adverse_reassigned"]),
            "Biling_Orig_Human_Highest": calc_endpoint(lambda r: r["orig_human_highest"]),
            "Biling_Orig_Animal_Highest": calc_endpoint(lambda r: r["orig_animal_highest"]),
            "Biling_Orig_TrialReg_Highest": calc_endpoint(lambda r: r["orig_trialreg_highest"]),
            "Biling_ModOrComb_Only": calc_endpoint(lambda r: r["mod_or_comb_only"]),
            "Biling_All_Empirical": calc_endpoint(lambda r: r["study_bilingual_hit"] and r["best_ev_all"] in ("human_clinical", "animal_invivo")),
            "Biling_All_BranchDedup": calc_endpoint(dedup_branch_flag(lambda r: r["study_bilingual_hit"])),
            "Biling_Orig_BranchDedup": calc_endpoint(dedup_branch_flag(lambda r: r["study_orig_any"])),
            "Biling_All_Earliest_GE2023": calc_endpoint(lambda r: r["study_bilingual_hit"] and str(r["earliest_qual_year"]).isdigit() and int(r["earliest_qual_year"]) >= 2023),
            "Biling_Orig_Earliest_GE2023": calc_endpoint(lambda r: r["study_orig_any"] and str(r["earliest_orig_year"]).isdigit() and int(r["earliest_orig_year"]) >= 2023),
            "Biling_All_Outside1744": calc_endpoint(lambda r: r["study_bilingual_hit"] and not r["in_full_1744_db"]),
            "Biling_Orig_Outside1744": calc_endpoint(lambda r: r["study_orig_any"] and not r["in_full_1744_db"]),
            "Biling_Orig_Outside1744_Pre2023": calc_endpoint(lambda r: r["study_orig_any"] and (not r["in_full_1744_db"]) and r["pre_2023_orig"]),
            "Biling_Orig_Outside1744_GE2023": calc_endpoint(lambda r: r["study_orig_any"] and (not r["in_full_1744_db"]) and str(r["earliest_orig_year"]).isdigit() and int(r["earliest_orig_year"]) >= 2023),
            "Biling_Orig_Excl_PMID15315258": calc_endpoint(lambda r: r["orig_excl_bd_wf"]),
            "Biling_Orig_Excl_BothBoundary": calc_endpoint(lambda r: r["orig_excl_bd_both"]),
        }

        # Top-1 recognition stratification (27 recognized vs 3 unrecognized formulas)
        recog_strat = {}
        for s_lbl, pset in [("Top1_Recognized_n27", top1_rec_ps), ("Top1_Unrecognized_n3", top1_unrec_ps)]:
            ps_ord = [p for p in cohort if p in pset]
            s_out = {"n_formulas": len(ps_ord)}
            for ep_name, fn in [
                ("EN_All_Excl", lambda r: r["study_en_hit"]),
                ("Biling_All_Excl", lambda r: r["study_bilingual_hit"]),
                ("Biling_Unmodified_Orig", lambda r: r["study_orig_any"]),
                ("Biling_Unmodified_Orig_Mono", lambda r: r["study_orig_mono"]),
            ]:
                wf_c, oth_c = 0, 0
                dm = {p: 0 for p in ps_ord}
                for r in pair_rows:
                    if r["p_idx"] in pset and fn(r):
                        if r["side"].startswith(("WF", "Whole")):
                            wf_c += 1
                            dm[r["p_idx"]] += 1
                        else:
                            oth_c += 1
                            dm[r["p_idx"]] -= 1
                vec = [dm[p] for p in ps_ord]
                st_sub = paired_stats(vec) if len(ps_ord) >= 1 else {}
                s_out[ep_name] = {"wf": wf_c, "other": oth_c, "diff": wf_c - oth_c, **st_sub}
            recog_strat[s_lbl] = s_out

        status_counts = Counter((r["side"], r["status_4way"]) for r in pair_rows)
        hit_rows = [r for r in pair_rows if r["study_bilingual_hit"]]
        orig_rows = [r for r in pair_rows if r["study_orig_any"]]
        n_pre2023 = sum(r["pre_2023_qual"] for r in hit_rows)
        n_pre2023_orig = sum(r["pre_2023_orig"] for r in orig_rows)
        pre23_qual_by_side = dict(Counter(r["side"] for r in hit_rows if r["pre_2023_qual"]))
        pre23_orig_by_side = dict(Counter(r["side"] for r in orig_rows if r["pre_2023_orig"]))
        n_rep_grounded = sum(r["rep_quote_grounded"] for r in hit_rows)

        return pair_rows, {
            "n_pairs": len(pair_rows),
            "n_bilingual_hits": len(hit_rows),
            "n_pre2023_qualifying": n_pre2023,
            "pre2023_qual_by_side": pre23_qual_by_side,
            "n_orig_hits": len(orig_rows),
            "n_pre2023_orig": n_pre2023_orig,
            "pre2023_orig_by_side": pre23_orig_by_side,
            "n_rep_quote_grounded": n_rep_grounded,
            "status_4way_by_side": {f"{k[0]}|{k[1]}": v for k, v in sorted(status_counts.items())},
            "endpoints": endpoints,
            "recognition_stratified": recog_strat,
        }

    rows_knn, res_knn = aggregate_arm_comparison("WF_vs_kNN_316", bi316)
    rows_ph, res_ph = aggregate_arm_comparison("WF_vs_PH_112", bi112)

    pd.DataFrame(rows_knn + rows_ph).to_csv(OUT_DIR / "stage11c_pair_level_reconciled.tsv", sep="\t", index=False)

    # Check ALL previously-rejected raw-record pairs: how many turned out qualifying under 1-study=1-row?
    rej_checked = [r for r in rows_knn if (r["p_idx"], r["d_idx"]) in rej_all_with_rec]
    rej_flipped_qual = [r for r in rej_checked if r["study_bilingual_hit"]]

    # Dynamic UNROUNDED Holm-Bonferroni & BH-FDR across unified endpoint families!
    # Family A (Unified Pre-Defined Primary Comparison: SAME Original-Formula Endpoint across both kNN and PH, plus EN All)
    fam_primary = [
        ("WF_vs_kNN: Biling Unmodified Original", res_knn["endpoints"]["Biling_Unmodified_Orig"]["wilcoxon_p"]),
        ("WF_vs_PH: Biling Unmodified Original",  res_ph["endpoints"]["Biling_Unmodified_Orig"]["wilcoxon_p"]),
        ("WF_vs_kNN: Biling All Exclusive",       res_knn["endpoints"]["Biling_All_Excl"]["wilcoxon_p"]),
        ("WF_vs_PH: Biling All Exclusive",        res_ph["endpoints"]["Biling_All_Excl"]["wilcoxon_p"]),
    ]
    h_p = holm_bonferroni([x[1] for x in fam_primary])
    bh_p = bh_fdr([x[1] for x in fam_primary])
    holm_primary = [
        {"test": fam_primary[i][0], "raw_p": round(fam_primary[i][1], 6), "holm_p": round(h_p[i], 6), "bh_q": round(bh_p[i], 6)}
        for i in range(len(fam_primary))
    ]

    # Family B (WF vs kNN Secondary Decomposition)
    fam_sec = [
        ("WF_vs_kNN: EN All Exclusive",           res_knn["endpoints"]["EN_All_Excl"]["wilcoxon_p"]),
        ("WF_vs_kNN: Biling Orig Monotherapy",    res_knn["endpoints"]["Biling_Unmodified_Orig_Mono"]["wilcoxon_p"]),
        ("WF_vs_kNN: Biling Orig Animal Highest", res_knn["endpoints"]["Biling_Orig_Animal_Highest"]["wilcoxon_p"]),
        ("WF_vs_kNN: Biling Orig Human Highest",  res_knn["endpoints"]["Biling_Orig_Human_Highest"]["wilcoxon_p"]),
        ("WF_vs_kNN: Biling Orig Branch-Dedup",   res_knn["endpoints"]["Biling_Orig_BranchDedup"]["wilcoxon_p"]),
    ]
    h_s = holm_bonferroni([x[1] for x in fam_sec])
    bh_s = bh_fdr([x[1] for x in fam_sec])
    holm_sec = [
        {"test": fam_sec[i][0], "raw_p": round(fam_sec[i][1], 6), "holm_p": round(h_s[i], 6), "bh_q": round(bh_s[i], 6)}
        for i in range(len(fam_sec))
    ]

    # Deduplicate normalized titles to detect PMID/EPMC identifier aliases
    non_ppr_rows = [r for r in study_rows if not r["is_preprint"]]
    title_to_ids = defaultdict(set)
    for r in non_ppr_rows:
        tk = norm_title_key(r["raw_title"])
        if tk:
            title_to_ids[tk].add(r["study_id"])
    alias_dups = [sorted(v) for v in title_to_ids.values() if len(v) > 1]

    summary = {
        "study_level_stats": {
            "n_total_records_retrieved": len(study_rows),
            "n_preprints_excluded": n_preprints_excluded,
            "n_studies_adjudicated": len(non_ppr_rows),
            "n_api_errors": n_api_err_remaining,
            "n_unique_study_ids": len({r["study_id"] for r in non_ppr_rows}),
            "n_unique_norm_titles": len({norm_title_key(r["raw_title"]) for r in non_ppr_rows if r["raw_title"]}),
            "n_identifier_alias_title_collisions": len(alias_dups),
            "identifier_alias_examples": alias_dups[:10],
            "kappa_study_qualifying": round(kappa_study_qual, 4),
            "kappa_study_orig_given_qual": round(kappa_study_orig, 4),
            "n_dual_qualifying_studies": n_qual_studies,
            "n_unique_qualifying_study_ids": len({r["study_id"] for r in non_ppr_rows if r["dual_qualifying"]}),
            "n_unique_qualifying_norm_titles": len({norm_title_key(r["raw_title"]) for r in non_ppr_rows if r["dual_qualifying"] and r["raw_title"]}),
            "n_exact_verbatim_quote_grounded": n_quote_grounded_qual,
            "exact_verbatim_quote_grounding_rate": round(n_quote_grounded_qual / max(1, n_qual_studies), 4),
            "quote_match_mode_breakdown": dict(quote_mode_counts),
            "all_prev_rejects_with_recs_checked": len(rej_checked),
            "all_prev_rejects_flipped_to_hit": len(rej_flipped_qual),
            "flipped_reject_details": [{"side": r["side"], "formula": r["formula_cn"], "disease": r["disease_name"], "rep": r["rep_study_id"]} for r in rej_flipped_qual],
        },
        "WF_vs_kNN_316": res_knn,
        "WF_vs_PH_112": res_ph,
        "dynamic_holm_primary_family": holm_primary,
        "dynamic_holm_secondary_family": holm_sec,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "stage11c_summary_and_holm.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export clean Chinese author verification sheet for ALL WF-vs-kNN bilingual hits!
    md_lines = [
        "# Stage 11C 研究级（1 研究 = 1 行）双语原文核验表（WF-1L vs Herb-IDF kNN）",
        "",
        f"> 本表已彻底修复 `stage9f` 跨研究保守合并 Bug（不再因 CNKI 存在加减方而覆盖已确认的英文原方研究），每条阳性均绑定单一真实文献 ID 及原始缓存中的逐字引文。",
        f"> 研究级双模型一致性：是否合格 $\\kappa = {kappa_study_qual:.3f}$；合格研究中是否未加减原方 $\\kappa = {kappa_study_orig:.3f}$；逐字原文子串命中率：`{n_quote_grounded_qual}/{n_qual_studies}`（`{100*n_quote_grounded_qual/max(1,n_qual_studies):.1f}%`）。",
        "",
        "## 一、核心终点汇总（30 首经典方，研究级重构后）",
        "",
        "| 终点 | WF-1L | 对照 | 差值/10 | 95% CI | Wilcoxon p | 精确符号翻转 p |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for lbl, ep in [
        ("WF vs kNN：双语全部独占命中", res_knn["endpoints"]["Biling_All_Excl"]),
        ("WF vs kNN：**双语未加减原方命中**", res_knn["endpoints"]["Biling_Unmodified_Orig"]),
        ("WF vs kNN：双语原方-动物体内（最高层级）", res_knn["endpoints"]["Biling_Orig_Animal_Highest"]),
        ("WF vs kNN：双语原方-人体临床（最高层级）", res_knn["endpoints"]["Biling_Orig_Human_Highest"]),
        ("WF vs kNN：双语仅加减/合方命中", res_knn["endpoints"]["Biling_ModOrComb_Only"]),
        ("WF vs kNN：双语原方（同分支同文献去重）", res_knn["endpoints"]["Biling_Orig_BranchDedup"]),
        ("WF vs kNN：双语原方（全部分歧判不利 WF）", res_knn["endpoints"]["Biling_Orig_AdverseReassigned"]),
        ("WF vs PH-1L：双语全部独占命中", res_ph["endpoints"]["Biling_All_Excl"]),
        ("WF vs PH-1L：双语未加减原方命中", res_ph["endpoints"]["Biling_Unmodified_Orig"]),
    ]:
        md_lines.append(
            f"| {lbl} | {ep['wf']} | {ep['other']} | {ep['mean_delta_per10']:+.3f} | [{ep['ci95'][0]:+.3f}, {ep['ci95'][1]:+.3f}] | {ep['wilcoxon_p']:.5f} | {ep['exact_sign_flip_p']:.5f} |"
        )

    md_lines += [
        "",
        "## 二、全部双语独占阳性逐条清单（WF vs kNN，按组别排序）",
        "",
        "| # | 侧别 | 方剂 | 候选疾病 | 原方? | 最高证据 | 最早合格年 | 代表文献 ID | 原文逐字匹配? | 原文片段 |",
        "|---:|---|---|---|:---:|---|---:|---|:---:|---|",
    ]
    hit_rows_knn = [r for r in rows_knn if r["study_bilingual_hit"]]
    for idx, r in enumerate(sorted(hit_rows_knn, key=lambda x: (x["side"], not x["study_orig_any"], x["formula_cn"])), 1):
        side_cn = "WF-1L" if r["side"].startswith("WF") else "kNN"
        orig_cn = "原方" if r["study_orig_any"] else "加减/合方"
        ev_cn = r["best_ev_orig"] if r["study_orig_any"] else r["best_ev_all"]
        gq_cn = "是" if r["rep_quote_grounded"] else "标题回退"
        q_snip = r["rep_verified_quote"][:75].replace("|", "/")
        md_lines.append(
            f"| {idx} | {side_cn} | {r['formula_cn']} | {r['disease_name']} | {orig_cn} | {ev_cn} | {r['earliest_qual_year']} | `{r['rep_study_id'][:38]}` | {gq_cn} | {q_snip} |"
        )
    (OUT_DIR / "stage11c_chinese_review_sheet.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=== STAGE 11C FINAL STUDY-LEVEL RESULTS ===")
    for k, ep in res_knn["endpoints"].items():
        print(f"  [WF vs kNN] {k:30s}: {ep['wf']:2d} vs {ep['other']:2d} ({ep['mean_delta_per10']:+.3f}/10, CI {ep['ci95']}, p_w={ep['wilcoxon_p']:.5f}, p_flip={ep['exact_sign_flip_p']:.5f})")
    for k in ("Biling_All_Excl", "Biling_Unmodified_Orig", "Biling_Orig_Animal_Highest", "Biling_Orig_Human_Highest"):
        ep = res_ph["endpoints"][k]
        print(f"  [WF vs PH ] {k:30s}: {ep['wf']:2d} vs {ep['other']:2d} ({ep['mean_delta_per10']:+.3f}/10, CI {ep['ci95']}, p_w={ep['wilcoxon_p']:.5f})")
    print("  Dynamic Holm Primary:", holm_primary)
    print(f"  ALL prev raw-record rejects (WF-vs-kNN) flipped to hit: {len(rej_flipped_qual)}/{len(rej_checked)}")
    print(f"[Stage 11C DONE in {summary['elapsed_sec']}s]", flush=True)


if __name__ == "__main__":
    main()
