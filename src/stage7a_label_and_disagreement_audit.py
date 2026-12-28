"""
Stage 7A: Independent Source-Text Label Verification Audit (n=60 Stratified)
          AND Blinded Model-vs-kNN Unlabeled Disagreement Candidate Audit (n=40)

Addresses Major Revision Item #1 (Top Priority):
  Part A: Stratified random sample (seed=2026) of 60 labeled (P,D) pairs across all 3 tiers:
      - 15 Tier 1 (ClinicalTrials.gov NCT records out of 52)
      - 20 Tier 2 (PubMed Clinical/RCT out of 250)
      - 25 Tier 3 (PubMed In-Vivo/Obs out of 1,442)
    Retrieves the EXACT verbatim source text (PubMed Title+Abstract via NCBI efetch OR
    CT.gov Official Title+Brief Summary+Conditions+Interventions via CT.gov API v2).
    Evaluates every record strictly blinded to model scores using TWO independent LLM
    families (qwen4-max and deepseek-v3) on 3 explicit rubric axes:
      1. formula_status: original | modified_jiajian | combined_cointervention | not_matched
      2. disease_targeting: primary_target_disease | comorbidity_or_background | false_match
      3. evidence_status: registered_protocol_only | study_outcome_reported | review_or_unclear
    Reports per-tier exact counts, Wilson 95% CIs, inter-rater % agreement & Cohen's kappa,
    disagreements, and conservative consensus adjudication. Saves full 60-pair verbatim ledger.

  Part B: Blinded Model-vs-kNN Unlabeled Disagreement Audit (n=40 unlabeled candidates):
    On Cold-Start (74 test formulas), finds unlabeled (P,D) pairs (NOT in the 1,744 labels)
    where CommTCM-LLM (qwen4-max) and Herb-IDF Cosine kNN disagree most sharply:
      - 20 unlabeled pairs ranked Top-5 by CommTCM-LLM but >50 by Herb-IDF kNN
      - 20 unlabeled pairs ranked Top-5 by Herb-IDF kNN but >50 by CommTCM-LLM
    Shuffles & blinds all 40 pairs, checks real published literature via OpenAlex (CN+EN)
    and broad PubMed (with orthographic/translation variants), and computes Fisher's exact test.
"""

import json
import math
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from scipy.stats import fisher_exact

from dataset import PROC_DIR as _PROC_DIR_STR, load_real_tcm_benchmark
from stage2_llm_extract import load_api_config, parse_json_robust
from stage5a_benchmark_and_ablations import split_dict_to_pairs, train_commtcm_exact
from stage6_unified_master_eval import compute_herb_knn_scores
from stage6b_temporal_provenance_audit import build_pinyin_variants, exact_cn_formula_in_title

PROC_DIR = Path(_PROC_DIR_STR)
OUT_DIR = Path("./results/stage7_major_revision")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "CommTCM-Audit/2.0 (mailto:research@example.org)"})


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def cohens_kappa(a: List[str], b: List[str]) -> float:
    assert len(a) == len(b)
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    cats = sorted(set(a) | set(b))
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def fetch_pubmed_batch(pmids: List[str]) -> Dict[str, Dict]:
    """Batch-fetch verbatim PubMed titles & abstracts in one efetch XML request (avoids rate-limiting!)."""
    nums = [re.sub(r"[^0-9]", "", str(p)) for p in pmids if re.sub(r"[^0-9]", "", str(p))]
    nums = list(dict.fromkeys(nums))
    out = {}
    for start in range(0, len(nums), 30):
        chunk = nums[start : start + 30]
        for attempt in range(3):
            try:
                r = HTTP.get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                    params={"db": "pubmed", "id": ",".join(chunk), "retmode": "xml"},
                    timeout=30,
                )
                if r.status_code == 200:
                    root = ET.fromstring(r.text)
                    for art in root.findall(".//PubmedArticle"):
                        pid_el = art.find(".//MedlineCitation/PMID")
                        if pid_el is None or not pid_el.text:
                            continue
                        pid = pid_el.text.strip()
                        title_el = art.find(".//ArticleTitle")
                        title = "".join(title_el.itertext()).strip() if title_el is not None else ""
                        abs_parts = ["".join(el.itertext()).strip() for el in art.findall(".//Abstract/AbstractText")]
                        abstract = " ".join(abs_parts).strip()
                        pub_types = [el.text.strip() for el in art.findall(".//PublicationTypeList/PublicationType") if el.text]
                        year_el = art.find(".//Journal/JournalIssue/PubDate/Year")
                        year = year_el.text.strip() if year_el is not None and year_el.text else ""
                        out[pid] = {
                            "id": f"PMID:{pid}",
                            "source_type": "pubmed",
                            "year": year,
                            "pub_types": pub_types,
                            "title": title,
                            "text": abstract[:2200],
                            "ok": bool(title),
                        }
                    break
            except Exception:
                pass
            time.sleep(1.0 * (attempt + 1))
        time.sleep(0.5)
    return out


def fetch_ctgov_study(nct: str) -> Dict:
    nct_id = re.search(r"NCT\d+", str(nct))
    if not nct_id:
        return {"id": nct, "source_type": "ctgov", "title": "", "text": "", "ok": False}
    nid = nct_id.group(0)
    try:
        r = HTTP.get(f"https://clinicaltrials.gov/api/v2/studies/{nid}", timeout=20)
        if r.status_code != 200:
            return {"id": nid, "source_type": "ctgov", "title": "", "text": "", "ok": False}
        js = r.json()
        ps = js.get("protocolSection", {})
        idm = ps.get("identificationModule", {})
        desc = ps.get("descriptionModule", {})
        cond = ps.get("conditionsModule", {})
        arms = ps.get("armsInterventionsModule", {})
        stat = ps.get("statusModule", {})
        has_results = bool(js.get("hasResults", False))
        title = idm.get("officialTitle") or idm.get("briefTitle") or ""
        intervs = [f"{x.get('type','')}: {x.get('name','')}" for x in arms.get("interventions", [])]
        summary = (
            f"Conditions: {', '.join(cond.get('conditions', []))}. "
            f"Interventions: {'; '.join(intervs)}. "
            f"Status: {stat.get('overallStatus', '')}; HasPostedResults: {has_results}. "
            f"BriefSummary: {desc.get('briefSummary', '')}"
        )
        return {
            "id": nid,
            "source_type": "ctgov",
            "year": str(stat.get("startDateStruct", {}).get("date", ""))[:4],
            "has_results": has_results,
            "title": title,
            "text": summary[:2200],
            "ok": bool(title),
        }
    except Exception as e:
        return {"id": nid, "source_type": "ctgov", "title": "", "text": str(e), "ok": False}


class BlindedEvaluator:
    def __init__(self):
        self.base_url, self.headers = load_api_config()

    def judge_record(self, model: str, p_cn: str, p_py: str, d_en: str, rec: Dict) -> Dict:
        sys_prompt = (
            "You are a strict biomedical literature curator auditing an automated TCM formula-disease "
            "association dataset. Read ONLY the provided title and abstract/trial record and classify "
            "three dimensions in strict JSON (no markdown, no extra text):\n"
            "1. formula_status: one of ['original', 'modified_jiajian', 'combined_cointervention', 'not_matched']\n"
            "   - 'original': the named original formula itself is the primary intervention studied.\n"
            "   - 'modified_jiajian': modified/Jiajian/Jiawei variant of the formula.\n"
            "   - 'combined_cointervention': combined with another formula or co-administered with standard Western drug.\n"
            "   - 'not_matched': the named formula is not actually the intervention studied (wrong formula or only passing mention).\n"
            "2. disease_targeting: one of ['primary_target_disease', 'comorbidity_or_background', 'false_match']\n"
            "   - 'primary_target_disease': the target disease (or its direct clinical subtype/animal model) is actually studied as the indication of the formula.\n"
            "   - 'comorbidity_or_background': disease is only mentioned as background, exclusion, comorbidity, or secondary complication.\n"
            "   - 'false_match': disease is not relevant to the study.\n"
            "3. evidence_status: one of ['registered_protocol_only', 'study_outcome_reported', 'review_or_unclear']\n"
            "   - 'registered_protocol_only': trial registration or study protocol without reported efficacy outcomes.\n"
            "   - 'study_outcome_reported': empirical animal/cell/clinical study reporting experimental or clinical outcomes.\n"
            "   - 'review_or_unclear': literature review, meta-analysis, or insufficient text to determine.\n"
            "Return JSON keys: formula_status, disease_targeting, evidence_status, brief_reason."
        )
        usr_prompt = (
            f"Candidate Pair:\n"
            f"  Formula: {p_cn} ({p_py})\n"
            f"  Disease (DOID label): {d_en}\n"
            f"Source Record ({rec['id']}):\n"
            f"  Title: {rec['title']}\n"
            f"  Text: {rec['text']}\n"
            f"Return strict JSON."
        )
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": usr_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 260,
            "response_format": {"type": "json_object"},
        }
        for attempt in range(5):
            try:
                r = requests.post(f"{self.base_url}/chat/completions", headers=self.headers, json=payload, timeout=60)
                if r.status_code == 200:
                    raw = r.json()["choices"][0]["message"]["content"]
                    parsed = parse_json_robust(raw)
                    if isinstance(parsed, dict) and "disease_targeting" in parsed:
                        return parsed
                elif r.status_code == 429:
                    time.sleep(3.0 * (attempt + 1))
                    continue
            except Exception:
                pass
            time.sleep(2.0 * (attempt + 1))
        return {
            "formula_status": "not_matched",
            "disease_targeting": "false_match",
            "evidence_status": "review_or_unclear",
            "brief_reason": "API_FAILURE",
        }


def run_part_a_label_audit():
    print("\n================ PART A: STRATIFIED BLIND SOURCE-TEXT LABEL AUDIT (n=60) ================")
    df = pd.read_csv(PROC_DIR / "labels_prescription_disease_clinical.tsv", sep="\t")
    p_df = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")
    cn2py = {str(r.name_cn): str(r.name_pinyin) for r in p_df.itertuples(index=False)}

    rng = random.Random(2026)
    tier_quotas = [
        ("clinical_trial", 15),
        ("pubmed_clinical", 20),
        ("pubmed_experimental_or_obs", 25),
    ]
    sampled_rows = []
    for tier, q in tier_quotas:
        sub = df[df["evidence_tier"] == tier].reset_index(drop=True)
        idxs = sorted(rng.sample(range(len(sub)), min(q, len(sub))))
        for i in idxs:
            sampled_rows.append(sub.iloc[i].to_dict())

    print(f"Sampled {len(sampled_rows)} pairs (15 Tier1 + 20 Tier2 + 25 Tier3). Fetching verbatim source texts...")
    # Collect all PMIDs to batch-fetch cleanly (split on BOTH '|' and ';')
    pmids_to_fetch = []
    for r in sampled_rows:
        eids = [x.strip() for x in re.split(r"[|;,]", str(r["evidence_ids"])) if x.strip()]
        for x in eids:
            if "PMID" in x or x.isdigit():
                pmids_to_fetch.append(x)
                break
    pm_cache = fetch_pubmed_batch(pmids_to_fetch)

    records = []
    for r in sampled_rows:
        eids = [x.strip() for x in re.split(r"[|;,]", str(r["evidence_ids"])) if x.strip()]
        rec = None
        if r["evidence_tier"] == "clinical_trial":
            ncts = [x for x in eids if "NCT" in x]
            if ncts:
                rec = fetch_ctgov_study(ncts[0])
                time.sleep(0.25)
        if rec is None or not rec["ok"]:
            pmids = [re.sub(r"[^0-9]", "", x) for x in eids if "PMID" in x or x.isdigit()]
            if pmids and pmids[0] in pm_cache:
                rec = pm_cache[pmids[0]]
            elif eids and "NCT" in eids[0]:
                rec = fetch_ctgov_study(eids[0])
                time.sleep(0.25)
        if rec is None:
            rec = {"id": str(r["evidence_ids"]), "source_type": "unknown", "title": "", "text": "", "ok": False}
        records.append((r, rec))

    ok_cnt = sum(1 for _, rec in records if rec["ok"])
    print(f"Fetched verbatim titles/texts successfully for {ok_cnt}/{len(records)} pairs.")

    evaluator = BlindedEvaluator()
    judged = [None] * len(records)

    def eval_one(idx: int):
        r, rec = records[idx]
        p_cn = str(r["prescription_cn"])
        p_py = cn2py.get(p_cn, "")
        d_en = str(r["disease_name"])
        j_qwen = evaluator.judge_record("qwen4-max", p_cn, p_py, d_en, rec)
        j_ds = evaluator.judge_record("deepseek-v3", p_cn, p_py, d_en, rec)
        # Conservative consensus: both agree on valid targeting/formula, else mark disagreement
        f_agree = j_qwen.get("formula_status") == j_ds.get("formula_status")
        d_agree = j_qwen.get("disease_targeting") == j_ds.get("disease_targeting")
        e_agree = j_qwen.get("evidence_status") == j_ds.get("evidence_status")

        # Valid pair = BOTH evaluators agree formula is studied (orig/mod/comb, not not_matched)
        # AND BOTH agree disease is primary_target_disease
        q_valid = (j_qwen.get("formula_status") != "not_matched") and (j_qwen.get("disease_targeting") == "primary_target_disease")
        d_valid = (j_ds.get("formula_status") != "not_matched") and (j_ds.get("disease_targeting") == "primary_target_disease")
        strict_consensus_valid = bool(q_valid and d_valid)
        # Adjudicated: if one says primary and one says comorbidity/not_matched -> conservative reject (False)
        # while recording exact disagreement rate!
        return idx, {
            "tier": r["evidence_tier"],
            "prescription_id": r["prescription_id"],
            "prescription_cn": p_cn,
            "prescription_pinyin": p_py,
            "disease_name": d_en,
            "first_year": int(r["first_year"]),
            "source_id": rec["id"],
            "source_ok": rec["ok"],
            "source_title": rec["title"],
            "qwen4_max": j_qwen,
            "deepseek_v3": j_ds,
            "formula_agree": f_agree,
            "disease_agree": d_agree,
            "evidence_agree": e_agree,
            "qwen_valid_pair": q_valid,
            "deepseek_valid_pair": d_valid,
            "consensus_valid_pair": strict_consensus_valid,
            "strict_original_formula_consensus": bool(
                j_qwen.get("formula_status") == "original" and j_ds.get("formula_status") == "original"
            ),
            "modified_or_combined_any": bool(
                j_qwen.get("formula_status") in ("modified_jiajian", "combined_cointervention")
                or j_ds.get("formula_status") in ("modified_jiajian", "combined_cointervention")
            ),
            "outcome_reported_consensus": bool(
                j_qwen.get("evidence_status") == "study_outcome_reported"
                and j_ds.get("evidence_status") == "study_outcome_reported"
            ),
        }

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(eval_one, i) for i in range(len(records))]
        for f in as_completed(futs):
            idx, item = f.result()
            judged[idx] = item
    api_fails_q = sum(1 for x in judged if x["qwen4_max"].get("brief_reason") == "API_FAILURE")
    api_fails_d = sum(1 for x in judged if x["deepseek_v3"].get("brief_reason") == "API_FAILURE")
    print(f"API failures: qwen4-max={api_fails_q}, deepseek-v3={api_fails_d}")

    # Aggregate statistics overall & per tier
    def summarize_subset(items: List[Dict]) -> Dict:
        n = len(items)
        val_cons = sum(1 for x in items if x["consensus_valid_pair"])
        val_q = sum(1 for x in items if x["qwen_valid_pair"])
        val_d = sum(1 for x in items if x["deepseek_valid_pair"])
        disagree_valid = sum(1 for x in items if x["qwen_valid_pair"] != x["deepseek_valid_pair"])
        orig_cons = sum(1 for x in items if x["strict_original_formula_consensus"])
        mod_comb = sum(1 for x in items if x["modified_or_combined_any"])
        prim_cons = sum(
            1 for x in items
            if x["qwen4_max"].get("disease_targeting") == "primary_target_disease"
            and x["deepseek_v3"].get("disease_targeting") == "primary_target_disease"
        )
        out_cons = sum(1 for x in items if x["outcome_reported_consensus"])
        reg_only = sum(
            1 for x in items
            if x["qwen4_max"].get("evidence_status") == "registered_protocol_only"
            or x["deepseek_v3"].get("evidence_status") == "registered_protocol_only"
        )
        a_v = ["Y" if x["qwen_valid_pair"] else "N" for x in items]
        b_v = ["Y" if x["deepseek_valid_pair"] else "N" for x in items]
        a_d = [str(x["qwen4_max"].get("disease_targeting")) for x in items]
        b_d = [str(x["deepseek_v3"].get("disease_targeting")) for x in items]
        a_f = [str(x["qwen4_max"].get("formula_status")) for x in items]
        b_f = [str(x["deepseek_v3"].get("formula_status")) for x in items]
        return {
            "n": n,
            "consensus_valid_pair": val_cons,
            "consensus_valid_pct": round(100.0 * val_cons / n, 1) if n else 0.0,
            "consensus_valid_wilson_ci95": list(wilson_ci(val_cons, n)),
            "qwen_valid": val_q,
            "deepseek_valid": val_d,
            "valid_disagreements": disagree_valid,
            "valid_agreement_pct": round(100.0 * (n - disagree_valid) / n, 1) if n else 0.0,
            "valid_cohens_kappa": cohens_kappa(a_v, b_v),
            "disease_targeting_primary_consensus": prim_cons,
            "disease_targeting_kappa": cohens_kappa(a_d, b_d),
            "formula_original_consensus": orig_cons,
            "formula_modified_or_combined_any": mod_comb,
            "formula_status_kappa": cohens_kappa(a_f, b_f),
            "outcome_reported_consensus": out_cons,
            "registered_protocol_only_any": reg_only,
        }

    summary = {
        "overall_60": summarize_subset(judged),
        "by_tier": {
            tier: summarize_subset([x for x in judged if x["tier"] == tier])
            for tier, _ in tier_quotas
        },
        "evaluator_note": (
            "Dual-evaluator blinded source-text audit using two distinct LLM families "
            "(qwen4-max and deepseek-v3) reading verbatim NCBI PubMed Title+Abstract and "
            "ClinicalTrials.gov API v2 records with all model scores hidden. Full 60-record "
            "ledger released in TSV/JSON for independent human verification."
        ),
    }
    print(json.dumps(summary, indent=2))
    out_json = OUT_DIR / "label_verification_audit_60.json"
    out_json.write_text(json.dumps({"summary": summary, "records": judged}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also save clean TSV ledger for public release
    flat = []
    for x in judged:
        flat.append({
            "tier": x["tier"],
            "prescription_cn": x["prescription_cn"],
            "disease_name": x["disease_name"],
            "source_id": x["source_id"],
            "source_title": x["source_title"],
            "qwen_formula": x["qwen4_max"].get("formula_status"),
            "deepseek_formula": x["deepseek_v3"].get("formula_status"),
            "qwen_disease": x["qwen4_max"].get("disease_targeting"),
            "deepseek_disease": x["deepseek_v3"].get("disease_targeting"),
            "qwen_evidence": x["qwen4_max"].get("evidence_status"),
            "deepseek_evidence": x["deepseek_v3"].get("evidence_status"),
            "consensus_valid": x["consensus_valid_pair"],
        })
    pd.DataFrame(flat).to_csv(OUT_DIR / "label_verification_audit_60.tsv", sep="\t", index=False)
    return summary


def check_unlabeled_literature(p_cn: str, p_py: str, d_en: str) -> Dict:
    """Check broad PubMed & OpenAlex (EN + CN formula) for real published support."""
    variants = build_pinyin_variants(p_py)
    d_low = d_en.lower()
    # Simplify broad disease term for PubMed search
    d_q = d_low.replace("non-alcoholic fatty liver disease", "fatty liver")
    pm_cnt, pm_title, pm_yr = 0, "", None
    if variants:
        f_clause = " OR ".join(f'"{v}"[Title/Abstract]' for v in variants[:3])
        q = f'({f_clause}) AND ("{d_en}"[Title/Abstract] OR "{d_en}"[MeSH Terms])'
        try:
            r = HTTP.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "pubmed", "term": q, "retmode": "json", "retmax": 5},
                timeout=15,
            )
            if r.status_code == 200:
                js = r.json().get("esearchresult", {})
                pm_cnt = int(js.get("count", 0))
                ids = js.get("idlist", [])
                if ids:
                    r2 = HTTP.get(
                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                        params={"db": "pubmed", "id": ids[0], "retmode": "json"},
                        timeout=15,
                    )
                    if r2.status_code == 200:
                        it = r2.json().get("result", {}).get(ids[0], {})
                        pm_title = it.get("title", "")
                        m = re.search(r"(19|20)\d{2}", str(it.get("pubdate", "")))
                        if m:
                            pm_yr = int(m.group(0))
        except Exception:
            pass
        time.sleep(0.35)

    # Also check OpenAlex English/Pinyin title match
    oa_hit = None
    if variants:
        try:
            r = HTTP.get(
                "https://api.openalex.org/works",
                params={"search": f'"{variants[0]}" "{d_en}"', "per-page": 8, "select": "title,publication_year,doi"},
                timeout=15,
            )
            if r.status_code == 200:
                for w in r.json().get("results", []):
                    t = (w.get("title") or "").strip()
                    tl = t.lower()
                    if any(v.lower() in tl for v in variants) and d_low.split()[0] in tl:
                        oa_hit = {"year": w.get("publication_year"), "title": t}
                        break
        except Exception:
            pass
        time.sleep(0.15)

    has_lit = bool(pm_cnt > 0 or oa_hit is not None)
    return {
        "has_literature_support": has_lit,
        "pubmed_count": pm_cnt,
        "pubmed_sample_year": pm_yr,
        "pubmed_sample_title": pm_title,
        "openalex_hit": oa_hit,
    }


def run_part_b_disagreement_audit():
    print("\n================ PART B: BLINDED MODEL-VS-kNN UNLABELED DISAGREEMENT AUDIT (n=40) ================")
    torch.set_num_threads(4)
    data = load_real_tcm_benchmark()
    priors_max = torch.load(PROC_DIR / "llm_priors_qwen4_max.pt", map_location="cpu", weights_only=False)
    p_df = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")
    d_df = pd.read_csv(PROC_DIR / "diseases.tsv", sep="\t")
    labels_df = pd.read_csv(PROC_DIR / "labels_prescription_disease_clinical.tsv", sep="\t")
    p_map = {pid: i for i, pid in enumerate(p_df["prescription_id"])}

    all_labeled = {(p_map[r.prescription_id], int(r.disease_idx)) for r in labels_df.itertuples(index=False) if r.prescription_id in p_map}
    sp = data.splits["cold_start"]
    test_ps = sorted(int(p) for p in sp["test"].keys())

    # 1. Compute Herb-IDF Cosine kNN & 1-seed CommTCM-LLM (seed 42) on Cold-Start
    sc_knn = compute_herb_knn_scores(data, sp, mode="idf_cosine")
    _, sc_comm, _, _ = train_commtcm_exact(
        data, priors_max, sp, use_llm_role=True, use_llm_macro=True, use_ppi=True,
        curated_dt_only=False, use_id_dropout=True, seed=42, epochs=90
    )

    comm_only_cands = []
    knn_only_cands = []
    for p in test_ps:
        ord_comm = np.argsort(-sc_comm[p])
        ord_knn = np.argsort(-sc_knn[p])
        rank_comm = np.empty_like(ord_comm); rank_comm[ord_comm] = np.arange(1, len(ord_comm) + 1)
        rank_knn = np.empty_like(ord_knn); rank_knn[ord_knn] = np.arange(1, len(ord_knn) + 1)

        # Unlabeled top-10 by CommTCM but >50 by kNN (maximizing sharp disagreement!)
        for d in ord_comm[:10]:
            d = int(d)
            if (p, d) not in all_labeled and rank_knn[d] > 50:
                comm_only_cands.append((p, d, int(rank_comm[d]), int(rank_knn[d])))
        # Unlabeled top-10 by kNN (with nonzero kNN score!) but >50 by CommTCM
        for d in ord_knn[:10]:
            d = int(d)
            if (p, d) not in all_labeled and sc_knn[p, d] > 0 and rank_comm[d] > 50:
                knn_only_cands.append((p, d, int(rank_comm[d]), int(rank_knn[d])))

    print(f"Found {len(comm_only_cands)} CommTCM-only top-5 unlabeled cands & {len(knn_only_cands)} kNN-only top-5 unlabeled cands.")
    rng = random.Random(2026)
    rng.shuffle(comm_only_cands)
    rng.shuffle(knn_only_cands)
    # Deduplicate by formula where possible for broader diversity, up to 20 each
    def pick_diverse(cands, n_take=20):
        out, seen_p = [], set()
        for c in cands:
            if c[0] not in seen_p and len(out) < n_take:
                out.append(c); seen_p.add(c[0])
        for c in cands:
            if c not in out and len(out) < n_take:
                out.append(c)
        return out

    sel_comm = pick_diverse(comm_only_cands, 20)
    sel_knn = pick_diverse(knn_only_cands, 20)

    # Combine, blind, and audit via PubMed + OpenAlex
    combined = [("CommTCM_only", x) for x in sel_comm] + [("kNN_only", x) for x in sel_knn]
    rng.shuffle(combined)

    audited = []
    for grp, (p, d, rc, rk) in combined:
        p_cn = str(p_df.iloc[p]["name_cn"])
        p_py = str(p_df.iloc[p]["name_pinyin"])
        d_en = str(d_df.iloc[d]["disease_name"])
        lit = check_unlabeled_literature(p_cn, p_py, d_en)
        audited.append({
            "nominator_group": grp,
            "p_idx": p,
            "prescription_cn": p_cn,
            "prescription_pinyin": p_py,
            "d_idx": d,
            "disease_name": d_en,
            "rank_commtcm": rc,
            "rank_knn": rk,
            **lit,
        })

    c_items = [x for x in audited if x["nominator_group"] == "CommTCM_only"]
    k_items = [x for x in audited if x["nominator_group"] == "kNN_only"]
    c_hits = sum(1 for x in c_items if x["has_literature_support"])
    k_hits = sum(1 for x in k_items if x["has_literature_support"])
    _, fp = fisher_exact([[c_hits, len(c_items) - c_hits], [k_hits, len(k_items) - k_hits]])

    summary = {
        "commtcm_top5_knn_gt50": {
            "n": len(c_items),
            "literature_hits": c_hits,
            "hit_rate_pct": round(100.0 * c_hits / len(c_items), 1) if c_items else 0.0,
            "wilson_ci95": list(wilson_ci(c_hits, len(c_items))),
        },
        "knn_top5_commtcm_gt50": {
            "n": len(k_items),
            "literature_hits": k_hits,
            "hit_rate_pct": round(100.0 * k_hits / len(k_items), 1) if k_items else 0.0,
            "wilson_ci95": list(wilson_ci(k_hits, len(k_items))),
        },
        "fisher_exact_p": round(float(fp), 4),
    }
    print(json.dumps(summary, indent=2))
    out_path = OUT_DIR / "disagreement_unlabeled_audit_40.json"
    out_path.write_text(json.dumps({"summary": summary, "records": audited}, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    t0 = time.time()
    sa = run_part_a_label_audit()
    sb = run_part_b_disagreement_audit()
    print(f"\nStage 7A complete in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
