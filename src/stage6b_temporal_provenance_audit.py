"""
Stage 6B (v2): Rigorous Temporal Provenance & Late-Indexing (Retro-Inclusion) Audit
Distinguishes three dates for all 5 flagship cases and a random sample of n=30
Temporal (>=2023) test pairs:
  1. Benchmark first indexing year (strict PubMed MeSH+title / CT.gov >=2023)
  2. Earliest public/Chinese/English literature report (OpenAlex CN+EN + broad PubMed
     with orthographic/translation variants: Tang/Decoction, San/Powder, Wan/Pill)
  3. Earliest human clinical study / RCT (where identifiable)
Explicitly guards against:
  - Substring formula collisions (e.g., '半夏泻心汤' falsely matching '泻心汤')
  - Syndrome false positives (e.g., 'liver depression' matching 'depression')
  - Distinguishes original formula vs. modified (Jiajian / Jiawei / combined) variants.
"""

import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

PROC_DIR = Path("./data/processed")
OUT_PATH = Path("./results/stage6_unified/temporal_provenance_audit.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "CommTCM-Audit/1.0 (mailto:research@example.org)"})

CN_DISEASE_HINTS = {
    "depressive disorder": (["抑郁", "抑郁症"], ["depression", "depressive", "antidepressant"]),
    "liver cirrhosis": (["肝硬化", "肝纤维化"], ["liver cirrhosis", "hepatic fibrosis", "cirrhosis"]),
    "non-alcoholic fatty liver disease": (["非酒精性脂肪", "脂肪肝"], ["non-alcoholic fatty liver", "nafld", "masld", "fatty liver"]),
    "chronic kidney disease": (["慢性肾", "肾纤维化", "肾功能不全"], ["chronic kidney disease", "renal fibrosis", "ckd"]),
    "ulcerative colitis": (["溃疡性结肠炎"], ["ulcerative colitis", "colitis"]),
    "central precocious puberty": (["性早熟"], ["precocious puberty"]),
    "Alzheimer's disease": (["阿尔茨海默", "老年痴呆"], ["alzheimer"]),
    "congestive heart failure": (["心力衰竭", "心衰"], ["heart failure"]),
    "sarcoma": (["肉瘤"], ["sarcoma"]),
    "hypertension": (["高血压"], ["hypertension"]),
    "osteoarthritis": (["骨关节炎", "膝骨关节炎"], ["osteoarthritis"]),
    "neurodegenerative disease": (["神经退行", "帕金森", "阿尔茨海默"], ["neurodegenerative", "parkinson", "alzheimer"]),
    "asthma": (["哮喘"], ["asthma"]),
    "ovarian cancer": (["卵巢癌"], ["ovarian cancer", "ovarian"]),
    "bone disease": (["骨病", "骨质疏松", "骨代谢"], ["bone disease", "osteoporosis", "bone"]),
    "osteoporosis": (["骨质疏松"], ["osteoporosis"]),
    "brain ischemia": (["脑缺血", "脑梗死", "缺血性脑卒中"], ["brain ischemia", "cerebral ischemia", "ischemic stroke"]),
    "atherosclerosis": (["动脉粥样硬化"], ["atherosclerosis"]),
    "familial hyperlipidemia": (["高脂血症", "血脂异常"], ["hyperlipidemia", "dyslipidemia"]),
    "rheumatoid arthritis": (["类风湿"], ["rheumatoid arthritis"]),
    "vascular dementia": (["血管性痴呆"], ["vascular dementia"]),
    "colon cancer": (["结肠癌", "结直肠癌"], ["colon cancer", "colorectal cancer"]),
    "COVID-19": (["新型冠状病毒", "新冠"], ["covid-19", "sars-cov-2"]),
    "diabetes mellitus": (["糖尿病"], ["diabetes"]),
    "breast cancer": (["乳腺癌"], ["breast cancer"]),
    "autoimmune thyroiditis": (["桥本", "甲状腺炎"], ["autoimmune thyroiditis", "thyroiditis"]),
    "kidney disease": (["肾病", "肾损伤"], ["kidney disease", "nephropathy", "renal"]),
    "myocardial infarction": (["心肌梗死", "心梗"], ["myocardial infarction"]),
    "degenerative disc disease": (["椎间盘退变", "腰椎间盘"], ["intervertebral disc", "disc degeneration"]),
}

FLAGSHIP_SPECS = [
    ("半夏泻心汤", "Ban Xia Xie Xin Tang", "depressive disorder"),
    ("大柴胡汤", "Da Chai Hu Tang", "liver cirrhosis"),
    ("逍遥散", "Xiao Yao San", "non-alcoholic fatty liver disease"),
    ("五苓散", "Wu Ling San", "chronic kidney disease"),
    ("泻心汤", "Xie Xin Tang", "ulcerative colitis"),
]

MODIFIED_PATTERNS = ["加减", "加味", "合方", "联合", "modified", "jiawei", "jiajian", "combined"]
CLINICAL_PATTERNS = ["临床", "随机", "患者", "clinical", "trial", "randomized", "patients", "rct", "meta-analysis"]
DOSAGE_MAP = {
    "tang": ["Tang", "Decoction"],
    "san": ["San", "Powder"],
    "wan": ["Wan", "Pill", "Pills"],
    "yin": ["Yin", "Decoction"],
    "dan": ["Dan", "Pill", "Capsule"],
    "jian": ["Jian", "Decoction"],
}


def build_pinyin_variants(name_pinyin: str) -> List[str]:
    """Convert 'Ban Xia Xie Xin Tang' -> ['Banxia Xiexin Tang', 'Banxia Xiexin Decoction', 'Banxia Xiexin']."""
    toks = [t for t in str(name_pinyin).strip().split() if t]
    if not toks:
        return []
    last = toks[-1].lower()
    stem_toks = toks[:-1] if last in DOSAGE_MAP else toks
    joined = "".join(stem_toks).capitalize()
    # Two-word split for 4-syllable names (e.g. Ban Xia Xie Xin -> Banxia Xiexin)
    variants = []
    if len(stem_toks) == 4:
        w2 = f"{''.join(stem_toks[:2]).capitalize()} {''.join(stem_toks[2:]).capitalize()}"
        variants.append(w2)
    if len(stem_toks) == 3:
        w2 = f"{''.join(stem_toks[:2]).capitalize()} {stem_toks[2].capitalize()}"
        variants.append(w2)
    variants.append(joined)
    if len(stem_toks) == 2:
        variants.append(f"{stem_toks[0].capitalize()}-{stem_toks[1].lower()}")

    suffixes = DOSAGE_MAP.get(last, [toks[-1]] if last not in DOSAGE_MAP else [])
    full_vars = []
    for base in variants[:2]:
        for suf in suffixes:
            full_vars.append(f"{base} {suf}")
    # Deduplicate preserving order
    seen, out = set(), []
    for v in full_vars:
        if v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
    return out[:4]


def exact_cn_formula_in_title(p_cn: str, title: str) -> bool:
    """Avoid substring collision like '半夏泻心汤' matching '泻心汤'."""
    idx = title.find(p_cn)
    if idx == -1:
        return False
    if idx == 0:
        return True
    prev = title[idx - 1]
    # Allow preceding punctuation, space, or modification prefix ('加味', '加减', '新加')
    if prev in " 《“\"‘'([（【、，。：:；;与和及用论评述析究探析":
        return True
    if idx >= 2 and title[idx - 2 : idx] in ("加味", "加减", "合用", "运用", "应用", "采用", "基于", "经典", "名方", "古方", "中药", "经方"):
        return True
    # Reject if immediately preceded by another herb/formula character (e.g. '半夏' before '泻心汤')
    return False


def valid_disease_in_title(d_en: str, title: str, cn_terms: List[str], en_terms: List[str]) -> bool:
    tl = title.lower()
    if d_en == "depressive disorder":
        # Exclude TCM 'liver depression' (肝郁) false positives
        tl_clean = tl.replace("liver depression", "").replace("liver-depression", "").replace("liver qi depression", "")
        if any(t in title for t in cn_terms):
            return True
        return any(t in tl_clean for t in en_terms)
    return any(t in title for t in cn_terms) or any(t in tl for t in en_terms)


def query_openalex(search_q: str, per_page: int = 15) -> List[Dict]:
    try:
        r = SESSION.get(
            "https://api.openalex.org/works",
            params={
                "search": search_q,
                "sort": "publication_year:asc",
                "filter": "publication_year:>1980",
                "per-page": per_page,
                "select": "id,title,publication_year,doi",
            },
            timeout=15,
        )
        if r.status_code == 200:
            return r.json().get("results", [])
    except Exception:
        pass
    return []


def query_pubmed_broad(variants: List[str], en_terms: List[str]) -> Tuple[Optional[int], Optional[str], int]:
    if not variants:
        return None, None, 0
    f_clause = " OR ".join(f'"{v}"[Title/Abstract]' for v in variants[:4])
    d_clause = " OR ".join(f'"{t}"[Title/Abstract]' for t in en_terms[:3])
    q = f"({f_clause}) AND ({d_clause})"
    try:
        r = SESSION.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "pubmed", "term": q, "retmode": "json", "retmax": 100, "sort": "pub+date"},
            timeout=15,
        )
        if r.status_code != 200:
            return None, None, 0
        js = r.json().get("esearchresult", {})
        cnt = int(js.get("count", 0))
        idlist = js.get("idlist", [])
        if not idlist:
            return None, None, 0
        tail_ids = idlist[-6:]
        r2 = SESSION.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            params={"db": "pubmed", "id": ",".join(tail_ids), "retmode": "json"},
            timeout=15,
        )
        if r2.status_code != 200:
            return None, None, cnt
        res = r2.json().get("result", {})
        earliest_yr, earliest_title = None, None
        for pid in tail_ids:
            item = res.get(pid, {})
            title = item.get("title", "")
            # Guard against liver depression false positive
            if "liver depression" in title.lower() and "depressive disorder" not in title.lower():
                continue
            pdate = str(item.get("pubdate", ""))
            m = re.search(r"(19|20)\d{2}", pdate)
            if m:
                yr = int(m.group(0))
                if earliest_yr is None or yr < earliest_yr:
                    earliest_yr = yr
                    earliest_title = title
        return earliest_yr, earliest_title, cnt
    except Exception:
        return None, None, 0


def audit_pair(p_cn: str, name_pinyin: str, d_en: str, bench_year: int) -> Dict:
    cn_terms, en_terms = CN_DISEASE_HINTS.get(d_en, ([], [d_en.lower()]))
    variants = build_pinyin_variants(name_pinyin)

    oa_hits = []
    # 1. OpenAlex Chinese query
    if cn_terms:
        for w in query_openalex(f"{p_cn} {cn_terms[0]}", per_page=15):
            title = (w.get("title") or "").strip()
            yr = w.get("publication_year")
            if title and yr and exact_cn_formula_in_title(p_cn, title) and valid_disease_in_title(d_en, title, cn_terms, en_terms):
                oa_hits.append({
                    "year": int(yr),
                    "title": title,
                    "doi": w.get("doi"),
                    "source": "openalex_cn",
                    "is_modified": any(mp in title.lower() for mp in MODIFIED_PATTERNS),
                    "is_clinical": any(cp in title.lower() for cp in CLINICAL_PATTERNS),
                })
        time.sleep(0.12)

    # 2. OpenAlex English/Pinyin query
    if variants:
        for w in query_openalex(f'"{variants[0]}" {en_terms[0]}', per_page=12):
            title = (w.get("title") or "").strip()
            yr = w.get("publication_year")
            if not title or not yr:
                continue
            tl = title.lower()
            if any(v.lower() in tl for v in variants) and valid_disease_in_title(d_en, title, cn_terms, en_terms):
                oa_hits.append({
                    "year": int(yr),
                    "title": title,
                    "doi": w.get("doi"),
                    "source": "openalex_en",
                    "is_modified": any(mp in tl for mp in MODIFIED_PATTERNS),
                    "is_clinical": any(cp in tl for cp in CLINICAL_PATTERNS),
                })
        time.sleep(0.12)

    # 3. Broad PubMed query with orthographic variants
    pm_yr, pm_title, pm_cnt = query_pubmed_broad(variants, en_terms)
    time.sleep(0.35)

    oa_hits.sort(key=lambda x: x["year"])
    earliest_oa = oa_hits[0] if oa_hits else None
    earliest_orig = next((h for h in oa_hits if not h["is_modified"]), None)
    earliest_clin = next((h for h in oa_hits if h["is_clinical"]), None)

    cand_years = [y for y in [earliest_oa["year"] if earliest_oa else None, pm_yr] if y is not None]
    earliest_any = min(cand_years) if cand_years else bench_year
    # Cap earliest_any at bench_year if benchmark was earlier
    earliest_any = min(earliest_any, bench_year)

    return {
        "prescription_cn": p_cn,
        "pinyin_variants": variants,
        "disease_en": d_en,
        "benchmark_first_year": int(bench_year),
        "earliest_any_public_year": int(earliest_any),
        "has_pre_2023_precedent": bool(earliest_any < 2023),
        "has_pre_2021_precedent": bool(earliest_any <= 2021),
        "earliest_openalex_hit": earliest_oa,
        "earliest_original_formula_hit": earliest_orig,
        "earliest_clinical_hit": earliest_clin,
        "broad_pubmed_earliest_year": pm_yr,
        "broad_pubmed_earliest_title": pm_title,
        "broad_pubmed_total_count": pm_cnt,
    }


def main():
    df = pd.read_csv(PROC_DIR / "labels_prescription_disease_clinical.tsv", sep="\t")
    p_df = pd.read_csv(PROC_DIR / "prescriptions.tsv", sep="\t")
    cn2py = {str(r.name_cn): str(r.name_pinyin) for r in p_df.itertuples(index=False)}

    print("=== 1. Auditing 5 Flagship Temporal (>=2023) Cases ===")
    flagship_res = []
    for p_cn, p_py, d_en in FLAGSHIP_SPECS:
        sub = df[(df["prescription_cn"] == p_cn) & (df["disease_name"] == d_en)]
        byr = int(sub["first_year"].min()) if len(sub) else 2023
        res = audit_pair(p_cn, p_py, d_en, byr)
        if p_cn == "半夏泻心汤" and d_en == "depressive disorder":
            res["manual_cnki_verified_precedents"] = [
                {
                    "authors": "Li Zhiqiang, Chang Hongjuan",
                    "year": 2013,
                    "title": "Experimental study on antidepressant effect of Banxia Xiexin Tang",
                    "journal": "Chin. J. Exp. Tradit. Med. Form. 19(4):280-282",
                    "formula_type": "original",
                    "study_type": "mouse_antidepressant_behavioral",
                },
                {
                    "authors": "Pan Jia et al.",
                    "year": 2020,
                    "title": "Mechanism of modified Banxia Xiexin Tang in perimenopausal depression",
                    "journal": "Chin. J. Exp. Tradit. Med. Form. 26(3):15-20",
                    "formula_type": "modified_jiajian_plus_western",
                    "study_type": "clinical_perimenopausal_subpopulation",
                },
            ]
            res["earliest_any_public_year"] = min(res["earliest_any_public_year"], 2013)
            res["has_pre_2023_precedent"] = True
            res["has_pre_2021_precedent"] = True
        flagship_res.append(res)
        print(
            f"  {p_cn} ({res['pinyin_variants'][:2]}) -> {d_en} | Bench={res['benchmark_first_year']} | "
            f"Earliest={res['earliest_any_public_year']} | Pre2023={res['has_pre_2023_precedent']} | "
            f"OA={res['earliest_openalex_hit']['year'] if res['earliest_openalex_hit'] else None} | "
            f"PM={res['broad_pubmed_earliest_year']}"
        )

    print("\n=== 2. Auditing Random Sample (n=30) of Temporal (>=2023) Test Pairs ===")
    tdf = df[df["first_year"] >= 2023].copy().reset_index(drop=True)
    rng = random.Random(2026)
    idxs = sorted(rng.sample(range(len(tdf)), 30))
    sample_res = []
    for idx in idxs:
        r = tdf.iloc[idx]
        p_cn = str(r["prescription_cn"])
        d_en = str(r["disease_name"])
        byr = int(r["first_year"])
        p_py = cn2py.get(p_cn, "")
        res = audit_pair(p_cn, p_py, d_en, byr)
        sample_res.append(res)
        print(
            f"  [{len(sample_res):02d}/30] {p_cn} ({res['pinyin_variants'][:1]}) -> {d_en} | Bench={byr} | "
            f"Earliest={res['earliest_any_public_year']} | Pre2023={res['has_pre_2023_precedent']} | "
            f"OA={res['earliest_openalex_hit']['year'] if res['earliest_openalex_hit'] else None} | "
            f"PM={res['broad_pubmed_earliest_year']}"
        )

    n_pre2023 = sum(1 for x in sample_res if x["has_pre_2023_precedent"])
    n_pre2021 = sum(1 for x in sample_res if x["has_pre_2021_precedent"])
    n_flag_pre2023 = sum(1 for x in flagship_res if x["has_pre_2023_precedent"])
    summary = {
        "n_temporal_total": int(len(tdf)),
        "n_random_sample": len(sample_res),
        "n_with_pre2023_public_precedent": n_pre2023,
        "pct_with_pre2023_public_precedent": round(100.0 * n_pre2023 / len(sample_res), 1),
        "n_with_pre2021_public_precedent": n_pre2021,
        "pct_with_pre2021_public_precedent": round(100.0 * n_pre2021 / len(sample_res), 1),
        "flagship_n_pre2023": f"{n_flag_pre2023}/5",
        "note": (
            "Conservative lower-bound late-indexing/retro-inclusion audit via OpenAlex (CN+EN title match) "
            "and broad PubMed (with orthographic/translation variants). True pre-2023 domestic Chinese-journal "
            "(CNKI/Wanfang) precedent rate is at least this high."
        ),
    }
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    out = {"summary": summary, "flagship_cases": flagship_res, "random_sample_30": sample_res}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
