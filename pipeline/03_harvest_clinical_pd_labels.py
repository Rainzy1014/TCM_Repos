"""
Step 3: Harvest verifiable, leakage-free clinical Prescription -> Modern Disease (P-D)
ground-truth labels with exact publication/registration years from:
  1. PubMed E-utilities (NLM human-curated MeSH Disease headings + PubYear + PMIDs)
  2. ClinicalTrials.gov API v2 (NCT IDs + StartDate + conditionBrowseModule MeSH)

CRITICAL ANTI-LEAKAGE GUARANTEE:
  - Labels come STRICTLY from external clinical trials and biomedical literature,
    NEVER from p-h-i-t-d target overlap!
  - Every (p, d) edge carries `first_year`, `n_pubmed`, `n_trials`, and traceable
    `evidence_ids` (PMID/NCT), enabling true Temporal Prospective Evaluation
    (e.g., Train <= 2021, Val = 2022, Test >= 2023 newly emerging indications!).

Usage:
  python pipeline/03_harvest_clinical_pd_labels.py --max_formulas 400
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
import pandas as pd
from pypinyin import lazy_pinyin

NCBI_LOCK = threading.Lock()
_LAST_NCBI_TS = 0.0


def ncbi_throttle(min_interval: float = 0.36):
    global _LAST_NCBI_TS
    with NCBI_LOCK:
        now = time.monotonic()
        wait = min_interval - (now - _LAST_NCBI_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_NCBI_TS = time.monotonic()

PROC_DIR = os.path.join(_REPO_ROOT, "/data/processed".lstrip("/"))
RAW_DIR = os.path.join(_REPO_ROOT, "/data/raw".lstrip("/"))
CACHE_DIR = os.path.join(_REPO_ROOT, "/data/raw/clinical_cache".lstrip("/"))

# Generic / non-specific MeSH headings that must be excluded as disease targets
STOP_MESH_NAMES = {
    "disease", "diseases", "syndrome", "chronic disease", "acute disease",
    "pathologic processes", "inflammation", "pain", "recurrence", "mortality",
    "drug-related side effects and adverse reactions", "signs and symptoms",
    "comorbidity", "prognosis", "neoplasms", "wounds and injuries",
    "infections", "genetic diseases, inborn", "rare diseases",
    "drug eruptions", "postoperative complications",
}

# Standard dosage form suffixes for constructing clean PubMed / ClinicalTrials queries
FORM_MAP = {
    "汤": ["Tang", "Decoction"],
    "丸": ["Wan", "Pill", "Pills"],
    "散": ["San", "Powder"],
    "饮": ["Yin", "Decoction"],
    "丹": ["Dan", "Pill"],
    "膏": ["Gao"],
    "煎": ["Jian", "Decoction"],
    "片": ["Pian", "Tablet"],
    "颗粒": ["Granule", "Granules", "Keli"],
    "胶囊": ["Capsule", "Capsules", "Jiaonang"],
    "口服液": ["Oral Liquid"],
    "注射液": ["Injection"],
    "方": ["Fang", "Formula"],
}

# High-frequency MeSH -> PrimeKG disease_name canonical aliases
MESH_TO_PRIMEKG_SYNONYMS = {
    "stomach neoplasms": ["gastric cancer", "stomach cancer", "stomach neoplasm"],
    "colorectal neoplasms": ["colorectal cancer", "colon cancer"],
    "breast neoplasms": ["breast cancer"],
    "lung neoplasms": ["lung cancer"],
    "liver neoplasms": ["liver cancer", "hepatocellular carcinoma"],
    "carcinoma, hepatocellular": ["hepatocellular carcinoma", "liver cancer"],
    "prostatic neoplasms": ["prostate cancer"],
    "esophageal neoplasms": ["esophageal cancer"],
    "pancreatic neoplasms": ["pancreatic cancer"],
    "ovarian neoplasms": ["ovarian cancer"],
    "uterine cervical neoplasms": ["cervical cancer"],
    "diabetes mellitus, type 2": ["type 2 diabetes mellitus"],
    "diabetes mellitus, type 1": ["type 1 diabetes mellitus"],
    "diabetic nephropathies": ["diabetic nephropathy"],
    "diabetic retinopathy": ["diabetic retinopathy"],
    "diabetic neuropathies": ["diabetic neuropathy"],
    "myocardial ischemia": ["myocardial ischemia", "coronary artery disease"],
    "coronary artery disease": ["coronary artery disease"],
    "myocardial infarction": ["myocardial infarction"],
    "heart failure": ["heart failure", "congestive heart failure"],
    "hypertension": ["hypertension"],
    "atherosclerosis": ["atherosclerosis"],
    "angina, unstable": ["unstable angina"],
    "angina pectoris": ["angina pectoris"],
    "atrial fibrillation": ["atrial fibrillation"],
    "arrhythmias, cardiac": ["cardiac arrhythmia"],
    "stroke": ["stroke", "ischemic stroke"],
    "ischemic stroke": ["ischemic stroke", "brain ischemia"],
    "brain ischemia": ["brain ischemia", "cerebral ischemia"],
    "cerebral infarction": ["cerebral infarction", "ischemic stroke"],
    "alzheimer disease": ["alzheimer disease"],
    "parkinson disease": ["parkinson disease"],
    "epilepsy": ["epilepsy"],
    "migraine disorders": ["migraine disorder", "migraine"],
    "depressive disorder": ["depressive disorder", "major depressive disorder"],
    "depressive disorder, major": ["major depressive disorder", "depressive disorder"],
    "depression": ["depressive disorder", "major depressive disorder"],
    "anxiety disorders": ["anxiety disorder"],
    "sleep initiation and maintenance disorders": ["insomnia"],
    "schizophrenia": ["schizophrenia"],
    "dementia, vascular": ["vascular dementia"],
    "colitis, ulcerative": ["ulcerative colitis"],
    "crohn disease": ["crohn disease"],
    "irritable bowel syndrome": ["irritable bowel syndrome"],
    "gastritis": ["gastritis"],
    "gastritis, atrophic": ["atrophic gastritis"],
    "peptic ulcer": ["peptic ulcer disease", "peptic ulcer"],
    "gastroesophageal reflux": ["gastroesophageal reflux disease"],
    "dyspepsia": ["dyspepsia", "functional dyspepsia"],
    "constipation": ["constipation"],
    "non-alcoholic fatty liver disease": ["non-alcoholic fatty liver disease", "fatty liver disease"],
    "liver cirrhosis": ["liver cirrhosis"],
    "hepatitis b": ["hepatitis b"],
    "hepatitis b, chronic": ["chronic hepatitis b", "hepatitis b"],
    "liver fibrosis": ["liver cirrhosis", "hepatic fibrosis"],
    "cholelithiasis": ["cholelithiasis"],
    "pancreatitis": ["pancreatitis"],
    "asthma": ["asthma"],
    "pulmonary disease, chronic obstructive": ["chronic obstructive pulmonary disease"],
    "pneumonia": ["pneumonia"],
    "pulmonary fibrosis": ["pulmonary fibrosis", "idiopathic pulmonary fibrosis"],
    "rhinitis, allergic": ["allergic rhinitis"],
    "influenza, human": ["influenza"],
    "covid-19": ["covid-19"],
    "bronchitis": ["bronchitis"],
    "bronchitis, chronic": ["chronic bronchitis"],
    "arthritis, rheumatoid": ["rheumatoid arthritis"],
    "osteoarthritis": ["osteoarthritis"],
    "osteoarthritis, knee": ["knee osteoarthritis", "osteoarthritis"],
    "osteoporosis": ["osteoporosis"],
    "osteoporosis, postmenopausal": ["postmenopausal osteoporosis", "osteoporosis"],
    "gout": ["gout"],
    "lupus erythematosus, systemic": ["systemic lupus erythematosus"],
    "spondylitis, ankylosing": ["ankylosing spondylitis"],
    "psoriasis": ["psoriasis"],
    "dermatitis, atopic": ["atopic dermatitis"],
    "eczema": ["eczema", "atopic dermatitis"],
    "urticaria": ["urticaria"],
    "acne vulgaris": ["acne vulgaris"],
    "renal insufficiency, chronic": ["chronic kidney disease"],
    "kidney failure, chronic": ["chronic kidney disease"],
    "glomerulonephritis": ["glomerulonephritis"],
    "nephrotic syndrome": ["nephrotic syndrome"],
    "polycystic ovary syndrome": ["polycystic ovary syndrome"],
    "endometriosis": ["endometriosis"],
    "dysmenorrhea": ["dysmenorrhea"],
    "infertility, female": ["female infertility"],
    "benign prostatic hyperplasia": ["benign prostatic hyperplasia"],
    "prostatic hyperplasia": ["benign prostatic hyperplasia"],
    "hyperlipidemias": ["hyperlipidemia"],
    "dyslipidemias": ["dyslipidemia", "hyperlipidemia"],
    "obesity": ["obesity"],
    "metabolic syndrome": ["metabolic syndrome"],
    "hyperuricemia": ["hyperuricemia"],
    "anemia": ["anemia"],
    "sepsis": ["sepsis"],
    "acute lung injury": ["acute lung injury"],
    "acute kidney injury": ["acute kidney injury"],
    "myocarditis": ["myocarditis"],
    "thyroiditis, autoimmune": ["autoimmune thyroiditis"],
    "hyperthyroidism": ["hyperthyroidism"],
    "hypothyroidism": ["hypothyroidism"],
    "glaucoma": ["glaucoma"],
    "cataract": ["cataract"],
    "macular degeneration": ["macular degeneration"],
    "tinnitus": ["tinnitus"],
    "vertigo": ["vertigo"],
}


def build_formula_queries(cn_name: str):
    """Build precise Pinyin search variants for a Chinese formula name."""
    clean = re.sub(r"[（(].*?[）)]", "", str(cn_name)).strip()
    if len(clean) < 3:
        return None, None
    # Detect dosage form suffix
    form_cn = None
    stem_cn = clean
    for suf in sorted(FORM_MAP.keys(), key=len, reverse=True):
        if clean.endswith(suf) and len(clean) - len(suf) >= 2:
            form_cn = suf
            stem_cn = clean[: -len(suf)]
            break
    if not form_cn:
        return None, None

    stem_py_list = [w for w in lazy_pinyin(stem_cn) if w.isalpha()]
    if len(stem_py_list) < 2:
        return None, None

    stem_joined = "".join(stem_py_list).capitalize()
    # Two-word split for 4-char stems like Banxia Xiexin -> "Banxia Xiexin"
    variants = set()
    if len(stem_py_list) == 4:
        two_word = (
            (stem_py_list[0] + stem_py_list[1]).capitalize()
            + " "
            + (stem_py_list[2] + stem_py_list[3]).capitalize()
        )
        for f_en in FORM_MAP[form_cn][:2]:
            variants.add(f"{two_word} {f_en}")
        ct_query = f'"{two_word}"'
    elif len(stem_py_list) == 3:
        two_word = (
            (stem_py_list[0] + stem_py_list[1]).capitalize() + " " + stem_py_list[2].capitalize()
        )
        for f_en in FORM_MAP[form_cn][:2]:
            variants.add(f"{two_word} {f_en}")
            variants.add(f"{stem_joined} {f_en}")
        ct_query = f'"{stem_joined} {FORM_MAP[form_cn][0]}"'
    else:
        for f_en in FORM_MAP[form_cn][:2]:
            variants.add(f"{stem_joined} {f_en}")
        ct_query = f'"{stem_joined} {FORM_MAP[form_cn][0]}"'

    # Also joined form + suffix (e.g. "Banxiaxiexin Decoction")
    variants.add(f"{stem_joined} {FORM_MAP[form_cn][0]}")
    if len(FORM_MAP[form_cn]) > 1:
        variants.add(f"{stem_joined} {FORM_MAP[form_cn][1]}")

    pm_query = "(" + " OR ".join(f'"{v}"[Title/Abstract]' for v in sorted(variants)) + ")"
    return pm_query, ct_query


def build_disease_matcher():
    """Build exact MeSH UI / name / inverted-name / synonym matcher -> PrimeKG disease_idx."""
    dis = pd.read_csv(f"{PROC_DIR}/diseases.tsv", sep="\t")
    smde = pd.read_excel(f"{RAW_DIR}/symmap/SMDE.xlsx")

    # Prefer PrimeKG disease with highest target count if multiple share a normalized name
    dis = dis.sort_values("num_targets", ascending=False)
    name_to_idx = {}
    mesh_to_idx = {}
    idx_to_name = {}
    for row in dis.itertuples(index=False):
        idx = int(row.disease_idx)
        nm = str(row.disease_name).strip().lower()
        idx_to_name[idx] = str(row.disease_name).strip()
        if nm not in name_to_idx:
            name_to_idx[nm] = idx
        # Match official DOID->MeSH list and DOID synonyms!
        mids = str(row.mesh_ids).strip() if pd.notna(row.mesh_ids) else ""
        if mids and mids != "nan":
            for mid in mids.split("|"):
                mid = mid.strip()
                if mid and mid not in mesh_to_idx:
                    mesh_to_idx[mid] = idx
        syns = str(row.synonyms).strip() if pd.notna(row.synonyms) else ""
        if syns and syns != "nan":
            for syn in syns.split("|"):
                sl = syn.strip().lower()
                if sl and sl not in name_to_idx:
                    name_to_idx[sl] = idx

    # Augment mesh_to_idx using SymMap SMDE (MeSH_id -> Disease_Name -> PrimeKG name)
    for row in smde.itertuples(index=False):
        mid = str(row.MeSH_id).strip() if pd.notna(row.MeSH_id) else ""
        nm = str(row.Disease_Name).strip().lower() if pd.notna(row.Disease_Name) else ""
        if mid and mid not in mesh_to_idx and nm in name_to_idx:
            mesh_to_idx[mid] = name_to_idx[nm]

    def match(mesh_ui: str, mesh_term: str):
        term_low = str(mesh_term or "").strip().lower()
        if not term_low or term_low in STOP_MESH_NAMES:
            return None
        if mesh_ui and mesh_ui in mesh_to_idx:
            return mesh_to_idx[mesh_ui]
        if term_low in name_to_idx:
            return name_to_idx[term_low]
        # Try explicit synonym dictionary
        if term_low in MESH_TO_PRIMEKG_SYNONYMS:
            for syn in MESH_TO_PRIMEKG_SYNONYMS[term_low]:
                if syn in name_to_idx:
                    return name_to_idx[syn]
        # Try un-inverting MeSH comma notation: "Colitis, Ulcerative" -> "ulcerative colitis"
        if "," in term_low:
            parts = [p.strip() for p in term_low.split(",", 1)]
            uninv = f"{parts[1]} {parts[0]}"
            if uninv in name_to_idx:
                return name_to_idx[uninv]
            if uninv in MESH_TO_PRIMEKG_SYNONYMS:
                for syn in MESH_TO_PRIMEKG_SYNONYMS[uninv]:
                    if syn in name_to_idx:
                        return name_to_idx[syn]
        # Singularize simple plural ("neoplasms" -> "neoplasm", "disorders" -> "disorder")
        if term_low.endswith("s") and term_low[:-1] in name_to_idx:
            return name_to_idx[term_low[:-1]]
        return None

    return match, idx_to_name


def http_get(url: str, timeout: int = 20, retries: int = 2) -> bytes:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TCM-Bioinfo-Research/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt == retries:
                raise
            time.sleep(1.0 * (attempt + 1))
    return b""


def query_pubmed_for_formula(pm_query: str, max_pmids: int | None = None):
    """Returns (total_count, articles) with full pagination by default (no 80-record cap)."""
    all_pmids = []
    retstart = 0
    page_size = 500
    total_count = 0
    while True:
        retmax = page_size if max_pmids is None else min(page_size, max_pmids - len(all_pmids))
        if retmax <= 0:
            break
        esearch_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            f"db=pubmed&term={urllib.parse.quote(pm_query)}&retstart={retstart}&retmax={retmax}&sort=pub+date&retmode=json"
        )
        ncbi_throttle()
        data = json.loads(http_get(esearch_url))
        res = data.get("esearchresult", {})
        total_count = int(res.get("count", 0))
        batch = res.get("idlist", [])
        if not batch:
            break
        all_pmids.extend(batch)
        retstart += len(batch)
        if retstart >= total_count:
            break
    pmids = list(dict.fromkeys(all_pmids))
    if not pmids:
        return total_count, []

    articles = []
    for i in range(0, len(pmids), 150):
        chunk = pmids[i : i + 150]
        ncbi_throttle()
        efetch_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
            f"db=pubmed&id={','.join(chunk)}&retmode=xml"
        )
        xml_bytes = http_get(efetch_url, timeout=45)
        root = ET.fromstring(xml_bytes)

        for art in root.findall(".//PubmedArticle"):
            pmid_el = art.find(".//MedlineCitation/PMID")
            pmid = pmid_el.text.strip() if pmid_el is not None and pmid_el.text else ""

            year = None
            for yp in [
                ".//Article/Journal/JournalIssue/PubDate/Year",
                ".//Article/ArticleDate/Year",
                ".//MedlineCitation/DateCompleted/Year",
            ]:
                el = art.find(yp)
                if el is not None and el.text and el.text.isdigit():
                    year = int(el.text)
                    break
            if year is None:
                md = art.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
                if md is not None and md.text:
                    m = re.search(r"(19|20)\d{2}", md.text)
                    if m:
                        year = int(m.group(0))

            pub_types = [
                pt.text.strip()
                for pt in art.findall(".//PublicationTypeList/PublicationType")
                if pt.text
            ]
            meshes = []
            for mh in art.findall(".//MeshHeadingList/MeshHeading/DescriptorName"):
                ui = mh.attrib.get("UI", "").strip()
                term = (mh.text or "").strip()
                if ui and term:
                    meshes.append((ui, term))
            if pmid and year and meshes:
                articles.append({"pmid": pmid, "year": year, "pub_types": pub_types, "meshes": meshes})
    return total_count, articles


def query_clinicaltrials_for_formula(ct_query: str):
    """Returns list of dicts: {nct_id, year, meshes: [(ui, term)]}."""
    url = (
        "https://clinicaltrials.gov/api/v2/studies?"
        f"query.intr={urllib.parse.quote(ct_query)}&pageSize=30"
    )
    data = json.loads(http_get(url, timeout=20))
    trials = []
    for s in data.get("studies", []):
        ps = s.get("protocolSection", {})
        nct = ps.get("identificationModule", {}).get("nctId", "")
        dt_str = (
            ps.get("statusModule", {}).get("startDateStruct", {}).get("date", "")
            or ps.get("statusModule", {}).get("studyFirstPostDateStruct", {}).get("date", "")
        )
        m = re.search(r"(19|20)\d{2}", str(dt_str))
        year = int(m.group(0)) if m else None
        meshes = []
        for mesh in s.get("derivedSection", {}).get("conditionBrowseModule", {}).get("meshes", []):
            ui = mesh.get("id", "").strip()
            term = mesh.get("term", "").strip()
            if term:
                meshes.append((ui, term))
        # Also keep raw conditions if MeSH empty
        if not meshes:
            for c in ps.get("conditionsModule", {}).get("conditions", []):
                meshes.append(("", c))
        if nct and year and meshes:
            trials.append({"nct_id": nct, "year": year, "meshes": meshes})
    return trials


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_formulas", type=int, default=1300)
    args = parser.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, "formula_clinical_cache.jsonl")

    # Load existing cache for resumability
    cached = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cached[rec["prescription_id"]] = rec
        print(f"Loaded {len(cached)} cached formula queries.")

    df_p = pd.read_csv(f"{PROC_DIR}/prescriptions.tsv", sep="\t")
    # Prioritize GB/T 31773 classic books first, then remaining GB/T, then ZhongyiGraph
    classic_books = [
        "伤寒论", "金匮要略", "太平惠民和剂局方", "医林改错", "小儿药证直诀",
        "脾胃论", "温病条辨", "丹溪心法", "景岳全书", "医学心悟", "医方集解",
        "兰室秘藏", "内外伤辨惑论", "校注妇人良方", "济生方", "三因极一病证方论",
        "外台秘要", "备急千金要方", "千金翼方", "圣济总录", "小品方", "医宗金鉴",
    ]
    df_p["origin_prio"] = df_p["dataset_origin"].apply(lambda x: 0 if x == "GBT31773" else 1)
    df_p["book_priority"] = df_p["source_book"].apply(
        lambda s: 0 if any(b in str(s) for b in classic_books) else 1
    )
    df_p = df_p.sort_values(["origin_prio", "book_priority", "num_herbs"], ascending=[True, True, False])

    candidates = []
    for row in df_p.itertuples(index=False):
        pm_q, ct_q = build_formula_queries(row.name_cn)
        if pm_q:
            candidates.append((row.prescription_id, row.name_cn, row.name_pinyin, pm_q, ct_q))
    candidates = candidates[: args.max_formulas]
    remaining = [c for c in candidates if c[0] not in cached]
    print(
        f"Total queryable formulas: {len(candidates)} | already cached: {len(candidates) - len(remaining)} "
        f"| remaining to fetch: {len(remaining)}"
    )

    def fetch_one(item):
        pid, cn, py, pm_q, ct_q = item
        try:
            total_pm, articles = query_pubmed_for_formula(pm_q, max_pmids=None)
            trials = []
            if total_pm > 0:
                trials = query_clinicaltrials_for_formula(ct_q)
            return {
                "prescription_id": pid,
                "name_cn": cn,
                "name_pinyin": py,
                "pubmed_total": total_pm,
                "articles": articles,
                "trials": trials,
            }
        except Exception as e:
            print(f"  [WARN] {cn} ({pid}) failed: {e}")
            return None

    n_new_hits = 0
    done_cnt = 0
    if remaining:
        with open(cache_path, "a", encoding="utf-8") as cache_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                for rec in ex.map(fetch_one, remaining):
                    done_cnt += 1
                    if rec is not None:
                        cached[rec["prescription_id"]] = rec
                        if rec["pubmed_total"] > 0:
                            n_new_hits += 1
                        cache_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cache_f.flush()
                    if done_cnt % 100 == 0 or done_cnt == len(remaining):
                        hit_total = sum(1 for r in cached.values() if r.get("pubmed_total", 0) > 0)
                        print(
                            f"  Progress: {done_cnt}/{len(remaining)} new | total cached: {len(cached)} "
                            f"| total formulas w/ PubMed hits: {hit_total} (+{n_new_hits} new)",
                            flush=True,
                        )

    # Aggregate verified (prescription_id, disease_idx) pairs with exact temporal metadata
    # AND filter out purely in-silico "Network Pharmacology" papers lacking human/animal/clinical backing!
    match_disease, idx_to_name = build_disease_matcher()
    edge_agg = defaultdict(
        lambda: {
            "years": [],
            "grounded_years": [],
            "pmids": [],
            "ncts": [],
            "clinical_pmids": 0,
            "grounded_pmids": 0,
            "insilico_only_pmids": 0,
            "mesh_terms": set(),
        }
    )

    GROUNDED_MESH_UIS = {
        "D006801",  # Humans
        "D000818",  # Animals
        "D051381",  # Rats
        "D051379",  # Mice
        "D004195",  # Disease Models, Animal
        "D016032",  # Randomized Controlled Trials as Topic
        "D016896",  # Treatment Outcome
    }
    INSILICO_MESH_UIS = {"D000091484", "D062105"}  # Network Pharmacology, Molecular Docking Simulation

    for pid, rec in cached.items():
        for art in rec.get("articles", []):
            yr = art["year"]
            pmid = art["pmid"]
            art_uis = {ui for ui, _ in art.get("meshes", [])}
            is_clin = any(
                any(k in pt.lower() for k in ["clinical trial", "randomized", "meta-analysis", "observational"])
                for pt in art.get("pub_types", [])
            )
            # Require affirmative clinical publication type or experimental/clinical MeSH term (no fallback pass-through)
            is_grounded = is_clin or bool(art_uis & GROUNDED_MESH_UIS)

            matched_d_in_art = set()
            for ui, term in art.get("meshes", []):
                d_idx = match_disease(ui, term)
                if d_idx is not None and d_idx not in matched_d_in_art:
                    matched_d_in_art.add(d_idx)
                    st = edge_agg[(pid, d_idx)]
                    st["years"].append(yr)
                    st["pmids"].append(f"PMID:{pmid}")
                    if is_clin:
                        st["clinical_pmids"] += 1
                    if is_grounded:
                        st["grounded_pmids"] += 1
                        st["grounded_years"].append(yr)
                    else:
                        st["insilico_only_pmids"] += 1
                    st["mesh_terms"].add(term)

        for tr in rec.get("trials", []):
            yr = tr["year"]
            nct = tr["nct_id"]
            matched_d_in_tr = set()
            for ui, term in tr.get("meshes", []):
                d_idx = match_disease(ui, term)
                if d_idx is not None and d_idx not in matched_d_in_tr:
                    matched_d_in_tr.add(d_idx)
                    st = edge_agg[(pid, d_idx)]
                    st["years"].append(yr)
                    st["grounded_years"].append(yr)
                    st["ncts"].append(nct)
                    st["mesh_terms"].add(term)

    pid_to_cn = dict(zip(df_p["prescription_id"], df_p["name_cn"]))
    rows = []
    n_dropped_insilico = 0
    for (pid, d_idx), st in edge_agg.items():
        n_pm = len(set(st["pmids"]))
        n_ct = len(set(st["ncts"]))
        has_grounded = (n_ct > 0) or (st["grounded_pmids"] > 0)
        if not has_grounded:
            n_dropped_insilico += 1
            continue
        first_yr = min(st["grounded_years"])
        last_yr = max(st["grounded_years"])
        tier = (
            "clinical_trial"
            if n_ct > 0
            else ("pubmed_clinical" if st["clinical_pmids"] > 0 else "pubmed_experimental_or_obs")
        )
        ev_ids = sorted(set(st["ncts"]))[:5] + sorted(set(st["pmids"]))[:5]
        rows.append(
            {
                "prescription_id": pid,
                "prescription_cn": pid_to_cn.get(pid, ""),
                "disease_idx": d_idx,
                "disease_name": idx_to_name.get(d_idx, ""),
                "first_year": first_yr,
                "last_year": last_yr,
                "num_pubmed": n_pm,
                "num_grounded_pubmed": st["grounded_pmids"],
                "num_trials": n_ct,
                "num_clinical_pubmed": st["clinical_pmids"],
                "evidence_tier": tier,
                "matched_mesh": "|".join(sorted(st["mesh_terms"])[:3]),
                "evidence_ids": "|".join(ev_ids),
            }
        )

    df_pd = pd.DataFrame(rows).sort_values(
        ["prescription_id", "first_year", "num_trials", "num_pubmed"],
        ascending=[True, True, False, False],
    )
    out_path = f"{PROC_DIR}/labels_prescription_disease_clinical.tsv"
    df_pd.to_csv(out_path, sep="\t", index=False)

    print("\n=== Clinical Ground-Truth P-D Labels Summary ===")
    print(f"  Saved to: {out_path}")
    print(f"  Dropped pure in-silico Network Pharmacology pairs: {n_dropped_insilico}")
    print(f"  Total verified grounded (P, D) pairs : {len(df_pd):,}")
    if len(df_pd) > 0:
        print(f"  Unique Prescriptions w/ D            : {df_pd['prescription_id'].nunique():,}")
        print(f"  Unique Modern Diseases               : {df_pd['disease_idx'].nunique():,}")
        print(
            f"  Avg diseases / prescription          : {len(df_pd) / df_pd['prescription_id'].nunique():.2f}"
        )
        print(f"  Evidence tiers                       : {df_pd['evidence_tier'].value_counts().to_dict()}")
        print(
            f"  Temporal breakdown                   : <=2021: {(df_pd['first_year'] <= 2021).sum()}, "
            f"2022: {(df_pd['first_year'] == 2022).sum()}, "
            f">=2023 (Prospective): {(df_pd['first_year'] >= 2023).sum()}"
        )


if __name__ == "__main__":
    main()
