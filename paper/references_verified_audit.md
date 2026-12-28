# Verified Reference & Full-Ledger PMID Audit Report

Every reference in `paper/references.bib` (33/33 cited entries) and all 151 distinct PubMed identifiers linked to dual-qualifying records across Stage 11C (Gen-1 bilingual) and Stage 12B (Gen-2 dedicated uniform 3-source English), plus 15 Table S8 / reference PMIDs (166 total), were programmatically audited against live **NCBI PubMed E-utilities (`efetch`/`esummary`)**, **Crossref**, and **OpenAlex** metadata.

---

## Part 1: Full Bibliography Audit (`paper/references.bib`, 33/33 Cited, Real & Live-Verified)

| # | BibTeX Key | First Author (Year) | Venue / Vol(Iss) / Pages | Verified Identifier (DOI / PMID) | Audit Status |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 1 | `menche2015uncovering` | J. Menche et al. (2015) | *Science*, 347(6224), 1257601 | `10.1126/science.1257601` | Exact Match |
| 2 | `hopkins2008network` | A. L. Hopkins (2008) | *Nat. Chem. Biol.*, 4(11), 682–690 | `10.1038/nchembio.118` | Exact Match |
| 3 | `li2013traditional` | S. Li & B. Zhang (2013) | *Chin. J. Nat. Med.*, 11(2), 110–120 | `10.1016/s1875-5364(13)60037-0` | Exact Match |
| 4 | `gan2023network` | X. Gan et al. (2023) | *Sci. Adv.*, 9(43), eadh0215 | `10.1126/sciadv.adh0215` | Exact Match |
| 5 | `ru2014tcmsp` | J. Ru et al. (2014) | *J. Cheminform.*, 6, 13 | `10.1186/1758-2946-6-13` | Exact Match |
| 6 | `xue2013tcmid` | R. Xue et al. (2013) | *Nucleic Acids Res.*, 41(D1), D1089–D1095 | `10.1093/nar/gks1100` | Exact Match |
| 7 | `wu2019symmap` | Y. Wu et al. (2019) | *Nucleic Acids Res.*, 47(D1), D1110–D1117 | `10.1093/nar/gky1021` | Exact Match |
| 8 | `lv2023tcmbank` | Q. Lv et al. (2023) | *Signal Transduct. Target. Ther.*, 8(1), 127 | `10.1038/s41392-023-01339-1` / `PMID:36997527` | Exact Match (Live PubMed Verified) |
| 9 | `gao2025herb` | K. Gao et al. (2025) | *Nucleic Acids Res.*, 53(D1), D1404–D1414 | `10.1093/nar/gkae1037` / `PMID:39558177` | Exact Match |
| 10 | `ren2024tcmm` | **Z. Ren et al. (2024)** | *Comput. Struct. Biotechnol. J.*, 23, 1619–1630 | `10.1016/j.csbj.2024.04.016` / `PMID:38680873` | Exact Match (Live PubMed Verified) |
| 11 | `yue2025sdpr` | W. Yue et al. (2025) | *IEEE J. Biomed. Health Inform.*, 29(5), 3736–3749 | `10.1109/JBHI.2025.3525507` / `PMID:40031024` | Exact Match (Live PubMed Verified) |
| 12 | `hu2020heterogeneous` | Z. Hu et al. (2020) | *Proc. WWW*, 2704–2710 | `10.1145/3366423.3380027` | Exact Match |
| 13 | `wang2019heterogeneous` | X. Wang et al. (2019) | *Proc. WWW*, 2022–2032 | `10.1145/3308558.3313562` | Exact Match |
| 14 | `wang2019kgat` | X. Wang et al. (2019) | *Proc. ACM SIGKDD*, 950–958 | `10.1145/3292500.3330989` | Exact Match |
| 15 | `huang2024zero` | K. Huang et al. (2024) | *Nat. Med.*, 30(12), 3601–3613 | `10.1038/s41591-024-03233-x` | Exact Match |
| 16 | `zhang2026ghfacl` | Y. Zhang et al. (2026) | *PLoS Comput. Biol.*, 22(6), e1014461 | `10.1371/journal.pcbi.1014461` / `PMID:42371969` | Exact Match (Live PubMed Verified) |
| 17 | `chen2024exploring` | Z. Chen et al. (2024) | *ACM SIGKDD Explor. Newsl.*, 25(2), 42–61 | `10.1145/3655103.3655110` | Exact Match |
| 18 | `kim2023pubchem` | S. Kim et al. (2023) | *Nucleic Acids Res.*, 51(D1), D1373–D1380 | `10.1093/nar/gkac956` | Exact Match |
| 19 | `szklarczyk2023string` | D. Szklarczyk et al. (2023) | *Nucleic Acids Res.*, 51(D1), D638–D646 | `10.1093/nar/gkac1000` | Exact Match |
| 20 | `grissa2022diseases` | D. Grissa et al. (2022) | *Database*, 2022, baac019 | `10.1093/database/baac019` | Exact Match |
| 21 | `schriml2022disease` | L. M. Schriml et al. (2022) | *Nucleic Acids Res.*, 50(D1), D1255–D1261 | `10.1093/nar/gkab1063` | Exact Match |
| 22 | `rendle2009bpr` | S. Rendle et al. (2009) | *Proc. UAI*, 452–461 | `10.48550/arxiv.1205.2618` | Exact Match |
| 23 | `oord2018infonce` | A. van den Oord et al. (2018) | *arXiv:1807.03748* | `10.48550/arxiv.1807.03748` | Exact Match |
| 24 | `li2013banxia` | Z. Li & H. Chang (2013) | *Chin. J. Exp. Tradit. Med. Form.*, 19(4), 280–282 | CNKI / Domestic Core Journal | Exact Match |
| 25 | `pan2020banxia` | J. Pan et al. (2020) | *Chin. J. Exp. Tradit. Med. Form.*, 26(3), 15–20 | CNKI / Domestic Core Journal | Exact Match |
| 26 | `guney2016network` | E. Guney et al. (2016) | *Nat. Commun.*, 7, 10331 | `10.1038/ncomms10331` | Exact Match |
| 27 | `milacic2024reactome` | M. Milacic et al. (2024) | *Nucleic Acids Res.*, 52(D1), D672–D678 | `10.1093/nar/gkad1025` | Exact Match |
| 28 | `eberhardt2021autodock` | J. Eberhardt et al. (2021) | *J. Chem. Inf. Model.*, 61(8), 3891–3898 | `10.1021/acs.jcim.1c00203` | Exact Match |
| 29 | `trott2010autodock` | O. Trott & A. J. Olson (2010) | *J. Comput. Chem.*, 31(2), 455–461 | `10.1002/jcc.21334` | Exact Match |
| 30 | `berman2000pdb` | H. M. Berman et al. (2000) | *Nucleic Acids Res.*, 28(1), 235–242 | `10.1093/nar/28.1.235` | Exact Match |
| 31 | `bickerton2012quantifying` | G. R. Bickerton et al. (2012) | *Nat. Chem.*, 4(2), 90–98 | `10.1038/nchem.1243` | Exact Match |
| 32 | `lipinski2001experimental` | C. A. Lipinski et al. (2001) | *Adv. Drug Deliv. Rev.*, 46(1–3), 3–26 | `10.1016/S0169-409X(00)00129-0` | Exact Match |
| 33 | `daina2016boiled` | A. Daina & V. Zoete (2016) | *ChemMedChem*, 11(11), 1117–1121 | `10.1002/cmdc.201600182` | Exact Match |

---

## Part 2: Programmatic Live PubMed Dual-Qualifying & Extended PMID Audit (`stage13a_full_pmid_content_audit.tsv`)

Executed via `src/stage13a_rebuild_s8_and_full_pmid_audit.py` across ALL **151 distinct PubMed identifiers linked to dual-qualifying records** in **Gen-1 (`stage11c_study_level_ledger.tsv`)** and **Gen-2 (`stage12b_uniform_en_study_ledger.tsv`)** (out of 1,657 distinct non-preprint PMIDs across both retrieval ledgers), plus **15 distinct Table S8 (exact seed=2026 random-30 sample + 5 separate showcase cases) and `ren2024tcmm` (`PMID:38680873`) entries** (`166` distinct PMIDs, `207` ledger rows; metadata checks do not independently establish formula identity or therapeutic efficacy):

- **Total ledger rows audited:** `207` (`166` unique PMIDs)
- **Live PubMed existence check (`efetch` XML):** **`207/207 (100.0%)` real (`missing = 0`)**
- **Preprint contamination check:** **`0/207` (`preprints = 0`)** — all 9 Gen-1 and 23 Gen-2 preprints deterministically excluded prior to scoring
- **Title consistency check (live PubMed vs. cached record title):** **`207/207 (100.0%)` consistent (`title_mismatches = 0`)**
- **Table S8 real seed=2026 random-30 provenance PMIDs (100% live-verified):**
  - Verified original-formula *in vivo* empirical pre-2023 (`4/30`): `PMID:24517068` (Banxia Xiexin $\to$ diabetes, 2013), `PMID:29873261` (Banxia Xiexin $\to$ Alzheimer's, 2018), `PMID:35488941` (Wuzi Yanzong $\to$ neurodegenerative disease, 2022), `PMID:26236546` (Danggui Shaoyao $\to$ brain ischemia, 2015).
  - Non-empirical / *in vitro* / network-pharmacology pre-2023 leads (`3/30`): `PMID:32187175` (Taohong Siwu $\to$ hypertension, 2020), `PMID:26497741` (Bushen Zhuangjin $\to$ osteoarthritis *in vitro*, 2015; plus 2015 CN OpenAlex animal/clinical lead), `PMID:36017167` (Yiyi Fuzi $\to$ rheumatoid arthritis, 2022).
  - Different-formula substring leads excluded (`3/30`): `PMID:34868332` (*Tingli Dazao Xiefei* $\neq$ *Xiefei Yin*), `PMID:16834970` (*Ruanjian Xiaoying* $\neq$ *Xiaoying Jian*), `PMID:30621672` (*Danggui Buxue* $\neq$ *Buxue Tang*).
  - Separate 5 showcase cases (`100%` live-verified): `PMID:32600331` + Li & Chang 2013 CNKI (Banxia Xiexin $\to$ depression), `PMID:23619018` (Xiexin $\to$ ulcerative colitis, 2013 rat), `PMID:34496266` (2022 mouse) & `PMID:35051605` (2022 meta) (Xiaoyao $\to$ NAFLD/MASLD), `PMID:18570213` (2008 *Wen-pi-tang-Hab-Wu-ling-san* combination formula in mice), Dachaihu $\to$ cirrhosis (no pre-2023 match found in scoped audit).
