# Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning

**Curated Code, Raw `float32` Ridge Score Arrays, Frozen Rank Packs (HGT, ZeroMP, Strict `M1`–`M5`, Uncapped 1,911 5F, Cold-D HGT), Verbatim Prompts, 297-Formula Recognition & Gen-3 4-Arm Ledgers, & Offline Verification Suite**  
Companion repository for the IEEE JBHI submission (*v1.5-jbhi-submission*):  
> Run Zhu, *"Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning: Cross-Architecture Comparison and Retrospective Evidence Audit"*, Beijing University of Agriculture, Beijing 102206, China (`rainzy1617234498@outlook.com`).

---

## One-Command Offline Verification (Zero GPU, Zero Network, Zero API Keys)

Requires only standard **Python 3 + NumPy**:

```bash
python3 -B verify_all_tables_offline.py
```

The verifier runs tie-aware permutation-invariance unit tests (`<1e-12`), directly recomputes exact tie-aware Ridge metrics from raw `float32` score arrays and neural metrics from frozen `int16` rank packs (within 4-decimal rounding / `2e-4` tolerance), directly scans verified per-herb and `M1`–`M5` texts, and validates all three generations of external evidence ledgers, portability, and structured LaTeX tables across:
- **Tier 1 (Integrity, Audits, Disease Namespaces, & Provenance):** SHA-256 checksums across all version-controlled release files (zero `.pyc`), direct scan of 5,176 per-herb texts (`0` missing canonical herbs) and `B2-untrunc` (`0/1,294` missing), exact disease namespace audit (`1,168 DOID + 566 ICD10 + 14 AmyCo + 1 OMIM = 1,749`), 896-pair 3-tier twin audit (`514/403/316`), 466-pair CS verbatim audit (`214/164`), Gen-1 bilingual (`686` non-preprint pairs, `301/301` literal quotes, `0` API errors), Gen-2 dedicated 3-source EN (`2,175` records, `0/243` errors, zero Gen-1 import), and real `seed=2026` Table S8 live-verified PubMed provenance.
- **Tier 2 (Selected Independent Recomputation Across Raw `float32` Ridge Scores & Frozen `int16` Rank Packs):**
  - **Stages 12–16:** Cold-Start, Warm, Homology `<0.35`, Temporal (legacy 907 & rebuilt uncapped 833), Two-Tower, Herb-IDF kNN, `B2-untrunc`, Clean-Test (`Drop-102`, `T316`, `Unseen-D 0/32`), Formula-Size (`<=8` vs. `>8`), Standard/DOID-Restricted/Source-Disjoint/Family-Grouped `<0.50` 5-fold CV, matched `ZeroMP-1L` (`0.1613` Std 5F, `0.1309` Warm, `0.1650` Family `<0.50`), `HGT-NoID` (`0.2550`), and `A2-SetTransformer`.
  - **Stage 17 (v1.4 P0 Fixes & Unit Tests):** Permutation-invariance & edge-case unit tests (`<1e-12`), exact `seed=42` Cold-Disease reconstruction (`44` unseen DOIDs $\to$ `184P`, `408p`; formula-independent `MeSH-ID` baseline `0.7535`; `CommTCM-LLM DeepSeek-V3 NoBias 0.8954`), direct scan of `1,294` formulas in `stage17_m1_m5_verified_texts.jsonl` (`0/0/0/0`), Strict `M3` (`0.3507`/`0.2544`), Scrubbed `M5` (`0.2299`/`0.2091`), and fixed-fold Uncapped 1,911-Pair (230 DOID) 5F (Ridge `0.3580` vs. `0.3012`; HGT `0.2625` vs. `0.2237`).
  - **Stage 18 (v1.5 Direct Raw-Score Ridge, Cold-D HGT, 297-Formula Recognition, & Gen-3 4-Arm External Audit):**
    - Direct exact tie-aware recomputation from raw `float32` Ridge score arrays (`stage18a_ridge_raw_scores_f32.npz`): Std 5F `B2 0.3512` (AUROC `0.9051` / 1,168-DOID `0.8988`), Fam `<0.50` s101 `B2 0.3365`, Strict-No-Giant-82 `B2 0.3204`, and **all 4-split Strict-58 (`164` pairs) sensitivity scores** (Single CS `0.3352/0.3372`, Std 5F `0.3502/0.3138`, Source-Disjoint 5F `0.3600/0.3306`, 1,911-Pair 5F `0.3483/0.3108`).
    - Direct recomputation of newly evaluated 3-seed **`1L-Linear HGT` on Cold-Disease** (`stage18a_cold_d_1l_linear_ranks_int16.npz`: `B2 0.8975`, `A1-untrunc 0.8976`, `Recall@10 = 0.0000`).
    - Verification of **all 297-formula masked-name recognition** (`stage18b_recog297_qwen4max.jsonl`: `204/297` Top-1 recognized vs. `93/297` unrecognized), Extra-23 CS-466 audit (`2/23` upgraded $\to$ `166/466`), and **Gen-3 disjoint stratified 30-formula 4-arm external audit** (`stage18c_gen3_frozen_4arm_nominations.json` & `stage18c_gen3_study_ledger.tsv`: `0/30` dev-30 overlap, `0` updated-1,911 $\le 2022$ masking violations, `592`-pair union across `1,200` slots, `2,925` non-preprint studies, `0` errors, `28/26/23/21` original hits of `300`, plus rebuilt-833 S8 provenance `1/30`).
- **Tier 3 (Quote Grounding, Prompts, Portability, Templates, & Structured LaTeX Assertions):** Strict literal CNKI quote check + negative corruption self-test, optional `--local-en-cache-dir` hook, `PROMPTS_AND_PROTOCOLS.md` check, zero hardcoded `/Users/` paths across all release Python scripts, copyright-safe blinded audit templates (`CS100_PUBLIC`, `PRIORITY_114_PUBLIC`; private keys excluded), structured LaTeX table verification (Tables I/II/III/S4/S5/S8), and 36/36 BibTeX consistency.

---

## Repository Layout
- `PROMPTS_AND_PROTOCOLS.md` — Verbatim LLM system/user prompts, model versions, temperatures, retry policies, and missing-role rules across extraction, recognition, and dual-LLM adjudication.
- `paper/` — Complete IEEE JBHI LaTeX source (`main_jbhi.tex`, `supplementary_jbhi.tex`, `references.bib`), portable plotting scripts, and vector/300-DPI figures (`figures/`).
- `data/processed/` — Compact graph tables (`prescriptions.tsv`, `herbs.tsv`, `diseases.tsv`, edge tables, `labels_prescription_disease_clinical.tsv`, official splits, `llm_roles_qwen4_max.jsonl`, and `stage11_fair_per_herb_controls_qwen4_max.pt`).
- `results/` — Raw `float32` Ridge score arrays (`stage18a_ridge_raw_scores_f32.npz`), frozen `int16` rank packs (`stage12`–`stage18`), verified `M1`–`M5` text archive, uncapped `1,911`-pair labels, complete study-ID recovery (`3,662` links), source-disjoint & family-grouped `<0.50` splits, 297-formula recognition log, Gen-1/2/3 external ledgers, Table S8 audits, and copyright-safe blinded templates.
- `pipeline/` & `src/` — Portable end-to-end reference scripts (`pipeline/01–04`, `src/stage2–18`; resolve repo root via `TCM_ROOT` env var or relative path).
- `CHECKSUMS.sha256` — Complete SHA-256 manifest of all version-controlled files.

## Scope of Upstream Retraining
While `verify_all_tables_offline.py` runs 100% offline using only files in this release, full upstream retraining from scratch and some figure-generation scripts require larger raw/local inputs outside this curated archive—specifically local embedding tensors (`stage8_holistic_controls_qwen4_max.pt`, `stage13_b2_untrunc_qwen4_max.pt`, `stage16c_clean_mechanism_qwen4_max.pt`, `stage17_clean_m3_m5_qwen4_max.pt`), raw PubMed/ClinicalTrials JSON caches (`data/raw/clinical_cache/`), and optional raw English abstract caches—all reconstructible via the included reference scripts.
