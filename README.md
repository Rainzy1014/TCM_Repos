# Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning

**Curated Code, Frozen Rank Packs (Tie-Aware Ridge, HGT, ZeroMP, Strict M1–M5 Controls, Uncapped 1,911 5F), Verified Texts, Evidence Ledgers, & Offline Verification Suite**  
Companion repository for the IEEE JBHI submission (*v1.4-jbhi-submission*):  
> Run Zhu, *"Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning: Cross-Architecture Comparison and Retrospective Evidence Audit"*, Beijing University of Agriculture, Beijing 102206, China (`rainzy1617234498@outlook.com`).

---

## One-Command Offline Verification (Zero GPU, Zero Network, Zero API Keys)

Requires only standard **Python 3 + NumPy**:

```bash
python3 -B verify_all_tables_offline.py
```

The verifier runs a disease-column permutation-invariance unit test (`<1e-12`), independently recomputes selected ranking metrics (within 4-decimal rounding / `2e-4` tolerance), directly scans verified per-herb and `M1`–`M5` texts, and validates key evidence-audit, portability, and LaTeX table assertions across:
- **Tier 1 (Integrity, Audits, Disease Namespaces, & Provenance):** SHA-256 checksums across all version-controlled release files (zero `.pyc`), direct scan of 5,176 per-herb texts (`0` missing canonical herbs) and `B2-untrunc` (`0/1,294` missing), exact disease namespace audit (`1,168 DOID + 566 ICD10 + 14 AmyCo + 1 OMIM = 1,749`), 896-pair 3-tier twin audit (`514/403/316`), 466-pair CS verbatim audit (`214/164`), Gen-1 bilingual (`686` non-preprint pairs, `301/301` literal quotes, `0` API errors) & Gen-2 dedicated 3-source English (`2,175` records, `0/243` errors, zero Gen-1 import), and real `seed=2026` Table S8 live-verified PubMed provenance.
- **Tier 2 (Selected Independent Recomputation Across All 13 Frozen `int16` Rank Packs):**
  - **Stages 12–13:** Cold-Start, Warm, Homology `<0.35`, Temporal, Two-Tower, Herb-IDF kNN, `B2-untrunc`, Clean-Test (`Drop-102`, `T316`, `Unseen-D 0/32`), Formula-Size (`<=8` vs. `>8`), DiD, T316 graph components, and disease-clustered PPI sign-flip.
  - **Stage 14B:** Standard 5-fold 297-formula CV (`stage14b_5fold_cv_297_ranks_int16.npz`), rebuilt uncapped-PubMed Temporal (`stage14b_uncapped_temporal_ranks_int16.npz`), and `SetTransformer` assertions (`Drop-102 = 0.1477`, `T316 = 0.1156`).
  - **Stage 15 (v1.2):** Evidence-Source-Disjoint 5-Fold (`B2 0.2535` vs. `A1-cov 0.2129`, `kNN 0.2527`), DOID-Restricted 1,168-DOID 5-Fold (`B2 0.2620`/AUROC `0.9385` vs. `A1-cov 0.2318`, `SetTF 0.1701`/AUROC `0.9494`), and Warm `1L-Linear WholeFull B2` (`0.2925`).
  - **Stage 16 (v1.3):** Multi-Output Ridge across splits, matched `ZeroMP-1L` (`0.1613` Std 5F, `0.1309` Warm, `0.1650` Family `<0.50`), `HGT-NoID` (`0.2550`), Source-Disjoint `A2-SetTransformer` (`0.1718`), and Family-Grouped `<0.50` 5F (`HGT B2 0.2396` vs. `A1-cov 0.1971` vs. `kNN 0.2597`).
  - **Stage 17 (v1.4 P0 Fixes & Unit Tests):**
    - Disease-column permutation-invariance & edge-case unit tests (`<1e-12`, including ties straddling rank 10 and all-zero columns) for tie-aware Mann–Whitney AUROC (`ties = 0.5`), step-function AP (`scikit-learn`), and exact McSherry–Najork expected-discount NDCG@10 unified across `src/stage17_v14_p0_fixes.py` and `verify_all_tables_offline.py` (Std 5F Ridge `B2` AUROC `0.9051` / 1,168 DOID `0.8988`; Fam `<0.50` s101 `B2 0.3365`, `B2u 0.3374`).
    - Exact `seed=42` Cold-Disease reconstruction (`44` unseen DOIDs $\to$ `184` formulas, `408` pairs; tie-aware Ridge `0.4859`, kNN `0.4575`, formula-independent `MeSH-ID` baseline `0.7535` verified offline, and archived `results/stage5a_exact_p2_temp.json` neural metrics: `CommTCM-LLM DeepSeek-V3 NoBias 0.8954`, Full `0.8951`, AP `0.0104`).
    - Direct offline scan of all `1,294` formulas in `results/stage17_v14_revision/stage17_m1_m5_verified_texts.jsonl` verifying `0/1,294` canonical herbs/roles in `M1`, `0` herb additions and `0` herb losses in `M3_StrictPairPerm`, and `0/1,294` donor canonical herbs in `M5_ScrubbedDonorSwap`.
    - `stage17_v14_ranks_int16.npz`: Strict `M3` (`0.3507` Ridge / `0.2544` HGT), Scrubbed `M5` (`0.2299` Ridge / `0.2091` HGT), and fixed-fold **Uncapped 1,911-Pair (230 DOID) 5F** for both Ridge (`B2 0.3580`, `B2u 0.3583`, `A1-cov 0.3084`, `A1-unt 0.3012`, `Herb-IDF 0.2787`) and HGT (`B2 0.2625`, `A1-cov 0.2281`, `A1-unt 0.2237`, `kNN 0.2718`).
- **Tier 3 (Quote Grounding, Portability, Templates, & Structured LaTeX Assertions):** Strict literal CNKI quote check + negative corruption self-test, optional `--local-en-cache-dir` hook, zero hardcoded `/Users/` paths across all release Python scripts, copyright-safe blinded audit templates (`CS100_PUBLIC`, `PRIORITY_114_PUBLIC`; private keys excluded), structured LaTeX table verification (Tables I/II/III/S4/S5/S8), and 34/34 BibTeX consistency.

---

## Repository Layout
- `paper/` — Complete IEEE JBHI LaTeX source (`main_jbhi.tex`, `supplementary_jbhi.tex`, `references.bib`), portable plotting scripts, and vector/300-DPI figures (`figures/`).
- `data/processed/` — Compact graph tables (`prescriptions.tsv`, `herbs.tsv`, `diseases.tsv`, edge tables, `labels_prescription_disease_clinical.tsv`, official splits, `llm_roles_qwen4_max.jsonl`, and `stage11_fair_per_herb_controls_qwen4_max.pt`).
- `results/` — Frozen `int16` rank packs (`stage12`–`stage17`), verified `M1`–`M5` text archive (`stage17_m1_m5_verified_texts.jsonl`), uncapped `1,911`-pair label table (`labels_prescription_disease_uncapped.tsv`), complete study-ID recovery (`full_evidence_ids_all1744.tsv`), source-disjoint & family-grouped `<0.50` 5F splits, bilingual/English study ledgers, real `seed=2026` Table S8 audit, and copyright-safe blinded templates.
- `pipeline/` & `src/` — Portable end-to-end reference scripts (`pipeline/01–04`, `src/stage2–17`; resolve repo root via `TCM_ROOT` env var or relative path).
- `CHECKSUMS.sha256` — Complete SHA-256 manifest of all version-controlled files.

## Scope of Upstream Retraining
While `verify_all_tables_offline.py` runs 100% offline using only files in this release, full upstream retraining from scratch and some figure-generation scripts require larger raw/local inputs outside this curated archive—specifically local embedding tensors (`stage8_holistic_controls_qwen4_max.pt`, `stage13_b2_untrunc_qwen4_max.pt`, `stage16c_clean_mechanism_qwen4_max.pt`, `stage17_clean_m3_m5_qwen4_max.pt`), raw PubMed/ClinicalTrials JSON caches (`data/raw/clinical_cache/`), and optional raw English abstract caches—all reconstructible via the included reference scripts.
