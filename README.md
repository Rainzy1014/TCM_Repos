# Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning

**Curated Code, Frozen Rank Packs (Ridge, HGT, ZeroMP, Clean Mechanism Controls), Evidence Ledgers, & Offline Verification Suite**  
Companion repository for the IEEE JBHI submission (*v1.3-jbhi-submission*):  
> Run Zhu, *"Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning: Cross-Architecture Comparison and Retrospective Evidence Audit"*, Beijing University of Agriculture, Beijing 102206, China (`rainzy1617234498@outlook.com`).

---

## One-Command Offline Verification (Zero GPU, Zero Network, Zero API Keys)

Requires only standard **Python 3 + NumPy**:

```bash
python3 -B verify_all_tables_offline.py
```

The verifier independently recomputes selected ranking metrics (within 4-decimal rounding / `2e-4` tolerance) and validates key evidence-audit, portability, and LaTeX table assertions across:
- **Tier 1 (Integrity, Audits, Disease Namespaces, & Provenance):** SHA-256 checksums across all version-controlled release files (zero `.pyc`), direct scan of 5,176 per-herb texts (`0` missing canonical herbs) and `B2-untrunc` (`0/1,294` missing), exact disease namespace audit (`1,168 DOID + 566 ICD10 + 14 AmyCo + 1 OMIM = 1,749`), 896-pair 3-tier twin audit (`514/403/316`), 466-pair CS verbatim audit (`214/164`) & 354-pair cross-audit concordance (`100` shared, `37` discordant, `0` wrong$\leftrightarrow$strict flips), Gen-1 bilingual (`686` non-preprint pairs, `301/301` literal quotes, `0` API errors) & Gen-2 dedicated 3-source English (`2,175` records, `0/243` errors, zero Gen-1 import), and real `seed=2026` Table S8 live-verified PubMed provenance.
- **Tier 2 (Selected Independent Recomputation Across All 12 Frozen `int16` Rank Packs):**
  - **Stages 12–13:** Cold-Start, Warm, Homology `<0.35`, Temporal, Two-Tower, Herb-IDF kNN, `B2-untrunc`, Clean-Test (`Drop-102`, `T316`, `Unseen-D 0/32`), Formula-Size (`<=8` vs. `>8`), DiD, T316 graph components, and disease-clustered PPI sign-flip.
  - **Stage 14B:** Standard 5-fold 297-formula CV (`stage14b_5fold_cv_297_ranks_int16.npz`), rebuilt uncapped-PubMed Temporal (`stage14b_uncapped_temporal_ranks_int16.npz`), and fixed `SetTransformer` assertions (`Drop-102 = 0.1477`, `T316 = 0.1156`).
  - **Stage 15 (v1.2):** Evidence-Source-Disjoint 5-Fold Retraining (`B2 0.2535` vs. `A1-cov 0.2129`, `kNN 0.2527`), DOID-Restricted 1,168-DOID 5-Fold Retraining (`B2 0.2620`/AUROC `0.9385` vs. `A1-cov 0.2318`, `SetTF 0.1701`/AUROC `0.9494`), legacy mechanism controls, and Warm `1L-Linear WholeFull B2` (`0.2925`).
  - **Stage 16 (v1.3 Cross-Architecture & Zero-Confound Controls):**
    - `stage16a_ridge_all_splits_ranks_int16.npz`: Deterministic Multi-Output Ridge ($\lambda=1.0$, solve $=$ SVD verified) across Standard 5F (`B2 0.3512` vs. `A1-cov 0.2967`, `A1-untrunc 0.2934`, `Herb-IDF 0.2675`, `M1 0.3521`, `M2 0.3516`, `M3 0.3564`, `M4 0.3211`, `M5 0.1931`), Source-Disjoint 5F (`0.3423` vs. `0.2954`), Fresh Family-Grouped `<0.50` 5F (`0.3362` vs. `0.2872`), Stratified Uncapped Temporal (`228P: 0.2272`, train-seen `156P: 0.2485`, train-unseen `72P: 0.1810`), Warm (`0.2732`), and CS-74 (`0.3520`).
    - `stage16b_zeromp_sdsettf_fam5f_ranks_int16.npz`: Matched `ZeroMP-1L` (`0.1613` Std 5F, `0.1309` Warm, `0.1650` Family `<0.50`), `ZeroMP-NoID` (`0.1566`), `HGT-NoID` (`0.2550`), Source-Disjoint `A2-SetTransformer` (`0.1718`), and Fresh Family-Grouped `<0.50` 5F (`HGT B2 0.2396` vs. `A1-cov 0.1971` vs. `kNN 0.2597`).
    - `stage16c_clean_mech_hgt_ranks_int16.npz`: Five verified zero-confound mechanism controls (`0/1,294` canonical herb/role hits in `M1`; `0` herb-set changes in `M2`; `0` outside herbs in `M3`) under `1L-Linear HGT` (`M1 0.2472`, `M2 0.2552`, `M3 0.2577`, `M4 0.2293`, `M5 0.2074`).
- **Tier 3 (Quote Grounding, Portability, Templates, & Structured LaTeX Assertions):** Strict literal CNKI quote check + negative corruption self-test, optional `--local-en-cache-dir` hook, zero hardcoded `/Users/` paths across all release Python scripts, `stage8a_herb_additive_text.py` completeness check, copyright-safe public blinded human-audit templates (`CS100_PUBLIC`, `PRIORITY_114_PUBLIC`; private keys excluded), structured LaTeX table verification (Tables II, III, S5, S8), and 34/34 BibTeX consistency.

---

## Repository Layout
- `paper/` — Complete IEEE JBHI LaTeX source (`main_jbhi.tex`, `supplementary_jbhi.tex`, `references.bib`), portable plotting scripts, and vector/300-DPI figures (`figures/`).
- `data/processed/` — Compact graph tables (`prescriptions.tsv`, `herbs.tsv`, `diseases.tsv`, edge tables, `labels_prescription_disease_clinical.tsv`, official splits, `llm_roles_qwen4_max.jsonl`, and `stage11_fair_per_herb_controls_qwen4_max.pt`).
- `results/` — Frozen `int16` rank packs (`stage12`–`stage16`), complete uncapped study-ID recovery (`full_evidence_ids_all1744.tsv`), source-disjoint & fresh family-grouped `<0.50` 5-fold splits, bilingual/English study ledgers, real `seed=2026` Table S8 audit, and copyright-safe blinded human-audit templates.
- `pipeline/` & `src/` — Portable end-to-end reference scripts (`pipeline/01–04`, `src/stage2–16`, including `stage8a_herb_additive_text.py` and `stage16*.py`; resolve repo root via `TCM_ROOT` env var or relative path).
- `CHECKSUMS.sha256` — Complete SHA-256 manifest of all version-controlled files.

## Scope of Upstream Retraining
While `verify_all_tables_offline.py` runs 100% offline using only files in this release, full upstream retraining from scratch and some figure-generation scripts require larger raw/local inputs outside this curated archive—specifically local embedding tensors (`stage8_holistic_controls_qwen4_max.pt`, `stage13_b2_untrunc_qwen4_max.pt`, `stage16c_clean_mechanism_qwen4_max.pt`), raw PubMed/ClinicalTrials JSON caches (`data/raw/clinical_cache/`), and optional raw English abstract caches—all reconstructible via the included reference scripts.
