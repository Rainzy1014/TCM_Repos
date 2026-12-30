# Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning

**Curated Code (Clean-Dir Import Verified), Entity-Disambiguated Corpora, Raw `float32` Ridge & 3-Seed HGT Rank Packs, Zero-Empty 297-Formula Recognition, Verbatim Prompts, Gen-1/2/3/4 5-Arm Study Ledgers, & Offline Verification Suite**  
Companion repository for the IEEE JBHI submission (*v1.6-jbhi-submission*):  
> Run Zhu, *"Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning: Cross-Architecture Comparison and Retrospective Evidence Audit"*, Beijing University of Agriculture, Beijing 102206, China (`rainzy1617234498@outlook.com`).

---

## One-Command Offline Verification (Zero GPU, Zero Network, Zero API Keys)

Requires only standard **Python 3 + NumPy**:

```bash
python3 -B verify_all_tables_offline.py
```

The verifier runs tie-aware permutation-invariance unit tests (`<1e-12`), directly recomputes exact tie-aware Ridge metrics from raw `float32` score arrays and neural metrics from frozen `int16` rank packs (within 4-decimal rounding / `2e-4` tolerance), directly scans verified per-herb and `M1`–`M6` text archives, validates entity-disambiguated corpora and zero-empty 297-formula recognition logs, and checks all four generations of external evidence ledgers, portability, and structured LaTeX tables across:
- **Tier 1 (Integrity, Audits, Disease Namespaces, & Provenance):** SHA-256 checksums across all version-controlled release files (zero `.pyc`), direct scan of 5,176 per-herb texts (`0` missing canonical herbs) and `B2-untrunc` (`0/1,294` missing), exact disease namespace audit (`1,168 DOID + 566 ICD10 + 14 AmyCo + 1 OMIM = 1,749`), 896-pair 3-tier twin audit (`514/403/316`), 466-pair CS verbatim audit (`214/164`), Gen-1 bilingual (`686` non-preprint pairs, `301/301` literal quotes, `0` API errors), Gen-2 dedicated 3-source EN (`2,175` records, `0/243` errors, zero Gen-1 import), and real `seed=2026` Table S8 live-verified PubMed provenance.
- **Tier 2 (Selected Independent Recomputation Across Raw `float32` Ridge Scores & Frozen `int16` Rank Packs):**
  - **Stages 12–18:** Cold-Start, Warm, Homology `<0.35`, Temporal (legacy 907 & rebuilt uncapped 833), Two-Tower, Herb-IDF kNN, `B2-untrunc`, Clean-Test (`Drop-102`, `T316`, `Unseen-D 0/32`), Formula-Size (`<=8` vs. `>8`), Standard/DOID-Restricted/Source-Disjoint/Family-Grouped `<0.50` 5F CV, Strict-No-Giant-82 (`0.3204` vs. `0.2742`), matched `ZeroMP-1L` / `HGT-NoID`, Strict `M3`/`M5`, Uncapped `1,911`-Pair 5F, 4-split Strict-58 (`164`/`166`), and Cold-Disease `1L-Linear HGT` (`0.8975`/`0.8976`, `Recall@10 = 0.0000`, `MeSH-ID 0.7535`).
  - **Stage 19 (`v1.6` Entity Disambiguation, `M6`, Clean 297 Recognition DiD, Gen-3 5-Arm, & Gen-4 Truly Unseen 5-Arm):**
    - Verifies `formula_identity_table_297.tsv`, `stage19a_substring_disambiguation_ledger.tsv` (`203` CN-substring pairs $\to$ `160` dual-confirmed collisions removed, `p=1066` *Buxue Tang* `34/34` removed, $\kappa_{\text{collision}}=0.8558$), and cleaned corpora (`1,623` & `1,751` pairs, `296` formulas).
    - Direct exact tie-aware raw `float32` Ridge + `int16` 3-seed HGT recomputation (`stage19a_cleaned_ridge_raw_f32.npz`, `stage19a_cleaned_hgt_ranks_int16.npz`): Cleaned 1,623 (`0.3407 vs. 0.2867` Ridge; `0.2467 vs. 0.2083` HGT), Cleaned Source-Disjoint, Cleaned Family `<0.50`, Cleaned 1,751, Drop-26 (`271P`), complete original HGT Family `<0.50` (`B2u 0.2362 vs. A1u 0.1979`), and style-matched per-herb `M6` (`0.2942` Ridge; `0.2334` HGT; `1,294` texts scanned).
    - Clean zero-empty 297-formula recognition probe (`stage19b_recog297_v2_clean.jsonl`: `297/297` valid 5-guess responses, **`0` empty lists**, `216` Top-1 / `255` Top-5) + Top-1/Top-5 DiD (`stage19b_results.json`).
    - **Gen-3 5-Arm Composition-Aware Audit** (`0` `p=1066` *Buxue Tang* false hits, unified `1,159` DOIDs, `24/24/22/21/19` orig hits `/300`) and **Gen-4 Truly Train-Unseen Cold-Start 5-Arm Audit** (`0/30` train, `0/30` val, `0/30` dev-30, `0/30` Gen-3, `0/30` `flag26`, `30` distinct families, `19/18/15/15/14` orig hits `/300`).
- **Tier 3 (Quote Grounding, Prompts, Portability, Clean-Dir Imports, Templates, & Structured LaTeX Assertions):** Strict literal CNKI quote check + negative corruption self-test, optional `--local-en-cache-dir` hook, `PROMPTS_AND_PROTOCOLS.md`, zero hardcoded `/Users/` paths across all 44 `src/` + `pipeline/` + `paper/` scripts (including `src/stage5b_llm_leakage_audit.py`), copyright-safe blinded audit workbooks (`CS100_PUBLIC`, `PRIORITY_114_PUBLIC`; private keys excluded), structured LaTeX table verification (Tables I/II/III/IV/S4/S5/S8), and 36/36 BibTeX consistency.

---

## Repository Layout
- `PROMPTS_AND_PROTOCOLS.md` — Verbatim LLM system/user prompts across Stage 2 extraction, `M6` style-matched per-herb control, clean 297 recognition v2, entity disambiguation, and composition-aware superstring-rejecting dual-LLM adjudication.
- `paper/` — Complete IEEE JBHI LaTeX source (`main_jbhi.tex`, `supplementary_jbhi.tex`, `references.bib`), portable plotting script (`generate_stage19_all_figs.py`), and vector/300-DPI figures (`figures/`).
- `data/processed/` — Compact graph tables (`prescriptions.tsv`, `herbs.tsv`, `diseases.tsv`, edge tables, `labels_prescription_disease_clinical.tsv`, official splits, `llm_roles_qwen4_max.jsonl`, and `stage11_fair_per_herb_controls_qwen4_max.pt`).
- `results/` — Raw `float32` Ridge score arrays (`stage18a`, `stage19a`), frozen `int16` rank packs (`stage12`–`stage19a`), entity-disambiguated corpora & ledgers, verified `M1`–`M6` text archives, zero-empty 297-formula recognition log, Gen-1/2/3/4 external ledgers, Table S8 audits, and copyright-safe blinded templates.
- `pipeline/` & `src/` — Portable end-to-end reference scripts (`pipeline/01–04`, 44 `src/` modules incl. `stage5b` & `stage19a–c`; clean-directory import verified).
- `CHECKSUMS.sha256` — Complete SHA-256 manifest of all version-controlled files.

## Scope of Upstream Retraining
While `verify_all_tables_offline.py` runs 100% offline using only files in this release, full upstream retraining from scratch requires regenerating larger local embedding tensors (`llm_priors_*.pt`, `stage13–19*.pt`) and raw PubMed/ClinicalTrials JSON caches via the included reference scripts.
