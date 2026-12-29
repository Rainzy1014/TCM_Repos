# Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning

**Curated Code, Frozen Three-Seed Rank Packs, Evidence Ledgers, & Offline Verification Suite**  
Companion repository for the IEEE JBHI submission (*v1.2-jbhi-submission*):  
> Run Zhu, *"Whole-Formula Versus Per-Herb Representations for Multi-Herb Prescription Repositioning: A Controlled Comparison and Retrospective Evidence Audit"*, Beijing University of Agriculture, Beijing 102206, China (`rainzy1617234498@outlook.com`).

---

## One-Command Offline Verification (Zero GPU, Zero Network, Zero API Keys)

Requires only standard **Python 3 + NumPy**:

```bash
python3 -B verify_all_tables_offline.py
```

The verifier independently recomputes selected ranking metrics (within 4-decimal rounding / `2e-4` tolerance) and validates key evidence-audit and LaTeX table assertions across:
- **Tier 1 (Integrity, Audits, Disease Namespaces, & Provenance):** SHA-256 checksums across all version-controlled release files (zero `.pyc`), direct scan of 5,176 per-herb texts (`0` missing canonical herbs) and `B2-untrunc` (`0/1,294` missing), exact disease namespace audit (`1,168 DOID + 566 ICD10 + 14 AmyCo + 1 OMIM = 1,749`), 896-pair 3-tier twin audit (`514/403/316`), 466-pair CS verbatim audit (`214/164`) & 354-pair cross-audit concordance (`100` shared, `37` discordant, `0` wrong$\leftrightarrow$strict flips), Gen-1 bilingual (`686` non-preprint pairs, `301/301` literal quotes, `0` API errors) & Gen-2 dedicated 3-source English (`2,175` records, `0/243` errors, zero Gen-1 import), and real `seed=2026` Table S8 live-verified PubMed provenance.
- **Tier 2 (Selected Independent Recomputation Across All 9 Frozen `int16` 3-Seed Rank Packs):**
  - Stages 12–13: Cold-Start, Warm, Homology `<0.35`, Temporal, Two-Tower, Herb-IDF kNN, `B2-untrunc`, Clean-Test (`Drop-102`, `T316`, `Unseen-D 0/32`), Formula-Size (`<=8` vs. `>8`), DiD, T316 graph components, and disease-clustered PPI sign-flip.
  - Stage 14B: 5-fold 297-formula CV (`stage14b_5fold_cv_297_ranks_int16.npz`), rebuilt uncapped-PubMed Temporal (`stage14b_uncapped_temporal_ranks_int16.npz`), and fixed `SetTransformer` assertions (`Drop-102 = 0.1477`, `T316 = 0.1156`).
  - Stage 15 (v1.2): **Evidence-Source-Disjoint 5-Fold Retraining** (`stage15a_source_disjoint_5fold_ranks_int16.npz`: `B2 0.2535` vs. `A1-cov 0.2129`, `kNN 0.2527`), **Pure 1,168-DOID Negative-Sampled 5-Fold Retraining** (`stage15b_doid1168_5fold_ranks_int16.npz`: `B2 0.2620`/AUROC `0.9385` vs. `A1-cov 0.2318`, `SetTF 0.1701`/AUROC `0.9494`, `kNN 0.2654`/AUROC `0.9339`), **Mechanism Controls** (`stage15c_mechanism_controls_ranks_int16.npz`: `B1_PureMech 0.2535`, `B2_RolePerm 0.2563`, `B2_untrunc_UnknownRole 0.2588`), and **Warm `1L-Linear WholeFull B2`** (`stage15_warm_linear1l_b2_ranks_int16.npz`: `0.2925` NDCG@10, `0.2467` AUPRC, `0.9668` AUROC).
- **Tier 3 (Quote Grounding, Copyright-Safe Templates, & Structured LaTeX Assertions):** Strict literal CNKI quote check + negative corruption self-test, optional `--local-en-cache-dir` hook for raw English abstract verification, copyright-safe public blinded human-audit templates (`BLIND_HUMAN_AUDIT_WORKBOOK_CS100_PUBLIC.tsv` and `BLIND_HUMAN_AUDIT_PRIORITY_114_PUBLIC.tsv`; private keys excluded from the public repo), structured LaTeX table verification (Tables II, III, S5, S8), 34/34 BibTeX consistency (including Han et al., *Chin. Med.* 2024), and hard bans on stale PMIDs and the `1,749 DOID` misnomer.

---

## Repository Layout
- `paper/` — Complete IEEE JBHI LaTeX source (`main_jbhi.tex`, `supplementary_jbhi.tex`, `references.bib`) and vector/300-DPI figures (`figures/`).
- `data/processed/` — Compact graph tables (`prescriptions.tsv`, `herbs.tsv`, `diseases.tsv`, edge tables, `labels_prescription_disease_clinical.tsv`, official splits, `llm_roles_qwen4_max.jsonl`, and `stage11_fair_per_herb_controls_qwen4_max.pt`).
- `results/` — Frozen `int16` 3-seed rank packs (`stage12`–`stage15`), complete uncapped study-ID recovery (`stage15_v12_revision/full_evidence_ids_all1744.tsv`), source-disjoint 5-fold splits, bilingual/English study ledgers, real `seed=2026` Table S8 audit, and copyright-safe blinded human-audit templates.
- `pipeline/` & `src/` — Reference end-to-end data harvesting, LLM extraction, training, retraining, and audit scripts (`pipeline/01–04`, `src/stage2–15`).
- `CHECKSUMS.sha256` — Complete SHA-256 manifest of all version-controlled files.

## Scope of Upstream Retraining
While `verify_all_tables_offline.py` runs 100% offline using only files in this release, full upstream retraining from scratch and some figure-generation scripts require larger raw/local inputs outside this curated archive—specifically the local embedding tensors (`stage8_holistic_controls_qwen4_max.pt`, `stage13_b2_untrunc_qwen4_max.pt`, `stage15c_mechanism_controls_qwen4_max.pt`), raw PubMed/ClinicalTrials JSON caches (`data/raw/clinical_cache/`), and optional raw English abstract caches—all of which can be regenerated via the included `pipeline/01–04` and `src/stage2–15` reference scripts with an OpenAI-compatible LLM/embedding endpoint.
