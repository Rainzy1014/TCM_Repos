# CommTCM-LLM: Whole-Formula Representations for Multi-Herb Prescription Repositioning

Official curated code, benchmark data, frozen three-seed rankings (including 5-fold CV and rebuilt uncapped-Temporal rank packs), candidate lists, and evidence-audit release accompanying the IEEE JBHI manuscript:

> **Whole-Formula Representations Improve Cold-Start Disease Ranking for Multi-Herb Prescription Repositioning: A Controlled Comparison and Retrospective Audit**  
> Run Zhu (`rainzy1617234498@outlook.com`), Beijing University of Agriculture, Beijing 102206, China  
> Release tag: `v1.1-jbhi-submission`

![CommTCM-LLM Framework](assets/fig1_framework.png)

---

## One-Command Offline Verification (Zero GPU, Zero Network, Zero API Keys)

```bash
python3 -B verify_all_tables_offline.py
```

The release provides frozen three-seed rankings, 5-fold CV and rebuilt uncapped-Temporal rank packs, candidate lists, evidence ledgers, and an offline verification script (`verify_all_tables_offline.py`, standard Python 3 + NumPy) that independently recomputes selected ranking metrics (verified within 4-decimal table rounding / `2e-4` tolerance) and validates key evidence-audit results:

1. **Tier 1 — Cryptographic Integrity & Verbatim Audit Ledgers:**
   - Verifies SHA-256 checksums for every version-controlled release file (`CHECKSUMS.sha256`, generated strictly from `git ls-files` with zero cached bytecode).
   - Direct scan of `5,176` serialized per-herb control texts (`0/5,176` missing canonical herbs) and untruncated `B2-untrunc` (`0/1,294` missing herbs, mean `202.3c`).
   - 896-pair twin audit (`514`/`403`/`316`) AND **100%-coverage Cold-Start 466-pair verbatim audit (`results/stage14_multi_reviewer_revision/cs466_full_verbatim_audit.tsv`)**: `606` PMIDs + `11` NCTs, `0` API errors, $\kappa_{\text{emp}}=0.816$, $\kappa_{\text{orig}}=0.842$, yielding `378` drop-wrong-formula (`70P`), `214` dual-empirical (`62P`), and `164` strict unmodified-original empirical (`58P`) pairs.
   - **Gen-1 Bilingual Study-Level Audit (`results/stage11_code_audit_revision/`):** `686` non-preprint candidate–record pairs (including `13` clinical trial registrations across `9` NCT IDs; `9` preprints excluded, `0` API errors, `301/301` exact literal quotes). WF vs. kNN unmodified original: EN `36 vs. 20` ($p=0.0231$), bilingual `50 vs. 27` (Holm `0.0143`), 20 uncapped formulas `25 vs. 8` ($p=0.0078$).
   - **Gen-2 Dedicated Uniform 3-Source English Audit (`results/stage12_round2_revision/`):** `0/243` channel errors, `2,175` non-preprint records in dedicated Gen-2 cache (zero Gen-1 import, `0` API errors, `84/84` grounded; all per-herb comparisons $p>0.4$).
   - **Stage 14A Uncapped PubMed Audit (`results/stage14_multi_reviewer_revision/`):** Full pagination across all 26 capped formulas (1986–2027) + removing the non-*in-silico* fallback filter (`0/1,744` pairs lost) expands the corpus to `1,911` pairs (`+167`: `157` $\le 2022$) and shifts `86/907` Temporal pairs to $\le 2022$ (`91/907` earliest Electronic/PubDate), yielding rebuilt uncapped Temporal (`949/129/833` pairs, `228` test formulas).

2. **Tier 2 — Selected Offline Recomputation From Five `int16` 3-Seed Rank Packs:**
   - `results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz`
   - `results/stage12_round2_revision/stage12_ranks_part2_temp_homol_tt_int16.npz`
   - `results/stage13_round3_revision/stage13b_b2_untrunc_ranks_int16.npz`
   - `results/stage14_multi_reviewer_revision/stage14b_5fold_cv_297_ranks_int16.npz` (**5-fold CV across all 297 formulas + `A2-SetTransformer`**)
   - `results/stage14_multi_reviewer_revision/stage14b_uncapped_temporal_ranks_int16.npz` (**rebuilt uncapped Temporal 833 pairs**)
   - Recomputes 5-fold 297-formula CV (`B2` `0.2548` / `B2-untrunc` `0.2584` beat all 4 per-herb controls `0.1716`–`0.2263` in 5/5 folds, $p \le 1.3\times 10^{-5}$; kNN `0.2654`, $p=0.637$), rebuilt uncapped Temporal (`B2`/`B2-untrunc` `0.1952` beat per-herb `0.1450`–`0.1838` and kNN `0.1622`, $p=0.0105$), original Cold-Start & 100%-audited CS-466 tiers (`0.3023` / `0.2597` / `0.2757`), Architecture$\times$Text DiD, undirected comparison graph, and disease-clustered PPI.

3. **Tier 3 — Literal CNKI Quote Self-Test & Structured LaTeX Sync:**
   - Verifies all `188/188` CNKI core-journal quotes as exact raw substrings (plus negative corruption self-test), checks `33/33` cited BibTeX entries, pure ASCII LaTeX, zero `.pyc` in `CHECKSUMS.sha256`, and cell-level sync of Tables II, III, S5, and S8.

> **Scope Note:** All public Python scripts pass `py_compile` and AST undefined-name checks (reading API credentials solely from `LLM_API_KEY` / `LLM_API_BASE` environment variables). Full upstream retraining, certain plotting scripts, and raw English abstract quote verification rely on larger local datasets/caches not bundled in this curated release; optional raw English quote verification is supported via `--local-en-cache-dir <path>`.

---

## Repository Structure

```text
TCM_Repos/
├── verify_all_tables_offline.py   # Offline verification script (Python 3 + NumPy)
├── CHECKSUMS.sha256               # Git-tracked SHA-256 manifest (zero .pyc)
├── requirements.txt               # Python dependencies
├── data/processed/                # Five-layer molecular graph TSVs, splits, & 0%-drop control texts
├── pipeline/                      # Uncapped paginated harvesting & split construction scripts (01–04)
├── src/                           # Core CommTCM-LLM models, training, & Stage 11–14 audit scripts
├── results/                       # Curated final audit ledgers & 5 int16 3-seed rank packs
├── paper/                         # IEEE JBHI LaTeX sources (main + supp, 33 refs, 8 PDF figures)
├── paper_scripts/                 # Publication figure generation scripts (Fig. 1–4 & Fig. S3)
└── assets/                        # README preview figures
```

![Equal-Budget Retrospective Audit](assets/fig5_equal_budget_repositioning.png)

## License & Contact

Released under the MIT License ([LICENSE](LICENSE)). For questions or reproducibility inquiries, please contact Run Zhu (`rainzy1617234498@outlook.com`).
