# CommTCM-LLM: Whole-Formula Representations for Multi-Herb Prescription Repositioning

Official curated code, benchmark data, frozen three-seed rankings, candidate lists, and evidence-audit release accompanying the IEEE JBHI manuscript:

> **Whole-Formula Representations Improve Cold-Start Disease Ranking for Multi-Herb Prescription Repositioning: A Controlled Comparison and Retrospective Audit**  
> Run Zhu (`rainzy1617234498@outlook.com`), Beijing University of Agriculture, Beijing 102206, China  
> Release tag: `v1.0-jbhi-submission`

![CommTCM-LLM Framework](assets/fig1_framework.png)

---

## One-Command Offline Verification (Zero GPU, Zero Network, Zero API Keys)

```bash
python3 -B verify_all_tables_offline.py
```

The release provides frozen three-seed rankings, candidate lists, evidence ledgers, and an offline verification script (`verify_all_tables_offline.py`, standard Python 3 + NumPy) that independently recomputes selected ranking metrics (verified within 4-decimal table rounding / `2e-4` tolerance) and validates key evidence-audit results:

1. **Tier 1 — Cryptographic Integrity & Verbatim Audit Ledgers:**
   - Verifies SHA-256 checksums for every version-controlled release file (`CHECKSUMS.sha256`, generated strictly from `git ls-files` with zero cached bytecode).
   - Direct scan of `5,176` serialized per-herb control texts (`0/5,176` missing canonical herbs) and untruncated `B2-untrunc` (`0/1,294` missing herbs, mean `202.3c`).
   - 896-pair 3-tier verbatim twin audit (`514` text-verified / `403` dual-empirical / `316` strict unmodified-original empirical; `11` `deepseek-v3` MISSING; `102` Cold-Start dual-wrong/substring labels).
   - **Gen-1 Bilingual Study-Level Audit (`results/stage11_code_audit_revision/`):** `695` retrieved $\to$ `9` preprints deterministically excluded $\to$ **`686` non-preprint candidate–record pairs (including 13 clinical trial registrations across 9 NCT IDs; `0` API errors; `301/301` exact literal quotes; $\kappa_{\text{qual}}=0.8338$, $\kappa_{\text{orig}|\text{qual}}=0.9748$)**. WF vs. kNN: EN original **`36 vs. 20`** (exact sign-flip $p=0.0231$); bilingual all **`55 vs. 33`** (Holm $0.0181$); bilingual unmodified-original **`50 vs. 27`** (Holm $0.0143$; Pre-2023 `38 vs. 20`; Post-2022 `12 vs. 7`; frozen outside-1,744 `38 vs. 21`, Pre-2023 `31 vs. 17`, $p=0.0044$; excluding 2 `trial_reg_only` records leaves `55/33` and `50/27` unchanged).
   - **Gen-2 Dedicated Uniform 3-Source English Audit (`results/stage12_round2_revision/`):** `0/243` channel errors, `9` zero-record pairs, `2,198` retrieved $\to$ `23` preprints excluded $\to$ **`2,175` non-preprint records in a dedicated Gen-2 cache (zero Gen-1 judge import; `0` API errors; `279` with stored SHA-256 text hashes; $\kappa_{\text{qual}}=0.8645$, `84/84` grounded)**. WF vs. `A1-cov` `8 vs. 7`, `A1-untrunc` `8 vs. 4`, `A2-AttnPool` `17 vs. 16` original (`18 vs. 16` all; all $p > 0.4$).
   - **Table S8 Seed=2026 Provenance & Dual-Qualifying Live PMID Audit (`results/stage13_round3_revision/`):** Verifies exact `seed=2026` 30-pair draw from 907 Temporal ($\ge 2023$) pairs and NCBI EFetch live audit across all `151` distinct dual-qualifying PMIDs (of `1,657` distinct non-preprint PMIDs) + `15` Table S8/reference entries (`166` distinct PMIDs, `207` rows: `0` missing, `0` preprints, `0` title mismatches).

2. **Tier 2 — Selected Offline Recomputation From Three `int16` 3-Seed Rank Packs:**
   - `results/stage12_round2_revision/stage12_ranks_part1_cs_warm_int16.npz`
   - `results/stage12_round2_revision/stage12_ranks_part2_temp_homol_tt_int16.npz`
   - `results/stage13_round3_revision/stage13b_b2_untrunc_ranks_int16.npz`
   - Recomputes Cold-Start (`B2` `0.3023`, `B2-untrunc` `0.3012`, `A1-cov` `0.2309`, `A1-untrunc` `0.2389`, `A2-AttnPool` `0.2417`, `Herb-IDF kNN` `0.2888`), Clean-Test (`Drop-102` `0.2903`/`0.2894`, `Strict T316` `0.1959`/`0.1982`, train-unseen diseases `0/32`), Formula-Size strata (`>8` vs. `<=8` herbs), Architecture$\times$Text DiD (`+0.0737`/`+0.0620`), undirected formula-comparison graph (`9` components, `48` triangles, `185/198` giant), and disease-clustered PPI ($p=0.0313/0.0469$).

3. **Tier 3 — Literal CNKI Quote Self-Test & Structured LaTeX Table Sync:**
   - Verifies all `188/188` CNKI core-journal quotes as exact raw substrings (plus negative corruption self-test), checks `33/33` cited BibTeX entries, pure ASCII LaTeX, zero `.pyc` in `CHECKSUMS.sha256`, and structured cell-level sync of Tables II, S5, and S8.

> **Scope Note:** Upstream model training, certain plotting scripts, and raw English abstract quote verification rely on larger local datasets/caches not bundled in this curated release; optional raw English quote verification is supported via `--local-en-cache-dir <path>`.

---

## Repository Structure

```text
TCM_Repos/
├── verify_all_tables_offline.py   # Offline verification script (Python 3 + NumPy)
├── CHECKSUMS.sha256               # Git-tracked SHA-256 manifest (zero .pyc)
├── requirements.txt               # Python dependencies
├── data/processed/                # Five-layer molecular graph TSVs, splits, & 0%-drop control texts
├── pipeline/                      # Data harvesting & split construction scripts (01–04)
├── src/                           # Core CommTCM-LLM models, training, & Stage 11–13 audit scripts
├── results/                       # Curated final audit ledgers & 3 int16 3-seed rank packs
├── paper/                         # IEEE JBHI LaTeX sources (main + supp, 33 refs, 8 PDF figures)
├── paper_scripts/                 # Publication figure generation scripts (incl. Fig. 1–4 & Fig. S3)
└── assets/                        # README preview figures
```

![Equal-Budget Retrospective Audit](assets/fig5_equal_budget_repositioning.png)

## License & Contact

Released under the MIT License ([LICENSE](LICENSE)). For questions or reproducibility inquiries, please contact Run Zhu (`rainzy1617234498@outlook.com`).
