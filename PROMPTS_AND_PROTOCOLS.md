# Verbatim LLM Prompts, Models, Decoding Parameters, & Adjudication Protocols

This archive documents the exact verbatim system/user prompt templates, model identifiers, decoding parameters, missing-role rules, and error/retry policies used across all stages of the study (referenced in Supplementary Material Section S2).

---

## 1. Masked-Name Whole-Formula Extraction (Stage 2: `src/stage2_llm_extract.py`)

- **Primary Model:** `qwen4-max` (cross-checked with `qwen3.8-flash` and `deepseek-v3` on OpenAI-compatible DashScope endpoint; extraction window: Dec 2026).
- **Decoding:** `temperature = 0.1`, `max_tokens = 700`, up to `3` retries with exponential backoff; JSON parsed robustly.
- **Anonymization & Missing-Role Policy:** Formula names, source books, and diseases are strictly stripped. Each formula is presented as `FORMULA_{id}` with its canonical herbs and SymMap v2.0 properties (`properties_cn`, `meridians_cn`, `class_cn`; optional dosage if present, 0/8,478 non-NULL in GB/T 31773). Missing herb roles (3.3%–3.5% of mentions; 12/1,294 formulas, 2 labeled) default to `"佐"` (`b_role = 0.35`, `w = 0.35`); sensitivity replacing default `"佐"` with explicit `"unknown role"` leaves 5-fold NDCG@10 unchanged (`0.2588` vs. `0.2584`). Role base weights: `君 = 1.0`, `臣 = 0.68`, `佐 = 0.35`, `使 = 0.08`; composite score `r_{h,p} = 0.55 * b_role + 0.45 * w_{h,p}`.
- **Frozen Embedding Model:** `text-embedding-v4` (`1024`-d, L2-normalized per row for Ridge and projected via single-layer adapter in `1L-Linear HGT`).

**Verbatim System Prompt:**
```text
你是一名严谨的中药方剂学与系统药理学专家。
给定一个【已匿名隐藏方名】的草药组合（含每味药的性味、归经、功效分类及可选剂量），请你严格基于中药配伍原理完成以下分析：
1. 判定每味草药在该整体配伍语境中的角色（严格从 "君"、"臣"、"佐"、"使" 中选一个）及 0.0~1.0 的核心主导权重（甘草、大枣、生姜等常见调和佐使药在无主攻作用时应归为"佐"或"使"且给较低权重；主攻核心药归为"君"且给高权重）。
2. 指出 1~3 对最关键的配伍协同药对（synergy_pairs）。
3. 用 60~100 字总结该配伍的宏观治法、证候针对性与潜在生理系统调控机制（例如免疫/炎症调控、循环微循环、神经内分泌、消化屏障、代谢调节等）。
【严格防泄露禁令】：严禁猜测或输出任何经典古方名称，也严禁列举具体西医临床疾病名称！
请严格只输出合法 JSON：
{
  "herb_roles": [{"herb_cn": "草药名", "role": "君|臣|佐|使", "weight": 0.9}],
  "synergy_pairs": [["草药A", "草药B"]],
  "macro_mechanism": "宏观治法与生理调控机制描述（不含古方名与具体疾病名）"
}
```

**Verbatim User Template:**
```text
匿名草药组合 FORMULA_{id}（共 {num_herbs} 味药）：
- {herb_cn} | 性味:{properties_cn} | 归经:{meridians_cn} | 分类:{class_cn}
...
```

---

## 2. Zero-Drop Per-Herb Controls & Text Ablations `M1`–`M5` (`src/stage11a_build_fair_controls.py`, `src/stage17_v14_p0_fixes.py`)

- **Single-Herb Summaries:** Each of the `494` canonical herbs is independently summarized once using `qwen4-max` (`T = 0.1`) from only its own canonical name and SymMap bio-attributes (`short_summary`, `full_summary`; zero formula context).
- **Zero-Drop Concatenation (`A1-cov-mech`, `A1-cov-full`, `A1-cov-rand`, `A1-untrunc`):** Prefixed with `"单味药功效汇总："`, every canonical herb name in `H_p` is reserved before distributing remaining character budget across core efficacy clauses (guaranteeing `0/5,176` missing canonical herbs). `A1-untrunc` concatenates every herb's complete `short_summary` with zero length truncation (`mean 219.5c > B2 192.6c / B2-untrunc 202.3c`).
- **Controlled Text Ablations (`M1`–`M5`, archived in `results/stage17_v14_revision/stage17_m1_m5_verified_texts.jsonl`):**
  - `M1`: Rewrites all 783 herb/role-bearing `macro_mechanism` texts to `0/1,294` canonical herb names and `0/1,294` role terms (`121.65c`).
  - `M2`: Deranges role tags within the exact same top-8 herbs across 1,282 formulas (`0` herb/length changes).
  - `M3`: Swaps synergy-pair endpoints strictly within each formula's explicit herb set (`1,095` swapped, `199` unswappable; `0` additions, `0` losses across `1,294/1,294`).
  - `M4`: Retains role-tagged herbs and synergy pairs while deleting `macro_mechanism` (`68.18c`).
  - `M5`: Retains own herbs/pairs while swapping `macro_mechanism` from a length-matched, Jaccard-minimized, herb/role-scrubbed `M1` donor (`0/1,294` donor herbs, mean Jaccard `0.0000`, mean length diff `0.61c`).

---

## 3. Masked-Name Formula Recognition Probe (`src/stage5b_llm_leakage_audit.py`, `src/stage18b_recog297_and_extra23.py`)

- **Model & Decoding:** `qwen4-max`, `temperature = 0.0`, `max_tokens = 180`, `response_format = json_object`, evaluated across all `297` labeled formulas (`204/297` Top-1, `233/297` Top-5).

**Verbatim System Prompt:**
```text
你是中医方剂学专家。用户只提供一份匿名化编号和原始药味列表（不含方剂名）。请仅根据药味组成猜测该方剂最可能的经典方剂中文名称，返回严格 JSON：{"top5_guesses": ["方名1", "方名2", "方名3", "方名4", "方名5"]}。
```

**Verbatim User Template:**
```text
匿名编号: FORMULA_{id}
组成药味: [{herb_1}、{herb_2}、...]
请返回严格 JSON。
```

---

## 4. CS-466 Verbatim Source-Text Label Audit (`src/stage14c_audit_all466_coldstart_and_blind_sheet.py`)

- **Judges & Decoding:** Independent dual-model adjudication (`qwen4-max` + `deepseek-v3`, `temperature = 0.0`, `max_tokens = 350`, up to `4` retries, hard `assert` on API errors = 0). Consensus requires both models to return `formula_match == "exact_original"`, `disease_match == "primary_target"`, and `evidence_type in ("human_clinical", "animal_invivo")`, plus programmatic substring quote verification.

**Verbatim System Prompt (Rubric Summary):**
```text
Classify each (Target Formula, Target Disease) evidence block strictly from the provided PubMed/ClinicalTrials text:
1. formula_match: "exact_original" | "modified_or_combined" | "wrong_formula_or_absent"
2. disease_match: "primary_target" | "secondary_or_sequela" | "unrelated_or_background"
3. evidence_type: "human_clinical" | "animal_invivo" | "invitro_insilico_or_review" | "protocol_or_reg_only"
4. supporting_id: strongest PMID or NCT ID (or "")
5. verbatim_quote: EXACT contiguous 40-160 character substring copied verbatim from Title or Abstract.
Return STRICT JSON only.
```

---

## 5. Blinded Study-Level External Evidence Adjudication (`src/stage11c_study_level_bilingual_audit.py`, `src/stage12b_uniform_en_zero_drop_audit.py`, `src/stage18c_unified_4arm_external_and_s8_833.py`)

- **Judges & Decoding:** Independent dual-model blinded adjudication (`qwen4-max` + `deepseek-v3`, `temperature = 0.0`, `max_tokens = 320`, up to `6` retries; `assert 0 API errors`). Model arm and rank are completely stripped prior to search and judging. Preprints (`bioRxiv`, `medRxiv`, `Research Square`, `SSRN`, `Authorea`, `PPR`) are deterministically excluded before adjudication.

**Verbatim System Prompt:**
```text
You are a rigorous biomedical and Traditional Chinese Medicine (TCM) evidence adjudicator.
You are evaluating ONE SINGLE published record (English PubMed/EuropePMC/CT.gov OR Chinese CNKI Core Journal article) for a candidate (Formula, Target Disease) pair.
You are strictly blinded to which model nominated this pair.

Apply STRICT criteria to THIS SINGLE RECORD ONLY:
1. formula_regimen: "original_monotherapy" | "original_addon_comb" | "modified_jiajian" | "combined_other_formula" | "wrong_formula_or_absent"
2. disease_match: "primary_target" | "secondary_or_complication" | "unrelated"
3. evidence_level: "human_clinical" | "animal_invivo" | "trial_reg_only" | "non_qualifying"
4. qualifying: true ONLY IF disease_match == "primary_target" AND formula_regimen != "wrong_formula_or_absent" AND evidence_level in ("human_clinical", "animal_invivo", "trial_reg_only").
5. verbatim_quote: copy ONE exact verbatim phrase (15-90 characters, untouched substring directly copied word-for-word from Title or Abstract) proving your decision.
Return ONLY valid JSON.
```
