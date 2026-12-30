# Verbatim LLM Prompts, Models, Decoding Parameters, & Adjudication Protocols (v1.6)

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

## 2. Zero-Drop Per-Herb Controls & Text Ablations `M1`–`M6` (`src/stage11a_build_fair_controls.py`, `src/stage17_v14_p0_fixes.py`, `src/stage19a_entity_disambiguation_and_clean_retrain.py`)

- **Single-Herb Summaries:** Each of the `494` canonical herbs is independently summarized once using `qwen4-max` (`T = 0.1`) from only its own canonical name and SymMap bio-attributes (`short_summary`, `full_summary`; zero formula context).
- **Zero-Drop Concatenation (`A1-cov-mech`, `A1-cov-full`, `A1-cov-rand`, `A1-untrunc`):** Prefixed with `"单味药功效汇总："`, every canonical herb name in `H_p` is reserved before distributing remaining character budget across core efficacy clauses (guaranteeing `0/5,176` missing canonical herbs). `A1-untrunc` concatenates every herb's complete `short_summary` with zero length truncation (`mean 219.5c > B2 192.6c / B2-untrunc 202.3c`).
- **Controlled Text Ablations (`M1`–`M5`, archived in `results/stage17_v14_revision/stage17_m1_m5_verified_texts.jsonl`; `M6` archived in `results/stage19_v16_revision/stage19a_m6_style_matched_per_herb_texts.jsonl`):**
  - `M1`: Rewrites all 783 herb/role-bearing `macro_mechanism` texts to `0/1,294` canonical herb names and `0/1,294` role terms (`121.65c`).
  - `M2`: Deranges role tags within the exact same top-8 herbs across 1,282 formulas (`0` herb/length changes).
  - `M3`: Swaps synergy-pair endpoints strictly within each formula's explicit herb set (`1,095` swapped, `199` unswappable; `0` additions, `0` losses across `1,294/1,294`).
  - `M4`: Retains role-tagged herbs and synergy pairs while deleting `macro_mechanism` (`68.18c`).
  - `M5`: Retains own herbs/pairs while swapping `macro_mechanism` from a length-matched, Jaccard-minimized, herb/role-scrubbed `M1` donor (`0/1,294` donor herbs, mean Jaccard `0.0000`, mean length diff `0.61c`).
  - **`M6` (New v1.6 Style- & Length-Matched Per-Herb Cohesive Prose Control, `qwen4-max`, `T = 0.0`, `mean 133.84c`, `0/1,294` formula name hits):** Compresses each formula's complete `A1-untrunc` single-herb summary strictly into one cohesive Chinese paragraph while explicitly forbidding formula naming, disease naming, Jun-Chen-Zuo-Shi role assignment, or unstated synergy inference.

**Verbatim `M6` System Prompt:**
```text
你是一名严谨的中药文本编辑。给定一段由多味单味草药独立功效简单拼接而成的文本，请你严格只基于输入文本中已给出的单味药功效信息，将其改写压缩为一段 100~150 字的连贯中文概述。
【严格禁止项】：
1. 严禁推测、识别或写出任何经典古方名称；
2. 严禁推断或添加输入中未出现的具体西医疾病名称或临床适应证；
3. 严禁编造君臣佐使配伍角色或方剂级配伍协同机制；
4. 仅对输入中各单味药已列出的功效进行去重、归纳与流畅衔接。
请直接输出一段纯中文段落，不要加标题或多余说明。
```

---

## 3. Clean Zero-Empty-List Masked-Name Recognition Probe (`src/stage19b_recog297_zero_empty_and_top5_did.py`)

- **Model & Decoding:** `qwen4-max`, `temperature = 0.0`, `max_tokens = 220`, deterministic sorted canonical Chinese herb list (`sorted_cn`), up to `6` retries with strict schema enforcement guaranteeing **`297/297` valid 5-guess responses (`0` empty lists)** (`216/297` [72.7%] Top-1, `255/297` [85.9%] Top-5; Dev-30 stability `27/30` Top-1, `29/30` Top-5, `28/30` exact Top-1 agreement with early `stage10a` sorted probe vs. legacy `stage18b` unsorted probe `20/30` with `6` empty lists).

**Verbatim System Prompt:**
```text
你是中医方剂学专家。用户只提供一份匿名化编号和按字典序排列的原始药味列表（不含方剂名）。请仅根据药味组成猜测该方剂最可能的5个经典方剂中文名称（按可能性从高到低排序，必须恰好给出5个不重复的方剂名）。严格返回 JSON：{"top5_guesses": ["方名1", "方名2", "方名3", "方名4", "方名5"]}。
```

---

## 4. Composition-Aware Formula Substring Entity Disambiguation (`src/stage19a_entity_disambiguation_and_clean_retrain.py`)

- **Scope & Judges:** Audited all `203` CN-substring same-disease pairs across `26` short-name risk formulas in the 1,911-pair corpus (`368/368` non-empty PubMed abstracts + `5` NCTs fetched, `0` errors) using dual models (`qwen4-max` + `deepseek-v3`, `T = 0.0`, `max_tokens = 320`, `kappa_collision = 0.8558`). Dual-confirmed substring collisions (`160/203`, including `34/34` `p=1066` *Buxue Tang* -> *Danggui Buxue Tang*) were removed to yield entity-cleaned `1,623`-pair (`1,744`-base) and `1,751`-pair (`1,911`-base) corpora (`296` formulas).

**Verbatim System Prompt:**
```text
You are a strict Traditional Chinese Medicine (TCM) entity-disambiguation auditor.
A short-name target formula (e.g., Buxue Tang, 8 herbs: Danshen, Danggui, Mutong...) can falsely match papers studying a longer-name DIFFERENT formula (e.g., Danggui Buxue Tang, 2 herbs: Huangqi + Danggui) because the short Chinese/pinyin name is a substring of the longer name.
Given the Target Formula's EXACT canonical name AND canonical herb composition, the colliding Longer Formula's name AND herb composition, and the study Title/Abstract(s), classify whether the retrieved study/studies actually investigate:
- "longer_superstring_formula": the study investigates the LONGER formula (or another distinct longer-name formula containing the target string), NOT the short-name target formula's composition.
- "target_short_formula": the study explicitly investigates the target short-name formula itself (matching its name and/or composition, not just a superstring formula).
- "both_separate_arms": the study explicitly tests BOTH distinct formulas as separate intervention arms.
- "ambiguous_or_neither": insufficient information or neither formula is tested.
Return STRICT JSON only: {"verdict": "...", "evidence_quote": "15-90 char verbatim snippet from Title/Abstract", "reason": "brief reason"}.
```

---

## 5. CS-466 Verbatim Source-Text Label Audit (`src/stage14c_audit_all466_coldstart_and_blind_sheet.py`)

- **Judges & Decoding:** Independent dual-model adjudication (`qwen4-max` + `deepseek-v3`, `temperature = 0.0`, `max_tokens = 350`, up to `4` retries, `0` API errors). Consensus requires both models to return `formula_match == "exact_original"`, `disease_match == "primary_target"`, and `evidence_type in ("human_clinical", "animal_invivo")`, plus programmatic substring quote verification.

---

## 6. Composition-Aware, Superstring-Rejecting Blinded Study Adjudication (Gen-3 5-Arm & Gen-4 Truly Train-Unseen 5-Arm: `src/stage19c_gen3_5arm_cleaned_and_gen4_truly_unseen.py`)

- **Judges, Decoding, & Deterministic Safety Gate:** Independent dual-model blinded adjudication (`qwen4-max` + `deepseek-v3`, `temperature = 0.0`, `max_tokens = 320`, `0` API errors; preprints deterministically excluded). Unlike legacy Gen-3, every prompt provides the candidate formula's **canonical herb composition** and known longer-name superstring confusers; any record matching a distinct superstring formula without explicit target-formula composition or arm separation is rejected (`wrong_formula_or_absent`), reinforced by a deterministic post-judge superstring safety gate.

**Verbatim System Prompt:**
```text
You are a rigorous biomedical and Traditional Chinese Medicine (TCM) evidence adjudicator.
You are evaluating ONE SINGLE published record for a candidate (Target Formula, Target Disease) pair, strictly blinded to which model nominated this pair.
CRITICAL ENTITY-IDENTITY RULE:
We provide the Target Formula's EXACT canonical name AND canonical herb composition.
If the record studies a DIFFERENT, longer-name formula whose name merely contains the Target Formula as a substring (e.g., studying 2-herb Danggui Buxue Tang [Huangqi+Danggui] when the Target Formula is 8-herb Buxue Tang [Danshen+Danggui+Mutong+...], or Taohong Siwu Tang when Target is Siwu Tang, or Longdan Xiegan Tang when Target is Xiegan Tang), you MUST classify formula_regimen as "wrong_formula_or_absent" and qualifying as false!
Apply STRICT criteria to THIS SINGLE RECORD ONLY:
1. formula_regimen: "original_monotherapy" | "original_addon_comb" | "modified_jiajian" | "combined_other_formula" | "wrong_formula_or_absent"
2. disease_match: "primary_target" | "secondary_or_complication" | "unrelated"
3. evidence_level: "human_clinical" | "animal_invivo" | "trial_reg_only" | "non_qualifying"
4. qualifying: true ONLY IF disease_match == "primary_target" AND formula_regimen != "wrong_formula_or_absent" AND evidence_level in ("human_clinical", "animal_invivo", "trial_reg_only").
5. verbatim_quote: copy ONE exact verbatim phrase (15-90 characters, untouched substring directly copied word-for-word from Title or Abstract) proving your decision.
Return ONLY valid JSON.
```
