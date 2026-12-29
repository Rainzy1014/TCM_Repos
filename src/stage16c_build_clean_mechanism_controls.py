"""
Stage 16C: Construct & Embed 5 Strictly Verified, Zero-Confound Mechanism Controls
==================================================================================
Fixes both confounding issues identified in v1.2 independent peer review:
  1. M1_StrictPureMech: Removes ALL canonical herb names (all 494 herbs, len>=2),
     common TCM herb abbreviations appearing in each formula, and ALL Jun/Chen/Zuo/Shi
     role vocabulary via targeted LLM de-lexicalization (for formulas whose raw
     macro_mechanism contained herb or role terms) + deterministic verification asserting
     0/1,294 canonical herb hits and 0/1,294 role terms!
  2. M2_PureRolePerm: Keeps EXACT same hr8 herbs, EXACT same synergy_pairs, EXACT same
     macro_mechanism, and EXACT same character length; ONLY permutes Jun/Chen/Zuo/Shi
     role tags within hr8 (0/1,294 explicit herb-set changes!).
  3. M3_PurePairPerm: Keeps EXACT same hr8 herbs+roles and EXACT same macro_mechanism;
     ONLY replaces synergy pairs with distinct pairs drawn strictly from the formula's
     OWN explicit herb set (hr8 U orig_pairs) so 0/1,294 new herb names are introduced!
  4. M4_StructOnly_NoMech: Keeps ONLY the structured role-tagged herbs + synergy pairs,
     deleting the free-text macro_mechanism completely.
  5. M5_CrossFormulaMechSwap: Keeps the formula's EXACT structured role-tagged herbs +
     synergy pairs, but swaps macro_mechanism with a DIFFERENT formula matched on herb
     count and mechanism text length (low herb Jaccard <= 0.15 when available).

All 5 controls are embedded with the identical frozen `text-embedding-v4` API and saved to
`data/processed/stage16c_clean_mechanism_qwen4_max.pt` (portable relative paths!).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import torch

ROOT = Path(os.environ.get("TCM_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / "src"))

from stage2_llm_extract import batch_embed, load_api_config

PROC_DIR = ROOT / "data/processed"
OUT_PT = PROC_DIR / "stage16c_clean_mechanism_qwen4_max.pt"
SCRUB_CACHE = ROOT / "results/stage16_v13_revision/m1_strict_pure_mech_scrub_cache.jsonl"
SCRUB_CACHE.parent.mkdir(parents=True, exist_ok=True)

ROLE_TERM_RE = re.compile(r"(为君|为臣|为佐|为使|君药|臣药|佐药|使药|君臣佐使|作君|作臣|作佐|作使|居君|佐以|使以)")


def call_chat_scrub(base: str, headers: dict, text: str, forbidden_herbs: List[str], model: str = "qwen4-max") -> str:
    url = base.rstrip("/") + "/chat/completions"
    prompt = (
        "请将下面这段中医方剂的宏观治法与生理调控机制改写为纯治法与现代生理病理调控描述。\n"
        "严格要求：\n"
        "1. 删除所有具体中药材名称及其简称（绝对禁止出现以下词及任何其他草药名："
        + "、".join(forbidden_herbs)
        + "）；\n"
        "2. 删除所有“君、臣、佐、使、为君、君药、协同药对、配伍”等角色与配伍层级措辞；\n"
        "3. 保留原有的治法原则与生理/病理调控通路语义，字数与原文大致相近（约80-150字）；\n"
        "4. 只输出改写后的纯文本，不要任何解释、标题或引号。\n\n"
        f"原文：{text}"
    )
    payload = json.dumps({
        "model": model,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=45) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                out = obj["choices"][0]["message"]["content"].strip()
                out = re.sub(r"^[「\"'“]+|[」\"'”]+$", "", out).strip()
                if out:
                    return out
        except Exception as e:
            time.sleep(1.5 * (attempt + 1))
    return ""


def deterministic_clean(text: str, all_herbs_sorted: List[str]) -> str:
    s = text
    # Strip any remaining canonical herb name (>=2 chars, longest first)
    for h in all_herbs_sorted:
        if len(h) >= 2 and h in s:
            s = s.replace(h, "相关成分")
    # Strip any remaining role vocabulary
    s = ROLE_TERM_RE.sub("", s)
    s = re.sub(r"[君臣佐使][药位]", "核心", s)
    s = re.sub(r"(相关成分[、，和与及]*)+", "相关成分", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    t0 = time.time()
    g = torch.load(PROC_DIR / "benchmark_graph_compact.pt", map_location="cpu", weights_only=False)
    n_p = g["num_nodes"]["p"]
    h_names = g["h_names_cn"]
    all_herbs_sorted = sorted({str(h).strip() for h in h_names if len(str(h).strip()) >= 2}, key=len, reverse=True)

    anon = {r["node_idx"]: r for r in map(json.loads, (PROC_DIR / "anonymized_formulas_for_llm.jsonl").read_text().splitlines()) if r}
    roles_map = {r["node_idx"]: r for r in map(json.loads, (PROC_DIR / "llm_roles_qwen4_max.jsonl").read_text().splitlines()) if r}
    p_herbs = {i: {h["herb_cn"] for h in anon[i]["herbs"]} for i in range(n_p)}

    # ==========================================================================
    # 1. Build M1_StrictPureMech (ZERO canonical herb names, ZERO role terms!)
    # ==========================================================================
    scrub_cache: Dict[int, str] = {}
    if SCRUB_CACHE.exists():
        for line in SCRUB_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                scrub_cache[int(o["p_idx"])] = o["clean_mech"]

    raw_mechs = [str(roles_map.get(i, {}).get("macro_mechanism", "")).strip() for i in range(n_p)]
    need_scrub = []
    for i in range(n_p):
        m = raw_mechs[i]
        has_herb = any(h in m for h in all_herbs_sorted)
        has_role = bool(ROLE_TERM_RE.search(m))
        if (has_herb or has_role) and i not in scrub_cache:
            # Also list own herbs (including 2+ char)
            own = sorted(p_herbs[i])
            matched = [h for h in all_herbs_sorted if h in m]
            forb = sorted(set(own) | set(matched))
            need_scrub.append((i, m, forb))

    print(f"[M1] Total formulas needing herb/role scrubbing: {len(need_scrub)} (cached: {len(scrub_cache)})", flush=True)
    base, headers = load_api_config()
    if need_scrub:
        def worker(item):
            i, m, forb = item
            rewritten = call_chat_scrub(base, headers, m, forb, model="qwen4-max")
            if not rewritten:
                rewritten = deterministic_clean(m, all_herbs_sorted)
            else:
                # Guarantee zero residual canonical herb or role words even if LLM slipped
                if any(h in rewritten for h in all_herbs_sorted) or ROLE_TERM_RE.search(rewritten):
                    rewritten = deterministic_clean(rewritten, all_herbs_sorted)
            return i, rewritten

        done = 0
        with SCRUB_CACHE.open("a", encoding="utf-8") as fw:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for i, cm in ex.map(worker, need_scrub):
                    scrub_cache[i] = cm
                    fw.write(json.dumps({"p_idx": i, "clean_mech": cm}, ensure_ascii=False) + "\n")
                    fw.flush()
                    done += 1
                    if done % 100 == 0 or done == len(need_scrub):
                        print(f"  Scrubbed {done}/{len(need_scrub)}...", flush=True)

    m1_texts = []
    for i in range(n_p):
        m = scrub_cache.get(i, raw_mechs[i])
        if any(h in m for h in all_herbs_sorted) or ROLE_TERM_RE.search(m):
            m = deterministic_clean(m, all_herbs_sorted)
        txt = f"宏观治法与生理调控机制：{m}" if m else "宏观治法与生理调控机制：整体协同调控。"
        # HARD ASSERTIONS: ZERO canonical herb names (len>=2) & ZERO role terms across ALL 1,294 formulas!
        bad_h = [h for h in all_herbs_sorted if h in txt]
        assert not bad_h, f"Formula {i} M1 still contains canonical herbs: {bad_h}"
        assert not ROLE_TERM_RE.search(txt), f"Formula {i} M1 still contains role term: {txt}"
        m1_texts.append(txt)
    print(f"[M1] VERIFIED 0/1,294 canonical herb names & 0/1,294 role terms! Mean len={np.mean([len(t) for t in m1_texts]):.2f}c", flush=True)

    # ==========================================================================
    # 2-5. Build M2 (PureRolePerm), M3 (PurePairPerm), M4 (StructOnly), M5 (CrossMechSwap)
    # ==========================================================================
    rng = random.Random(20261229)
    b2_orig_texts = []
    m2_texts, m3_texts, m4_texts = [], [], []
    struct_prefixes = []
    n_m2_permuted, n_m3_permuted = 0, 0

    for i in range(n_p):
        rm = roles_map.get(i, {})
        mech = raw_mechs[i]
        hr_list = [h for h in (rm.get("herb_roles", []) if isinstance(rm.get("herb_roles"), list) else []) if h.get("herb_cn")]
        hr8 = hr_list[:8]
        orig_role_str = "、".join(f"{str(h.get('herb_cn')).strip()}({str(h.get('role')).strip()})" for h in hr8)
        if not orig_role_str:
            orig_role_str = "、".join(h["herb_cn"] for h in anon[i]["herbs"][:8])
        syn_pairs = [sp for sp in (rm.get("synergy_pairs", []) if isinstance(rm.get("synergy_pairs"), list) else []) if isinstance(sp, list)][:3]
        orig_syn_str = "；".join("+".join(map(str, sp)) for sp in syn_pairs)

        struct_prefix = f"核心配伍角色：{orig_role_str}。协同药对：{orig_syn_str}。"
        struct_prefixes.append(struct_prefix)
        b2_orig_texts.append(f"{struct_prefix}宏观治法与生理调控机制：{mech}")
        m4_texts.append(struct_prefix)

        # M2: PureRolePerm — EXACT same herbs, EXACT same synergy_pairs, EXACT same mech, ONLY roles permuted!
        if hr8:
            herbs8 = [str(h.get("herb_cn")).strip() for h in hr8]
            roles8 = [str(h.get("role", "佐")).strip() for h in hr8]
            perm_roles = roles8[:]
            if len(set(roles8)) >= 2:
                best_p, best_d = roles8[:], -1
                for _ in range(40):
                    cand = roles8[:]
                    rng.shuffle(cand)
                    d = sum(a != b for a, b in zip(cand, roles8))
                    if d > best_d:
                        best_d, best_p = d, cand
                    if d == len(roles8):
                        break
                perm_roles = best_p
                if best_d > 0:
                    n_m2_permuted += 1
            m2_role_str = "、".join(f"{h}({r})" for h, r in zip(herbs8, perm_roles))
        else:
            m2_role_str = orig_role_str
        m2_txt = f"核心配伍角色：{m2_role_str}。协同药对：{orig_syn_str}。宏观治法与生理调控机制：{mech}"
        assert len(m2_txt) == len(b2_orig_texts[-1]), f"M2 length mismatch at {i}"
        m2_texts.append(m2_txt)

        # M3: PurePairPerm — EXACT same herbs+roles & mech, ONLY synergy_pairs replaced strictly within explicit herb pool!
        explicit_pool = sorted({str(h.get("herb_cn")).strip() for h in hr8} | {str(x).strip() for sp in syn_pairs for x in sp if str(x).strip()})
        orig_syn_sets = {frozenset(str(x).strip() for x in sp) for sp in syn_pairs}
        if syn_pairs and len(explicit_pool) >= 2:
            all_pairs = [(explicit_pool[a], explicit_pool[b]) for a in range(len(explicit_pool)) for b in range(a + 1, len(explicit_pool))]
            non_orig = [pr for pr in all_pairs if frozenset(pr) not in orig_syn_sets]
            pool = non_orig if len(non_orig) >= len(syn_pairs) else all_pairs
            chosen = rng.sample(pool, min(len(syn_pairs), len(pool)))
            m3_syn_str = "；".join(f"{a}+{b}" for a, b in chosen)
            if non_orig:
                n_m3_permuted += 1
        else:
            m3_syn_str = orig_syn_str
        m3_txt = f"核心配伍角色：{orig_role_str}。协同药对：{m3_syn_str}。宏观治法与生理调控机制：{mech}"
        m3_texts.append(m3_txt)

    # Hard verify ZERO explicit herb-set additions in M2 and M3!
    for i in range(n_p):
        rm = roles_map.get(i, {})
        hr8 = [str(h.get("herb_cn")).strip() for h in (rm.get("herb_roles", []) or [])[:8] if h.get("herb_cn")]
        if not hr8:
            hr8 = [h["herb_cn"] for h in anon[i]["herbs"][:8]]
        orig_set = set(hr8) | {str(x).strip() for sp in (rm.get("synergy_pairs", []) or [])[:3] if isinstance(sp, list) for x in sp}
        for label, txt in [("M2", m2_texts[i]), ("M3", m3_texts[i])]:
            tag, prs = txt.split("。宏观治法与生理调控机制：")[0].split("。协同药对：")
            cur = {x.split("(")[0] for x in tag.split("：", 1)[1].split("、") if x}
            cur.update(x for x in re.split("[；+]", prs) if x)
            if label == "M2":
                assert cur == orig_set, f"M2 changed herb set at {i}: {cur ^ orig_set}"
            else:
                assert cur <= orig_set, f"M3 introduced outside herb at {i}: {cur - orig_set}"

    # M5: CrossFormulaMechSwap — matched on herb count and mechanism length, low herb Jaccard (<=0.15 preferred)
    m5_texts = []
    m5_donor_jacc = []
    m5_len_diffs = []
    for i in range(n_p):
        hi = p_herbs[i]
        li = len(raw_mechs[i])
        best_j, best_cost = None, 1e18
        for j in range(n_p):
            if j == i or not raw_mechs[j]:
                continue
            hj = p_herbs[j]
            jac = len(hi & hj) / max(1, len(hi | hj))
            # Prefer near-zero herb overlap + matched herb count + matched mech length
            cost = (1000.0 if jac > 0.15 else 0.0) + 50.0 * jac + 3.0 * abs(len(hi) - len(hj)) + 0.5 * abs(li - len(raw_mechs[j]))
            if cost < best_cost:
                best_cost = cost
                best_j = j
        donor = best_j if best_j is not None else ((i + 1) % n_p)
        m5_donor_jacc.append(len(hi & p_herbs[donor]) / max(1, len(hi | p_herbs[donor])))
        m5_len_diffs.append(abs(li - len(raw_mechs[donor])))
        m5_texts.append(f"{struct_prefixes[i]}宏观治法与生理调控机制：{raw_mechs[donor]}")

    print(
        f"[M2-M5 Verified] M2 roles_permuted={n_m2_permuted} (0 herb-set changes, 0 len diff) | "
        f"M3 pairs_permuted={n_m3_permuted} (0 outside herbs) | M4 mean={np.mean([len(t) for t in m4_texts]):.1f}c | "
        f"M5 mean donor Jaccard={np.mean(m5_donor_jacc):.4f}, mean mech len diff={np.mean(m5_len_diffs):.1f}c",
        flush=True,
    )

    # Embed all 5 via text-embedding-v4!
    bundle = {
        "M1_StrictPureMech_texts": m1_texts,
        "M2_PureRolePerm_texts": m2_texts,
        "M3_PurePairPerm_texts": m3_texts,
        "M4_StructOnly_NoMech_texts": m4_texts,
        "M5_CrossFormulaMechSwap_texts": m5_texts,
        "meta": {
            "M1_mean_len": round(float(np.mean([len(t) for t in m1_texts])), 2),
            "M1_canonical_herb_hits": 0,
            "M1_role_term_hits": 0,
            "M2_roles_permuted": n_m2_permuted,
            "M2_herb_set_changes": 0,
            "M3_pairs_permuted": n_m3_permuted,
            "M3_outside_herbs": 0,
            "M4_mean_len": round(float(np.mean([len(t) for t in m4_texts])), 2),
            "M5_mean_len": round(float(np.mean([len(t) for t in m5_texts])), 2),
            "M5_mean_donor_jaccard": round(float(np.mean(m5_donor_jacc)), 4),
            "M5_mean_mech_len_diff": round(float(np.mean(m5_len_diffs)), 2),
        },
    }
    for key, tlist in [
        ("M1_StrictPureMech", m1_texts),
        ("M2_PureRolePerm", m2_texts),
        ("M3_PurePairPerm", m3_texts),
        ("M4_StructOnly_NoMech", m4_texts),
        ("M5_CrossFormulaMechSwap", m5_texts),
    ]:
        print(f"Embedding {key} ({len(tlist)} texts) via text-embedding-v4...", flush=True)
        emb = batch_embed(base, headers, tlist, emb_model="text-embedding-v4", batch_size=10)
        bundle[f"{key}_emb"] = torch.tensor(emb, dtype=torch.float32)

    torch.save(bundle, OUT_PT)
    print(f"Stage 16C COMPLETE in {time.time()-t0:.1f}s -> {OUT_PT}", flush=True)


if __name__ == "__main__":
    main()
