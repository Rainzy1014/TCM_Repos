"""
Step 4: Build Publication-Grade, Leakage-Free Benchmark Splits & Quality Audit Report.

Generates 4 standardized evaluation protocols strictly excluding any test labels from graph edges:
  1. Warm Split (60/20/20 stratified per prescription)
  2. Cold-Start New Formula Split (25% formulas completely held out with 0 training P-D edges)
  3. Temporal Prospective Split (Train: first_year <= 2021; Val: 2022; Test: >= 2023 new indications)
  4. Anonymized Herb-Set Prompts (formula names & indications stripped, preserving ONLY
     herb list, dosage, and SymMap properties/meridians for contamination-free LLM role extraction!)

Outputs:
  - data/processed/benchmark_graph_compact.pt  (ready for PyTorch HGT / CA-HGT / SCIB models)
  - data/processed/splits/{warm,cold_start,temporal}.json
  - data/processed/anonymized_formulas_for_llm.jsonl
  - data/processed/dataset_audit_report.json
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import os
import numpy as np
import pandas as pd
import torch

PROC_DIR = os.path.join(_REPO_ROOT, "/data/processed".lstrip("/"))
SPLIT_DIR = os.path.join(PROC_DIR, "splits")


def main():
    os.makedirs(SPLIT_DIR, exist_ok=True)
    rng = np.random.default_rng(42)

    df_p = pd.read_csv(f"{PROC_DIR}/prescriptions.tsv", sep="\t")
    df_h = pd.read_csv(f"{PROC_DIR}/herbs.tsv", sep="\t")
    df_i = pd.read_csv(f"{PROC_DIR}/ingredients.tsv", sep="\t")
    df_t = pd.read_csv(f"{PROC_DIR}/targets.tsv", sep="\t")
    df_d = pd.read_csv(f"{PROC_DIR}/diseases.tsv", sep="\t")
    df_ph = pd.read_csv(f"{PROC_DIR}/edges_prescription_herb.tsv", sep="\t")
    df_hi = pd.read_csv(f"{PROC_DIR}/edges_herb_ingredient.tsv", sep="\t")
    df_it = pd.read_csv(f"{PROC_DIR}/edges_ingredient_target.tsv", sep="\t")
    df_ppi = pd.read_csv(f"{PROC_DIR}/edges_target_ppi.tsv", sep="\t")
    df_dt = pd.read_csv(f"{PROC_DIR}/edges_disease_target.tsv", sep="\t")
    df_pd = pd.read_csv(f"{PROC_DIR}/labels_prescription_disease_clinical.tsv", sep="\t")

    # Keep ALL 1,749 clean DOID diseases from diseases.tsv as the full candidate ranking universe!
    df_d_sub = df_d.copy().reset_index(drop=True)
    df_dt_sub = df_dt.copy()

    # Keep targets that appear in TCM I-T OR in selected D-T
    active_t = set(df_it["gene_symbol"].unique()) | set(df_dt_sub["gene_symbol"].unique())
    df_t_sub = df_t[df_t["gene_symbol"].isin(active_t)].copy().reset_index(drop=True)
    df_ppi_sub = df_ppi[
        df_ppi["gene_a"].isin(active_t) & df_ppi["gene_b"].isin(active_t)
    ].copy()

    # Create contiguous 0-based integer IDs for PyTorch
    p_map = {pid: i for i, pid in enumerate(df_p["prescription_id"])}
    h_map = {h: i for i, h in enumerate(df_h["herb_cn"])}
    i_map = {iid: i for i, iid in enumerate(df_i["ingredient_id"])}
    t_map = {g: i for i, g in enumerate(df_t_sub["gene_symbol"])}
    d_map = {int(did): i for i, did in enumerate(df_d_sub["disease_idx"])}

    def bidir_edge(u_list, v_list, st, fwd, rev, dt):
        fwd_t = torch.tensor([u_list, v_list], dtype=torch.long)
        rev_t = torch.tensor([v_list, u_list], dtype=torch.long)
        return {(st, fwd, dt): fwd_t, (dt, rev, st): rev_t}

    ph_u = [p_map[u] for u, v in zip(df_ph["prescription_id"], df_ph["herb_cn"]) if u in p_map and v in h_map]
    ph_v = [h_map[v] for u, v in zip(df_ph["prescription_id"], df_ph["herb_cn"]) if u in p_map and v in h_map]

    hi_u = [h_map[u] for u, v in zip(df_hi["herb_cn"], df_hi["ingredient_id"]) if u in h_map and v in i_map]
    hi_v = [i_map[v] for u, v in zip(df_hi["herb_cn"], df_hi["ingredient_id"]) if u in h_map and v in i_map]

    it_u = [i_map[u] for u, v in zip(df_it["ingredient_id"], df_it["gene_symbol"]) if u in i_map and v in t_map]
    it_v = [t_map[v] for u, v in zip(df_it["ingredient_id"], df_it["gene_symbol"]) if u in i_map and v in t_map]

    dt_u = [d_map[int(u)] for u, v in zip(df_dt_sub["disease_idx"], df_dt_sub["gene_symbol"]) if int(u) in d_map and v in t_map]
    dt_v = [t_map[v] for u, v in zip(df_dt_sub["disease_idx"], df_dt_sub["gene_symbol"]) if int(u) in d_map and v in t_map]

    ppi_u = [t_map[u] for u, v in zip(df_ppi_sub["gene_a"], df_ppi_sub["gene_b"]) if u in t_map and v in t_map]
    ppi_v = [t_map[v] for u, v in zip(df_ppi_sub["gene_a"], df_ppi_sub["gene_b"]) if u in t_map and v in t_map]

    # CRITICAL: edge_index contains ZERO prescription-disease edges!
    edge_index = {}
    edge_index.update(bidir_edge(ph_u, ph_v, "p", "has_h", "in_p", "h"))
    edge_index.update(bidir_edge(hi_u, hi_v, "h", "has_i", "in_h", "i"))
    edge_index.update(bidir_edge(it_u, it_v, "i", "targets", "targeted_by", "t"))
    edge_index.update(bidir_edge(dt_v, dt_u, "t", "causes_d", "related_t", "d"))
    # Undirected PPI (t <-> t)
    edge_index[("t", "ppi", "t")] = torch.tensor(
        [ppi_u + ppi_v, ppi_v + ppi_u], dtype=torch.long
    )

    # Map clinical P-D labels to contiguous integer IDs
    pd_records = []
    for r in df_pd.itertuples(index=False):
        if r.prescription_id in p_map and int(r.disease_idx) in d_map:
            pd_records.append(
                {
                    "p": p_map[r.prescription_id],
                    "d": d_map[int(r.disease_idx)],
                    "prescription_id": r.prescription_id,
                    "prescription_cn": r.prescription_cn,
                    "disease_idx": int(r.disease_idx),
                    "disease_name": r.disease_name,
                    "first_year": int(r.first_year),
                    "num_pubmed": int(r.num_pubmed),
                    "num_trials": int(r.num_trials),
                    "evidence_tier": str(r.evidence_tier),
                }
            )
    df_pd_int = pd.DataFrame(pd_records).drop_duplicates(subset=["p", "d"])

    # --- Split 1: Warm Split (60 / 20 / 20 per prescription for formulas with >= 3 diseases) ---
    warm_train, warm_val, warm_test = {}, {}, {}
    for p_id, grp in df_pd_int.groupby("p"):
        ds = grp["d"].tolist()
        rng.shuffle(ds)
        if len(ds) < 3:
            warm_train[str(p_id)] = ds
        else:
            n_tr = max(1, int(0.6 * len(ds)))
            n_va = max(1, int(0.2 * len(ds)))
            warm_train[str(p_id)] = ds[:n_tr]
            warm_val[str(p_id)] = ds[n_tr : n_tr + n_va]
            warm_test[str(p_id)] = ds[n_tr + n_va :]

    # --- Split 2: Cold-Start New Formula Split (25% labeled formulas held out completely!) ---
    labeled_ps = sorted(df_pd_int["p"].unique().tolist())
    rng.shuffle(labeled_ps)
    n_cold_test = max(1, int(0.25 * len(labeled_ps)))
    n_cold_val = max(1, int(0.15 * len(labeled_ps)))
    cold_test_ps = set(labeled_ps[:n_cold_test])
    cold_val_ps = set(labeled_ps[n_cold_test : n_cold_test + n_cold_val])
    cold_train, cold_val, cold_test = {}, {}, {}
    for p_id, grp in df_pd_int.groupby("p"):
        ds = grp["d"].tolist()
        if p_id in cold_test_ps:
            cold_test[str(p_id)] = ds
        elif p_id in cold_val_ps:
            cold_val[str(p_id)] = ds
        else:
            cold_train[str(p_id)] = ds

    # --- Split 3: Temporal Prospective Split (Train <= 2021, Val == 2022, Test >= 2023) ---
    temp_train, temp_val, temp_test = {}, {}, {}
    for p_id, grp in df_pd_int.groupby("p"):
        tr_d = grp[grp["first_year"] <= 2021]["d"].tolist()
        va_d = grp[grp["first_year"] == 2022]["d"].tolist()
        te_d = grp[grp["first_year"] >= 2023]["d"].tolist()
        if tr_d:
            temp_train[str(p_id)] = tr_d
        if va_d:
            temp_val[str(p_id)] = va_d
        if te_d:
            temp_test[str(p_id)] = te_d

    # Save splits
    for name, obj in [
        ("warm", {"train": warm_train, "val": warm_val, "test": warm_test}),
        ("cold_start", {"train": cold_train, "val": cold_val, "test": cold_test}),
        ("temporal", {"train": temp_train, "val": temp_val, "test": temp_test}),
    ]:
        with open(f"{SPLIT_DIR}/{name}.json", "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)

    # --- Split 4: Anonymized Herb-Set JSONL for Contamination-Free LLM Role Extraction ---
    herb_meta = df_h.set_index("herb_cn").to_dict(orient="index")
    p_herbs_grouped = {
        pid: list(zip(g["herb_cn"], g["dosage"].fillna("")))
        for pid, g in df_ph.groupby("prescription_id")
    }
    anon_path = f"{PROC_DIR}/anonymized_formulas_for_llm.jsonl"
    with open(anon_path, "w", encoding="utf-8") as f:
        for row in df_p.itertuples(index=False):
            pid = row.prescription_id
            h_list = []
            for h_cn, dos in p_herbs_grouped.get(pid, []):
                hm = herb_meta.get(h_cn, {})
                h_list.append(
                    {
                        "herb_cn": h_cn,
                        "dosage": str(dos) if pd.notna(dos) else "",
                        "properties_cn": str(hm.get("properties_cn", "") or ""),
                        "meridians_cn": str(hm.get("meridians_cn", "") or ""),
                        "class_cn": str(hm.get("class_cn", "") or ""),
                    }
                )
            # Formula name & indication are INTENTIONALLY MASKED!
            rec = {
                "anon_id": f"FORMULA_{p_map[pid]:04d}",
                "node_idx": p_map[pid],
                "num_herbs": len(h_list),
                "herbs": h_list,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Save PyTorch compact graph tensor bundle
    torch.save(
        {
            "num_nodes": {
                "p": len(df_p),
                "h": len(df_h),
                "i": len(df_i),
                "t": len(df_t_sub),
                "d": len(df_d_sub),
            },
            "edge_index": edge_index,
            "p_ids": df_p["prescription_id"].tolist(),
            "p_names_cn": df_p["name_cn"].tolist(),
            "h_names_cn": df_h["herb_cn"].tolist(),
            "i_ids": df_i["ingredient_id"].tolist(),
            "t_symbols": df_t_sub["gene_symbol"].tolist(),
            "d_idxs": df_d_sub["disease_idx"].astype(int).tolist(),
            "d_names": df_d_sub["disease_name"].tolist(),
        },
        f"{PROC_DIR}/benchmark_graph_compact.pt",
    )

    # Compute comprehensive Dataset Quality Audit Report
    # Check hub herb frequency (e.g., 甘草) to quantify real-world hub noise!
    herb_freq = df_ph["herb_cn"].value_counts().head(10).to_dict()
    audit = {
        "nodes": {
            "prescriptions": len(df_p),
            "herbs": len(df_h),
            "ingredients": len(df_i),
            "targets": len(df_t_sub),
            "diseases": len(df_d_sub),
        },
        "edges": {
            "P-H": len(ph_u),
            "H-I": len(hi_u),
            "I-T": len(it_u),
            "T-T_PPI": len(ppi_u),
            "D-T": len(dt_u),
        },
        "clinical_labels": {
            "total_pairs": len(df_pd_int),
            "labeled_prescriptions": int(df_pd_int["p"].nunique()),
            "labeled_diseases": int(df_pd_int["d"].nunique()),
            "avg_diseases_per_labeled_prescription": round(
                len(df_pd_int) / max(1, df_pd_int["p"].nunique()), 2
            ),
            "label_density_pct": round(
                100.0 * len(df_pd_int) / max(1, df_pd_int["p"].nunique() * len(df_d_sub)), 4
            ),
            "evidence_tiers": df_pd_int["evidence_tier"].value_counts().to_dict(),
        },
        "splits": {
            "warm": {
                "train_pairs": sum(len(v) for v in warm_train.values()),
                "val_pairs": sum(len(v) for v in warm_val.values()),
                "test_pairs": sum(len(v) for v in warm_test.values()),
            },
            "cold_start": {
                "train_formulas": len(cold_train),
                "val_formulas": len(cold_val),
                "test_formulas": len(cold_test),
                "test_pairs": sum(len(v) for v in cold_test.values()),
            },
            "temporal": {
                "train_le2021_pairs": sum(len(v) for v in temp_train.values()),
                "val_2022_pairs": sum(len(v) for v in temp_val.values()),
                "test_ge2023_pairs": sum(len(v) for v in temp_test.values()),
                "test_ge2023_formulas": len(temp_test),
            },
        },
        "top10_hub_herbs_frequency": herb_freq,
    }
    with open(f"{PROC_DIR}/dataset_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n=== Benchmark Dataset Audit Report ===")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
