"""
Comprehensive Real-World Benchmark Suite on the 1,294-Formula TCMHIN + STRING PPI Dataset.

Evaluates 8 models across ALL THREE strictly leakage-free protocols (3 random seeds each):
  1. Warm Split        (Train: 1,018 | Val: 300 | Test: 426 pairs)
  2. Cold-Start Split  (74 completely unseen formulas, 466 test pairs)
  3. Temporal >=2023   (Train <=2021: 707 | Val 2022: 130 | Prospective >=2023: 907 pairs!)

Models:
  - NetProx-PPI (Unsupervised Barabasi PPI-Module Cosine Proximity)
  - FM (Non-graph baseline)
  - LightGCN (He et al., SIGIR 2020)
  - HAN (Wang et al., WWW 2019)
  - KGAT (Wang et al., KDD 2019)
  - Vanilla HGT (Corrected CN114049930A, No PPI)
  - Vanilla HGT + PPI (Adding STRING PPI)
  - SCIB-CA-HGT (Ours: Bio-Attr + PPI Community + VIB + Community-Anchored HGT)

Plus:
  - Full Component Ablation of SCIB-CA-HGT (w/o PPI, w/o Bio-Attr, w/o VIB, w/o ID-Dropout, w/o Comm-Attn)
  - Interpretability Diagnostic: Comparing Hub-Herb (甘草) vs Monarch-Herb attention suppression
    in Vanilla HGT vs SCIB-CA-HGT, and inspecting top 2023-2026 Prospective Repositioning Hits!
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import os
import random
import time
from typing import Dict, Set, Tuple
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import RealTCMBenchmark, load_real_tcm_benchmark
from metrics import evaluate_full_universe
from models import (
    FMModel,
    HANModel,
    KGATModel,
    LightGCNModel,
    SCIB_CA_HGT,
    VanillaHGTModel,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_bpr_bce_batch(
    train_pos: Dict[int, Set[int]], n_d: int, neg_ratio: int = 8
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p_pos, d_pos, p_neg, d_neg = [], [], [], []
    # Also draw semi-hard negatives from diseases that have appeared in training (prevents trivial negatives)
    active_ds = list({d for ds in train_pos.values() for d in ds})
    for p, ds in train_pos.items():
        for d in ds:
            p_pos.append(p)
            d_pos.append(d)
            for k in range(neg_ratio):
                # 50% active-disease semi-hard negative, 50% full-universe uniform negative
                if k % 2 == 0 and len(active_ds) > len(ds) + 5:
                    nd = random.choice(active_ds)
                    while nd in ds:
                        nd = random.choice(active_ds)
                else:
                    nd = random.randrange(n_d)
                    while nd in ds:
                        nd = random.randrange(n_d)
                p_neg.append(p)
                d_neg.append(nd)
    return (
        torch.tensor(p_pos, dtype=torch.long),
        torch.tensor(d_pos, dtype=torch.long),
        torch.tensor(p_neg, dtype=torch.long),
        torch.tensor(d_neg, dtype=torch.long),
    )


def build_model(model_key: str, data: RealTCMBenchmark, dim: int = 64):
    ei_no = data.edge_index_no_ppi
    ei_ppi = data.edge_index_with_ppi
    bio_dims = {k: v.size(1) for k, v in data.bio_feats.items()}

    if model_key == "FM":
        return FMModel(data.num_nodes, dim=dim), ei_no, data.comm_mats_no_ppi
    elif model_key == "LightGCN":
        return LightGCNModel(data.num_nodes, ei_ppi, dim=dim, num_layers=3), ei_ppi, data.comm_mats_with_ppi
    elif model_key == "HAN":
        return HANModel(data.num_nodes, dim=dim), ei_ppi, data.comm_mats_with_ppi
    elif model_key == "KGAT":
        return KGATModel(data.num_nodes, list(ei_ppi.keys()), dim=dim, num_layers=2), ei_ppi, data.comm_mats_with_ppi
    elif model_key == "Vanilla_HGT":
        return VanillaHGTModel(data.num_nodes, list(ei_no.keys()), dim=dim, num_layers=2), ei_no, data.comm_mats_no_ppi
    elif model_key == "HGT_PPI":
        return VanillaHGTModel(data.num_nodes, list(ei_ppi.keys()), dim=dim, num_layers=2), ei_ppi, data.comm_mats_with_ppi
    elif model_key == "SCIB_CA_HGT":
        return (
            SCIB_CA_HGT(data.num_nodes, list(ei_ppi.keys()), bio_dims, dim=dim, num_layers=2),
            ei_ppi,
            data.comm_mats_with_ppi,
        )
    # Ablations of SCIB_CA_HGT
    elif model_key == "Abl_NoPPI":
        return (
            SCIB_CA_HGT(data.num_nodes, list(ei_no.keys()), bio_dims, dim=dim, num_layers=2),
            ei_no,
            data.comm_mats_no_ppi,
        )
    elif model_key == "Abl_NoBioAttr":
        return (
            SCIB_CA_HGT(data.num_nodes, list(ei_ppi.keys()), bio_dims, dim=dim, num_layers=2, use_bio_attrs=False),
            ei_ppi,
            data.comm_mats_with_ppi,
        )
    elif model_key == "Abl_NoVIB":
        return (
            SCIB_CA_HGT(data.num_nodes, list(ei_ppi.keys()), bio_dims, dim=dim, num_layers=2, use_vib=False),
            ei_ppi,
            data.comm_mats_with_ppi,
        )
    elif model_key == "Abl_NoIDDrop":
        return (
            SCIB_CA_HGT(data.num_nodes, list(ei_ppi.keys()), bio_dims, dim=dim, num_layers=2, use_id_dropout=False),
            ei_ppi,
            data.comm_mats_with_ppi,
        )
    elif model_key == "Abl_NoCommAttn":
        return (
            SCIB_CA_HGT(data.num_nodes, list(ei_ppi.keys()), bio_dims, dim=dim, num_layers=2, use_comm_attention=False),
            ei_ppi,
            data.comm_mats_with_ppi,
        )
    raise ValueError(model_key)


def train_and_eval(
    model_key: str,
    data: RealTCMBenchmark,
    split_name: str,
    dim: int = 64,
    epochs: int = 80,
    lr: float = 3e-3,
    seed: int = 42,
    return_artifacts: bool = False,
):
    sp = data.splits[split_name]
    train_pos, val_pos, test_pos = sp["train"], sp["val"], sp["test"]
    mask_tr_val = {
        p: train_pos.get(p, set()) | val_pos.get(p, set())
        for p in range(data.num_nodes["p"])
    }

    if model_key == "NetProx_PPI":
        m = evaluate_full_universe(data.netprox_scores, mask_tr_val, test_pos)
        return (m, None, data.netprox_scores) if return_artifacts else m

    set_seed(seed)
    model, ei, cm = build_model(model_key, data, dim=dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_score = -1.0
    best_test_metrics = None
    best_state = None
    neg_ratio = 8

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        x_dict, aux = model.encode(ei, cm, data.bio_feats)
        p_pos, d_pos, p_neg, d_neg = sample_bpr_bce_batch(train_pos, data.num_nodes["d"], neg_ratio=neg_ratio)

        pos_s = model.score_pairs(x_dict, p_pos, d_pos)
        neg_s = model.score_pairs(x_dict, p_neg, d_neg)

        pos_rep = pos_s.repeat_interleave(neg_ratio)
        bpr = -F.logsigmoid(pos_rep - neg_s).mean()
        all_s = torch.cat([pos_s, neg_s], dim=0)
        all_y = torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)], dim=0)
        bce = F.binary_cross_entropy_with_logits(all_s, all_y)
        loss = 0.6 * bpr + 0.4 * bce

        if "kl_loss" in aux:
            loss = loss + 0.01 * aux["kl_loss"]
        if "align_loss" in aux:
            loss = loss + 0.05 * aux["align_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            scores = model.full_score_matrix(ei, cm, data.bio_feats).cpu().numpy()
            val_m = evaluate_full_universe(scores, train_pos, val_pos)
            # Model selection strictly on validation NDCG@10 + 0.2 * AUROC
            sel = val_m["NDCG@10"] + 0.2 * val_m["AUROC"]
            if sel > best_val_score:
                best_val_score = sel
                best_test_metrics = evaluate_full_universe(scores, mask_tr_val, test_pos)
                if return_artifacts:
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if return_artifacts:
        model.load_state_dict(best_state)
        model.eval()
        scores = model.full_score_matrix(ei, cm, data.bio_feats).cpu().numpy()
        return best_test_metrics, (model, ei, cm), scores
    return best_test_metrics


def analyze_interpretability(data: RealTCMBenchmark, hgt_art, scib_art, scib_scores_temp):
    """
    1. Quantify hub-herb (甘草) attention weight suppression in Vanilla HGT vs SCIB-CA-HGT
    2. Inspect Top-5 2023-2026 Prospective Repositioning Hits for famous formulas!
    """
    diagnostics = {}

    # 1. Attention weight comparison on ('h', 'in_p', 'p') edges for 甘草 vs non-hub herbs
    gancao_idx = data.h_names_cn.index("甘草")
    for label, (model, ei, cm) in [("Vanilla_HGT", hgt_art), ("SCIB_CA_HGT", scib_art)]:
        model.eval()
        with torch.no_grad():
            _, aux = model.encode(ei, cm, data.bio_feats, return_ph_attn=True)
        alpha = aux["ph_attn"].cpu().numpy()
        # Incoming edges to 'p' are strictly ('h', 'in_p', 'p')
        src_h = ei[("h", "in_p", "p")][0].numpy()
        dst_p = ei[("h", "in_p", "p")][1].numpy()
        # Compute relative attention = alpha * degree(p) (1.0 = uniform; <1.0 = suppressed; >1.0 = up-weighted)
        deg_p = np.bincount(dst_p, minlength=data.num_nodes["p"])
        rel_attn = alpha * deg_p[dst_p]
        is_gancao = src_h == gancao_idx
        diagnostics[label] = {
            "gancao_mean_rel_attn": round(float(rel_attn[is_gancao].mean()), 4),
            "other_herbs_mean_rel_attn": round(float(rel_attn[~is_gancao].mean()), 4),
        }

    # 2. Prospective >=2023 Top-10 Hits on classic formulas
    sp_temp = data.splits["temporal"]
    mask_tr_val = {
        p: sp_temp["train"].get(p, set()) | sp_temp["val"].get(p, set())
        for p in range(data.num_nodes["p"])
    }
    hits_showcase = []
    for p, gt in sp_temp["test"].items():
        scores = scib_scores_temp[p].copy()
        for d in mask_tr_val.get(p, set()):
            scores[d] = -1e18
        top10 = np.argsort(-scores)[:10]
        matched = [
            {"rank": int(rk + 1), "disease": data.d_names[int(d)]}
            for rk, d in enumerate(top10)
            if int(d) in gt
        ]
        if matched:
            hits_showcase.append(
                {
                    "formula_cn": data.p_names_cn[p],
                    "num_prospective_gt": len(gt),
                    "top10_hits": matched,
                }
            )
    hits_showcase.sort(key=lambda x: (-len(x["top10_hits"]), x["top10_hits"][0]["rank"]))
    diagnostics["prospective_top10_hits_top15_formulas"] = hits_showcase[:15]
    return diagnostics


def main():
    os.makedirs(os.path.join(_REPO_ROOT, "/results".lstrip("/")), exist_ok=True)
    t0 = time.time()
    print("Loading Real 1,294-Formula TCMHIN + STRING PPI Benchmark ...")
    data = load_real_tcm_benchmark(ppi_top_k_hgt=12)
    print(f"Loaded in {time.time() - t0:.1f}s | Bio feature dims: {{k: v.shape[1] for k, v in data.bio_feats.items()}}")
    print("Bio feature dims:", {k: v.shape[1] for k, v in data.bio_feats.items()})

    seeds = [42, 100, 2024]
    main_models = [
        ("NetProx_PPI", "NetProx-PPI (Unsup.)"),
        ("FM", "FM"),
        ("LightGCN", "LightGCN"),
        ("HAN", "HAN"),
        ("KGAT", "KGAT"),
        ("Vanilla_HGT", "Vanilla HGT (CN114049930A)"),
        ("HGT_PPI", "HGT + STRING PPI"),
        ("SCIB_CA_HGT", "SCIB-CA-HGT (Ours)"),
    ]

    all_results = {"main": {}, "ablation": {}}

    # 1. Main Comparison across Warm, Cold-Start, and Temporal >=2023
    for split_name in ["warm", "cold_start", "temporal"]:
        print("\n" + "=" * 96)
        print(f"MAIN BENCHMARK | Split: {split_name.upper()} (3-seed mean ± std, Full 1,749 Diseases Universe)")
        print("=" * 96)
        all_results["main"][split_name] = {}
        for m_key, m_label in main_models:
            t_m = time.time()
            runs = []
            run_seeds = [42] if m_key == "NetProx_PPI" else seeds
            for s in run_seeds:
                runs.append(train_and_eval(m_key, data, split_name, dim=64, epochs=80, seed=s))
            agg = {
                k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
                for k in runs[0]
            }
            all_results["main"][split_name][m_label] = agg
            print(
                f"  {m_label:28s} | R@10={agg['Recall@10']['mean']:.4f} | R@20={agg['Recall@20']['mean']:.4f} "
                f"| NDCG@10={agg['NDCG@10']['mean']:.4f}±{agg['NDCG@10']['std']:.3f} "
                f"| MRR={agg['MRR']['mean']:.4f} | AUROC={agg['AUROC']['mean']:.4f} ({time.time()-t_m:.1f}s)",
                flush=True,
            )

    # 2. Component Ablation of SCIB-CA-HGT on Cold-Start & Temporal >=2023 (the hardest real splits!)
    abl_models = [
        ("SCIB_CA_HGT", "SCIB-CA-HGT (Full)"),
        ("Abl_NoPPI", "w/o STRING PPI"),
        ("Abl_NoBioAttr", "w/o SymMap Bio-Attrs"),
        ("Abl_NoVIB", "w/o SCIB Info Bottleneck"),
        ("Abl_NoIDDrop", "w/o ID-Dropout"),
        ("Abl_NoCommAttn", "w/o Comm-Guided Attn"),
    ]
    for split_name in ["cold_start", "temporal"]:
        print("\n" + "=" * 96)
        print(f"COMPONENT ABLATION | Split: {split_name.upper()} (3-seed mean)")
        print("=" * 96)
        all_results["ablation"][split_name] = {}
        for m_key, m_label in abl_models:
            if m_key == "SCIB_CA_HGT":
                agg = all_results["main"][split_name]["SCIB-CA-HGT (Ours)"]
            else:
                runs = [train_and_eval(m_key, data, split_name, dim=64, epochs=80, seed=s) for s in seeds]
                agg = {
                    k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
                    for k in runs[0]
                }
            all_results["ablation"][split_name][m_label] = agg
            print(
                f"  {m_label:28s} | R@10={agg['Recall@10']['mean']:.4f} | R@20={agg['Recall@20']['mean']:.4f} "
                f"| NDCG@10={agg['NDCG@10']['mean']:.4f} | MRR={agg['MRR']['mean']:.4f} | AUROC={agg['AUROC']['mean']:.4f}",
                flush=True,
            )

    # 3. Interpretability & Prospective Case Study Diagnostics on Temporal >=2023
    print("\nRunning Interpretability & >=2023 Prospective Case Diagnostics ...")
    _, hgt_art, _ = train_and_eval("Vanilla_HGT", data, "temporal", dim=64, epochs=80, seed=42, return_artifacts=True)
    _, scib_art, scib_scores_temp = train_and_eval(
        "SCIB_CA_HGT", data, "temporal", dim=64, epochs=80, seed=42, return_artifacts=True
    )
    diag = analyze_interpretability(data, hgt_art, scib_art, scib_scores_temp)
    all_results["diagnostics"] = diag
    print("  Hub-herb (甘草) relative attention vs other herbs:")
    print("    Vanilla HGT :", diag["Vanilla_HGT"])
    print("    SCIB-CA-HGT :", diag["SCIB_CA_HGT"])
    print("  Sample >=2023 Prospective Top-10 Hits (SCIB-CA-HGT trained strictly on <=2021):")
    for item in diag["prospective_top10_hits_top15_formulas"][:8]:
        hits_str = ", ".join(f"#{h['rank']} {h['disease']}" for h in item["top10_hits"])
        print(f"    {item['formula_cn']} (GT={item['num_prospective_gt']}): {hits_str}")

    with open(os.path.join(_REPO_ROOT, "/results/real_benchmark_results.json".lstrip("/")), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # 4. Publication-Grade Figure: 3 Splits Main Comparison + Ablation
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160)
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25

    m_labels = [lbl for _, lbl in main_models]
    short_m = ["NetProx\n(Unsup)", "FM", "LightGCN", "HAN", "KGAT", "Vanilla\nHGT", "HGT\n+PPI", "SCIB-CA\nHGT(Ours)"]
    x = np.arange(len(short_m))
    w = 0.26

    for idx, (sp_key, title) in enumerate(
        [
            ("warm", "A. Warm Split (426 Clinical Test Pairs)"),
            ("cold_start", "B. Cold-Start Unseen Formulas (74 Formulas, 466 Pairs)"),
            ("temporal", "C. Temporal Prospective >=2023 (229 Formulas, 907 New Pairs)"),
        ]
    ):
        ax = axes[idx // 2, idx % 2]
        d = all_results["main"][sp_key]
        ndcg = [d[m]["NDCG@10"]["mean"] for m in m_labels]
        r20 = [d[m]["Recall@20"]["mean"] for m in m_labels]
        auc = [d[m]["AUROC"]["mean"] for m in m_labels]
        ax.bar(x - w, ndcg, w, label="NDCG@10", color="#4C78A8")
        ax.bar(x, r20, w, label="Recall@20", color="#F58518")
        ax.bar(x + w, auc, w, label="AUROC", color="#54A24B")
        # Highlight Ours
        ax.axvspan(len(short_m) - 1.5, len(short_m) - 0.5, color="#E45756", alpha=0.08)
        for i in range(len(short_m)):
            ax.text(i - w, ndcg[i] + 0.015, f"{ndcg[i]:.2f}", ha="center", fontsize=6.5, rotation=90)
            ax.text(i + w, auc[i] + 0.015, f"{auc[i]:.2f}", ha="center", fontsize=6.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(short_m, fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left")

    # Panel D: Component Ablation on Cold-Start & Temporal (NDCG@10 & Recall@20)
    ax = axes[1, 1]
    a_labels = [lbl for _, lbl in abl_models]
    y_a = np.arange(len(a_labels))
    cold_ndcg = [all_results["ablation"]["cold_start"][k]["NDCG@10"]["mean"] for k in a_labels]
    temp_ndcg = [all_results["ablation"]["temporal"][k]["NDCG@10"]["mean"] for k in a_labels]
    ax.barh(y_a - 0.18, cold_ndcg, 0.34, label="Cold-Start NDCG@10", color="#F58518")
    ax.barh(y_a + 0.18, temp_ndcg, 0.34, label="Temporal >=2023 NDCG@10", color="#E45756")
    for i in range(len(a_labels)):
        ax.text(cold_ndcg[i] + 0.005, i - 0.18, f"{cold_ndcg[i]:.3f}", va="center", fontsize=7.5)
        ax.text(temp_ndcg[i] + 0.005, i + 0.18, f"{temp_ndcg[i]:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y_a)
    ax.set_yticklabels(a_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(cold_ndcg), max(temp_ndcg)) * 1.25 + 0.05)
    ax.set_title("D. Component Ablation of SCIB-CA-HGT")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(_REPO_ROOT, "/results/real_benchmark_comparison.png".lstrip("/")))
    print("\nSaved results/real_benchmark_results.json and results/real_benchmark_comparison.png")


if __name__ == "__main__":
    main()
