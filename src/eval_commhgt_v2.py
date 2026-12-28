"""
Fast evaluation of refined CommHGT-v2 + clean ablations merged with saved 7-baseline results.
Re-generates results/real_benchmark_results_v2.json and results/real_benchmark_comparison.png.
"""

import os
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import load_real_tcm_benchmark
from metrics import evaluate_full_universe
from models import CommHGTv2
from train_benchmark import sample_bpr_bce_batch, set_seed, train_and_eval


def compute_herb_idf_prior(data) -> torch.Tensor:
    """Zero-centered standardized log-IDF specificity prior per herb (甘草 gets strongly negative prior)."""
    ei = data.edge_index_no_ppi[("p", "has_h", "h")].numpy()
    df = np.bincount(ei[1], minlength=data.num_nodes["h"]).astype(np.float32)
    idf = np.log((data.num_nodes["p"] + 1.0) / (df + 1.0))
    idf_z = (idf - idf.mean()) / (idf.std() + 1e-6)
    return torch.tensor(idf_z, dtype=torch.float32)


def train_commhgt_v2(
    data,
    split_name: str,
    use_ppi: bool = True,
    use_bio_attrs: bool = True,
    use_role_bias: bool = True,
    use_comm_branch: bool = True,
    id_dropout: float = 0.4,
    dim: int = 64,
    epochs: int = 90,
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
    ei = data.edge_index_with_ppi if use_ppi else data.edge_index_no_ppi
    cm = data.comm_mats_with_ppi if use_ppi else data.comm_mats_no_ppi
    bio_dims = {k: v.size(1) for k, v in data.bio_feats.items()}
    herb_idf = compute_herb_idf_prior(data)

    set_seed(seed)
    model = CommHGTv2(
        num_nodes=data.num_nodes,
        edge_types=list(ei.keys()),
        bio_dims=bio_dims,
        herb_idf_prior=herb_idf,
        dim=dim,
        num_layers=2,
        num_heads=4,
        use_bio_attrs=use_bio_attrs,
        use_role_bias=use_role_bias,
        use_comm_branch=use_comm_branch,
        id_dropout=id_dropout,
        dropout=0.15,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_score = -1.0
    best_test = None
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
        loss = 0.6 * bpr + 0.4 * bce + 0.03 * aux["align_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            scores = model.full_score_matrix(ei, cm, data.bio_feats).cpu().numpy()
            val_m = evaluate_full_universe(scores, train_pos, val_pos)
            sel = val_m["NDCG@10"] + 0.25 * val_m["AUROC"]
            if sel > best_val_score:
                best_val_score = sel
                best_test = evaluate_full_universe(scores, mask_tr_val, test_pos)
                if return_artifacts:
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if return_artifacts:
        model.load_state_dict(best_state)
        model.eval()
        scores = model.full_score_matrix(ei, cm, data.bio_feats).cpu().numpy()
        return best_test, (model, ei, cm), scores
    return best_test


def main():
    data = load_real_tcm_benchmark(ppi_top_k_hgt=12)
    prev = json.load(open(os.path.join(_REPO_ROOT, "/results/real_benchmark_results.json".lstrip("/"))))
    seeds = [42, 100, 2024]

    # 1. Evaluate CommHGT-v2 on all 3 splits (Warm, Cold-Start, Temporal >=2023)
    for sp in ["warm", "cold_start", "temporal"]:
        t0 = time.time()
        runs = [train_commhgt_v2(data, sp, seed=s) for s in seeds]
        agg = {
            k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
            for k in runs[0]
        }
        prev["main"][sp]["CommHGT-v2 (Ours)"] = agg
        print(
            f"[MAIN {sp.upper():10s}] CommHGT-v2 (Ours) | "
            f"R@10={agg['Recall@10']['mean']:.4f} | R@20={agg['Recall@20']['mean']:.4f} | "
            f"NDCG@10={agg['NDCG@10']['mean']:.4f}±{agg['NDCG@10']['std']:.3f} | "
            f"MRR={agg['MRR']['mean']:.4f} | AUROC={agg['AUROC']['mean']:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    # 2. Clean Component Ablation of CommHGT-v2 on Cold-Start & Temporal >=2023
    abl_configs = [
        ("CommHGT-v2 (Full)", dict()),
        ("w/o STRING PPI", dict(use_ppi=False)),
        ("w/o SymMap Bio-Attrs", dict(use_bio_attrs=False)),
        ("w/o IDF Role Edge-Prior", dict(use_role_bias=False)),
        ("w/o Multi-Scale Comm Branch", dict(use_comm_branch=False)),
        ("w/o ID-Dropout", dict(id_dropout=0.0)),
    ]
    prev["ablation_v2"] = {}
    for sp in ["cold_start", "temporal"]:
        print(f"\n=== ABLATION CommHGT-v2 | {sp.upper()} ===")
        prev["ablation_v2"][sp] = {}
        for lbl, kwargs in abl_configs:
            if not kwargs:
                agg = prev["main"][sp]["CommHGT-v2 (Ours)"]
            else:
                runs = [train_commhgt_v2(data, sp, seed=s, **kwargs) for s in seeds]
                agg = {
                    k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
                    for k in runs[0]
                }
            prev["ablation_v2"][sp][lbl] = agg
            print(
                f"  {lbl:30s} | R@10={agg['Recall@10']['mean']:.4f} | R@20={agg['Recall@20']['mean']:.4f} "
                f"| NDCG@10={agg['NDCG@10']['mean']:.4f} | MRR={agg['MRR']['mean']:.4f} | AUROC={agg['AUROC']['mean']:.4f}",
                flush=True,
            )

    # 3. Interpretability check: Hub-herb (甘草) suppression + Multi-Scale Semantic Attention weights
    _, (m_v2, ei_v2, cm_v2), scores_v2_temp = train_commhgt_v2(
        data, "temporal", seed=42, return_artifacts=True
    )
    with torch.no_grad():
        _, aux = m_v2.encode(ei_v2, cm_v2, data.bio_feats, return_ph_attn=True)
    alpha = aux["ph_attn"].cpu().numpy()
    src_h = ei_v2[("h", "in_p", "p")][0].numpy()
    dst_p = ei_v2[("h", "in_p", "p")][1].numpy()
    deg_p = np.bincount(dst_p, minlength=data.num_nodes["p"])
    rel_attn = alpha * deg_p[dst_p]
    gancao_idx = data.h_names_cn.index("甘草")
    is_gc = src_h == gancao_idx
    prev["diagnostics"]["CommHGT-v2"] = {
        "gancao_mean_rel_attn": round(float(rel_attn[is_gc].mean()), 4),
        "other_herbs_mean_rel_attn": round(float(rel_attn[~is_gc].mean()), 4),
        "semantic_scale_weights_H_I_TPPI": [round(v, 4) for v in aux.get("sem_weights_mean", [])],
    }
    print("\n=== Interpretability: CommHGT-v2 Hub Suppression & Scale Weights ===")
    print(" ", prev["diagnostics"]["CommHGT-v2"])

    # Showcase top >=2023 prospective hits
    sp_temp = data.splits["temporal"]
    mask_tr_val = {
        p: sp_temp["train"].get(p, set()) | sp_temp["val"].get(p, set())
        for p in range(data.num_nodes["p"])
    }
    hits_show = []
    for p, gt in sp_temp["test"].items():
        sc = scores_v2_temp[p].copy()
        for d in mask_tr_val.get(p, set()):
            sc[d] = -1e18
        top10 = np.argsort(-sc)[:10]
        matched = [{"rank": int(rk + 1), "disease": data.d_names[int(d)]} for rk, d in enumerate(top10) if int(d) in gt]
        if matched:
            hits_show.append({"formula_cn": data.p_names_cn[p], "gt": len(gt), "hits": matched})
    hits_show.sort(key=lambda x: (-len(x["hits"]), x["hits"][0]["rank"]))
    prev["diagnostics"]["v2_prospective_hits"] = hits_show[:15]
    print("Top >=2023 Prospective Hits (CommHGT-v2, trained strictly <=2021):")
    for it in hits_show[:8]:
        hs = ", ".join(f"#{h['rank']} {h['disease']}" for h in it["hits"])
        print(f"  {it['formula_cn']} (GT={it['gt']}): {hs}")

    with open(os.path.join(_REPO_ROOT, "/results/real_benchmark_results_v2.json".lstrip("/")), "w", encoding="utf-8") as f:
        json.dump(prev, f, indent=2, ensure_ascii=False)

    # Re-plot publication-grade 4-panel chart replacing old SCIB-CA-HGT with CommHGT-v2
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160)
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25

    m_order = [
        ("NetProx-PPI (Unsup.)", "NetProx\n(Unsup)"),
        ("FM", "FM"),
        ("LightGCN", "LightGCN"),
        ("HAN", "HAN"),
        ("KGAT", "KGAT"),
        ("Vanilla HGT (CN114049930A)", "Vanilla\nHGT"),
        ("HGT + STRING PPI", "HGT\n+PPI"),
        ("CommHGT-v2 (Ours)", "CommHGT-v2\n(Ours)"),
    ]
    x = np.arange(len(m_order))
    w = 0.26

    for idx, (sp_key, title) in enumerate(
        [
            ("warm", "A. Warm Split (426 Clinical Test Pairs)"),
            ("cold_start", "B. Cold-Start Unseen Formulas (74 Formulas, 466 Pairs)"),
            ("temporal", "C. Temporal Prospective >=2023 (229 Formulas, 907 New Pairs)"),
        ]
    ):
        ax = axes[idx // 2, idx % 2]
        d = prev["main"][sp_key]
        ndcg = [d[k]["NDCG@10"]["mean"] for k, _ in m_order]
        r20 = [d[k]["Recall@20"]["mean"] for k, _ in m_order]
        auc = [d[k]["AUROC"]["mean"] for k, _ in m_order]
        ax.bar(x - w, ndcg, w, label="NDCG@10", color="#4C78A8")
        ax.bar(x, r20, w, label="Recall@20", color="#F58518")
        ax.bar(x + w, auc, w, label="AUROC", color="#54A24B")
        ax.axvspan(len(m_order) - 1.5, len(m_order) - 0.5, color="#E45756", alpha=0.10)
        for i in range(len(m_order)):
            ax.text(i - w, ndcg[i] + 0.015, f"{ndcg[i]:.3f}", ha="center", fontsize=6.5, rotation=90)
            ax.text(i + w, auc[i] + 0.015, f"{auc[i]:.3f}", ha="center", fontsize=6.5, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([s for _, s in m_order], fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left")

    ax = axes[1, 1]
    a_labels = [lbl for lbl, _ in abl_configs]
    y_a = np.arange(len(a_labels))
    cold_ndcg = [prev["ablation_v2"]["cold_start"][k]["NDCG@10"]["mean"] for k in a_labels]
    temp_ndcg = [prev["ablation_v2"]["temporal"][k]["NDCG@10"]["mean"] for k in a_labels]
    ax.barh(y_a - 0.18, cold_ndcg, 0.34, label="Cold-Start NDCG@10", color="#F58518")
    ax.barh(y_a + 0.18, temp_ndcg, 0.34, label="Temporal >=2023 NDCG@10", color="#E45756")
    for i in range(len(a_labels)):
        ax.text(cold_ndcg[i] + 0.004, i - 0.18, f"{cold_ndcg[i]:.3f}", va="center", fontsize=7.5)
        ax.text(temp_ndcg[i] + 0.004, i + 0.18, f"{temp_ndcg[i]:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y_a)
    ax.set_yticklabels(a_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(cold_ndcg), max(temp_ndcg)) * 1.25 + 0.04)
    ax.set_title("D. Component Ablation of CommHGT-v2")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(_REPO_ROOT, "/results/real_benchmark_comparison.png".lstrip("/")))
    print("\nSaved results/real_benchmark_results_v2.json and updated results/real_benchmark_comparison.png")


if __name__ == "__main__":
    main()
