"""
Full-Universe Top-K Clinical Ranking Metrics over all 1,749 DOID modern diseases.
Strictly masks training (+ validation during test) positives from candidate diseases.
"""

from typing import Dict, Set
import numpy as np


def evaluate_full_universe(
    score_matrix: np.ndarray,
    mask_pos: Dict[int, Set[int]],
    eval_pos: Dict[int, Set[int]],
) -> Dict[str, float]:
    n_p, n_d = score_matrix.shape
    r10s, r20s, ndcg10s, mrrs, aurocs = [], [], [], [], []
    log_disc = 1.0 / np.log2(np.arange(2, 12))

    for p, gt in eval_pos.items():
        if not gt:
            continue
        scores = score_matrix[p].copy()
        masked = mask_pos.get(p, set())
        for d in masked:
            scores[d] = -1e18

        order = np.argsort(-scores)
        top10 = order[:10]
        top20 = order[:20]

        hits10 = np.array([1.0 if int(d) in gt else 0.0 for d in top10], dtype=np.float64)
        hits20 = sum(1.0 for d in top20 if int(d) in gt)

        r10s.append(hits10.sum() / len(gt))
        r20s.append(hits20 / len(gt))

        dcg = (hits10 * log_disc).sum()
        ideal = np.ones(min(10, len(gt)), dtype=np.float64)
        idcg = (ideal * log_disc[: len(ideal)]).sum()
        ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)

        # MRR (first hit rank)
        ranks = np.where(np.isin(order, list(gt)))[0]
        mrrs.append(1.0 / (ranks[0] + 1) if len(ranks) > 0 else 0.0)

        # Exact AUROC over all non-masked candidate diseases
        valid_mask = np.ones(n_d, dtype=bool)
        for d in masked:
            valid_mask[d] = False
        valid_ids = np.where(valid_mask)[0]
        y_true = np.isin(valid_ids, list(gt))
        y_score = score_matrix[p, valid_ids]
        pos_s = y_score[y_true]
        neg_s = y_score[~y_true]
        if len(pos_s) > 0 and len(neg_s) > 0:
            cmp = (pos_s[:, None] > neg_s[None, :]).astype(np.float64)
            ties = (pos_s[:, None] == neg_s[None, :]).astype(np.float64)
            aurocs.append(float((cmp.sum() + 0.5 * ties.sum()) / (len(pos_s) * len(neg_s))))

    return {
        "Recall@10": float(np.mean(r10s)) if r10s else 0.0,
        "Recall@20": float(np.mean(r20s)) if r20s else 0.0,
        "NDCG@10": float(np.mean(ndcg10s)) if ndcg10s else 0.0,
        "MRR": float(np.mean(mrrs)) if mrrs else 0.0,
        "AUROC": float(np.mean(aurocs)) if aurocs else 0.0,
    }
