from __future__ import annotations

import torch


def topk_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    k: int = 5,
) -> tuple[float, float, float]:
    """
    Compute:
        Acc@1
        Acc@k
        MRR

    logits:
        [batch_size, num_classes]

    targets:
        [batch_size]

    MRR is computed using the full ranking over all classes,
    not only the top-k predictions.
    """

    if logits.ndim != 2:
        raise ValueError(
            "logits must have shape [batch, num_classes]."
        )

    if targets.ndim != 1:
        raise ValueError(
            "targets must have shape [batch]."
        )

    if logits.size(0) != targets.size(0):
        raise ValueError(
            "Batch size of logits and targets must match."
        )

    if targets.numel() == 0:
        raise ValueError(
            "Cannot compute metrics on empty batch."
        )

    batch_size = targets.size(0)

    max_k = min(k, logits.size(1))

    # ---------------------------------------------------------
    # Top-k predictions
    # ---------------------------------------------------------

    topk_indices = torch.topk(
        logits,
        k=max_k,
        dim=1,
    ).indices

    # ---------------------------------------------------------
    # Acc@1
    # ---------------------------------------------------------

    acc1 = (
        topk_indices[:, 0] == targets
    ).float().mean().item()

    # ---------------------------------------------------------
    # Acc@K
    # ---------------------------------------------------------

    correct_topk = (
        topk_indices == targets.unsqueeze(1)
    ).any(dim=1)

    acck = (
        correct_topk.float().mean().item()
    )

    # ---------------------------------------------------------
    # Full-ranking MRR
    # ---------------------------------------------------------
    #
    # Rank(target) =
    #   1 + number of classes with a score strictly greater
    #       than the target score.
    #
    # This avoids sorting all 23,523 classes.
    # ---------------------------------------------------------

    target_scores = logits.gather(
        1,
        targets.unsqueeze(1),
    )

    ranks = (
        (logits > target_scores).sum(dim=1)
        + 1
    )

    reciprocal_ranks = (
        1.0 / ranks.float()
    )

    mrr = (
        reciprocal_ranks.mean().item()
    )

    return acc1, acck, mrr