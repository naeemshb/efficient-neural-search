"""Listwise losses for the supervised and distilled student arms (FP32, masked)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits.float().masked_fill(~mask, float("-inf")), dim=-1)


def label_loss(student: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against equal mass on every judged positive.  Shapes: [queries, list]."""
    labels = labels.float() * mask
    target = labels / labels.sum(dim=-1, keepdim=True)
    logp = _masked_log_softmax(student, mask)
    per_query = -(torch.where(mask, target * logp, torch.zeros_like(logp))).sum(dim=-1)
    return per_query.mean()


def soft_loss(
    student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor, temperature: float
) -> torch.Tensor:
    """T^2 * KL(softmax(teacher / T) || softmax(student / T)), averaged over queries."""
    log_p_teacher = _masked_log_softmax(teacher / temperature, mask)
    log_p_student = _masked_log_softmax(student / temperature, mask)
    terms = log_p_teacher.exp() * (log_p_teacher - log_p_student)
    per_query = torch.where(mask, terms, torch.zeros_like(terms)).sum(dim=-1)
    return temperature**2 * per_query.mean()


def combined_loss(
    student: torch.Tensor,
    teacher: torch.Tensor | None,
    labels: torch.Tensor,
    mask: torch.Tensor,
    alpha: float,
    temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    hard = label_loss(student, labels, mask)
    if alpha == 0.0:
        return hard, {"label_loss": hard.item(), "soft_loss": float("nan")}
    if teacher is None:
        raise ValueError("teacher scores are required when alpha > 0")
    soft = soft_loss(student, teacher.detach(), mask, temperature)
    return (1 - alpha) * hard + alpha * soft, {"label_loss": hard.item(), "soft_loss": soft.item()}
