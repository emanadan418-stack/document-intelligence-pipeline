"""Precision, recall and F1 calculations for extraction evaluation."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


def normalize_answer(text: Optional[str]) -> str:
    """
    Normalise an answer string for comparison.

    - Lowercase
    - Remove punctuation except hyphens
    - Collapse whitespace
    """
    if text is None:
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_set(text: str) -> set[str]:
    """Return a set of tokens from a normalised string."""
    return set(normalize_answer(text).split())


def token_overlap_f1(prediction: Optional[str], ground_truth: Optional[str]) -> float:
    """
    Compute token-overlap F1 between prediction and ground truth.

    Matches the SQuAD evaluation metric. Returns 0.0 when either is empty.
    """
    pred_tokens = token_set(prediction or "")
    truth_tokens = token_set(ground_truth or "")

    if not pred_tokens and not truth_tokens:
        return 1.0  # both empty — correct null prediction
    if not pred_tokens or not truth_tokens:
        return 0.0

    common = pred_tokens & truth_tokens
    if not common:
        return 0.0

    prec = len(common) / len(pred_tokens)
    rec = len(common) / len(truth_tokens)
    f1 = 2 * prec * rec / (prec + rec)
    return f1


def token_overlap_f1_multi(
    prediction: Optional[str],
    ground_truths: list[Optional[str]],
) -> float:
    """
    Compute token-overlap F1 against multiple ground-truth spans.

    Returns the maximum F1 over all spans (SQuAD multi-answer evaluation style).
    An empty ground_truths list is treated as a single None ground truth.
    """
    if not ground_truths:
        return token_overlap_f1(prediction, None)
    return max(token_overlap_f1(prediction, gt) for gt in ground_truths)


def exact_match(prediction: Optional[str], ground_truth: Optional[str]) -> bool:
    """Return True when normalised strings are identical.

    Both-null returns False — consistent with precision_recall_f1, which skips
    null-null pairs rather than counting them as correct.
    """
    if prediction is None and ground_truth is None:
        return False
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def exact_match_multi(
    prediction: Optional[str],
    ground_truths: list[Optional[str]],
) -> bool:
    """Return True when prediction exactly matches any ground-truth span."""
    if not ground_truths:
        return exact_match(prediction, None)
    return any(exact_match(prediction, gt) for gt in ground_truths)


def precision_recall_f1(
    predictions: list[Optional[str]],
    ground_truths: list[Optional[str]],
    threshold: float = 0.5,
) -> tuple[float, float, float]:
    """
    Compute macro precision, recall and F1 over a list of predictions.

    A prediction is counted as a True Positive if its token-overlap F1 with
    the ground truth exceeds `threshold`.

    Returns (precision, recall, f1).
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal length")

    tp = 0
    fp = 0
    fn = 0

    for pred, truth in zip(predictions, ground_truths):
        f1 = token_overlap_f1(pred, truth)
        predicted_null = pred is None or normalize_answer(pred) == ""
        truth_null = truth is None or normalize_answer(truth) == ""

        if truth_null and predicted_null:
            # Both null — correct null prediction, don't count as error
            continue
        elif truth_null and not predicted_null:
            fp += 1  # predicted something when nothing expected
        elif not truth_null and predicted_null:
            fn += 1  # missed a real value
        else:
            if f1 >= threshold:
                tp += 1
            else:
                fp += 1
                fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1_score


def precision_recall_f1_multi(
    predictions: list[Optional[str]],
    ground_truth_spans: list[list[Optional[str]]],
    threshold: float = 0.5,
) -> tuple[float, float, float]:
    """
    Compute precision, recall and F1 where each sample may have multiple
    ground-truth spans.

    A prediction is a TP if its max token-overlap F1 over all spans of that
    sample exceeds ``threshold``.  truth_null means the sample has no non-empty
    spans at all.

    Returns (precision, recall, f1).
    """
    if len(predictions) != len(ground_truth_spans):
        raise ValueError("predictions and ground_truth_spans must have equal length")

    tp = fp = fn = 0

    for pred, spans in zip(predictions, ground_truth_spans):
        f1 = token_overlap_f1_multi(pred, spans)
        predicted_null = pred is None or normalize_answer(pred) == ""
        truth_null = not spans or all(
            s is None or normalize_answer(s) == "" for s in spans
        )

        if truth_null and predicted_null:
            continue
        elif truth_null and not predicted_null:
            fp += 1
        elif not truth_null and predicted_null:
            fn += 1
        else:
            if f1 >= threshold:
                tp += 1
            else:
                fp += 1
                fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1_score


@dataclass
class FieldMetrics:
    field_name: str
    num_samples: int
    precision: float
    recall: float
    f1: float
    exact_match_rate: float
    null_prediction_rate: float
    null_ground_truth_rate: float
    # False when no CUAD v1 category maps to this field — it cannot be evaluated
    # against official CUAD annotations and is excluded from CUAD aggregate scores.
    cuad_evaluable: bool = True


@dataclass
class CUADCategoryMetrics:
    """Per-CUAD-category evaluation metrics (all 41 categories)."""

    category_name: str
    # Which of our 10 extraction fields this category maps to, or None if unmapped.
    mapped_field: Optional[str]
    # True when the extractor has a field for this category.
    # False for the 29 unmapped categories — predictions are always null.
    has_extractor_coverage: bool
    num_samples: int
    precision: float
    recall: float
    f1: float
    exact_match_rate: float
    null_ground_truth_rate: float  # fraction of contracts without this clause


@dataclass
class EvaluationReport:
    """Aggregated evaluation report across all fields and documents."""

    total_documents: int
    total_fields_evaluated: int
    overall_precision: float
    overall_recall: float
    overall_f1: float
    field_metrics: list[FieldMetrics] = field(default_factory=list)
    # Per-CUAD-category metrics; populated only when real CUAD samples are evaluated
    cuad_category_metrics: list[CUADCategoryMetrics] = field(default_factory=list)
    latency_stats: dict = field(default_factory=dict)
    parsing_success_rate: float = 1.0
    errors: list[str] = field(default_factory=list)
    # Provenance: "cuad" (real CUAD data), "synthetic", or "mixed"
    data_source: str = "unknown"
    # Number of real CUAD documents (vs synthetic) in this evaluation
    real_cuad_documents: int = 0

    def to_dict(self) -> dict:
        return {
            "data_source": self.data_source,
            "real_cuad_documents": self.real_cuad_documents,
            "total_documents": self.total_documents,
            "total_fields_evaluated": self.total_fields_evaluated,
            "overall_precision": round(self.overall_precision, 4),
            "overall_recall": round(self.overall_recall, 4),
            "overall_f1": round(self.overall_f1, 4),
            "parsing_success_rate": round(self.parsing_success_rate, 4),
            "field_metrics": [
                {
                    "field": m.field_name,
                    "cuad_evaluable": m.cuad_evaluable,
                    "precision": round(m.precision, 4),
                    "recall": round(m.recall, 4),
                    "f1": round(m.f1, 4),
                    "exact_match_rate": round(m.exact_match_rate, 4),
                    "null_prediction_rate": round(m.null_prediction_rate, 4),
                    "null_ground_truth_rate": round(m.null_ground_truth_rate, 4),
                    "num_samples": m.num_samples,
                }
                for m in self.field_metrics
            ],
            "cuad_category_metrics": [
                {
                    "category": m.category_name,
                    "mapped_field": m.mapped_field,
                    "has_extractor_coverage": m.has_extractor_coverage,
                    "precision": round(m.precision, 4),
                    "recall": round(m.recall, 4),
                    "f1": round(m.f1, 4),
                    "exact_match_rate": round(m.exact_match_rate, 4),
                    "null_ground_truth_rate": round(m.null_ground_truth_rate, 4),
                    "num_samples": m.num_samples,
                }
                for m in self.cuad_category_metrics
            ],
            "latency_stats": self.latency_stats,
            "errors": self.errors,
        }


def field_level_metrics(
    field_name: str,
    predictions: list[Optional[str]],
    ground_truths: list[Optional[str]],
    threshold: float = 0.5,
    cuad_evaluable: bool = True,
) -> FieldMetrics:
    """Compute FieldMetrics for one field across multiple samples."""
    n = len(predictions)
    prec, rec, f1 = precision_recall_f1(predictions, ground_truths, threshold)
    em = sum(exact_match(p, t) for p, t in zip(predictions, ground_truths)) / n if n else 0.0
    null_pred = sum(1 for p in predictions if p is None or normalize_answer(p) == "") / n if n else 0.0
    null_truth = sum(1 for t in ground_truths if t is None or normalize_answer(t) == "") / n if n else 0.0

    return FieldMetrics(
        field_name=field_name,
        num_samples=n,
        precision=prec,
        recall=rec,
        f1=f1,
        exact_match_rate=em,
        null_prediction_rate=null_pred,
        null_ground_truth_rate=null_truth,
        cuad_evaluable=cuad_evaluable,
    )


def category_level_metrics(
    category_name: str,
    mapped_field: Optional[str],
    predictions: list[Optional[str]],
    ground_truth_spans: list[list[Optional[str]]],
    threshold: float = 0.5,
) -> CUADCategoryMetrics:
    """
    Compute CUADCategoryMetrics for one CUAD category.

    Uses multi-span evaluation: a prediction is a TP if its max F1 over all
    answer spans exceeds ``threshold``.
    """
    n = len(predictions)
    prec, rec, f1 = precision_recall_f1_multi(predictions, ground_truth_spans, threshold)
    em = (
        sum(exact_match_multi(p, spans) for p, spans in zip(predictions, ground_truth_spans)) / n
        if n else 0.0
    )
    null_truth = (
        sum(
            1 for spans in ground_truth_spans
            if not spans or all(s is None or normalize_answer(s) == "" for s in spans)
        ) / n
        if n else 0.0
    )

    return CUADCategoryMetrics(
        category_name=category_name,
        mapped_field=mapped_field,
        has_extractor_coverage=mapped_field is not None,
        num_samples=n,
        precision=prec,
        recall=rec,
        f1=f1,
        exact_match_rate=em,
        null_ground_truth_rate=null_truth,
    )
