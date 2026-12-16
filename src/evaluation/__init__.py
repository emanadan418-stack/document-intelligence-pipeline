"""Evaluation package — CUAD benchmarking and metrics."""
from .metrics import (
    precision_recall_f1,
    precision_recall_f1_multi,
    field_level_metrics,
    category_level_metrics,
    token_overlap_f1_multi,
    EvaluationReport,
    FieldMetrics,
    CUADCategoryMetrics,
)
from .cuad_loader import CUADLoader, CUADSample, CUAD_CATEGORIES, CUAD_TO_FIELD_MAP
from .evaluator import PipelineEvaluator

__all__ = [
    "precision_recall_f1",
    "precision_recall_f1_multi",
    "field_level_metrics",
    "category_level_metrics",
    "token_overlap_f1_multi",
    "EvaluationReport",
    "FieldMetrics",
    "CUADCategoryMetrics",
    "CUADLoader",
    "CUADSample",
    "CUAD_CATEGORIES",
    "CUAD_TO_FIELD_MAP",
    "PipelineEvaluator",
]
