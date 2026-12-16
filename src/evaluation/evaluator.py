"""End-to-end evaluation pipeline for the extraction system."""
from __future__ import annotations

import logging
import statistics
from typing import Optional

from ..extraction.extractor import ContractExtractor
from ..extraction.models import ExtractionResult
from ..parsers.base import ParsedDocument, DocumentPage
from .cuad_loader import CUAD_CATEGORIES, CUAD_TO_FIELD_MAP, CUAD_UNEVALUABLE_FIELDS, CUADLoader, CUADSample
from .metrics import (
    CUADCategoryMetrics,
    EvaluationReport,
    FieldMetrics,
    category_level_metrics,
    field_level_metrics,
    precision_recall_f1,
)

logger = logging.getLogger(__name__)

CONTRACT_FIELDS = [
    "contract_title",
    "effective_date",
    "expiration_date",
    "parties",
    "governing_law",
    "renewal_terms",
    "notice_period",
    "payment_terms",
    "liability_limitations",
    "confidentiality_obligations",
]


class PipelineEvaluator:
    """
    Runs the full extraction pipeline on CUAD samples and computes metrics.

    Two evaluation tracks run in a single pass:

    1. **10-field evaluation** — compares the extractor's structured output
       against the mapped annotations in ``sample.annotations``.  Runs for
       all samples (synthetic and real CUAD).

    2. **41-category evaluation** — compares predictions against the original
       CUAD category annotations in ``sample.cuad_category_spans``.  Runs only
       for samples where ``is_real_cuad=True``.  Categories not mapped to any
       extraction field always receive null predictions and report recall=0,
       which is the honest result given the extractor's scope.
    """

    def __init__(self, extractor: Optional[ContractExtractor] = None) -> None:
        self.extractor = extractor or ContractExtractor()

    def evaluate_samples(
        self, samples: list[CUADSample], max_samples: Optional[int] = None
    ) -> EvaluationReport:
        """
        Run extraction on all samples and compute precision/recall/F1.

        Uses the sample text directly (no PDF parsing needed for evaluation).
        """
        if max_samples:
            samples = samples[:max_samples]

        # Determine data type early — needed to decide which fields go into the aggregate
        real_count = sum(1 for s in samples if getattr(s, "is_real_cuad", False))

        # 10-field evaluation accumulators
        all_preds: dict[str, list] = {f: [] for f in CONTRACT_FIELDS}
        all_truths: dict[str, list] = {f: [] for f in CONTRACT_FIELDS}

        # 41-category evaluation accumulators (real CUAD only)
        all_cat_preds: dict[str, list[Optional[str]]] = {c: [] for c in CUAD_CATEGORIES}
        all_cat_spans: dict[str, list[list[Optional[str]]]] = {c: [] for c in CUAD_CATEGORIES}

        latencies: list[float] = []
        errors: list[str] = []
        parse_successes = 0

        for i, sample in enumerate(samples):
            logger.info("Evaluating sample %d/%d: %s", i + 1, len(samples), sample.contract_id)

            parsed_doc = self._text_to_parsed_doc(sample)
            parse_successes += 1  # text is always available for synthetic/CUAD

            result: ExtractionResult = self.extractor.extract(parsed_doc)

            if result.latency_seconds is not None:
                latencies.append(result.latency_seconds)

            extraction_failed = not result.success or result.extraction is None

            if extraction_failed:
                errors.append(
                    f"{sample.contract_id}: extraction failed — {result.validation_errors}"
                )

            # --- 10-field track ---
            for fname in CONTRACT_FIELDS:
                if extraction_failed:
                    pred_val = None
                else:
                    pred_field = getattr(result.extraction, fname, None)
                    pred_val = pred_field.value if pred_field else None
                all_preds[fname].append(pred_val)
                all_truths[fname].append(sample.annotations.get(fname))

            # --- 41-category track (real CUAD samples only) ---
            if sample.is_real_cuad:
                for cat in CUAD_CATEGORIES:
                    # Ground truth: all answer spans for this category
                    spans: list[Optional[str]] = sample.cuad_category_spans.get(cat, []) or []
                    all_cat_spans[cat].append(spans if spans else [])

                    # Prediction: use the mapped extraction field's value, if any
                    mapped_field = CUAD_TO_FIELD_MAP.get(cat)
                    if mapped_field and not extraction_failed:
                        pred_field = getattr(result.extraction, mapped_field, None)
                        cat_pred: Optional[str] = pred_field.value if pred_field else None
                    else:
                        cat_pred = None
                    all_cat_preds[cat].append(cat_pred)

        # --- Compute 10-field metrics ---
        field_reports: list[FieldMetrics] = []
        all_flat_preds: list = []
        all_flat_truths: list = []

        for fname in CONTRACT_FIELDS:
            preds = all_preds[fname]
            truths = all_truths[fname]
            if preds:
                # payment_terms (and any other CUAD_UNEVALUABLE_FIELDS) cannot be
                # scored against CUAD v1 ground truth — no corresponding category exists.
                evaluable = fname not in CUAD_UNEVALUABLE_FIELDS or real_count == 0
                fm = field_level_metrics(fname, preds, truths, cuad_evaluable=evaluable)
                field_reports.append(fm)
                # Exclude unevaluable fields from CUAD-based aggregate scores
                if evaluable:
                    all_flat_preds.extend(preds)
                    all_flat_truths.extend(truths)

        overall_p, overall_r, overall_f1 = (
            precision_recall_f1(all_flat_preds, all_flat_truths)
            if all_flat_preds
            else (0.0, 0.0, 0.0)
        )

        # --- Compute 41-category metrics (only when real CUAD data is present) ---
        cuad_cat_metrics: list[CUADCategoryMetrics] = []
        if real_count > 0:
            for cat in CUAD_CATEGORIES:
                preds_c = all_cat_preds[cat]
                spans_c = all_cat_spans[cat]
                if preds_c:
                    mapped_field = CUAD_TO_FIELD_MAP.get(cat)
                    cm = category_level_metrics(cat, mapped_field, preds_c, spans_c)
                    cuad_cat_metrics.append(cm)

        # --- Latency stats ---
        latency_stats = {}
        if latencies:
            latency_stats = {
                "mean_seconds": round(statistics.mean(latencies), 3),
                "median_seconds": round(statistics.median(latencies), 3),
                "min_seconds": round(min(latencies), 3),
                "max_seconds": round(max(latencies), 3),
            }

        # --- Data source label ---
        synth_count = len(samples) - real_count
        if real_count > 0 and synth_count == 0:
            data_source = "cuad"
        elif real_count == 0 and synth_count > 0:
            data_source = "synthetic"
        elif real_count > 0 and synth_count > 0:
            data_source = "mixed"
        else:
            data_source = "unknown"

        return EvaluationReport(
            total_documents=len(samples),
            total_fields_evaluated=len(all_flat_preds),
            overall_precision=overall_p,
            overall_recall=overall_r,
            overall_f1=overall_f1,
            field_metrics=field_reports,
            cuad_category_metrics=cuad_cat_metrics,
            latency_stats=latency_stats,
            parsing_success_rate=parse_successes / len(samples) if samples else 0.0,
            errors=errors,
            data_source=data_source,
            real_cuad_documents=real_count,
        )

    @staticmethod
    def _text_to_parsed_doc(sample: CUADSample) -> ParsedDocument:
        """Wrap a CUAD text sample as a ParsedDocument for the extractor."""
        page = DocumentPage(page_number=1, text=sample.text)
        return ParsedDocument(
            file_path=sample.file_name,
            total_pages=1,
            pages=[page],
            parser_name="cuad_text",
        )

    def compare_parsers(
        self,
        samples: list[CUADSample],
        parsers: list,  # list[BaseParser]
        pdf_dir: Optional[str] = None,
    ) -> dict[str, EvaluationReport]:
        """
        Compare multiple parsers by running evaluation for each.

        Returns a dict mapping parser_name → EvaluationReport.
        """
        from pathlib import Path

        reports: dict[str, EvaluationReport] = {}

        for parser in parsers:
            logger.info("Evaluating parser: %s", parser.name)
            parsed_samples: list[CUADSample] = []

            for sample in samples:
                if pdf_dir:
                    pdf_path = Path(pdf_dir) / sample.file_name
                    if pdf_path.exists():
                        parsed = parser.parse(pdf_path)
                        from copy import deepcopy
                        s = deepcopy(sample)
                        s.text = parsed.full_text if parsed.success else sample.text
                        parsed_samples.append(s)
                        continue
                parsed_samples.append(sample)

            reports[parser.name] = self.evaluate_samples(parsed_samples)

        return reports
