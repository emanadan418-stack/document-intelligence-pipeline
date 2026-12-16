"""Unit tests for evaluation module."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.evaluation.metrics import (
    normalize_answer,
    token_overlap_f1,
    token_overlap_f1_multi,
    exact_match,
    exact_match_multi,
    precision_recall_f1,
    precision_recall_f1_multi,
    field_level_metrics,
    category_level_metrics,
    CUADCategoryMetrics,
    EvaluationReport,
)
from src.evaluation.cuad_loader import (
    CUADLoader,
    CUADSample,
    CUAD_CATEGORIES,
    CUAD_TO_FIELD_MAP,
    CUAD_UNEVALUABLE_FIELDS,
)
from src.evaluation.evaluator import PipelineEvaluator, CONTRACT_FIELDS
from src.extraction.models import ContractExtraction, ExtractedField, ExtractionResult


# ---------------------------------------------------------------------------
# Metric unit tests
# ---------------------------------------------------------------------------

class TestNormalizeAnswer:
    def test_lowercases(self):
        assert normalize_answer("Delaware") == "delaware"

    def test_removes_punctuation(self):
        assert "," not in normalize_answer("Jan 1, 2024")

    def test_collapses_whitespace(self):
        assert normalize_answer("  foo  bar  ") == "foo bar"

    def test_none_returns_empty(self):
        assert normalize_answer(None) == ""


class TestTokenOverlapF1:
    def test_exact_match(self):
        assert token_overlap_f1("state of delaware", "state of delaware") == 1.0

    def test_no_overlap(self):
        assert token_overlap_f1("california", "new york") == 0.0

    def test_partial_overlap(self):
        f1 = token_overlap_f1("state of california", "california law")
        assert 0.0 < f1 < 1.0

    def test_both_none(self):
        assert token_overlap_f1(None, None) == 1.0

    def test_pred_none_truth_present(self):
        assert token_overlap_f1(None, "Delaware") == 0.0

    def test_pred_present_truth_none(self):
        assert token_overlap_f1("Delaware", None) == 0.0


class TestTokenOverlapF1Multi:
    """Regression tests for multi-span F1 (audit finding B)."""

    def test_matches_best_span(self):
        # prediction matches the second span perfectly
        f1 = token_overlap_f1_multi("new york", ["california", "new york"])
        assert f1 == 1.0

    def test_empty_spans_treated_as_null(self):
        assert token_overlap_f1_multi("x", []) == 0.0

    def test_all_null_spans(self):
        # both prediction and truth are effectively null
        assert token_overlap_f1_multi(None, [None]) == 1.0

    def test_partial_match_returned(self):
        f1 = token_overlap_f1_multi("state of california", ["california"])
        assert f1 > 0.0

    def test_max_taken_not_first(self):
        # First span has no overlap, second has perfect overlap
        f1 = token_overlap_f1_multi("delaware", ["new york", "delaware"])
        assert f1 == 1.0


class TestExactMatch:
    def test_exact_match_ignores_case(self):
        assert exact_match("Delaware", "delaware")

    def test_mismatch(self):
        assert not exact_match("California", "Delaware")

    def test_none_none_returns_false(self):
        """Both-null returns False — consistent with F1 null-null skip (fix 2)."""
        assert not exact_match(None, None)


class TestExactMatchMulti:
    def test_matches_one_span(self):
        assert exact_match_multi("Delaware", ["California", "Delaware"])

    def test_no_match(self):
        assert not exact_match_multi("Texas", ["California", "Delaware"])

    def test_empty_spans_match_null(self):
        """None vs empty spans — both null — returns False (fix 2)."""
        assert not exact_match_multi(None, [])


class TestPrecisionRecallF1:
    def test_all_correct(self):
        preds = ["Delaware", "30 days"]
        truths = ["Delaware", "30 days"]
        p, r, f1 = precision_recall_f1(preds, truths)
        assert p == 1.0 and r == 1.0 and f1 == 1.0

    def test_all_wrong(self):
        preds = ["California", "net sixty"]
        truths = ["Delaware", "net thirty"]
        p, r, f1 = precision_recall_f1(preds, truths, threshold=0.9)
        assert f1 == 0.0

    def test_all_null_correct(self):
        preds = [None, None]
        truths = [None, None]
        p, r, f1 = precision_recall_f1(preds, truths)
        assert isinstance(f1, float)

    def test_missed_value(self):
        preds = [None, "Delaware"]
        truths = ["something", "Delaware"]
        p, r, f1 = precision_recall_f1(preds, truths)
        assert r < 1.0

    def test_false_positive(self):
        preds = ["fabricated value", None]
        truths = [None, None]
        p, r, f1 = precision_recall_f1(preds, truths)
        assert p < 1.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            precision_recall_f1(["a"], ["a", "b"])

    def test_partial_overlap_above_threshold(self):
        preds = ["governed by state of delaware"]
        truths = ["state of delaware"]
        p, r, f1 = precision_recall_f1(preds, truths, threshold=0.5)
        assert f1 > 0.0

    def test_partial_overlap_below_threshold(self):
        preds = ["completely wrong jurisdiction"]
        truths = ["delaware"]
        p, r, f1 = precision_recall_f1(preds, truths, threshold=0.9)
        assert f1 == 0.0


class TestPrecisionRecallF1Multi:
    """Regression tests for multi-span P/R/F1 (audit finding B)."""

    def test_perfect_on_second_span(self):
        preds = ["new york"]
        spans = [["california", "new york"]]
        p, r, f1 = precision_recall_f1_multi(preds, spans)
        assert f1 == 1.0

    def test_all_null(self):
        preds = [None]
        spans = [[]]
        p, r, f1 = precision_recall_f1_multi(preds, spans)
        assert isinstance(f1, float)

    def test_missed_all_spans(self):
        preds = [None]
        spans = [["california"]]
        p, r, f1 = precision_recall_f1_multi(preds, spans)
        assert r == 0.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            precision_recall_f1_multi(["a"], [["a"], ["b"]])


class TestFieldLevelMetrics:
    def test_basic(self):
        fm = field_level_metrics(
            "governing_law",
            ["Delaware", "California"],
            ["Delaware", "New York"],
        )
        assert fm.field_name == "governing_law"
        assert fm.num_samples == 2
        assert 0.0 <= fm.f1 <= 1.0
        assert 0.0 <= fm.exact_match_rate <= 1.0

    def test_all_null_predictions(self):
        fm = field_level_metrics(
            "renewal_terms",
            [None, None],
            ["auto-renew", "annual renewal"],
        )
        assert fm.recall == 0.0
        assert fm.null_prediction_rate == 1.0

    def test_all_null_ground_truth(self):
        fm = field_level_metrics(
            "payment_terms",
            [None, None],
            [None, None],
        )
        assert fm.null_ground_truth_rate == 1.0


class TestCategoryLevelMetrics:
    """Tests for multi-span category evaluation."""

    def test_basic_category_metrics(self):
        cm = category_level_metrics(
            "Cap On Liability",
            "liability_limitations",
            ["1M USD"],
            [["1 million USD", "1M USD"]],
        )
        assert cm.category_name == "Cap On Liability"
        assert cm.mapped_field == "liability_limitations"
        assert cm.has_extractor_coverage is True
        assert cm.f1 == 1.0

    def test_unmapped_category(self):
        cm = category_level_metrics(
            "Audit Rights",
            None,
            [None],
            [["annual audit"]],
        )
        assert cm.has_extractor_coverage is False
        assert cm.recall == 0.0

    def test_null_ground_truth_rate(self):
        cm = category_level_metrics(
            "Insurance",
            None,
            [None, None],
            [[], []],
        )
        assert cm.null_ground_truth_rate == 1.0


# ---------------------------------------------------------------------------
# CUAD category constants
# ---------------------------------------------------------------------------

class TestCUADConstants:
    def test_41_categories(self):
        assert len(CUAD_CATEGORIES) == 41

    def test_known_categories_present(self):
        assert "Parties" in CUAD_CATEGORIES
        assert "Governing Law" in CUAD_CATEGORIES
        assert "Cap On Liability" in CUAD_CATEGORIES
        assert "Expiration Date" in CUAD_CATEGORIES
        assert "Third Party Beneficiary" in CUAD_CATEGORIES

    def test_field_map_values_are_valid_fields(self):
        """Every mapped field name must be a real CONTRACT_FIELDS entry (audit I)."""
        for cuad_name, field_name in CUAD_TO_FIELD_MAP.items():
            assert field_name in CONTRACT_FIELDS, (
                f"CUAD category '{cuad_name}' maps to unknown field '{field_name}'"
            )

    def test_payment_frequency_not_in_map(self):
        """'Payment Frequency' is not an official CUAD v1 category — must not be mapped (audit D)."""
        assert "Payment Frequency" not in CUAD_TO_FIELD_MAP

    def test_non_compete_not_in_map(self):
        """Non-Compete ≠ confidentiality_obligations — removed (audit E)."""
        assert "Non-Compete" not in CUAD_TO_FIELD_MAP

    def test_exclusivity_not_in_map(self):
        """Exclusivity ≠ renewal_terms — removed (audit E)."""
        assert "Exclusivity" not in CUAD_TO_FIELD_MAP

    def test_effective_date_before_agreement_date(self):
        """Effective Date must come before Agreement Date in map order (audit F)."""
        keys = list(CUAD_TO_FIELD_MAP.keys())
        eff_idx = keys.index("Effective Date")
        agr_idx = keys.index("Agreement Date")
        assert eff_idx < agr_idx, (
            "Effective Date must precede Agreement Date so it takes priority"
        )


# ---------------------------------------------------------------------------
# CUADSample flags and new fields
# ---------------------------------------------------------------------------

class TestCUADSampleFlags:
    def test_synthetic_samples_not_real_cuad(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()
        assert all(not s.is_real_cuad for s in samples)

    def test_synthetic_samples_no_category_answers(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()
        assert all(len(s.cuad_category_answers) == 0 for s in samples)

    def test_synthetic_samples_no_category_spans(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()
        assert all(len(s.cuad_category_spans) == 0 for s in samples)


# ---------------------------------------------------------------------------
# load_from_squad_json
# ---------------------------------------------------------------------------

def _make_squad_json(tmp_path: Path, contracts: list[dict]) -> Path:
    """Write a minimal SQuAD-style CUAD JSON file for testing."""
    data = {"data": []}
    for c in contracts:
        qas = []
        for cat, answers_list in c.get("answers", {}).items():
            if isinstance(answers_list, str):
                answers_list = [answers_list]
            elif answers_list is None:
                answers_list = []
            qa: dict = {
                "id": f"{c['title']}__{cat}__0",
                "question": f"Highlight the parts (if any) of this contract that correspond to '{cat}'",
                "answers": [{"text": a, "answer_start": 0} for a in answers_list],
                "is_impossible": len(answers_list) == 0,
            }
            qas.append(qa)
        data["data"].append({
            "title": c["title"],
            "paragraphs": [{"context": c.get("text", ""), "qas": qas}],
        })
    path = tmp_path / "CUAD_v1.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestLoadFromSquadJson:
    def test_basic_load(self, tmp_path):
        json_path = _make_squad_json(tmp_path, [
            {
                "title": "NDA_001.pdf",
                "text": "Agreement between Alpha and Beta.",
                "answers": {
                    "Parties": ["Alpha and Beta"],
                    "Governing Law": ["Delaware"],
                    "Expiration Date": None,
                },
            }
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert len(samples) == 1
        s = samples[0]
        assert s.contract_id == "NDA_001.pdf"
        assert s.is_real_cuad is True

    def test_annotations_mapped(self, tmp_path):
        json_path = _make_squad_json(tmp_path, [
            {
                "title": "contract.pdf",
                "text": "Some text.",
                "answers": {
                    "Parties": ["Acme Corp and Widget Inc"],
                    "Governing Law": ["California"],
                    "Expiration Date": ["December 31, 2025"],
                },
            }
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        s = samples[0]
        assert s.annotations.get("parties") == "Acme Corp and Widget Inc"
        assert s.annotations.get("governing_law") == "California"
        assert s.annotations.get("expiration_date") == "December 31, 2025"

    def test_no_answer_maps_to_none(self, tmp_path):
        json_path = _make_squad_json(tmp_path, [
            {"title": "c.pdf", "text": "text", "answers": {"Expiration Date": None}}
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert samples[0].annotations.get("expiration_date") is None

    def test_max_samples_respected(self, tmp_path):
        contracts = [
            {"title": f"c{i}.pdf", "text": "text", "answers": {}} for i in range(5)
        ]
        json_path = _make_squad_json(tmp_path, contracts)
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path), max_samples=3)
        assert len(samples) == 3

    def test_missing_file_raises(self, tmp_path):
        loader = CUADLoader(cuad_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError):
            loader.load_from_squad_json(json_path=str(tmp_path / "missing.json"))

    # --- Regression: audit finding B — multiple answer spans ---

    def test_multiple_spans_stored(self, tmp_path):
        """All answer spans must be stored in cuad_category_spans (audit B)."""
        json_path = _make_squad_json(tmp_path, [
            {
                "title": "c.pdf",
                "text": "text",
                "answers": {
                    "Parties": ["Acme Corp", "Widget Inc"],  # two spans
                },
            }
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        spans = samples[0].cuad_category_spans.get("Parties", [])
        assert len(spans) == 2
        assert "Acme Corp" in spans
        assert "Widget Inc" in spans

    def test_first_span_in_category_answers(self, tmp_path):
        """cuad_category_answers holds the first span for backward compat (audit B)."""
        json_path = _make_squad_json(tmp_path, [
            {
                "title": "c.pdf",
                "text": "text",
                "answers": {"Cap On Liability": ["1M USD", "one million dollars"]},
            }
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert samples[0].cuad_category_answers.get("Cap On Liability") == "1M USD"

    # --- Regression: audit finding C — exact-quote-only matching ---

    def test_exact_quote_matching_no_substring_fallback(self, tmp_path):
        """'Third Party Beneficiary' question must NOT match the 'Parties' category."""
        data = {
            "data": [{
                "title": "c.pdf",
                "paragraphs": [{
                    "context": "text",
                    "qas": [{
                        "id": "c__Third Party Beneficiary__0",
                        "question": "Highlight the parts ... 'Third Party Beneficiary' ...",
                        "answers": [{"text": "Section 12", "answer_start": 0}],
                        "is_impossible": False,
                    }],
                }],
            }]
        }
        path = tmp_path / "CUAD_v1.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(path))
        # Must be assigned to "Third Party Beneficiary", NOT "Parties"
        assert samples[0].cuad_category_answers.get("Third Party Beneficiary") == "Section 12"
        assert samples[0].cuad_category_answers.get("Parties") is None

    # --- Regression: audit finding F — Effective Date before Agreement Date ---

    def test_effective_date_beats_agreement_date(self, tmp_path):
        """When both are present, Effective Date annotation wins (audit F)."""
        json_path = _make_squad_json(tmp_path, [
            {
                "title": "c.pdf",
                "text": "text",
                "answers": {
                    "Agreement Date": ["June 1, 2023"],
                    "Effective Date": ["July 1, 2023"],
                },
            }
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert samples[0].annotations.get("effective_date") == "July 1, 2023"

    def test_agreement_date_fallback_when_no_effective_date(self, tmp_path):
        """Agreement Date is used as fallback when Effective Date is absent."""
        json_path = _make_squad_json(tmp_path, [
            {
                "title": "c.pdf",
                "text": "text",
                "answers": {
                    "Agreement Date": ["June 1, 2023"],
                },
            }
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert samples[0].annotations.get("effective_date") == "June 1, 2023"

    def test_cuad_category_answers_populated(self, tmp_path):
        json_path = _make_squad_json(tmp_path, [
            {"title": "c.pdf", "text": "text", "answers": {"Cap On Liability": ["1 million USD"]}}
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert samples[0].cuad_category_answers.get("Cap On Liability") == "1 million USD"


# ---------------------------------------------------------------------------
# load_from_csv
# ---------------------------------------------------------------------------

def _make_master_csv(tmp_path: Path, rows: list[dict]) -> Path:
    """Write a minimal CUAD master CSV for testing."""
    path = tmp_path / "master_clauses.csv"
    fieldnames = ["Filename"] + CUAD_CATEGORIES
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            full_row = {f: "" for f in fieldnames}
            full_row.update(row)
            writer.writerow(full_row)
    return path


class TestLoadFromCSV:
    def test_basic_load(self, tmp_path):
        csv_path = _make_master_csv(tmp_path, [
            {"Filename": "contract_001.pdf", "Parties": "A Corp and B LLC"},
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_csv(csv_path=str(csv_path))
        assert len(samples) == 1
        s = samples[0]
        assert s.is_real_cuad is True
        assert s.annotations.get("parties") == "A Corp and B LLC"

    def test_empty_cell_maps_to_none(self, tmp_path):
        csv_path = _make_master_csv(tmp_path, [
            {"Filename": "c.pdf", "Governing Law": ""},
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_csv(csv_path=str(csv_path))
        assert samples[0].annotations.get("governing_law") is None

    def test_max_samples_respected(self, tmp_path):
        rows = [{"Filename": f"c{i}.pdf"} for i in range(5)]
        csv_path = _make_master_csv(tmp_path, rows)
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_csv(csv_path=str(csv_path), max_samples=2)
        assert len(samples) == 2

    def test_missing_file_raises(self, tmp_path):
        loader = CUADLoader(cuad_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError):
            loader.load_from_csv(csv_path=str(tmp_path / "missing.csv"))

    def test_category_answers_stored(self, tmp_path):
        csv_path = _make_master_csv(tmp_path, [
            {"Filename": "c.pdf", "Cap On Liability": "2M USD"},
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_csv(csv_path=str(csv_path))
        assert samples[0].cuad_category_answers.get("Cap On Liability") == "2M USD"

    def test_category_spans_stored(self, tmp_path):
        """CSV single-span data must populate cuad_category_spans."""
        csv_path = _make_master_csv(tmp_path, [
            {"Filename": "c.pdf", "Cap On Liability": "2M USD"},
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_csv(csv_path=str(csv_path))
        assert samples[0].cuad_category_spans.get("Cap On Liability") == ["2M USD"]

    def test_empty_csv_spans_empty_list(self, tmp_path):
        csv_path = _make_master_csv(tmp_path, [
            {"Filename": "c.pdf", "Audit Rights": ""},
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_csv(csv_path=str(csv_path))
        assert samples[0].cuad_category_spans.get("Audit Rights") == []

    def test_warns_when_no_text_dir(self, tmp_path, caplog):
        """Warning must be emitted when no contract_texts_dir is given (audit H)."""
        import logging
        csv_path = _make_master_csv(tmp_path, [{"Filename": "c.pdf"}])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        with caplog.at_level(logging.WARNING, logger="src.evaluation.cuad_loader"):
            samples = loader.load_from_csv(csv_path=str(csv_path))
        assert any("empty contract text" in msg.lower() for msg in caplog.messages)
        assert samples[0].text == ""

    def test_no_warn_when_text_provided(self, tmp_path, caplog):
        """No empty-text warning when text file is found."""
        import logging
        csv_path = _make_master_csv(tmp_path, [{"Filename": "contract.pdf"}])
        # Write a matching .txt file
        (tmp_path / "contract.txt").write_text("Contract text here.", encoding="utf-8")
        loader = CUADLoader(cuad_dir=str(tmp_path))
        with caplog.at_level(logging.WARNING, logger="src.evaluation.cuad_loader"):
            samples = loader.load_from_csv(
                csv_path=str(csv_path),
                contract_texts_dir=str(tmp_path),
            )
        empty_text_warnings = [m for m in caplog.messages if "empty contract text" in m.lower()]
        assert len(empty_text_warnings) == 0
        assert samples[0].text == "Contract text here."


# ---------------------------------------------------------------------------
# load_from_local (save/load round-trip)
# ---------------------------------------------------------------------------

class TestCUADLoader:
    def test_synthetic_samples_returned(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()
        assert len(samples) >= 2
        assert all(isinstance(s, CUADSample) for s in samples)

    def test_synthetic_has_annotations(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()
        s = samples[0]
        assert "contract_title" in s.annotations
        assert "governing_law" in s.annotations

    def test_get_ground_truth(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()
        s = samples[0]  # NDA sample
        assert s.get_ground_truth("contract_title") == "Non-Disclosure Agreement"
        assert s.get_ground_truth("governing_law") == "California"

    def test_missing_field_returns_none(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()
        # First synthetic NDA has no payment_terms
        assert samples[0].get_ground_truth("payment_terms") is None

    def test_save_and_load_local(self, tmp_path):
        loader = CUADLoader(cuad_dir=str(tmp_path))
        saved_path = loader.save_synthetic_samples()
        assert saved_path.exists()
        loaded = loader.load_from_local(str(saved_path))
        assert len(loaded) >= 2
        assert loaded[0].contract_id == "synthetic_001"

    def test_save_and_load_preserves_is_real_cuad(self, tmp_path):
        """is_real_cuad persists through save/load round-trip."""
        loader = CUADLoader(cuad_dir=str(tmp_path))
        saved_path = loader.save_synthetic_samples()
        loaded = loader.load_from_local(str(saved_path))
        assert all(not s.is_real_cuad for s in loaded)

    def test_save_and_load_preserves_spans(self, tmp_path):
        """cuad_category_spans persists through save/load round-trip."""
        loader = CUADLoader(cuad_dir=str(tmp_path))
        saved_path = loader.save_synthetic_samples()
        loaded = loader.load_from_local(str(saved_path))
        # Synthetic samples have empty spans
        assert all(s.cuad_category_spans == {} for s in loaded)

    def test_load_local_missing_file_raises(self, tmp_path):
        loader = CUADLoader(cuad_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError):
            loader.load_from_local(str(tmp_path / "nonexistent.json"))


# ---------------------------------------------------------------------------
# PipelineEvaluator tests (mocked extractor)
# ---------------------------------------------------------------------------

def make_extraction_result(field_values: dict, file_path: str = "test.pdf") -> ExtractionResult:
    """Create a mock ExtractionResult with given field values."""
    extraction = ContractExtraction.model_validate({
        fname: {"value": val, "evidence": None, "page_number": None}
        for fname, val in {f: field_values.get(f) for f in CONTRACT_FIELDS}.items()
    })
    return ExtractionResult(
        file_path=file_path,
        parser_used="pymupdf",
        model_used="test",
        extraction=extraction,
        success=True,
    )


class TestPipelineEvaluator:
    def _make_evaluator(self, predictions: list[dict]) -> PipelineEvaluator:
        """Evaluator whose extractor returns pre-canned predictions."""
        pred_iter = iter(predictions)
        extractor = MagicMock()
        extractor.extract.side_effect = lambda doc: make_extraction_result(
            next(pred_iter), file_path=doc.file_path
        )
        return PipelineEvaluator(extractor=extractor)

    def test_evaluate_perfect_predictions(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()[:1]
        preds = [{k: v for k, v in samples[0].annotations.items()}]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples)
        assert report.total_documents == 1
        assert report.overall_f1 > 0.0

    def test_evaluate_all_null_predictions(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()[:1]
        preds = [{f: None for f in CONTRACT_FIELDS}]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples)
        assert report.overall_recall == 0.0

    def test_report_has_field_metrics(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()[:1]
        preds = [samples[0].annotations.copy()]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples)
        assert len(report.field_metrics) > 0
        assert all(hasattr(fm, "f1") for fm in report.field_metrics)

    def test_report_to_dict(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()[:1]
        preds = [samples[0].annotations.copy()]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples)
        d = report.to_dict()
        assert "overall_f1" in d
        assert "field_metrics" in d
        assert isinstance(d["field_metrics"], list)

    def test_max_samples_limit(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()
        preds = [samples[0].annotations.copy()]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples, max_samples=1)
        assert report.total_documents == 1

    def test_failed_extraction_counted_as_errors(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()[:1]
        extractor = MagicMock()
        extractor.extract.return_value = ExtractionResult(
            file_path="test.pdf",
            parser_used="pymupdf",
            model_used="test",
            extraction=None,
            success=False,
            validation_errors=["LLM unavailable"],
        )
        evaluator = PipelineEvaluator(extractor=extractor)
        report = evaluator.evaluate_samples(samples)
        assert len(report.errors) > 0

    def test_evaluation_report_parsing_success_rate(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()[:2]
        preds = [samples[0].annotations.copy(), samples[1].annotations.copy()]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples)
        assert report.parsing_success_rate == 1.0


# ---------------------------------------------------------------------------
# EvaluationReport data_source tracking
# ---------------------------------------------------------------------------

class TestEvaluationDataSource:
    def _make_evaluator(self, predictions: list[dict]) -> PipelineEvaluator:
        pred_iter = iter(predictions)
        extractor = MagicMock()
        extractor.extract.side_effect = lambda doc: make_extraction_result(
            next(pred_iter), file_path=doc.file_path
        )
        return PipelineEvaluator(extractor=extractor)

    def test_synthetic_data_source(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()[:1]
        preds = [samples[0].annotations.copy()]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples)
        assert report.data_source == "synthetic"
        assert report.real_cuad_documents == 0

    def test_real_cuad_data_source(self):
        """Samples marked is_real_cuad=True should be counted and labelled 'cuad'."""
        samples = [
            CUADSample(
                contract_id="real_001",
                file_name="real_001.pdf",
                text="Parties: Acme Corp and Widget Inc. Governing Law: Delaware.",
                annotations={"parties": "Acme Corp and Widget Inc", "governing_law": "Delaware"},
                cuad_category_spans={"Parties": ["Acme Corp and Widget Inc"]},
                is_real_cuad=True,
            )
        ]
        preds = [{"parties": "Acme Corp and Widget Inc", "governing_law": "Delaware"}]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples)
        assert report.data_source == "cuad"
        assert report.real_cuad_documents == 1

    def test_mixed_data_source(self):
        loader = CUADLoader()
        synth = loader.load_synthetic_samples()[:1]
        real_sample = CUADSample(
            contract_id="real_002",
            file_name="real_002.pdf",
            text="Agreement between X and Y.",
            annotations={"parties": "X and Y"},
            cuad_category_spans={"Parties": ["X and Y"]},
            is_real_cuad=True,
        )
        samples = synth + [real_sample]
        preds = [synth[0].annotations.copy(), {"parties": "X and Y"}]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples)
        assert report.data_source == "mixed"
        assert report.real_cuad_documents == 1

    def test_report_to_dict_has_data_source(self):
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()[:1]
        preds = [samples[0].annotations.copy()]
        evaluator = self._make_evaluator(preds)
        report = evaluator.evaluate_samples(samples)
        d = report.to_dict()
        assert "data_source" in d
        assert "real_cuad_documents" in d


# ---------------------------------------------------------------------------
# 41-category evaluation (audit finding G)
# ---------------------------------------------------------------------------

class TestCUADCategoryEvaluation:
    """Verify that all 41 CUAD categories are independently evaluated for real samples."""

    def _make_real_sample(
        self,
        spans: dict[str, list[str]] | None = None,
    ) -> CUADSample:
        """Make a minimal real CUAD sample with given category spans."""
        spans = spans or {}
        return CUADSample(
            contract_id="real_cat_test",
            file_name="real_cat_test.pdf",
            text="Contract text.",
            annotations={},
            cuad_category_spans={c: spans.get(c, []) for c in CUAD_CATEGORIES},
            is_real_cuad=True,
        )

    def _make_evaluator(self, field_values: dict) -> PipelineEvaluator:
        extractor = MagicMock()
        extractor.extract.return_value = make_extraction_result(field_values)
        return PipelineEvaluator(extractor=extractor)

    def test_all_41_categories_in_report(self):
        """Real CUAD sample must produce metrics for all 41 categories."""
        sample = self._make_real_sample()
        evaluator = self._make_evaluator({})
        report = evaluator.evaluate_samples([sample])
        assert len(report.cuad_category_metrics) == 41
        reported_cats = {m.category_name for m in report.cuad_category_metrics}
        assert reported_cats == set(CUAD_CATEGORIES)

    def test_no_category_metrics_for_synthetic(self):
        """Synthetic samples must not produce CUAD category metrics."""
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()[:1]
        evaluator = self._make_evaluator(samples[0].annotations)
        report = evaluator.evaluate_samples(samples)
        assert report.cuad_category_metrics == []

    def test_mapped_category_has_extractor_coverage(self):
        """Categories in CUAD_TO_FIELD_MAP must report has_extractor_coverage=True."""
        sample = self._make_real_sample({"Cap On Liability": ["1M USD"]})
        evaluator = self._make_evaluator({"liability_limitations": "1M USD"})
        report = evaluator.evaluate_samples([sample])
        cap_m = next(m for m in report.cuad_category_metrics if m.category_name == "Cap On Liability")
        assert cap_m.has_extractor_coverage is True
        assert cap_m.mapped_field == "liability_limitations"

    def test_unmapped_category_no_coverage(self):
        """Categories not in CUAD_TO_FIELD_MAP must report has_extractor_coverage=False."""
        sample = self._make_real_sample({"Audit Rights": ["annual audit"]})
        evaluator = self._make_evaluator({})
        report = evaluator.evaluate_samples([sample])
        audit_m = next(m for m in report.cuad_category_metrics if m.category_name == "Audit Rights")
        assert audit_m.has_extractor_coverage is False
        assert audit_m.mapped_field is None
        assert audit_m.recall == 0.0  # extractor never predicts it

    def test_perfect_prediction_gives_f1_one(self):
        """When extracted value exactly matches the CUAD category span, F1 = 1."""
        sample = self._make_real_sample({"Cap On Liability": ["1 million USD"]})
        evaluator = self._make_evaluator({"liability_limitations": "1 million USD"})
        report = evaluator.evaluate_samples([sample])
        cap_m = next(m for m in report.cuad_category_metrics if m.category_name == "Cap On Liability")
        assert cap_m.f1 == 1.0

    def test_multi_span_uses_max_f1(self):
        """Multi-span ground truth — prediction matching any span is counted as TP."""
        sample = self._make_real_sample(
            {"Parties": ["Acme Corp", "Widget Inc"]}  # two spans
        )
        evaluator = self._make_evaluator({"parties": "Widget Inc"})
        report = evaluator.evaluate_samples([sample])
        party_m = next(m for m in report.cuad_category_metrics if m.category_name == "Parties")
        assert party_m.f1 == 1.0  # matches the second span

    def test_category_metrics_in_to_dict(self):
        """to_dict() must include cuad_category_metrics."""
        sample = self._make_real_sample()
        evaluator = self._make_evaluator({})
        report = evaluator.evaluate_samples([sample])
        d = report.to_dict()
        assert "cuad_category_metrics" in d
        assert len(d["cuad_category_metrics"]) == 41

    def test_all_categories_appear_regardless_of_null_rate(self):
        """Categories with 100% null ground truth still appear in the report."""
        sample = self._make_real_sample()  # all spans empty
        evaluator = self._make_evaluator({})
        report = evaluator.evaluate_samples([sample])
        # All 41 categories should appear
        cats_with_all_null = [
            m for m in report.cuad_category_metrics if m.null_ground_truth_rate == 1.0
        ]
        assert len(cats_with_all_null) == 41


# ---------------------------------------------------------------------------
# Fix 1 — CUAD_v1.json uses double-quoted category names in questions
# ---------------------------------------------------------------------------

def _make_squad_json_double_quotes(tmp_path: Path, contracts: list[dict]) -> Path:
    """Write a SQuAD-style CUAD JSON using the actual CUAD_v1.json question format
    (double-quoted category names)."""
    data = {"data": []}
    for c in contracts:
        qas = []
        for cat, answers_list in c.get("answers", {}).items():
            if isinstance(answers_list, str):
                answers_list = [answers_list]
            elif answers_list is None:
                answers_list = []
            qa: dict = {
                "id": f"{c['title']}__{cat}__0",
                # Real CUAD_v1.json question format: double quotes around the category name
                "question": (
                    f'Highlight the parts (if any) of this contract related to "{cat}" '
                    "that should be reviewed by a lawyer. Details: ..."
                ),
                "answers": [{"text": a, "answer_start": 0} for a in answers_list],
                "is_impossible": len(answers_list) == 0,
            }
            qas.append(qa)
        data["data"].append({
            "title": c["title"],
            "paragraphs": [{"context": c.get("text", ""), "qas": qas}],
        })
    path = tmp_path / "CUAD_v1.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestDoubleQuoteQuestionMatching:
    """Regression tests for fix 1 — CUAD_v1.json uses double-quoted category names."""

    def test_double_quote_format_parties_recognized(self, tmp_path):
        """'Parties' question with double quotes must populate cuad_category_answers."""
        json_path = _make_squad_json_double_quotes(tmp_path, [
            {
                "title": "NDA.pdf",
                "text": "Agreement between Alpha and Beta.",
                "answers": {"Parties": ["Alpha and Beta"]},
            }
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert samples[0].cuad_category_answers.get("Parties") == "Alpha and Beta"
        assert samples[0].annotations.get("parties") == "Alpha and Beta"

    def test_double_quote_format_governing_law_recognized(self, tmp_path):
        json_path = _make_squad_json_double_quotes(tmp_path, [
            {"title": "c.pdf", "text": "text", "answers": {"Governing Law": ["Delaware"]}}
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert samples[0].cuad_category_answers.get("Governing Law") == "Delaware"
        assert samples[0].annotations.get("governing_law") == "Delaware"

    def test_double_quote_format_cap_on_liability(self, tmp_path):
        json_path = _make_squad_json_double_quotes(tmp_path, [
            {"title": "c.pdf", "text": "text", "answers": {"Cap On Liability": ["1M USD"]}}
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert samples[0].cuad_category_answers.get("Cap On Liability") == "1M USD"

    def test_all_41_categories_recognized_in_double_quote_format(self, tmp_path):
        """Every CUAD category must be recognized when wrapped in double quotes."""
        answers = {cat: [f"answer_for_{cat}"] for cat in CUAD_CATEGORIES}
        json_path = _make_squad_json_double_quotes(tmp_path, [
            {"title": "full.pdf", "text": "text", "answers": answers}
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        s = samples[0]
        missing = [
            cat for cat in CUAD_CATEGORIES
            if s.cuad_category_answers.get(cat) is None
        ]
        assert missing == [], f"Categories not recognized (double-quote format): {missing}"

    def test_single_quote_format_still_works(self, tmp_path):
        """Pre-existing single-quote format must continue to work."""
        json_path = _make_squad_json(tmp_path, [
            {"title": "c.pdf", "text": "text", "answers": {"Governing Law": ["California"]}}
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        assert samples[0].cuad_category_answers.get("Governing Law") == "California"

    def test_all_41_categories_recognized_in_single_quote_format(self, tmp_path):
        """Single-quote format must still recognize every CUAD category."""
        answers = {cat: [f"answer_for_{cat}"] for cat in CUAD_CATEGORIES}
        json_path = _make_squad_json(tmp_path, [
            {"title": "full.pdf", "text": "text", "answers": answers}
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        s = samples[0]
        missing = [
            cat for cat in CUAD_CATEGORIES
            if s.cuad_category_answers.get(cat) is None
        ]
        assert missing == [], f"Categories not recognized (single-quote format): {missing}"

    def test_double_quote_no_false_match_third_party_beneficiary(self, tmp_path):
        """'Third Party Beneficiary' with double quotes must not match 'Parties'."""
        data = {
            "data": [{
                "title": "c.pdf",
                "paragraphs": [{
                    "context": "text",
                    "qas": [{
                        "id": "c__Third Party Beneficiary__0",
                        "question": (
                            'Highlight the parts (if any) of this contract related to '
                            '"Third Party Beneficiary" that should be reviewed by a lawyer.'
                        ),
                        "answers": [{"text": "Section 12", "answer_start": 0}],
                        "is_impossible": False,
                    }],
                }],
            }]
        }
        path = tmp_path / "CUAD_v1.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(path))
        assert samples[0].cuad_category_answers.get("Third Party Beneficiary") == "Section 12"
        assert samples[0].cuad_category_answers.get("Parties") is None

    def test_double_quote_multiple_spans_preserved(self, tmp_path):
        """Multi-span answers must all be stored when using double-quote format."""
        json_path = _make_squad_json_double_quotes(tmp_path, [
            {"title": "c.pdf", "text": "text",
             "answers": {"Parties": ["Alpha Corp", "Beta LLC", "Gamma Ltd"]}}
        ])
        loader = CUADLoader(cuad_dir=str(tmp_path))
        samples = loader.load_from_squad_json(json_path=str(json_path))
        spans = samples[0].cuad_category_spans.get("Parties", [])
        assert len(spans) == 3
        assert "Alpha Corp" in spans
        assert "Beta LLC" in spans
        assert "Gamma Ltd" in spans


# ---------------------------------------------------------------------------
# Fix 2 — exact_match(None, None) returns False; EM / F1 now consistent
# ---------------------------------------------------------------------------

class TestExactMatchNullBehavior:
    """Regression tests confirming null-null EM is now consistent with F1."""

    def test_exact_match_none_none_false(self):
        assert not exact_match(None, None)

    def test_exact_match_none_vs_value_false(self):
        assert not exact_match(None, "Delaware")

    def test_exact_match_value_vs_none_false(self):
        assert not exact_match("Delaware", None)

    def test_exact_match_value_vs_value_true(self):
        assert exact_match("Delaware", "Delaware")

    def test_exact_match_multi_none_empty_spans_false(self):
        """None vs [] — both effectively null — returns False."""
        assert not exact_match_multi(None, [])

    def test_exact_match_multi_none_none_span_false(self):
        """None vs [None] — both null — returns False."""
        assert not exact_match_multi(None, [None])

    def test_exact_match_multi_value_vs_matching_span(self):
        assert exact_match_multi("Delaware", ["California", "Delaware"])

    def test_field_em_does_not_inflate_on_null_null_pairs(self):
        """
        Regression: before fix 2, null-null pairs inflated EM while F1 stayed 0.
        After the fix, EM and F1 are both 0 when all pairs are null-null.
        """
        fm = field_level_metrics(
            "payment_terms",
            [None, None, None, None, None],  # all null predictions
            [None, None, None, None, None],  # all null ground truths
        )
        assert fm.exact_match_rate == 0.0
        assert fm.f1 == 0.0

    def test_field_em_zero_when_all_null_null_plus_one_miss(self):
        """
        Classic 5-contract CUAD scenario: 4 null-null + 1 missed real value.
        Before fix 2: EM=0.800, F1=0.000.
        After fix 2:  EM=0.000, F1=0.000 (consistent).
        """
        fm = field_level_metrics(
            "governing_law",
            [None, None, None, None, None],
            [None, None, None, None, "Delaware"],
        )
        assert fm.exact_match_rate == 0.0
        assert fm.f1 == 0.0

    def test_field_em_matches_f1_direction(self):
        """When F1 > 0, EM should also reflect a correct prediction."""
        fm = field_level_metrics(
            "governing_law",
            ["Delaware", None],
            ["Delaware", None],
        )
        # One correct prediction, one null-null — only the correct one counts
        assert fm.exact_match_rate == 0.5   # 1 correct out of 2
        assert fm.f1 > 0.0


# ---------------------------------------------------------------------------
# Fix 3 — payment_terms excluded from CUAD aggregate; labelled not evaluable
# ---------------------------------------------------------------------------

class TestPaymentTermsCUADExclusion:
    """payment_terms has no CUAD v1 category — excluded from CUAD aggregate scores."""

    def test_cuad_unevaluable_fields_contains_payment_terms(self):
        assert "payment_terms" in CUAD_UNEVALUABLE_FIELDS

    def test_payment_terms_still_in_contract_fields(self):
        """Field must remain in CONTRACT_FIELDS — exclusion is evaluation-only."""
        from src.evaluation.evaluator import CONTRACT_FIELDS
        assert "payment_terms" in CONTRACT_FIELDS

    def _make_real_sample_with_payment(self) -> CUADSample:
        return CUADSample(
            contract_id="real_pay_test",
            file_name="real_pay_test.pdf",
            text="Contract text.",
            annotations={
                "governing_law": "Delaware",
                "payment_terms": None,  # always None for CUAD
            },
            cuad_category_spans={c: [] for c in CUAD_CATEGORIES},
            is_real_cuad=True,
        )

    def _make_evaluator_with_values(self, field_values: dict) -> PipelineEvaluator:
        extractor = MagicMock()
        extractor.extract.return_value = make_extraction_result(field_values)
        return PipelineEvaluator(extractor=extractor)

    def test_payment_terms_field_metrics_labeled_not_evaluable(self):
        """payment_terms FieldMetrics must have cuad_evaluable=False on CUAD data."""
        sample = self._make_real_sample_with_payment()
        evaluator = self._make_evaluator_with_values({"governing_law": "Delaware"})
        report = evaluator.evaluate_samples([sample])
        pt_metrics = next(m for m in report.field_metrics if m.field_name == "payment_terms")
        assert pt_metrics.cuad_evaluable is False

    def test_other_fields_still_evaluable(self):
        """Fields that DO have a CUAD category mapping must remain cuad_evaluable=True."""
        sample = self._make_real_sample_with_payment()
        evaluator = self._make_evaluator_with_values({"governing_law": "Delaware"})
        report = evaluator.evaluate_samples([sample])
        for m in report.field_metrics:
            if m.field_name != "payment_terms":
                assert m.cuad_evaluable is True, f"{m.field_name} should be evaluable"

    def test_payment_terms_excluded_from_overall_f1_on_cuad(self):
        """
        On real CUAD data, payment_terms (null GT, non-null pred) must NOT inflate
        the overall FP count.  Without exclusion, a non-null payment_terms prediction
        would add an FP and reduce overall precision.
        """
        sample = self._make_real_sample_with_payment()
        # Extractor fabricates a payment_terms value — should not hurt overall P
        evaluator_with_pt = self._make_evaluator_with_values({
            "governing_law": "Delaware",
            "payment_terms": "Net 30",   # fabricated — no CUAD GT to compare against
        })
        evaluator_without_pt = self._make_evaluator_with_values({
            "governing_law": "Delaware",
            "payment_terms": None,
        })
        report_with = evaluator_with_pt.evaluate_samples([sample])
        report_without = evaluator_without_pt.evaluate_samples([sample])
        # Overall scores should be identical because payment_terms is excluded
        assert report_with.overall_f1 == report_without.overall_f1
        assert report_with.overall_precision == report_without.overall_precision

    def test_to_dict_includes_cuad_evaluable_per_field(self):
        """to_dict() must carry cuad_evaluable for each field metric."""
        sample = self._make_real_sample_with_payment()
        evaluator = self._make_evaluator_with_values({})
        report = evaluator.evaluate_samples([sample])
        d = report.to_dict()
        for fm_dict in d["field_metrics"]:
            assert "cuad_evaluable" in fm_dict
        pt_dict = next(f for f in d["field_metrics"] if f["field"] == "payment_terms")
        assert pt_dict["cuad_evaluable"] is False

    def test_payment_terms_evaluable_on_synthetic_data(self):
        """
        On synthetic data, payment_terms IS evaluable — exclusion only applies
        to real CUAD samples (is_real_cuad=True).
        """
        loader = CUADLoader()
        samples = loader.load_synthetic_samples()
        # Synthetic MSA sample has payment_terms = "Net 45 days"
        extractor = MagicMock()
        extractor.extract.side_effect = lambda doc: make_extraction_result(
            {f: s.annotations.get(f) for s in samples for f in ["payment_terms"]}
            if False else {f: samples[0].annotations.get(f) for f in ["payment_terms"]},
            file_path=doc.file_path,
        )
        extractor.extract.side_effect = lambda doc: make_extraction_result(
            {"payment_terms": "Net 45 days"}, file_path=doc.file_path
        )
        evaluator = PipelineEvaluator(extractor=extractor)
        report = evaluator.evaluate_samples(samples[:1])
        pt_metrics = next(m for m in report.field_metrics if m.field_name == "payment_terms")
        assert pt_metrics.cuad_evaluable is True


# ---------------------------------------------------------------------------
# Integration test against actual CUAD_v1.json (skipped if file absent)
# ---------------------------------------------------------------------------

_CUAD_JSON = Path("data/cuad/CUAD_v1.json")

@pytest.mark.skipif(not _CUAD_JSON.exists(), reason="data/cuad/CUAD_v1.json not present")
class TestRealCUADJsonLoading:
    """Verify correct loading from the actual CUAD_v1.json file."""

    def _load(self, max_samples: int = 5) -> list[CUADSample]:
        loader = CUADLoader()
        return loader.load_from_squad_json(max_samples=max_samples)

    def test_loads_expected_count(self):
        samples = self._load(max_samples=5)
        assert len(samples) == 5

    def test_all_samples_marked_real_cuad(self):
        samples = self._load(max_samples=5)
        assert all(s.is_real_cuad for s in samples)

    def test_parties_not_null_in_first_contract(self):
        """'Parties' is present in every real contract — must not be null after fix 1."""
        samples = self._load(max_samples=5)
        # At least 4 of 5 should have a Parties annotation (some may be truly absent)
        populated = [s for s in samples if s.cuad_category_answers.get("Parties")]
        assert len(populated) >= 4, (
            "Parties is null in most contracts — question matching likely still broken. "
            f"Populated: {populated}"
        )

    def test_governing_law_not_all_null(self):
        samples = self._load(max_samples=5)
        populated = [s for s in samples if s.cuad_category_answers.get("Governing Law")]
        assert len(populated) >= 3, (
            "Governing Law is null in most contracts — double-quote fix may not have applied."
        )

    def test_document_name_not_null_in_first_contract(self):
        samples = self._load(max_samples=1)
        assert samples[0].cuad_category_answers.get("Document Name") is not None

    def test_all_41_categories_present_in_spans(self):
        """cuad_category_spans must have an entry for every CUAD category."""
        samples = self._load(max_samples=1)
        for cat in CUAD_CATEGORIES:
            assert cat in samples[0].cuad_category_spans, f"Missing category: {cat}"

    def test_multiple_spans_stored_for_parties(self):
        """Parties typically has 2-5 annotated spans per contract in CUAD v1."""
        samples = self._load(max_samples=5)
        # At least one contract should have more than one Parties span
        multi_span = any(
            len(s.cuad_category_spans.get("Parties", [])) > 1 for s in samples
        )
        assert multi_span, "Expected at least one contract with multiple Parties spans"

    def test_category_null_gt_not_all_one_for_common_cats(self):
        """
        After fix 1, common categories like Parties/Governing Law should have
        null_gt < 1.000 across 5 real contracts.
        """
        from src.evaluation.metrics import category_level_metrics
        samples = self._load(max_samples=5)
        for cat in ["Parties", "Document Name"]:
            spans_list = [s.cuad_category_spans.get(cat, []) for s in samples]
            cm = category_level_metrics(cat, CUAD_TO_FIELD_MAP.get(cat), [None]*5, spans_list)
            assert cm.null_ground_truth_rate < 1.0, (
                f"{cat} has null_gt=1.000 — double-quote question matching may still be broken"
            )
