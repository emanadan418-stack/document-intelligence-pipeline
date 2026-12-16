"""CUAD dataset loader — loads annotations for evaluation."""
from __future__ import annotations

import csv
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# All 41 official CUAD category names (v1)
# Reference: https://github.com/The-Atticus-Project/CUAD
# ---------------------------------------------------------------------------
CUAD_CATEGORIES: list[str] = [
    "Document Name",
    "Parties",
    "Agreement Date",
    "Effective Date",
    "Expiration Date",
    "Renewal Term",
    "Notice Period To Terminate Renewal",
    "Governing Law",
    "Most Favored Nation",
    "Non-Compete",
    "Exclusivity",
    "No-Solicit Of Customers",
    "Competitive Restriction Exception",
    "No-Solicit Of Employees",
    "Non-Disparagement",
    "Termination For Convenience",
    "ROFR/ROFO/ROFN",
    "Change Of Control",
    "Anti-Assignment",
    "Revenue/Profit Sharing",
    "Price Restrictions",
    "Minimum Commitment",
    "Volume Restriction",
    "IP Ownership Assignment",
    "Joint IP Ownership",
    "License Grant",
    "Non-Transferable License",
    "Affiliate IP License-Licensee",
    "Affiliate IP License-Licensor",
    "Unlimited/All-You-Can-Eat-License",
    "Irrevocable Or Perpetual License",
    "Source Code Escrow",
    "Post-Termination Services",
    "Audit Rights",
    "Uncapped Liability",
    "Cap On Liability",
    "Liquidated Damages",
    "Warranty Duration",
    "Insurance",
    "Covenant Not To Sue",
    "Third Party Beneficiary",
]

# ---------------------------------------------------------------------------
# Map CUAD category names → our ContractExtraction field names.
#
# Rules:
# - "Effective Date" is listed before "Agreement Date" so the specific
#   effective date takes precedence when both are present.
# - Only categories with a clear semantic match are mapped.  Categories that
#   don't map (26 of 41) are stored raw in cuad_category_answers/spans and
#   evaluated independently with predictions of None (extractor has no
#   corresponding field).
# - "Payment Frequency" is NOT an official CUAD v1 category and is excluded.
# - "Non-Compete" and "Exclusivity" are NOT mapped: Non-Compete ≠
#   confidentiality, Exclusivity ≠ renewal_terms.
# ---------------------------------------------------------------------------

# Fields in CONTRACT_FIELDS that have no corresponding CUAD v1 category.
# These fields cannot be evaluated against official CUAD ground truth and are
# excluded from CUAD-based aggregate scores.  They remain in the application
# for extraction; only their evaluation against CUAD annotations is unsupported.
CUAD_UNEVALUABLE_FIELDS: frozenset[str] = frozenset({"payment_terms"})

CUAD_TO_FIELD_MAP: dict[str, str] = {
    "Document Name": "contract_title",
    "Parties": "parties",
    "Effective Date": "effective_date",       # specific date takes precedence
    "Agreement Date": "effective_date",       # signing date as fallback
    "Expiration Date": "expiration_date",
    "Governing Law": "governing_law",
    "Renewal Term": "renewal_terms",
    "Notice Period To Terminate Renewal": "notice_period",
    "Cap On Liability": "liability_limitations",
    "Liquidated Damages": "liability_limitations",
    "Uncapped Liability": "liability_limitations",
    "Non-Disparagement": "confidentiality_obligations",
}


@dataclass
class CUADSample:
    """Single CUAD contract sample with ground-truth annotations."""

    contract_id: str
    file_name: str
    text: str  # full contract text
    annotations: dict[str, Optional[str]]  # field_name → answer (None if absent)
    # Raw CUAD category answers (first span) before mapping (category name → answer span)
    # Populated only when loaded from official CUAD formats.
    cuad_category_answers: dict[str, Optional[str]] = field(default_factory=dict)
    # All answer spans per CUAD category — may contain multiple spans per category.
    # Used for multi-span evaluation (max-F1 over all spans).
    cuad_category_spans: dict[str, list[str]] = field(default_factory=dict)
    # Whether this sample comes from real CUAD data (True) or synthetic test data (False)
    is_real_cuad: bool = False

    def get_ground_truth(self, field_name: str) -> Optional[str]:
        return self.annotations.get(field_name)


class CUADLoader:
    """
    Load CUAD dataset samples for evaluation.

    Supports four modes:
    1. HuggingFace datasets (auto-download, requires 'datasets' package)
    2. Official SQuAD-style JSON (CUAD_v1.json from GitHub release)
    3. Official master CSV (master_clauses.csv from GitHub)
    4. Local simple JSON (our own format, for synthetic/saved samples)
    """

    def __init__(self, cuad_dir: Optional[str] = None) -> None:
        self.cuad_dir = Path(cuad_dir) if cuad_dir else Path(
            os.getenv("CUAD_DATA_DIR", "./data/cuad")
        )

    # ------------------------------------------------------------------
    # HuggingFace loader
    # ------------------------------------------------------------------

    def load_from_huggingface(self, max_samples: int = 20) -> list[CUADSample]:
        """
        Download and load CUAD from HuggingFace datasets.

        Returns up to max_samples contracts (not QA rows).
        Samples are tagged is_real_cuad=True and have cuad_category_spans populated.
        """
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError:
            raise ImportError(
                "The 'datasets' package is required for HuggingFace CUAD loading. "
                "Install with: pip install datasets"
            )

        logger.info("Loading CUAD dataset from HuggingFace (max_samples=%d)…", max_samples)
        try:
            ds = load_dataset("theatticusproject/cuad-qa", split="train", trust_remote_code=True)
        except Exception as exc:
            logger.error("Failed to load CUAD from HuggingFace: %s", exc)
            raise

        # Build a contract_name → index map for fast lookup while streaming QA rows
        sample_index: dict[str, int] = {}
        samples: list[CUADSample] = []

        for item in ds:
            contract_id = item.get("id", "")
            # CUAD QA format: id = "contract_name__FIELD__N"
            contract_name = contract_id.split("__")[0] if "__" in contract_id else contract_id

            if contract_name not in sample_index:
                if len(sample_index) >= max_samples:
                    # We've seen enough unique contracts; skip new ones but keep
                    # processing QA rows that belong to already-seen contracts.
                    # (The dataset is ordered so all rows for a contract are
                    # contiguous — once we're past max_samples we can break.)
                    break
                sample_index[contract_name] = len(samples)
                samples.append(
                    CUADSample(
                        contract_id=contract_name,
                        file_name=contract_name,
                        text=item.get("context", ""),
                        annotations={},
                        cuad_category_answers={c: None for c in CUAD_CATEGORIES},
                        cuad_category_spans={c: [] for c in CUAD_CATEGORIES},
                        is_real_cuad=True,  # real CUAD data
                    )
                )

            if contract_name not in sample_index:
                continue

            idx = sample_index[contract_name]
            question: str = item.get("question", "")
            answers = item.get("answers", {})
            answer_texts: list[str] = answers.get("text", [])

            # Collect all non-empty spans
            spans = [t.strip() for t in answer_texts if t and t.strip()]

            # Match question to a known CUAD category.
            # Accepts both double-quoted ("Name") and single-quoted ('Name') formats.
            for cat in CUAD_CATEGORIES:
                if f'"{cat}"' in question or f"'{cat}'" in question:
                    if spans:
                        # Extend (a contract may have multiple QA rows per category
                        # on HuggingFace, one per annotator)
                        samples[idx].cuad_category_spans[cat].extend(spans)
                        if samples[idx].cuad_category_answers[cat] is None:
                            samples[idx].cuad_category_answers[cat] = spans[0]
                    break

        # Build mapped annotations from the first-span answers
        for s in samples:
            s.annotations = self._map_categories_to_fields(s.cuad_category_answers)

        logger.info("Loaded %d CUAD samples from HuggingFace", len(samples))
        return samples

    # ------------------------------------------------------------------
    # Official SQuAD-style JSON loader
    # ------------------------------------------------------------------

    def load_from_squad_json(
        self,
        json_path: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> list[CUADSample]:
        """
        Load CUAD v1 samples from the official SQuAD-style JSON file.

        The official file is ``CUAD_v1.json`` from the CUAD GitHub release:
        https://github.com/The-Atticus-Project/CUAD/releases

        Format::

            {
              "data": [
                {
                  "title": "<contract filename>",
                  "paragraphs": [
                    {
                      "context": "<full contract text>",
                      "qas": [
                        {
                          "id": "...",
                          "question": "Highlight the parts ... \"Parties\" ...",
                          "answers": [
                            {"text": "...", "answer_start": 42},
                            ...
                          ],
                          "is_impossible": false
                        },
                        ...
                      ]
                    }
                  ]
                }
              ]
            }

        Each ``"title"`` entry is one contract.  Questions with no answer spans
        (``is_impossible=true`` or empty ``answers``) are treated as ``None``.
        All answer spans are preserved in ``cuad_category_spans``; the first
        span is stored as ``cuad_category_answers[cat]`` for compatibility.
        """
        path = Path(json_path) if json_path else self.cuad_dir / "CUAD_v1.json"
        if not path.exists():
            raise FileNotFoundError(
                f"CUAD SQuAD JSON not found: {path}\n"
                "Download CUAD_v1.json from "
                "https://github.com/The-Atticus-Project/CUAD/releases and place it "
                f"in {self.cuad_dir}/"
            )

        logger.info("Loading CUAD SQuAD JSON from %s", path)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)

        squad_data = data.get("data", [])
        if max_samples is not None:
            squad_data = squad_data[:max_samples]

        samples: list[CUADSample] = []
        for contract_entry in squad_data:
            title = contract_entry.get("title", "unknown")
            paragraphs = contract_entry.get("paragraphs", [])
            if not paragraphs:
                continue

            # CUAD puts one contract in one paragraph block
            context = paragraphs[0].get("context", "")
            qas = paragraphs[0].get("qas", [])

            category_answers: dict[str, Optional[str]] = {c: None for c in CUAD_CATEGORIES}
            category_spans: dict[str, list[str]] = {c: [] for c in CUAD_CATEGORIES}

            for qa in qas:
                question: str = qa.get("question", "")
                answers = qa.get("answers", [])
                is_impossible = qa.get("is_impossible", False)

                # Collect ALL non-empty answer spans (not just answers[0])
                spans: list[str] = []
                if not is_impossible and answers:
                    spans = [
                        a.get("text", "").strip()
                        for a in answers
                        if a.get("text", "").strip()
                    ]

                # Match question to a known CUAD category.
                # CUAD v1 (CUAD_v1.json) wraps category names in double quotes:
                #   "... related to "Cap On Liability" that should be reviewed ..."
                # Some older or derived formats use single quotes:
                #   "... related to 'Cap On Liability' ..."
                # Both are accepted to maintain compatibility.
                # A plain substring check (cat.lower() in question.lower()) was
                # intentionally NOT used because it causes false matches (e.g.
                # "Parties" matching "Third Party Beneficiary" questions).
                for cat in CUAD_CATEGORIES:
                    if f'"{cat}"' in question or f"'{cat}'" in question:
                        category_spans[cat].extend(spans)
                        # First span wins for the single-string answer
                        if category_answers[cat] is None and spans:
                            category_answers[cat] = spans[0]
                        break

            # Map CUAD categories to our structured fields
            annotations = self._map_categories_to_fields(category_answers)

            samples.append(
                CUADSample(
                    contract_id=title,
                    file_name=title,
                    text=context,
                    annotations=annotations,
                    cuad_category_answers=category_answers,
                    cuad_category_spans=category_spans,
                    is_real_cuad=True,
                )
            )

        logger.info("Loaded %d CUAD samples from SQuAD JSON", len(samples))
        return samples

    # ------------------------------------------------------------------
    # Official master CSV loader
    # ------------------------------------------------------------------

    def load_from_csv(
        self,
        csv_path: Optional[str] = None,
        contract_texts_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> list[CUADSample]:
        """
        Load CUAD annotations from the master CSV file.

        The official master CSV ``master_clauses.csv`` has one row per contract
        with 41 category columns.  Contract texts are NOT stored in the CSV; pass
        ``contract_texts_dir`` to load them from plain-text ``.txt`` files
        extracted alongside the PDFs.

        **Important**: if ``contract_texts_dir`` is not provided (or the text files
        cannot be found), ``sample.text`` will be empty for every contract.  The
        extractor will then have no content to process and all predictions will be
        null, making every evaluation metric meaningless.  A warning is emitted
        and you should provide text files before running a real benchmark.

        Args:
            csv_path: Path to ``master_clauses.csv``.  Defaults to
                ``<cuad_dir>/master_clauses.csv``.
            contract_texts_dir: Directory containing ``.txt`` contract files
                (same basename as the CSV's ``Filename`` column).
            max_samples: Stop after this many contracts.
        """
        path = Path(csv_path) if csv_path else self.cuad_dir / "master_clauses.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"CUAD master CSV not found: {path}\n"
                "Download master_clauses.csv from "
                "https://github.com/The-Atticus-Project/CUAD and place it "
                f"in {self.cuad_dir}/"
            )

        logger.info("Loading CUAD master CSV from %s", path)
        samples: list[CUADSample] = []
        missing_text_count = 0

        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for i, row in enumerate(reader):
                if max_samples is not None and i >= max_samples:
                    break

                filename = row.get("Filename", row.get("Document Name", f"contract_{i}"))
                # Normalise filename: keep only the basename
                file_name = Path(filename).name

                # Build category → answer dict from CSV columns (single-span CSV)
                category_answers: dict[str, Optional[str]] = {}
                category_spans: dict[str, list[str]] = {}
                for cat in CUAD_CATEGORIES:
                    raw = row.get(cat, "").strip()
                    answer = raw if raw else None
                    category_answers[cat] = answer
                    category_spans[cat] = [answer] if answer else []

                annotations = self._map_categories_to_fields(category_answers)

                # Optionally load contract text
                text = ""
                if contract_texts_dir:
                    txt_path = Path(contract_texts_dir) / (
                        Path(file_name).stem + ".txt"
                    )
                    if txt_path.exists():
                        with open(txt_path, encoding="utf-8") as tf:
                            text = tf.read()
                    else:
                        logger.debug("No text file for %s at %s", file_name, txt_path)
                        missing_text_count += 1
                else:
                    missing_text_count += 1

                samples.append(
                    CUADSample(
                        contract_id=filename,
                        file_name=file_name,
                        text=text,
                        annotations=annotations,
                        cuad_category_answers=category_answers,
                        cuad_category_spans=category_spans,
                        is_real_cuad=True,
                    )
                )

        # Warn clearly when samples have no text — evaluation will be meaningless
        total = len(samples)
        if missing_text_count == total and total > 0:
            logger.warning(
                "ALL %d CSV samples have empty contract text. "
                "The extractor cannot produce any output and all evaluation metrics "
                "will be 0. Pass contract_texts_dir= pointing to .txt contract files "
                "to run a meaningful benchmark.",
                total,
            )
        elif missing_text_count > 0:
            logger.warning(
                "%d/%d CSV samples have empty contract text; .txt files may be missing "
                "or the filename stem does not match the CSV 'Filename' column.",
                missing_text_count,
                total,
            )

        logger.info("Loaded %d CUAD samples from CSV", total)
        return samples

    # ------------------------------------------------------------------
    # Simple local JSON loader
    # ------------------------------------------------------------------

    def load_from_local(self, json_path: Optional[str] = None) -> list[CUADSample]:
        """
        Load CUAD samples from a local simple JSON file.

        Expected format:
        [{"id": "...", "text": "...", "annotations": {"field": "value", ...}}, ...]
        """
        path = Path(json_path) if json_path else self.cuad_dir / "cuad_samples.json"
        if not path.exists():
            raise FileNotFoundError(f"CUAD data file not found: {path}")

        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)

        samples = []
        for item in data:
            samples.append(
                CUADSample(
                    contract_id=item.get("id", ""),
                    file_name=item.get("file_name", item.get("id", "")),
                    text=item.get("text", ""),
                    annotations=item.get("annotations", {}),
                    cuad_category_answers=item.get("cuad_category_answers", {}),
                    cuad_category_spans=item.get("cuad_category_spans", {}),
                    is_real_cuad=item.get("is_real_cuad", False),
                )
            )
        return samples

    # ------------------------------------------------------------------
    # Synthetic test samples (not CUAD ground truth)
    # ------------------------------------------------------------------

    def load_synthetic_samples(self) -> list[CUADSample]:
        """
        Return a small set of synthetic samples for testing without CUAD.

        These are manually constructed and are NOT ground truth for benchmarking.
        They are only for unit tests and development.  ``is_real_cuad`` is False.
        """
        samples = [
            CUADSample(
                contract_id="synthetic_001",
                file_name="synthetic_nda.pdf",
                text=(
                    "[Page 1]\n"
                    "NON-DISCLOSURE AGREEMENT\n\n"
                    "This Non-Disclosure Agreement ('Agreement') is entered into as of "
                    "March 1, 2024 ('Effective Date') between AlphaTech Inc. ('Disclosing Party') "
                    "and BetaSoft LLC ('Receiving Party').\n\n"
                    "This Agreement shall expire on February 28, 2026.\n\n"
                    "Governing Law: State of California.\n\n"
                    "Notice Period: 30 days written notice.\n\n"
                    "The Receiving Party agrees to maintain strict confidentiality."
                ),
                annotations={
                    "contract_title": "Non-Disclosure Agreement",
                    "effective_date": "March 1, 2024",
                    "expiration_date": "February 28, 2026",
                    "parties": "AlphaTech Inc. and BetaSoft LLC",
                    "governing_law": "California",
                    "notice_period": "30 days",
                    "renewal_terms": None,
                    "payment_terms": None,
                    "liability_limitations": None,
                    "confidentiality_obligations": "strict confidentiality",
                },
            ),
            CUADSample(
                contract_id="synthetic_002",
                file_name="synthetic_services.pdf",
                text=(
                    "[Page 1]\n"
                    "MASTER SERVICES AGREEMENT\n\n"
                    "Effective Date: June 15, 2023\n"
                    "Expiration Date: June 14, 2025\n\n"
                    "Parties: Vendor Corp ('Vendor') and Client Inc. ('Client').\n\n"
                    "Payment Terms: Net 45 days from invoice.\n\n"
                    "Governing Law: New York.\n\n"
                    "Renewal: Automatically renews for one-year terms unless 60 days notice.\n\n"
                    "Liability Cap: 12 months of fees paid.\n\n"
                    "Confidentiality: Both parties agree to 5-year confidentiality obligations."
                ),
                annotations={
                    "contract_title": "Master Services Agreement",
                    "effective_date": "June 15, 2023",
                    "expiration_date": "June 14, 2025",
                    "parties": "Vendor Corp and Client Inc.",
                    "governing_law": "New York",
                    "renewal_terms": "one-year terms with 60 days notice",
                    "notice_period": "60 days",
                    "payment_terms": "Net 45 days",
                    "liability_limitations": "12 months of fees paid",
                    "confidentiality_obligations": "5-year confidentiality",
                },
            ),
        ]
        return samples

    def save_synthetic_samples(self) -> Path:
        """Save synthetic samples to the CUAD data directory for reproducibility."""
        self.cuad_dir.mkdir(parents=True, exist_ok=True)
        samples = self.load_synthetic_samples()
        output = []
        for s in samples:
            output.append({
                "id": s.contract_id,
                "file_name": s.file_name,
                "text": s.text,
                "annotations": s.annotations,
                "cuad_category_answers": s.cuad_category_answers,
                "cuad_category_spans": s.cuad_category_spans,
                "is_real_cuad": s.is_real_cuad,
            })
        path = self.cuad_dir / "cuad_samples.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(output, fh, indent=2, ensure_ascii=False)
        return path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _map_categories_to_fields(
        category_answers: dict[str, Optional[str]],
    ) -> dict[str, Optional[str]]:
        """
        Convert a {CUAD category → answer} dict to our structured field names.

        When multiple CUAD categories map to the same field, the first non-None
        value wins (order follows CUAD_TO_FIELD_MAP insertion order).
        "Effective Date" is listed before "Agreement Date" in the map so the
        specific effective date takes precedence over the signing date.
        """
        annotations: dict[str, Optional[str]] = {}
        for cuad_name, field_name in CUAD_TO_FIELD_MAP.items():
            if field_name not in annotations or annotations[field_name] is None:
                annotations[field_name] = category_answers.get(cuad_name)
        return annotations
