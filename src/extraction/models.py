"""Pydantic schemas for contract field extraction."""
from __future__ import annotations

from typing import Any, Optional
from datetime import date

from pydantic import BaseModel, Field, field_validator, model_validator


class ExtractedField(BaseModel):
    """A single extracted field with its evidence."""

    value: Optional[str] = Field(
        default=None,
        description="Extracted value, or null if not found in the document.",
    )
    evidence: Optional[str] = Field(
        default=None,
        description="Verbatim text from the document supporting this value.",
    )
    page_number: Optional[int] = Field(
        default=None,
        description="1-indexed page where the evidence was found.",
        ge=1,
    )
    confidence: Optional[float] = Field(
        default=None,
        description="Extraction confidence between 0.0 and 1.0.",
        ge=0.0,
        le=1.0,
    )

    @field_validator("value", "evidence", mode="before")
    @classmethod
    def empty_string_to_none(cls, v: Any) -> Optional[str]:
        if isinstance(v, str) and v.strip() in ("", "null", "N/A", "n/a", "None"):
            return None
        return v


class ContractExtraction(BaseModel):
    """
    Structured extraction of key contract fields.

    All fields are optional — null means the information was not found
    in the document, never that it was invented.
    """

    contract_title: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Title or type of the contract.",
    )
    effective_date: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Date the contract becomes effective.",
    )
    expiration_date: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Date the contract expires or terminates.",
    )
    parties: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Names of the contracting parties.",
    )
    governing_law: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Jurisdiction or state whose law governs the contract.",
    )
    renewal_terms: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Automatic renewal conditions and notice requirements.",
    )
    notice_period: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Required notice period for termination.",
    )
    payment_terms: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Payment schedule and due dates.",
    )
    liability_limitations: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Caps or exclusions on liability.",
    )
    confidentiality_obligations: ExtractedField = Field(
        default_factory=ExtractedField,
        description="Confidentiality and non-disclosure obligations.",
    )

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a flat dict of field_name → value for quick inspection."""
        return {
            field_name: getattr(self, field_name).value
            for field_name in self.__class__.model_fields
        }

    def null_fields(self) -> list[str]:
        """Return names of fields where value is None."""
        return [
            field_name
            for field_name in self.__class__.model_fields
            if getattr(self, field_name).value is None
        ]

    def populated_fields(self) -> list[str]:
        """Return names of fields where value is not None."""
        return [
            field_name
            for field_name in self.__class__.model_fields
            if getattr(self, field_name).value is not None
        ]


class ExtractionResult(BaseModel):
    """Full result of running extraction on a document."""

    file_path: str
    parser_used: str
    model_used: str
    extraction: Optional[ContractExtraction] = None
    raw_response: Optional[str] = Field(default=None, exclude=True)
    validation_errors: list[str] = Field(default_factory=list)
    success: bool = True
    retry_count: int = 0
    latency_seconds: Optional[float] = None

    @property
    def is_valid(self) -> bool:
        return self.success and not self.validation_errors
