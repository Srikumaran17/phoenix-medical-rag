from typing import Any

from pydantic import BaseModel, Field


# =========================================================
# SECTION 1 — DOCUMENT / PDF PROCESSING MODELS
# =========================================================

class PageText(BaseModel):
    """
    Cleaned text extracted from a single PDF page.
    """

    page: int

    text: str


class DocumentContext(BaseModel):
    """
    Structured representation of an extracted PDF.

    This model is used internally by the PDF/document
    processing pipeline.

    It is NOT part of the P1 → P3 runtime contract.
    """

    source: str

    pages: list[PageText] = Field(
        default_factory=list
    )


class InputSources(BaseModel):
    """
    Indicates which raw input types were provided
    to the Intake Agent.
    """

    text_provided: bool = False

    pdf_provided: bool = False


class PreparedContext(BaseModel):
    """
    Internal output of the raw input/document-processing
    layer.

    This belongs upstream to the Intake Agent.

    It is NOT the P3 input contract.
    """

    input_sources: InputSources

    patient_context: dict[str, Any] = Field(
        default_factory=dict
    )

    clinical_context: dict[str, Any] = Field(
        default_factory=dict
    )

    documents: list[DocumentContext] = Field(
        default_factory=list
    )


# =========================================================
# SECTION 2 — P1 / INTAKE AGENT OUTPUT
# =========================================================

class IntakeResult(BaseModel):
    """
    Structured patient state produced by the Intake Agent.

    This becomes the patient portion of the P1 → P3
    RAGInput contract.
    """

    age: int | None = None

    gender: str | None = None

    symptoms: list[str] = Field(
        default_factory=list
    )

    duration: str | None = None

    progression: str | None = None

    medical_history: list[str] = Field(
        default_factory=list
    )

    medications: list[str] = Field(
        default_factory=list
    )

    observations: dict[str, Any] = Field(
        default_factory=dict
    )


# =========================================================
# SECTION 3 — P1 / CLINICAL AGENT OUTPUT
# =========================================================

class ClinicalResult(BaseModel):
    """
    Structured interpretation produced by the Clinical Agent.

    P3 uses this information as clinical context for
    evidence retrieval.

    IMPORTANT:
        possible_conditions are only clinical considerations.
        P3 must NOT treat them as confirmed diagnoses or as
        conditions that the knowledge base must prove.
    """

    findings: list[str] = Field(
        default_factory=list
    )

    risk_categories: list[str] = Field(
        default_factory=list
    )

    relevant_factors: list[str] = Field(
        default_factory=list
    )

    possible_conditions: list[str] = Field(
        default_factory=list
    )

    supporting_observations: list[str] = Field(
        default_factory=list
    )

    uncertainty: str | None = None

    additional_information_needed: list[str] = Field(
        default_factory=list
    )

    rag_query: str | None = None


# =========================================================
# SECTION 4 — P1 → P3 RAG INPUT CONTRACT
# =========================================================

class RAGInput(BaseModel):
    """
    Exact runtime input contract for P3.

    P3 receives ONLY structured JSON containing:

        patient
            ↓
        IntakeResult

        clinical
            ↓
        ClinicalResult

    P3 does NOT receive a PDF as part of this contract.
    """

    patient: IntakeResult

    clinical: ClinicalResult


# =========================================================
# SECTION 5 — P3 → CARE COORDINATOR OUTPUT
# =========================================================

class EvidenceItem(BaseModel):
    """
    One piece of evidence retrieved by P3 from the
    trusted medical knowledge base.
    """

    source: str

    page_or_section: str

    relevance_score: float

    text: str


class EvidenceResult(BaseModel):
    """
    Exact runtime output contract for P3.

    The Care Coordinator consumes this object.

    relevance_score is a retrieval similarity/relevance
    metric. It is NOT diagnostic confidence or probability.
    """

    status: str

    evidence: list[EvidenceItem] = Field(
        default_factory=list
    )

    supported_considerations: list[str] = Field(
        default_factory=list
    )

    conflicting_evidence: list[str] = Field(
        default_factory=list
    )