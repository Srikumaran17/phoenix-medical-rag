import re
from pathlib import Path

from pypdf import PdfReader

from app.models import DocumentContext, PageText


# =========================================================
# TEXT CLEANING
# =========================================================

def clean_text(text: str) -> str:
    """
    Clean text extracted from a medical PDF.

    Cleaning is intentionally conservative.

    We:
        - normalize common PDF whitespace artifacts
        - repair obvious line-break hyphenation
        - remove standalone page-number lines
        - remove excessive blank lines
        - preserve meaningful line structure

    We do NOT attempt to infer or rewrite medical content.
    """

    if not text:
        return ""

    # -----------------------------------------------------
    # 1. Replace common PDF whitespace artifacts
    # -----------------------------------------------------

    text = text.replace("\xa0", " ")
    text = text.replace("\x0c", "\n")
    text = text.replace("\x00", "")

    # Normalize Windows-style line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # -----------------------------------------------------
    # 2. Repair words broken across lines
    #
    # Example:
    #
    #   respira-
    #   tory
    #
    # becomes:
    #
    #   respiratory
    #
    # This only targets alphabetic hyphenation across
    # an actual line break.
    # -----------------------------------------------------

    text = re.sub(
        r"([A-Za-z]{3,})-\s*\n\s*([A-Za-z]{2,})",
        r"\1\2",
        text,
    )

    # -----------------------------------------------------
    # 3. Normalize spaces and tabs inside each line
    #
    # We intentionally preserve '\n'.
    # -----------------------------------------------------

    lines = []

    for line in text.split("\n"):

        line = re.sub(
            r"[ \t]+",
            " ",
            line,
        )

        line = line.strip()

        if not line:
            continue

        # -------------------------------------------------
        # Remove lines containing only a page number.
        #
        # This avoids removing clinically meaningful
        # numbers such as:
        #
        #   SpO2 90%
        #   age 58
        #   500 mg
        #
        # because those are not standalone lines.
        # -------------------------------------------------

        if re.fullmatch(
            r"\d{1,4}",
            line,
        ):
            continue

        lines.append(line)

    # -----------------------------------------------------
    # 4. Reconstruct text while preserving paragraphs /
    # headings / line boundaries.
    # -----------------------------------------------------

    text = "\n".join(lines)

    # -----------------------------------------------------
    # 5. Remove spaces before punctuation.
    #
    # Example:
    #
    #   fever , cough
    #
    # becomes:
    #
    #   fever, cough
    # -----------------------------------------------------

    text = re.sub(
        r"\s+([,.;:!?])",
        r"\1",
        text,
    )

    # -----------------------------------------------------
    # 6. Normalize repeated blank lines.
    # -----------------------------------------------------

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    # -----------------------------------------------------
    # 7. Remove leading/trailing whitespace.
    # -----------------------------------------------------

    return text.strip()


# =========================================================
# PDF EXTRACTION
# =========================================================

def extract_pdf(
    pdf_path: str | Path
) -> DocumentContext:
    """
    Extract text from a PDF page by page.

    Page numbers are preserved so that retrieved evidence
    can later identify its original source location.

    Empty pages are ignored.
    """

    pdf_path = Path(pdf_path)

    # -----------------------------------------------------
    # Validate file
    # -----------------------------------------------------

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":

        raise ValueError(
            f"Expected a PDF file: {pdf_path}"
        )

    # -----------------------------------------------------
    # Read PDF
    # -----------------------------------------------------

    reader = PdfReader(
        str(pdf_path)
    )

    pages = []

    # -----------------------------------------------------
    # Extract each page independently
    # -----------------------------------------------------

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        try:

            raw_text = page.extract_text()

        except Exception as exc:

            print(
                f"Warning: failed to extract "
                f"{pdf_path.name} page "
                f"{page_number}: {exc}"
            )

            continue

        cleaned_text = clean_text(
            raw_text or ""
        )

        # Ignore completely empty pages
        if not cleaned_text:
            continue

        pages.append(
            PageText(
                page=page_number,
                text=cleaned_text,
            )
        )

    # -----------------------------------------------------
    # Return structured document
    # -----------------------------------------------------

    return DocumentContext(
        source=pdf_path.name,
        pages=pages,
    )