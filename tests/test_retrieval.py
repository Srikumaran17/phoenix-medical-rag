import json
from pathlib import Path

from app.models import RAGInput
from app.retriever import MedicalRetriever


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "tests"
    / "sample_rag_input.json"
)


# =========================================================
# LOAD P1 → P3 JSON
# =========================================================

def load_rag_input() -> RAGInput:
    """
    Load and validate the simulated P1 → P3 JSON input.
    """

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Test input not found:\n"
            f"{INPUT_PATH}"
        )

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        raw_data = json.load(file)

    return RAGInput.model_validate(
        raw_data
    )


# =========================================================
# RUN P3 RETRIEVAL TEST
# =========================================================

def main():

    print()
    print("=" * 70)
    print("P3 RAG INTEGRATION TEST")
    print("=" * 70)

    # -----------------------------------------------------
    # 1. Load P1 → P3 JSON
    # -----------------------------------------------------

    rag_input = load_rag_input()

    print()
    print(
        "P1 → P3 input validated successfully."
    )

    # -----------------------------------------------------
    # 2. Initialize P3
    # -----------------------------------------------------

    retriever = MedicalRetriever()

    # -----------------------------------------------------
    # 3. Retrieve evidence
    # -----------------------------------------------------

    result = retriever.retrieve(
        rag_input
    )

    # -----------------------------------------------------
    # 4. Display final P3 output
    # -----------------------------------------------------

    print()
    print("=" * 70)
    print("P3 → COORDINATOR OUTPUT")
    print("=" * 70)

    print(
        result.model_dump_json(
            indent=2
        )
    )

    print()
    print("=" * 70)
    print("P3 TEST COMPLETE")
    print("=" * 70)


# =========================================================
# PROGRAM ENTRY POINT
# =========================================================

if __name__ == "__main__":

    main()