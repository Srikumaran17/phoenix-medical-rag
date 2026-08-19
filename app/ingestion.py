import json

import faiss
from sentence_transformers import SentenceTransformer

from app.config import (
    KNOWLEDGE_BASE_DIR,
    INDEX_DIR,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

from app.pdf_processor import extract_pdf


# =========================================================
# 1. CHUNKING
# =========================================================

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split extracted medical text into overlapping chunks.

    Current strategy:
        - word-based chunking
        - configurable chunk size
        - configurable overlap
        - ignores very small trailing chunks

    The chunk size and overlap are controlled from
    app/config.py.
    """

    if not text or not text.strip():
        return []

    words = text.split()

    if overlap >= chunk_size:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
        )

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk_words = words[start:end]

        # Ignore extremely small trailing chunks.
        # These usually contain too little context to be
        # useful as independent retrieval units.
        if len(chunk_words) >= 50:

            chunks.append(
                " ".join(chunk_words)
            )

        # Stop when the end of the page is reached.
        if end >= len(words):
            break

        # Move forward while preserving overlap.
        start = end - overlap

    return chunks


# =========================================================
# 2. PROCESS TRUSTED MEDICAL KNOWLEDGE BASE
# =========================================================

def process_knowledge_documents():
    """
    Process every trusted medical PDF from:

        data/documents/

    Pipeline:

        PDF
        ↓
        text extraction
        ↓
        text cleaning
        ↓
        page-level chunking
        ↓
        contextualized embedding text
        ↓
        metadata

    Returns:

        all_chunks
        document_count
    """

    pdf_files = sorted(
        KNOWLEDGE_BASE_DIR.glob("*.pdf")
    )

    if not pdf_files:

        raise RuntimeError(
            f"No PDF files found in:\n"
            f"{KNOWLEDGE_BASE_DIR}"
        )

    print(
        f"Found {len(pdf_files)} medical PDF(s)."
    )

    all_chunks = []

    for pdf_path in pdf_files:

        print()
        print(
            f"Processing: {pdf_path.name}"
        )

        # -------------------------------------------------
        # Extract and clean PDF
        # -------------------------------------------------

        document = extract_pdf(
            pdf_path
        )

        print(
            f"  Pages extracted: "
            f"{len(document.pages)}"
        )

        document_chunk_count = 0

        # -------------------------------------------------
        # Chunk each page
        # -------------------------------------------------

        for page in document.pages:

            chunks = chunk_text(
                page.text
            )

            for chunk_number, chunk in enumerate(
                chunks,
                start=1
            ):

                chunk_id = (
                    f"{pdf_path.stem}"
                    f"_p{page.page}"
                    f"_c{chunk_number}"
                )

                # -------------------------------------------------
                # Contextualized text
                #
                # This is what the embedding model receives.
                #
                # Adding source and page context helps the model
                # understand where the medical passage comes from.
                # -------------------------------------------------

                contextualized_text = (
                    f"Source: {pdf_path.name}\n"
                    f"Page: {page.page}\n\n"
                    f"{chunk}"
                )

                all_chunks.append(
                    {
                        # Unique identifier
                        "chunk_id": chunk_id,

                        # Text used for embedding
                        "text": contextualized_text,

                        # Original medical passage used when
                        # returning evidence to the Coordinator
                        "original_text": chunk,

                        # Source metadata
                        "source": pdf_path.name,

                        "page": page.page,

                        # Section extraction is not implemented
                        # yet, so leave this explicitly empty.
                        "section": None,
                    }
                )

                document_chunk_count += 1

        print(
            f"  Chunks created: "
            f"{document_chunk_count}"
        )

    return all_chunks, len(pdf_files)


# =========================================================
# 3. BUILD FAISS VECTOR DATABASE
# =========================================================

def build_faiss_index():

    print()
    print("=" * 70)
    print("BUILDING MEDICAL RAG KNOWLEDGE BASE")
    print("=" * 70)

    # -----------------------------------------------------
    # STEP 1 — Extract + clean + chunk
    # -----------------------------------------------------

    chunks, document_count = (
        process_knowledge_documents()
    )

    if not chunks:

        raise RuntimeError(
            "No chunks were created from the PDFs."
        )

    print()
    print(
        f"Total chunks: {len(chunks)}"
    )

    # -----------------------------------------------------
    # STEP 2 — Load embedding model
    # -----------------------------------------------------

    print()
    print(
        "Loading embedding model:"
    )

    print(
        EMBEDDING_MODEL
    )

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    # -----------------------------------------------------
    # STEP 3 — Prepare embedding text
    # -----------------------------------------------------

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    # -----------------------------------------------------
    # STEP 4 — Generate embeddings
    # -----------------------------------------------------

    print()
    print(
        "Generating embeddings..."
    )

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    print()
    print(
        f"Embedding matrix shape: "
        f"{embeddings.shape}"
    )

    # -----------------------------------------------------
    # STEP 5 — Normalize document vectors
    # -----------------------------------------------------

    """
    L2-normalized document vectors combined with
    IndexFlatIP provide cosine-similarity-style retrieval.
    """

    faiss.normalize_L2(
        embeddings
    )

    # -----------------------------------------------------
    # STEP 6 — Create FAISS index
    # -----------------------------------------------------

    dimension = embeddings.shape[1]

    print()
    print(
        f"Creating FAISS index "
        f"with dimension {dimension}..."
    )

    index = faiss.IndexFlatIP(
        dimension
    )

    # Add all document vectors
    index.add(
        embeddings
    )

    print(
        f"Vectors stored in FAISS: "
        f"{index.ntotal}"
    )

    # -----------------------------------------------------
    # STEP 7 — Save FAISS index
    # -----------------------------------------------------

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(FAISS_INDEX_PATH)
    )

    # -----------------------------------------------------
    # STEP 8 — Save metadata
    # -----------------------------------------------------

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # -----------------------------------------------------
    # STEP 9 — Final summary
    # -----------------------------------------------------

    print()
    print("=" * 70)
    print("KNOWLEDGE BASE CREATED SUCCESSFULLY")
    print("=" * 70)

    print(
        f"Medical PDFs : {document_count}"
    )

    print(
        f"Total chunks : {len(chunks)}"
    )

    print(
        f"Vector size  : {dimension}"
    )

    print(
        f"FAISS vectors: {index.ntotal}"
    )

    print(
        f"Chunk size   : {CHUNK_SIZE}"
    )

    print(
        f"Chunk overlap: {CHUNK_OVERLAP}"
    )

    print(
        f"FAISS index  : {FAISS_INDEX_PATH}"
    )

    print(
        f"Metadata     : {METADATA_PATH}"
    )

    print("=" * 70)


# =========================================================
# PROGRAM ENTRY POINT
# =========================================================

if __name__ == "__main__":

    build_faiss_index()