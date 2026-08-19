import json
import re

import faiss
from sentence_transformers import SentenceTransformer

from app.config import (
    FAISS_INDEX_PATH,
    METADATA_PATH,
    EMBEDDING_MODEL,
    TOP_K,
)

from app.models import (
    RAGInput,
    EvidenceItem,
    EvidenceResult,
)

from app.query_builder import build_rag_query


# =========================================================
# RETRIEVAL CONFIGURATION
# =========================================================

# Minimum FAISS similarity required for a candidate.
#
# IMPORTANT:
# This is a retrieval similarity score.
# It is NOT diagnostic confidence.
RELEVANCE_THRESHOLD = 0.45


# Retrieve more candidates than we finally return.
#
# This gives the filtering and reranking stages enough
# candidates to work with.
CANDIDATE_K = 10


# Final number of evidence items returned.
FINAL_TOP_K = TOP_K


# =========================================================
# CONTEXTUAL RETRIEVAL CONFIGURATION
# =========================================================

# General pediatric terminology.
PEDIATRIC_TERMS = {
    "child",
    "children",
    "pediatric",
    "paediatric",
    "infant",
    "infants",
    "newborn",
    "neonate",
    "neonatal",
    "toddler",
}


# Strong source-level pediatric indicators.
#
# These are deliberately based on the SOURCE name rather
# than treating every occurrence of "child" in a medical
# passage as a reason to reject it.
PEDIATRIC_SOURCE_TERMS = {
    "pediatric",
    "paediatric",
    "hospital care for children",
    "care for children",
    "pediatric hospital",
    "paediatric hospital",
}


# Adult terminology used only for a small reranking bonus.
ADULT_TERMS = {
    "adult",
    "adults",
    "older adult",
    "older adults",
    "elderly",
    "adult patient",
}


# Small contextual bonus.
#
# Semantic similarity remains the primary signal.
ADULT_BONUS = 0.03


# =========================================================
# MEDICAL RETRIEVER
# =========================================================

class MedicalRetriever:
    """
    P3 Medical Evidence Retriever.

    Runtime input:
        RAGInput

    Runtime output:
        EvidenceResult

    Internal knowledge source:
        FAISS vector index
        +
        trusted medical knowledge metadata

    P3 does NOT receive PDFs at runtime.

    Retrieval pipeline:

        RAGInput
            ↓
        Query Builder
            ↓
        Query Embedding
            ↓
        FAISS Candidate Search
            ↓
        Similarity Filtering
            ↓
        Demographic Compatibility Filtering
            ↓
        Context-Aware Reranking
            ↓
        Deduplication
            ↓
        EvidenceResult
    """

    def __init__(self):

        # =================================================
        # LOAD FAISS INDEX
        # =================================================

        print("Loading FAISS index...")

        self.index = faiss.read_index(
            str(FAISS_INDEX_PATH)
        )

        print(
            f"FAISS index loaded: "
            f"{self.index.ntotal} vectors"
        )

        # =================================================
        # LOAD METADATA
        # =================================================

        print("Loading metadata...")

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8",
        ) as file:

            self.metadata = json.load(file)

        print(
            f"Metadata loaded: "
            f"{len(self.metadata)} records"
        )

        # =================================================
        # VERIFY VECTOR ↔ METADATA ALIGNMENT
        # =================================================

        if self.index.ntotal != len(self.metadata):

            raise RuntimeError(
                "FAISS vector count does not match "
                "metadata count."
            )

        # =================================================
        # LOAD EMBEDDING MODEL
        # =================================================

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        print("Retriever ready.")

    # =====================================================
    # TEXT NORMALIZATION
    # =====================================================

    @staticmethod
    def _normalize_text(
        text: str,
    ) -> str:
        """
        Normalize text for internal matching and
        duplicate detection.

        This does NOT modify the evidence returned
        to the Coordinator.
        """

        if not text:

            return ""

        text = text.lower()

        text = re.sub(
            r"\s+",
            " ",
            text,
        )

        return text.strip()

    # =====================================================
    # TERM MATCHING
    # =====================================================

    @staticmethod
    def _contains_term(
        text: str,
        terms: set[str],
    ) -> bool:
        """
        Check whether any complete term appears in text.
        """

        normalized = (
            MedicalRetriever._normalize_text(
                text
            )
        )

        for term in terms:

            pattern = (
                rf"\b{re.escape(term)}\b"
            )

            if re.search(
                pattern,
                normalized,
            ):

                return True

        return False

    # =====================================================
    # PEDIATRIC SOURCE DETECTION
    # =====================================================

    @staticmethod
    def _is_pediatric_source(
        source: str,
    ) -> bool:
        """
        Determine whether the source itself is clearly
        pediatric-focused.

        Source-level information is much stronger than
        simply seeing the word "child" inside a general
        medical guideline.
        """

        normalized_source = (
            MedicalRetriever._normalize_text(
                source
            )
        )

        if not normalized_source:

            return False

        # -------------------------------------------------
        # Strong explicit source terms
        # -------------------------------------------------

        for term in PEDIATRIC_SOURCE_TERMS:

            if term in normalized_source:

                return True

        # -------------------------------------------------
        # Explicit source filename patterns
        # -------------------------------------------------

        source_patterns = [
            r"\bpediatric\b",
            r"\bpaediatric\b",
            r"\bhospital care for children\b",
            r"\bcare for children\b",
            r"\bchildren\b",
        ]

        for pattern in source_patterns:

            if re.search(
                pattern,
                normalized_source,
            ):

                return True

        return False

    # =====================================================
    # PEDIATRIC CHUNK DETECTION
    # =====================================================

    @staticmethod
    def _is_pediatric_focused_chunk(
        text: str,
    ) -> bool:
        """
        Determine whether a chunk inside a general
        medical document is clearly pediatric-focused.

        Merely mentioning children is NOT enough.

        We require explicit child-specific clinical
        instructions or terminology.
        """

        normalized = (
            MedicalRetriever._normalize_text(
                text
            )
        )

        if not normalized:

            return False

        # -------------------------------------------------
        # Strong child-specific clinical phrases
        # -------------------------------------------------

        strong_patterns = [

            r"\bexamine the child\b",

            r"\bundress the child\b",

            r"\bchild patient\b",

            r"\bchildren presenting\b",

            r"\bpediatric patients?\b",

            r"\bpaediatric patients?\b",

            r"\bpediatric population\b",

            r"\bpaediatric population\b",

            r"\bfor children only\b",

            r"\bchildren only\b",

            r"\bin infants\b",

            r"\bin newborns\b",

            r"\bin neonates\b",
        ]

        strong_matches = 0

        for pattern in strong_patterns:

            if re.search(
                pattern,
                normalized,
            ):

                strong_matches += 1

        # Multiple explicit pediatric signals indicate
        # that the chunk itself is pediatric-focused.
        if strong_matches >= 2:

            return True

        # A single very strong phrase can also be enough.
        very_strong_patterns = [

            r"\bexamine the child\b",

            r"\bundress the child\b",

            r"\bchild patient\b",

            r"\bpediatric patients?\b",

            r"\bpaediatric patients?\b",
        ]

        for pattern in very_strong_patterns:

            if re.search(
                pattern,
                normalized,
            ):

                return True

        return False

    # =====================================================
    # CONTEXT ADJUSTMENT
    # =====================================================

    @staticmethod
    def _context_adjustment(
        text: str,
        patient_age: int | None,
    ) -> float:
        """
        Calculate a small contextual reranking adjustment.

        This does NOT replace semantic similarity.

        For adult patients:
            explicitly adult-focused chunks receive
            a small bonus.

        For pediatric patients:
            pediatric terminology receives a small bonus.

        Unknown age:
            no demographic adjustment.
        """

        if patient_age is None:

            return 0.0

        normalized = (
            MedicalRetriever._normalize_text(
                text
            )
        )

        adjustment = 0.0

        # -------------------------------------------------
        # Adult patient
        # -------------------------------------------------

        if patient_age >= 18:

            adult_match = any(
                re.search(
                    rf"\b{re.escape(term)}\b",
                    normalized,
                )
                for term in ADULT_TERMS
            )

            if adult_match:

                adjustment += ADULT_BONUS

        # -------------------------------------------------
        # Pediatric patient
        # -------------------------------------------------

        else:

            pediatric_match = (
                MedicalRetriever._contains_term(
                    normalized,
                    PEDIATRIC_TERMS,
                )
            )

            if pediatric_match:

                adjustment += ADULT_BONUS

        return adjustment

    # =====================================================
    # RETRIEVE EVIDENCE
    # =====================================================

    def retrieve(
        self,
        rag_input: RAGInput,
        top_k: int = FINAL_TOP_K,
    ) -> EvidenceResult:
        """
        Retrieve evidence from the trusted medical
        knowledge base.
        """

        # =================================================
        # 1. BUILD RETRIEVAL QUERY
        # =================================================

        query = build_rag_query(
            rag_input
        )

        print()
        print("=" * 70)
        print("P3 RETRIEVAL")
        print("=" * 70)

        print()
        print("Retrieval query:")
        print(query)

        # =================================================
        # 2. EMBED QUERY
        # =================================================

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
        )

        # =================================================
        # 3. NORMALIZE QUERY VECTOR
        # =================================================

        faiss.normalize_L2(
            query_embedding
        )

        # =================================================
        # 4. FAISS SEARCH
        # =================================================

        candidate_k = min(
            CANDIDATE_K,
            self.index.ntotal,
        )

        scores, indices = self.index.search(
            query_embedding,
            candidate_k,
        )

        # =================================================
        # 5. DISPLAY RAW CANDIDATES
        # =================================================

        print()
        print(
            f"Raw FAISS candidates "
            f"(Top {candidate_k}):"
        )

        for rank, (
            score,
            index_id,
        ) in enumerate(
            zip(
                scores[0],
                indices[0],
            ),
            start=1,
        ):

            if index_id < 0:

                continue

            metadata = self.metadata[
                int(index_id)
            ]

            print(
                f"{rank}. "
                f"score={float(score):.4f} | "
                f"{metadata.get('source', 'unknown')} | "
                f"page={metadata.get('page', 'unknown')}"
            )

        # =================================================
        # 6. BUILD FILTERED CANDIDATES
        # =================================================

        candidates = []

        patient_age = (
            rag_input.patient.age
        )

        for score, index_id in zip(
            scores[0],
            indices[0],
        ):

            # -------------------------------------------------
            # Invalid FAISS result
            # -------------------------------------------------

            if index_id < 0:

                continue

            original_score = float(
                score
            )

            # -------------------------------------------------
            # Similarity threshold
            # -------------------------------------------------

            if (
                original_score
                < RELEVANCE_THRESHOLD
            ):

                continue

            # -------------------------------------------------
            # Metadata
            # -------------------------------------------------

            metadata = self.metadata[
                int(index_id)
            ]

            source = str(
                metadata.get(
                    "source",
                    "unknown",
                )
            )

            evidence_text = metadata.get(
                "original_text",
                metadata.get(
                    "text",
                    "",
                ),
            )

            # -------------------------------------------------
            # Adult demographic filtering
            # -------------------------------------------------

            if (
                patient_age is not None
                and patient_age >= 18
            ):

                # ---------------------------------------------
                # Strong source-level pediatric signal
                # ---------------------------------------------

                if self._is_pediatric_source(
                    source
                ):

                    print(
                        "Rejected pediatric source: "
                        f"{source} | "
                        f"page="
                        f"{metadata.get('page', 'unknown')}"
                    )

                    continue

                # ---------------------------------------------
                # Strong chunk-level pediatric signal
                # ---------------------------------------------

                if self._is_pediatric_focused_chunk(
                    evidence_text
                ):

                    print(
                        "Rejected pediatric-focused "
                        "chunk: "
                        f"{source} | "
                        f"page="
                        f"{metadata.get('page', 'unknown')}"
                    )

                    continue

            # -------------------------------------------------
            # Context adjustment
            # -------------------------------------------------

            adjustment = (
                self._context_adjustment(
                    evidence_text,
                    patient_age,
                )
            )

            rerank_score = (
                original_score
                + adjustment
            )

            candidates.append(
                {
                    "index_id": int(
                        index_id
                    ),

                    "original_score":
                        original_score,

                    "rerank_score":
                        rerank_score,

                    "metadata":
                        metadata,

                    "evidence_text":
                        evidence_text,
                }
            )

        # =================================================
        # 7. SORT CANDIDATES
        # =================================================

        candidates.sort(
            key=lambda item:
                item["rerank_score"],
            reverse=True,
        )

        # =================================================
        # 8. DEDUPLICATE EVIDENCE
        # =================================================

        selected = []

        seen_text = set()

        for candidate in candidates:

            normalized_text = (
                self._normalize_text(
                    candidate[
                        "evidence_text"
                    ]
                )
            )

            if not normalized_text:

                continue

            # Exact normalized duplicate
            if normalized_text in seen_text:

                continue

            seen_text.add(
                normalized_text
            )

            selected.append(
                candidate
            )

            if len(selected) >= top_k:

                break

        # =================================================
        # 9. DISPLAY RERANKED RESULTS
        # =================================================

        print()
        print("Reranked candidates:")

        for rank, candidate in enumerate(
            selected,
            start=1,
        ):

            metadata = candidate[
                "metadata"
            ]

            print(
                f"{rank}. "
                f"FAISS="
                f"{candidate['original_score']:.4f} | "
                f"rerank="
                f"{candidate['rerank_score']:.4f} | "
                f"{metadata.get('source', 'unknown')} | "
                f"page="
                f"{metadata.get('page', 'unknown')}"
            )

        # =================================================
        # 10. INSUFFICIENT EVIDENCE
        # =================================================

        if not selected:

            print()
            print(
                "No retrieved evidence passed "
                "the relevance and contextual "
                "filtering stages."
            )

            return EvidenceResult(
                status="INSUFFICIENT",

                evidence=[],

                supported_considerations=[],

                conflicting_evidence=[],
            )

        # =================================================
        # 11. BUILD PUBLIC EVIDENCE RESULT
        # =================================================

        evidence = []

        for candidate in selected:

            metadata = candidate[
                "metadata"
            ]

            page = metadata.get(
                "page"
            )

            section = metadata.get(
                "section"
            )

            if section:

                page_or_section = str(
                    section
                )

            elif page:

                page_or_section = (
                    f"Page {page}"
                )

            else:

                page_or_section = (
                    "unknown"
                )

            evidence.append(
                EvidenceItem(

                    source=str(
                        metadata["source"]
                    ),

                    page_or_section=(
                        page_or_section
                    ),

                    # IMPORTANT:
                    # Return the original FAISS score.
                    #
                    # Do NOT expose the internal reranking
                    # score as "relevance_score".
                    relevance_score=float(
                        candidate[
                            "original_score"
                        ]
                    ),

                    text=candidate[
                        "evidence_text"
                    ],
                )
            )

        # =================================================
        # 12. FINAL RESULT
        # =================================================

        print()
        print(
            f"Final evidence chunks: "
            f"{len(evidence)}"
        )

        return EvidenceResult(

            status="EVIDENCE_FOUND",

            evidence=evidence,

            # P3 retrieves evidence.
            # It does not independently interpret it.
            supported_considerations=[],

            conflicting_evidence=[],
        )