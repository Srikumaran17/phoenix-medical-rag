from app.models import RAGInput


def build_rag_query(rag_input: RAGInput) -> str:
    """
    Build the retrieval query used by P3.

    The query prioritizes the patient's actual clinical
    presentation and uses the Clinical Agent's interpretation
    as supporting context.

    Retrieval priority:

        1. Patient demographics
        2. Presenting symptoms
        3. Duration and progression
        4. Objective observations
        5. Clinical findings
        6. Relevant medical history
        7. Clinical risk categories
        8. Supporting observations
        9. Clinical Agent retrieval intent

    IMPORTANT:

        clinical.possible_conditions are NOT included.

        clinical.uncertainty is NOT included.

        clinical.additional_information_needed is NOT
        included.

    These fields are useful to downstream clinical reasoning,
    but they are not primary evidence-retrieval targets.

    The goal is to retrieve evidence about the patient's
    presentation rather than evidence intended to prove a
    condition suggested by the Clinical Agent.
    """

    patient = rag_input.patient
    clinical = rag_input.clinical

    query_parts: list[str] = []

    # =====================================================
    # 1. PATIENT DEMOGRAPHICS
    # =====================================================

    if patient.age is not None:

        age = patient.age

        if age >= 18:
            age_group = "adult"

        elif age >= 13:
            age_group = "adolescent"

        elif age >= 1:
            age_group = "child"

        else:
            age_group = "infant"

        query_parts.append(
            f"{age}-year-old {age_group}"
        )

    if patient.gender:

        query_parts.append(
            f"gender {patient.gender}"
        )

    # =====================================================
    # 2. PRESENTING SYMPTOMS
    # =====================================================

    if patient.symptoms:

        symptoms = [
            str(symptom).strip()
            for symptom in patient.symptoms
            if symptom
        ]

        if symptoms:

            query_parts.append(
                "presenting with "
                + ", ".join(symptoms)
            )

    # =====================================================
    # 3. DURATION
    # =====================================================

    if patient.duration:

        query_parts.append(
            f"duration {patient.duration}"
        )

    # =====================================================
    # 4. PROGRESSION
    # =====================================================

    if patient.progression:

        query_parts.append(
            f"progression {patient.progression}"
        )

    # =====================================================
    # 5. OBJECTIVE / CLINICAL OBSERVATIONS
    # =====================================================

    if patient.observations:

        observation_parts = []

        for key, value in patient.observations.items():

            if value is None:
                continue

            observation_parts.append(
                f"{key}: {value}"
            )

        if observation_parts:

            query_parts.append(
                "observations: "
                + "; ".join(
                    observation_parts
                )
            )

    # =====================================================
    # 6. CLINICAL FINDINGS
    # =====================================================

    if clinical.findings:

        findings = [
            str(item).strip()
            for item in clinical.findings
            if item
        ]

        if findings:

            query_parts.append(
                "clinical findings: "
                + "; ".join(findings)
            )

    # =====================================================
    # 7. MEDICAL HISTORY
    # =====================================================

    if patient.medical_history:

        history = [
            str(item).strip()
            for item in patient.medical_history
            if item
        ]

        if history:

            query_parts.append(
                "medical history: "
                + ", ".join(history)
            )

    # =====================================================
    # 8. CLINICAL RISK CATEGORIES
    # =====================================================

    if clinical.risk_categories:

        risks = [
            str(item).strip()
            for item in clinical.risk_categories
            if item
        ]

        if risks:

            query_parts.append(
                "clinical risk context: "
                + ", ".join(risks)
            )

    # =====================================================
    # 9. RELEVANT CLINICAL FACTORS
    # =====================================================

    if clinical.relevant_factors:

        factors = [
            str(item).strip()
            for item in clinical.relevant_factors
            if item
        ]

        if factors:

            query_parts.append(
                "relevant factors: "
                + "; ".join(factors)
            )

    # =====================================================
    # 10. SUPPORTING OBSERVATIONS
    # =====================================================

    if clinical.supporting_observations:

        supporting = [
            str(item).strip()
            for item in clinical.supporting_observations
            if item
        ]

        if supporting:

            query_parts.append(
                "supporting observations: "
                + "; ".join(supporting)
            )

    # =====================================================
    # 11. CLINICAL AGENT RETRIEVAL INTENT
    # =====================================================

    if clinical.rag_query:

        rag_query = clinical.rag_query.strip()

        if rag_query:

            query_parts.append(
                f"clinical retrieval context: {rag_query}"
            )

    # =====================================================
    # IMPORTANT EXCLUSIONS
    # =====================================================

    # clinical.possible_conditions
    #
    # Deliberately excluded.
    #
    # P3 should not retrieve evidence with the intention
    # of proving a suggested condition.

    # clinical.uncertainty
    #
    # Deliberately excluded.
    #
    # This describes the Clinical Agent's uncertainty and
    # should not distort the evidence-search embedding.

    # clinical.additional_information_needed
    #
    # Deliberately excluded.
    #
    # These are downstream information requirements rather
    # than evidence-retrieval targets.

    # patient.medications
    #
    # Deliberately excluded from the primary query.
    #
    # Medication information can be relevant in some cases,
    # but including every medication can introduce unrelated
    # semantic signals into retrieval. Medication relevance
    # can be added later if evaluation shows it improves
    # retrieval quality.

    # =====================================================
    # 12. BUILD FINAL QUERY
    # =====================================================

    query = ". ".join(
        part.strip()
        for part in query_parts
        if part and part.strip()
    )

    if not query:

        raise ValueError(
            "Unable to construct a RAG query "
            "from the supplied patient and clinical data."
        )

    return query