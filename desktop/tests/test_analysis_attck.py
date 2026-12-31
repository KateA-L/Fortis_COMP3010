import asyncio

from core import analysis

def test_generate_flat_enriches_attck_candidate(monkeypatch):
    evidence_hash = "a" * 64
    evidence_id = "test-evidence-id"

    expected_reference = (
        f"EVIDENCE:{evidence_id}:SHA256:{evidence_hash}:CHUNK:0"
    )

    async def fake_call_json(system_prompt, user_content):
        if system_prompt == analysis.ATTCK_REVIEW_SYSTEM_PROMPT:
            return {
                "reviews": [
                    {
                        "technique_id": "T1197",
                        "supported": True,
                        "reason": (
                            "The cited evidence supports the "
                            "BITS Jobs technique."
                        ),
                    }
                ]
            }

        return {
            "title": "Test Security Report",
            "client_context": "A test engagement.",
            "scope": "One evidence document.",
            "executive_summary": "Test summary.",
            "findings": [],
            "overall_risk_rating": "Low",
            "recommendations_summary": [],
            "attck_candidate_mappings": [
                {
                    "technique_id": "T1197",
                    "rationale": (
                        "The evidence describes activity relevant "
                        "to BITS Jobs."
                    ),
                    "evidence_refs": [expected_reference],
                }
            ],
        }

    # Mock the model response.
    monkeypatch.setattr(analysis, "_call_json", fake_call_json)

    # Mock engagement and framework lookups.
    monkeypatch.setattr(
        analysis,
        "_engagement_header",
        lambda engagement_id: "Test engagement",
    )
    monkeypatch.setattr(
        analysis,
        "_framework_context_block",
        lambda *args, **kwargs: "",
    )

    # Mock evidence retrieval.
    monkeypatch.setattr(
        analysis.vectorstore,
        "list_engagement_files",
        lambda engagement_id: ["evidence.txt"],
    )
    monkeypatch.setattr(
        analysis.vectorstore,
        "get_document_chunks_with_metadata",
        lambda engagement_id, filename: [
            {
                "text": "Test evidence text.",
                "metadata": {
                    "chunk_index": 0,
                    "evidence_id": evidence_id,
                    "sha256": evidence_hash,
                    "filename": "evidence.txt",
                },
            }
        ],
    )

    # Generate the report without calling external services.
    report = asyncio.run(
        analysis._generate_flat("test-engagement", "")
    )

    # Verify the candidate was enriched from the local catalogue.
    assert len(report.attck_candidate_mappings) == 1

    candidate = report.attck_candidate_mappings[0]

    assert candidate.technique_id == "T1197"
    assert candidate.technique_title == "BITS Jobs"
    assert candidate.human_review_status == "pending"
    assert candidate.evidence_refs == [expected_reference]


def test_normalise_finding_remediation():
    data = {
        "findings": [
            {"title": "Missing remediation"},
            {"title": "Null remediation", "remediation": None},
            {"title": "Valid remediation", "remediation": "Review access controls."},
        ]
    }

    result = analysis._normalise_finding_remediation(data)

    assert result["findings"][0]["remediation"] == (
        "Further investigation is required to determine "
        "appropriate remediation."
    )
    assert result["findings"][1]["remediation"] == (
        "Further investigation is required to determine "
        "appropriate remediation."
    )
    assert result["findings"][2]["remediation"] == "Review access controls."

def test_remove_no_mapping_status_findings():
    from core.analysis import _remove_no_mapping_status_findings

    data = {
        "findings": [
            {
                "title": "No MITRE ATT&CK Mapping",
                "severity": "Informational",
            },
            {
                "title": "Suspicious USB activity",
                "severity": "Medium",
            },
            {
                "title": "no mitre attack mapping",
                "severity": "Informational",
            },
        ]
    }

    result = _remove_no_mapping_status_findings(data)

    assert len(result["findings"]) == 1
    assert result["findings"][0]["title"] == "Suspicious USB activity"

def test_validate_references_accepts_lowercase_evidence_prefix():
    from core.analysis import _validate_references

    trusted_ref = (
        "EVIDENCE:2b5a8e20-7688-477a-ac3f-8ff8f202ff92:"
        "SHA256:b1cfee3ae72912e6721723c9b96b5698e4d3bc8a9483c26f24c24a52c65b8eca:"
        "CHUNK:0"
    )

    model_ref = trusted_ref.replace("EVIDENCE:", "Evidence:", 1)

    reference_metadata = {trusted_ref: {}}
    response = {
        "findings": [
            {
                "title": "Test finding",
                "evidence_refs": [model_ref],
            }
        ]
    }

    _validate_references(reference_metadata, response)

    assert response["findings"][0]["evidence_refs"] == [trusted_ref]
