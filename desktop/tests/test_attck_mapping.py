"""Tests for Fortis evidence references and MITRE ATT&CK candidate validation."""

from core.analysis import (
    _build_evidence_reference,
    _validated_attck_candidates,
)

def test_build_evidence_reference_uses_ept_provenance():
    """New evidence references must retain the evidence ID and SHA-256 hash."""
    metadata = {
        "chunk_index": 3,
        "evidence_id": "evidence-123",
        "sha256": "abc123",
    }

    reference = _build_evidence_reference(
        "engagement-001",
        "evidence.txt",
        metadata,
    )

    assert reference == (
        "EVIDENCE:evidence-123:SHA256:abc123:CHUNK:3"
    )

def test_build_evidence_reference_supports_legacy_evidence():
    """Older evidence without provenance fields must retain legacy references."""
    metadata = {
        "chunk_index": 2,
    }

    reference = _build_evidence_reference(
        "engagement-001",
        "evidence.txt",
        metadata,
    )

    assert reference == (
        "LEGACY:engagement-001:evidence.txt:CHUNK:2"
    )

def test_attck_candidate_rejects_invalid_technique_id():
    """Malformed IDs, tactic IDs and unknown techniques must be discarded."""
    reference_metadata = {
        "valid-ref": {"chunk_index": 0},
    }

    candidates = [
        {
            "technique_id": "TA0001",
            "rationale": "Invalid because this is a tactic ID.",
            "evidence_refs": ["valid-ref"],
        },
        {
            "technique_id": "T9999",
            "rationale": "Unknown technique.",
            "evidence_refs": ["valid-ref"],
        },
        {
            "technique_id": "INVALID",
            "rationale": "Malformed technique ID.",
            "evidence_refs": ["valid-ref"],
        },
    ]

    result = _validated_attck_candidates(
        candidates,
        reference_metadata,
    )

    assert result == []

def test_attck_candidate_rejects_invented_evidence_reference():
    """A candidate must not cite evidence references Fortis did not supply."""
    reference_metadata = {
        "valid-ref": {"chunk_index": 0},
    }

    candidates = [
        {
            "technique_id": "T1059",
            "rationale": "Evidence suggests command execution.",
            "evidence_refs": ["invented-ref"],
        },
    ]

    result = _validated_attck_candidates(
        candidates,
        reference_metadata,
    )

    assert result == []

def test_attck_candidate_accepts_valid_evidence_supported_technique():
    """A catalogue-backed technique with a valid reference is accepted."""
    reference_metadata = {
        "valid-ref": {"chunk_index": 0},
    }

    candidates = [
        {
            "technique_id": "T1059",
            "rationale": (
                "The supplied evidence records command and scripting "
                "interpreter execution."
            ),
            "evidence_refs": ["valid-ref"],
        },
    ]

    result = _validated_attck_candidates(
        candidates,
        reference_metadata,
    )

    assert len(result) == 1
    assert result[0].technique_id == "T1059"
    assert result[0].technique_title == "Command and Scripting Interpreter"
    assert result[0].evidence_refs == ["valid-ref"]
    assert result[0].human_review_status == "pending"
