
import asyncio
import pytest

from core import analysis


def make_candidate(technique_id, rationale, evidence_ref):
    return {
        "technique_id": technique_id,
        "rationale": rationale,
        "evidence_refs": [evidence_ref],
    }


def make_reference(text):
    reference = (
        "EVIDENCE:2b5a8e20-7688-477a-ac3f-8ff8f202ff92:"
        "SHA256:b1cfee3ae72912e6721723c9b96b5698e4d3bc8a9483c26f24c24a52c65b8eca:"
        "CHUNK:0"
    )

    return reference, {
        reference: {
            "metadata": {},
            "text": text,
        },
    }


def test_rejects_t1190_for_usb_connection_only(monkeypatch):
    candidate = make_candidate(
        "T1190",
        "A removable USB device was connected to the workstation.",
        "placeholder",
    )

    reference, metadata = make_reference(
        "USB device connected to workstation. No evidence of exploitation "
        "of a public-facing application."
    )
    candidate["evidence_refs"] = [reference]

    async def fake_call_json(system_prompt, user_prompt):
        return {
            "reviews": [
                {
                    "technique_id": "T1190",
                    "supported": False,
                    "reason": "USB connection does not demonstrate application exploitation.",
                }
            ]
        }

    monkeypatch.setattr(analysis, "_call_json", fake_call_json)

    result = asyncio.run(
        analysis._review_attck_candidates([candidate], metadata)
    )

    assert result == []


def test_rejects_t1552_001_for_network_activity_without_credentials(monkeypatch):
    candidate = make_candidate(
        "T1552.001",
        "Network activity may indicate credentials were exposed.",
        "placeholder",
    )

    reference, metadata = make_reference(
        "An HTTPS connection transferred 8.4 MB. No credentials or files "
        "containing credentials were identified."
    )
    candidate["evidence_refs"] = [reference]

    async def fake_call_json(system_prompt, user_prompt):
        return {
            "reviews": [
                {
                    "technique_id": "T1552.001",
                    "supported": False,
                    "reason": "The evidence does not identify credentials in files.",
                }
            ]
        }

    monkeypatch.setattr(analysis, "_call_json", fake_call_json)

    result = asyncio.run(
        analysis._review_attck_candidates([candidate], metadata)
    )

    assert result == []


def test_retains_supported_attck_candidate(monkeypatch):
    candidate = make_candidate(
        "T1059.001",
        "Process telemetry records PowerShell executing an encoded command.",
        "placeholder",
    )

    reference, metadata = make_reference(
        "Endpoint process telemetry records powershell.exe executing "
        "an encoded command."
    )
    candidate["evidence_refs"] = [reference]

    async def fake_call_json(system_prompt, user_prompt):
        return {
            "reviews": [
                {
                    "technique_id": "T1059.001",
                    "supported": True,
                    "reason": "The process evidence supports PowerShell execution.",
                }
            ]
        }

    monkeypatch.setattr(analysis, "_call_json", fake_call_json)

    result = asyncio.run(
        analysis._review_attck_candidates([candidate], metadata)
    )

    assert len(result) == 1
    assert result[0].technique_id == "T1059.001"
    assert result[0].evidence_refs == [reference]
    assert result[0].human_review_status == "pending"


def test_rejects_unknown_attck_technique(monkeypatch):
    candidate = make_candidate(
        "T9999",
        "Unknown technique.",
        "placeholder",
    )

    reference, metadata = make_reference("Example evidence.")
    candidate["evidence_refs"] = [reference]

    async def unexpected_call(system_prompt, user_prompt):
        pytest.fail("The reviewer should not be called for an unknown technique.")

    monkeypatch.setattr(analysis, "_call_json", unexpected_call)

    result = asyncio.run(
        analysis._review_attck_candidates([candidate], metadata)
    )

    assert result == []


def test_accepts_empty_candidate_list_without_model_call(monkeypatch):
    async def unexpected_call(system_prompt, user_prompt):
        pytest.fail("The reviewer should not be called for an empty candidate list.")

    monkeypatch.setattr(analysis, "_call_json", unexpected_call)

    result = asyncio.run(
        analysis._review_attck_candidates([], {})
    )

    assert result == []


def test_discards_candidates_when_review_response_is_invalid(monkeypatch):
    candidate = make_candidate(
        "T1059.001",
        "PowerShell execution recorded in process telemetry.",
        "placeholder",
    )

    reference, metadata = make_reference(
        "powershell.exe executed an encoded command."
    )
    candidate["evidence_refs"] = [reference]

    async def fake_call_json(system_prompt, user_prompt):
        return {"unexpected": "response"}

    monkeypatch.setattr(analysis, "_call_json", fake_call_json)

    result = asyncio.run(
        analysis._review_attck_candidates([candidate], metadata)
    )

    assert result == []


def test_rejects_candidate_when_evidence_reference_is_unknown(monkeypatch):
    candidate = make_candidate(
        "T1059.001",
        "PowerShell execution recorded.",
        "EVIDENCE:unknown:SHA256:unknown:CHUNK:0",
    )

    reference, metadata = make_reference(
        "powershell.exe executed an encoded command."
    )

    async def unexpected_call(system_prompt, user_prompt):
        pytest.fail("The reviewer should not be called with an unknown evidence reference.")

    monkeypatch.setattr(analysis, "_call_json", unexpected_call)

    result = asyncio.run(
        analysis._review_attck_candidates([candidate], metadata)
    )

    assert result == []
