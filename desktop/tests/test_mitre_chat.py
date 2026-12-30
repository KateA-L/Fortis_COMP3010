from core.routers.chat import _get_mitre_lookup_reply


def test_mitre_lookup_returns_official_catalogue_title():
    reply = _get_mitre_lookup_reply(
        "Look up MITRE ATT&CK technique T1197 in the local catalogue."
    )

    assert "T1197" in reply
    assert "BITS Jobs" in reply
    assert "Enterprise v20.2" in reply
    assert "Exploit Public-facing Application" not in reply


def test_mitre_lookup_returns_correct_subtechnique():
    reply = _get_mitre_lookup_reply(
        "Retrieve catalogue record T1059.001."
    )

    assert "T1059.001" in reply
    assert "PowerShell" in reply


def test_mitre_lookup_ignores_unrelated_chat():
    assert _get_mitre_lookup_reply(
        "Explain what happened during this incident."
    ) is None


def test_mitre_lookup_rejects_unknown_technique():
    reply = _get_mitre_lookup_reply(
        "Look up T999999 in the local catalogue."
    )

    assert "not found" in reply.casefold()