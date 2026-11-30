import pytest
from pydantic import ValidationError
from core.reports.schema import Finding


@pytest.mark.parametrize(
    ("framework_input", "expected"),
    [
        ("OWASP Top 10", "OWASP_TOP10"),
        ("CIS Controls v8.1", "CIS_CONTROLS"),
        ("NIST Cybersecurity Framework", "NIST_CSF"),
    ],
)
def test_framework_alias_is_normalised(framework_input, expected):
    finding = Finding(
        title="Test finding",
        severity="High",
        description="Test",
        evidence="Test evidence",
        framework=framework_input,
        remediation="Test remediation",
    )

    assert finding.framework == expected


def test_unknown_framework_is_rejected():
    with pytest.raises(ValidationError):
        Finding(
            title="Test",
            severity="High",
            description="Test",
            evidence="Test evidence",
            framework="Unknown Framework",
            remediation="Test remediation",
        )