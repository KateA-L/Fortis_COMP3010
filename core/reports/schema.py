from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

##SeverityLevel = Literal["Critical", "High", "Medium", "Low", "Informational"]
##FrameworkName = Literal["NIST_CSF", "OWASP_TOP10", "CIS_CONTROLS"]

SeverityLevel = Literal["Critical", "High", "Medium", "Low", "Informational"]
FrameworkName = Literal["NIST_CSF", "OWASP_TOP10", "CIS_CONTROLS"]


def normalise_framework(value: Optional[str]) -> Optional[str]:
    """Convert recognised framework names and aliases to canonical values."""
    if value is None:
        return None

    cleaned = value.strip().lower().replace("_", " ").replace("-", " ")
    cleaned = " ".join(cleaned.split())

    aliases = {
        "nist csf": "NIST_CSF",
        "nist cybersecurity framework": "NIST_CSF",
        "nist cybersecurity framework 2.0": "NIST_CSF",
        "owasp": "OWASP_TOP10",
        "owasp top 10": "OWASP_TOP10",
        "owasp top ten": "OWASP_TOP10",
        "cis controls": "CIS_CONTROLS",
        "cis controls v8": "CIS_CONTROLS",
        "cis controls v8.1": "CIS_CONTROLS",
    }

    return aliases.get(cleaned, value)


class Finding(BaseModel):
    title: str
    severity: SeverityLevel
    description: str
    evidence: str = Field(description="Quoted or paraphrased evidence from the source document")
    source_file: Optional[str] = None
    framework: Optional[FrameworkName] = None
    control_id: Optional[str] = None
    remediation: str

    # References to the original document chunks supporting this finding.
    # Optional to maintain compatibility with existing reports.
    evidence_refs: Optional[List[str]] = None

    @field_validator("framework", mode="before")
    @classmethod
    def normalise_framework_value(cls, value):
        return normalise_framework(value)

class MappingCandidate(BaseModel):
    technique_id: str
    technique_title: str
    rationale: str
    evidence_refs: List[str]

    # Set by Fortis, never trusted from model output.
    human_review_status: Literal["pending"] = "pending"

class SecurityReport(BaseModel):
    title: str
    client_context: str = Field(description="One-paragraph summary of what was reviewed")
    scope: str
    executive_summary: str
    findings: List[Finding]
    overall_risk_rating: SeverityLevel
    recommendations_summary: List[str]
    diagram: Optional[str] = Field(default=None, description="Optional mermaid flowchart source describing the client architecture or data flow")
    attck_candidate_mappings: List[MappingCandidate] = Field(default_factory=list)

SEVERITY_ORDER = ["Critical", "High", "Medium", "Low", "Informational"]

def severity_counts(report: SecurityReport) -> Dict[str, int]:
    counts = {sev: 0 for sev in SEVERITY_ORDER}
    for finding in report.findings:
        if finding.severity in counts:
            counts[finding.severity] += 1
    return counts

def framework_counts(report: SecurityReport) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for finding in report.findings:
        if finding.framework:
            counts[finding.framework] = counts.get(finding.framework, 0) + 1
    return counts
