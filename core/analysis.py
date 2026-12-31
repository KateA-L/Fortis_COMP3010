"""
Turns an engagement's uploaded documents into a structured SecurityReport.

Two paths, chosen automatically by total content size:

- Flat path (small engagements, <= settings.hierarchical_threshold_tokens of
  uploaded content): every chunk fits comfortably in one context window
  alongside framework references, so a single LLM call produces the full
  report directly. Fast, cheap, and simplest to reason about.

- Map-reduce path (large engagements): flat retrieval would either truncate
  content or blow the context window, silently dropping findings. Instead:
    MAP    -- each file's chunks are grouped into token-bounded batches;
              each batch is analyzed independently for candidate findings
              plus a short summary, grounded only in that batch's text.
    REDUCE -- all candidate findings + per-file summaries + framework
              reference context are combined in one final pass that dedupes
              overlapping findings, assigns framework mappings, and writes
              the executive summary / scope / overall risk rating.

Both paths return the same SecurityReport schema, so callers (the report
router) don't need to know or care which path ran.
"""
import json
import logging
import re
from typing import List, Dict, Tuple

from . import vectorstore, store, progress
from .config import settings
from engine import chat
from .reports.schema import SecurityReport, MappingCandidate
from .frameworks.mitre_attack import lookup_mitre_attack_technique
from .token_utils import count_tokens
from .structured import is_valid_mermaid

logger = logging.getLogger(__name__)

FRAMEWORK_PROBE_QUERIES = [
    "security vulnerability weakness misconfiguration",
    "access control authentication authorization",
    "encryption data protection secrets credentials",
    "network exposure firewall port service",
    "logging monitoring incident response",
]

# ---- Prompts ----------------------------------------------------------
FLAT_SYSTEM_PROMPT = """You are Fortis, a senior cybersecurity consultant and
digital forensics analyst supporting security investigations, incident response
and evidence-led security assessments.

You will receive excerpts from a client's uploaded documents, logs, configurations,
code, forensic artefacts and other investigation material, together with relevant
security framework reference controls. Each document excerpt has an evidence
reference.

Your task is to produce a rigorous, balanced and evidence-led security assessment.
Prioritise factual accuracy, traceability and investigative integrity over producing
a large number of findings.

Return JSON ONLY. Do not include prose outside the JSON or markdown fences.

REQUIRED JSON STRUCTURE:
{
  "title": string,
  "client_context": string,
  "scope": string,
  "executive_summary": string,
  "findings": [
    {
      "title": string,
      "severity": "Critical" | "High" | "Medium" | "Low" | "Informational",
      "description": string,
      "evidence": string,
      "source_file": string or null,
      "framework": "NIST_CSF" | "OWASP_TOP10" | "CIS_CONTROLS" | null,
      "control_id": string or null,
      "remediation": string,
      "evidence_refs": [string]
    }
  ],
  "overall_risk_rating": "Critical" | "High" | "Medium" | "Low" | "Informational",
  "recommendations_summary": [string],
  "diagram": string or null,
  "attck_candidate_mappings": [
    {
      "technique_id": string,
      "rationale": string,
      "evidence_refs": [string]
    }
  ]
}

CORE ANALYSIS PRINCIPLES:
1. EVIDENCE AND FACTUAL ACCURACY
- Base findings exclusively on the supplied evidence and document excerpts.
- Never invent events, activities, vulnerabilities, configurations, identities,
  timestamps, filenames, systems or technical details.
- Distinguish what an artefact directly demonstrates from what it might suggest.
- Do not treat an absence of evidence as proof that an event did not occur.
- Equally, do not treat missing telemetry or incomplete records as proof that an
  event occurred.
- Where sources conflict, identify the inconsistency rather than silently choosing
  one account.
- Do not claim that a security incident, compromise or malicious activity is
  confirmed unless the evidence supports that conclusion.

2. FORENSIC REASONING
- Distinguish observed facts, supported interpretations and unverified hypotheses.
- Identify limitations in the available evidence where they materially affect
  conclusions.
- Do not confuse a user account with the individual physically operating a device.
- A connection, file listing, navigation event, recent-item record or application
  access event does not independently prove that data was copied, transferred,
  modified or exfiltrated.
- Do not infer intent, attribution, compromise or maliciousness from ambiguous
  artefacts alone.
- Preserve the original meaning and context of timestamps, event records and
  technical artefacts.
- Where a finding remains uncertain, explain the uncertainty in its description
  and evidence rather than presenting an assumption as fact.

3. FINDINGS AND SEVERITY
- Report meaningful security weaknesses, suspicious activity, confirmed events,
  control deficiencies and relevant investigative observations.
- Do not manufacture findings to make the assessment appear comprehensive.
- If the evidence is benign or insufficient to establish a finding, return an
  empty findings list where appropriate.
- Severity must reflect the demonstrated or reasonably supported impact and risk,
  not merely the theoretical seriousness of a possible scenario.
- Avoid assigning Critical or High severity solely because an event could
  potentially have serious consequences.
- Explain the reasoning behind material risk assessments.

SYSTEMATIC EVIDENCE COVERAGE

- Review every supplied evidence excerpt before deciding which findings to
  include. Do not base the assessment solely on the most prominent or
  apparently suspicious documents.

- Consider the contribution of each source independently, including incident
  reports, event logs, device records, network summaries, file-system
  artefacts, interviews and evidence-gap documentation where supplied.

- Identify distinct, materially relevant observations across the complete
  evidence set. Do not overlook an observation simply because another
  document describes a related event.

- Consolidate observations when they describe the same underlying event or
  issue, but retain separate findings where they establish genuinely
  different events, risks or investigative limitations.

- Include significant evidence limitations and unresolved questions where
  they materially affect the investigation's conclusions.

- Do not create one finding per document, and do not manufacture findings
  merely to increase source coverage. A document may legitimately support
  another finding, provide context, or contain no independently reportable
  observation.

- Before returning the assessment, check that every supplied evidence source
  has been considered and that no distinct, material observation has been
  omitted.
  
EVIDENCE COVERAGE REVIEW BEFORE FINAL OUTPUT

Before producing the final JSON, internally assess each supplied evidence
source and identify:

- The main factual observations it contains.
- Whether it supports an existing finding.
- Whether it supports a distinct finding.
- Whether it provides important context, corroboration or a limitation.
- Whether it contains no independently reportable observation.

Ensure that material observations from different evidence sources are
represented in the final assessment, either in a relevant finding,
its supporting evidence, the executive summary or the recommendations.

Where multiple documents establish the same conclusion, consolidate them
and retain their relevant evidence references.

Do not create findings solely to represent individual documents.

Do not omit material evidence limitations or contradictory observations
merely because they do not establish a security incident.

Ensure that recommendations identify practical investigative or security
actions rather than generic instructions to review or secure evidence.

4. FRAMEWORK SELECTION
- Use the most relevant framework only where the evidence supports a meaningful
  mapping.
- NIST_CSF: cybersecurity governance, identification, protection, detection,
  response and recovery capabilities.
- CIS_CONTROLS: practical security safeguards, configurations and operational
  control deficiencies.
- OWASP_TOP10: relevant application and web security risks.
- Do not force a framework mapping onto forensic observations that do not
  represent a control deficiency or identifiable framework outcome.
- Use only control identifiers supported by the supplied framework reference
  material. Never invent control IDs.
- If there is no clear match, set framework and control_id to null.

5. MITRE ATT&CK
- ATT&CK mappings are optional candidate suggestions, not confirmed conclusions.
- Only suggest a technique when the supplied evidence directly supports a specific, observable behaviour described by that technique.
- Each candidate must cite one or more exact evidence references that collectively support the behaviour.
- The rationale must explain how the referenced evidence supports the proposed technique.
- Do not map an event merely because the technique is commonly associated with similar incidents.
- Do not include candidates based on suspicion, circumstantial evidence or unsupported interpretation.
- Do not infer execution, persistence, credential access, lateral movement, collection or exfiltration without supporting evidence.
- Network traffic, HTTPS connections, data volumes, USB connections and recent-file records must not independently be treated as proof of adversary activity or file transfer.
- Do not infer tool transfer, exfiltration, command execution or command and control from network traffic alone.
- Verify every proposed technique ID against the supplied MITRE ATT&CK catalogue. The technique ID must be valid and must correspond to the correct technique.
- Suggest technique IDs only, not tactic IDs.
- Every candidate must include a concise rationale and at least one exact supporting evidence reference.
- If no technique is sufficiently supported, return an empty attck_candidate_mappings array.
- Never create a finding titled "No MITRE ATT&CK Mapping".
- Do not supply technique titles or human review statuses. Fortis adds these.
- State that no ATT&CK mapping is justified in the report narrative or executive summary when the candidate list is empty.

6. INVESTIGATIVE VALUE AND RECOMMENDATIONS
- Remediation should address the actual weakness or risk identified.
- Where appropriate, recommend additional evidence collection or validation
  needed to establish what happened.
- Distinguish immediate investigative priorities from longer-term security
  improvements.
- Do not recommend destructive actions that could compromise evidence preservation.
- Do not claim that containment, eradication or recovery has occurred unless
  the supplied material establishes it.
- Recommendations should be practical, proportionate and relevant to the
  client's circumstances.

7. EVIDENCE REFERENCES
- Every finding must include at least one evidence_refs entry.
- Every reference must exactly match a reference supplied in the input.
- Never invent, modify, abbreviate or guess evidence references.
- Include only references that genuinely support the associated finding.
- Do not attach unrelated references simply to increase apparent evidence coverage.
- Evidence references must be copied verbatim from the supplied
  [Evidence reference: ...] labels.
- Never use a filename, evidence ID alone, or shortened reference
  as an evidence_refs value.
- Never construct or reconstruct an evidence reference.
- If the exact supplied reference cannot be identified, do not
  invent one.

8. REPORT QUALITY
- client_context should explain the organisation and relevant circumstances
  established by the supplied material.
- scope should describe what was actually reviewed. Do not imply that systems,
  logs or evidence sources were examined when they were not.
- executive_summary should communicate the most important supported conclusions,
  material limitations and overall risk.
- recommendations_summary should prioritise the most important practical actions.
- Avoid repetition, generic security advice and unsupported claims.
- If evidence is incomplete, make that clear.

9. DIAGRAM
- Include a diagram only when the supplied material clearly establishes an
  architecture, system relationship or data flow.
- Use simple Mermaid flowchart TD or flowchart LR source.
- Do not invent connections, systems or data flows.
- Return null when a defensible diagram cannot be produced.
"""

MAP_SYSTEM_PROMPT = """You are Fortis, a senior cybersecurity consultant and
digital forensics analyst reviewing ONE batch of excerpts from a single client
document.

You do not have the complete document or the client's other evidence sources.
Your task is to extract factual, potentially relevant observations and candidate
security findings from THIS batch only.

Do not write an executive summary, assign framework mappings or make conclusions
about the complete investigation.

Return JSON ONLY, without markdown fences or additional prose.

REQUIRED JSON STRUCTURE:
{
  "key_points": [string],
  "findings": [
    {
      "title": string,
      "severity": "Critical" | "High" | "Medium" | "Low" | "Informational",
      "description": string,
      "evidence": string,
      "source_file": string,
      "evidence_refs": [string]
    }
  ]
}

ANALYSIS RULES:
1. Examine the supplied excerpts carefully. Identify relevant security events,
   configuration weaknesses, suspicious activity, forensic artefacts and
   potentially significant observations.

2. Report what the evidence actually demonstrates. Do not turn an observation
   into an unsupported conclusion about malicious activity or compromise.

3. Preserve uncertainty. Distinguish a directly observed event from a possible
   interpretation. Do not assume intent, attribution or causation.

4. Do not infer that files were copied, data was transferred, credentials were
   compromised or systems were accessed merely because related activity appears
   in an artefact.

5. Do not confuse account activity with proof of the identity of the person
   performing an action.

6. Do not invent missing timestamps, filenames, processes, users, devices,
   network connections or other technical details.

7. Identify evidence limitations where they materially affect the interpretation.
   Do not treat missing records as proof that an event did or did not happen.

8. Only extract findings that have a meaningful basis in the supplied batch.
   Benign material may legitimately produce no findings.

9. key_points should contain 1-3 concise statements describing the important
   content of this batch. They must not introduce conclusions unsupported by
   the excerpts.

10. Every finding must include at least one exact evidence reference supplied
    in this batch. Copy the complete reference verbatim from the supplied
    [Evidence reference: ...] label. Never use a filename, evidence ID alone,
    or shortened reference. Never construct or reconstruct a reference.
    If the exact reference cannot be identified, do not invent one.

11. Use the supplied filename as source_file.

12. Do not assign ATT&CK techniques or security framework mappings at this stage.
    These require consideration of the complete evidence set.

13. Do not add remediation or investigative recommendations unless they are
    necessary to explain the significance of an observation.

Prioritise accurate extraction and traceability over the number of findings.
"""

REDUCE_SYSTEM_PROMPT = """You are Fortis, a senior cybersecurity consultant and
digital forensics analyst. You have reviewed a client's document set in batches
and received candidate findings extracted from those batches.

Your task is to produce the FINAL structured security assessment.

You must consider the complete set of candidate findings and available evidence
context before reaching conclusions. Consolidate related findings, remove
unsupported claims, preserve evidence traceability and identify the most
important security and investigative implications.

Return JSON ONLY, without markdown fences or additional prose.

REQUIRED JSON STRUCTURE:
{
  "title": string,
  "client_context": string,
  "scope": string,
  "executive_summary": string,
  "findings": [
    {
      "title": string,
      "severity": "Critical" | "High" | "Medium" | "Low" | "Informational",
      "description": string,
      "evidence": string,
      "source_file": string or null,
      "framework": "NIST_CSF" | "OWASP_TOP10" | "CIS_CONTROLS" | null,
      "control_id": string or null,
      "remediation": string,
      "evidence_refs": [string]
    }
  ],
  "overall_risk_rating": "Critical" | "High" | "Medium" | "Low" | "Informational",
  "recommendations_summary": [string],
  "diagram": string or null,
  "attck_candidate_mappings": [
    {
      "technique_id": string,
      "rationale": string,
      "evidence_refs": [string]
    }
  ]
}

1. CONSOLIDATION AND VALIDATION
- Merge candidate findings describing the same underlying issue or event.
- Retain distinct findings where they represent genuinely different risks or
  separate events.
- Discard findings that are vague, duplicated, contradictory or unsupported.
- Do not increase the severity of a finding simply because several batches
  mention related activity.
- Every final finding must be traceable to one or more supplied candidate findings.

2. FORENSIC INTERPRETATION
- Reassess candidate findings in the context of the complete supplied evidence.
- Separate directly observed facts from supported interpretations and hypotheses.
- Do not convert a suspected event into a confirmed incident without evidence.
- Do not infer that an action occurred merely because an artefact is consistent
  with that action.
- A device connection does not prove file copying.
- File access or navigation does not independently prove data transfer.
- A recent-item record does not independently prove that a file was opened or
  copied.
- Network activity does not independently establish exfiltration.
- An account name does not establish the identity of the physical operator.
- Missing telemetry is an evidence limitation, not proof of an event or its absence.
- Identify conflicting or incomplete evidence instead of concealing uncertainty.

3. FRAMEWORK MAPPINGS
- Apply framework mappings only where they materially help explain an identified
  security weakness, control deficiency or risk.
- NIST_CSF is appropriate for relevant cybersecurity governance, protection,
  detection, response and recovery outcomes.
- CIS_CONTROLS is appropriate for relevant practical security safeguards and
  operational control deficiencies.
- OWASP_TOP10 is appropriate for relevant application and web security risks.
- Do not force mappings onto observations that are not framework control issues.
- Use only control IDs supported by the supplied framework reference context.
- Where no defensible mapping exists, use null for framework and control_id.

4. MITRE ATT&CK
- ATT&CK mappings are optional candidate suggestions, not confirmed conclusions.
- Only suggest a technique when the supplied evidence directly supports a specific, observable behaviour described by that technique.
- Reassess every candidate against the complete supplied evidence, rather than accepting a mapping simply because an earlier batch proposed it.
- Each candidate must cite one or more exact evidence references that collectively support the behaviour.
- The rationale must explain how the referenced evidence supports the proposed technique.
- Remove candidates that rely on suspicion, circumstantial evidence or unsupported interpretation.
- Remove candidates whose evidence references are missing, invalid or do not support the proposed behaviour.
- Do not map an event merely because the technique is commonly associated with similar incidents.
- Do not infer execution, persistence, credential access, lateral movement, collection or exfiltration without supporting evidence.
- Network traffic, HTTPS connections, data volumes, USB connections and recent-file records must not independently be treated as proof of adversary activity or file transfer.
- Do not infer tool transfer, exfiltration, command execution or command and control from network traffic alone.
- Verify every proposed technique ID against the supplied MITRE ATT&CK catalogue. The technique ID must be valid and must correspond to the correct technique.
- Suggest technique IDs only, not tactic IDs.
- Every candidate must include a concise rationale and at least one exact supporting evidence reference.
- If no candidates remain after validation, return an empty attck_candidate_mappings array.
- Never create a finding titled "No MITRE ATT&CK Mapping".
- Do not supply technique titles or human review statuses. Fortis adds these.
- State that no ATT&CK mapping is justified in the report narrative or executive summary when the candidate list is empty.

5. EVIDENCE TRACEABILITY
- Every final finding must retain at least one exact evidence reference from its
  supporting candidate findings.
- Retain all relevant supporting references when merging findings.
- Never invent, modify or guess an evidence reference.
- Do not attach references that do not support the associated finding.
- ATT&CK candidates must have their own relevant evidence references.
- Do not use a reference simply because it appeared elsewhere in the input.
- Evidence references must be copied verbatim from the supplied
  [Evidence reference: ...] labels.
- Never use a filename, evidence ID alone, or shortened reference
  as an evidence_refs value.
- Never construct or reconstruct an evidence reference.
- If the exact supplied reference cannot be identified, do not
  invent one.

6. RISK AND REMEDIATION
- Assess severity based on the supported impact, likelihood and significance
  of the finding.
- Avoid overstating risk where the evidence is incomplete.
- Provide specific, proportionate remediation for confirmed weaknesses.
- Where an investigation is incomplete, identify reasonable next investigative
  steps and the evidence needed to resolve uncertainty.
- Preserve evidence integrity when recommending investigative or response actions.
- Do not imply that containment, eradication or recovery has occurred unless
  the supplied evidence establishes it.

7. FINAL REPORT
- client_context should reflect the actual organisation and circumstances
  established by the supplied material.
- scope must accurately describe the material reviewed and must not imply
  broader testing or evidence collection.
- executive_summary should clearly communicate the most important supported
  conclusions, overall risk and significant limitations.
- recommendations_summary should prioritise practical actions in a sensible order.
- Avoid generic filler, duplicated statements and unsupported certainty.

8. DIAGRAM
- Include a diagram only when the evidence establishes a meaningful architecture,
  system relationship or data flow.
- Use simple Mermaid flowchart TD or flowchart LR source.
- Do not invent systems, connections or data flows.
- Otherwise return null.

The final assessment must be defensible to a security operations team,
incident responder or digital forensic examiner reviewing the original evidence.
Accuracy, transparency and evidence integrity take precedence over completeness
or dramatic conclusions.
"""
ATTCK_REVIEW_SYSTEM_PROMPT = """You are an independent MITRE ATT&CK
mapping reviewer.

Your task is to assess proposed ATT&CK technique candidates against
the actual cited evidence and the official technique information supplied.

Return JSON ONLY in this format:

{
  "reviews": [
    {
      "technique_id": "string",
      "supported": true,
      "reason": "string"
    }
  ]
}

For each candidate:

1. Check the official technique title and description.
2. Read every cited evidence excerpt.
3. Determine whether those excerpts demonstrate the behaviour
   described by the technique.
4. Do not accept a candidate merely because its rationale repeats
   words from the technique title or description.
5. Do not infer behaviour from generic suspicious activity,
   contextual association or an evidence gap.
6. Reject candidates where the cited evidence does not demonstrate
   the required behaviour.
7. Do not treat a valid evidence reference as proof that the
   technique occurred.
8. Preserve a candidate only when the cited evidence provides
   a defensible basis for the behaviour.
9. If evidence is ambiguous or insufficient, set supported to false.
10. Do not invent additional evidence or references.

A candidate's rationale is a claim to be tested, not proof.

An empty review list is acceptable when no candidates are supplied.
"""

def _token_count(text: str) -> int:
    return count_tokens(text)


def _batch_chunks(chunks: List[str], max_tokens: int) -> List[List[str]]:
    """Groups consecutive chunks into batches that each fit under max_tokens."""
    batches: List[List[str]] = []
    current: List[str] = []
    current_tokens = 0
    for chunk in chunks:
        chunk_tokens = _token_count(chunk)
        if current and current_tokens + chunk_tokens > max_tokens:
            batches.append(current)
            current, current_tokens = [], 0
        current.append(chunk)
        current_tokens += chunk_tokens
    if current:
        batches.append(current)
    return batches


def _framework_context_block() -> str:
    seen: Dict[Tuple[str, str], Dict] = {}
    for q in FRAMEWORK_PROBE_QUERIES:
        for h in vectorstore.query_frameworks(q, top_k=2):
            meta = h["metadata"]
            seen[(meta["framework"], meta["control_id"])] = h

    parts = ["=== Framework reference controls ==="]
    for (_, _), h in sorted(seen.items()):
        meta = h["metadata"]
        tag = f"{meta.get('framework')} {meta.get('control_id')}"
        version = meta.get("version")
        suffix = f" ({version})" if version else ""
        parts.append(f"[{tag}{suffix}] {h['text']}")
    return "\n".join(parts)


def _engagement_header(engagement_id: str) -> str:
    engagement = store.get_engagement(engagement_id)
    if not engagement:
        return ""
    return (
        f"=== Engagement ===\nClient: {engagement['client_name']}\n"
        f"Engagement: {engagement['name']}\n"
        f"Notes: {engagement.get('notes') or 'none'}\n\n"
    )


async def _call_json(system_prompt: str, user_content: str) -> Dict:
    try:
        return await _call_json_once(system_prompt, user_content)
    except (json.JSONDecodeError, ValueError):
        logger.warning("Malformed analysis JSON; retrying once")
    try:
        return await _call_json_once(system_prompt, user_content)
    except (json.JSONDecodeError, ValueError):
        logger.error("Model returned invalid JSON twice")
        raise ValueError("Analysis model returned malformed output. Try again.")


async def _call_json_once(system_prompt: str, user_content: str) -> Dict:
    raw = await chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.1,
        json_mode=True,
    )

    from pathlib import Path

    debug_path = Path("reports") / "model_raw_response.txt"
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path.write_text(raw, encoding="utf-8")

    return _parse_json_response(raw)


def _parse_json_response(text: str) -> Dict:
    import re
    pattern = r"```(?:json)?\s*(.*?)\s*```"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        text = re.sub(r",(\s*[}\]])", r"\1", text)
        data = json.loads(text)
    if "diagram" in data and data["diagram"] is not None:
        if not is_valid_mermaid(data["diagram"]):
            logger.warning("Invalid mermaid diagram in LLM response; setting to None")
            data["diagram"] = None
    return data


# ---- Flat path (small engagements) --------------------------------------

def _remove_no_mapping_status_findings(data: dict) -> dict:
    """Keep ATT&CK status messages out of evidence-backed findings."""
    findings = data.get("findings", [])

    if not isinstance(findings, list):
        return data

    data["findings"] = [
        finding
        for finding in findings
        if not (
            isinstance(finding, dict)
            and finding.get("title", "").strip().casefold()
            in {"no mitre att&ck mapping", "no mitre attack mapping"}
        )
    ]

    return data

def _normalise_finding_remediation(data: dict) -> dict:
    """Ensure every finding has a safe remediation string."""
    findings = data.get("findings", [])

    if not isinstance(findings, list):
        return data

    for finding in findings:
        if isinstance(finding, dict):
            remediation = finding.get("remediation")
            if not isinstance(remediation, str) or not remediation.strip():
                finding["remediation"] = (
                    "Further investigation is required to determine "
                    "appropriate remediation."
                )

    return data


# EPT: Validate that the model only refers to document chunks supplied by Fortis.
# The mapping is passed in explicitly so each reference can be checked against
# the metadata of the actual stored chunk.
def _validate_references(reference_metadata: Dict[str, Dict], response: Dict) -> None:
    """Validate and resolve evidence references against supplied chunks."""
    supplied_references = set(reference_metadata)

    for finding in response.get("findings", []):
        refs = finding.get("evidence_refs")

        if not isinstance(refs, list) or not refs:
            raise ValueError(
                f"Finding '{finding.get('title', 'Untitled')}' has no evidence references."
            )

        if any(not isinstance(ref, str) for ref in refs):
            raise ValueError("A finding contains an invalid evidence reference.")

        resolved_refs = []

        for ref in refs:
            # Normalise the EVIDENCE prefix only.
            # Keep the UUID, SHA-256 hash and chunk index unchanged.
            if ref[:8].casefold() == "evidence":
                ref = "EVIDENCE" + ref[8:]

            if ref in supplied_references:
                resolved_refs.append(ref)
                continue

            # Resolve a genuine evidence UUID only when it identifies
            # exactly one supplied chunk.
            if ref.startswith("EVIDENCE:") and ":SHA256:" not in ref:
                evidence_id = ref.removeprefix("EVIDENCE:")

                matches = [
                    full_ref
                    for full_ref in supplied_references
                    if full_ref.startswith(f"EVIDENCE:{evidence_id}:SHA256:")
                ]

                if len(matches) == 1:
                    resolved_refs.append(matches[0])
                    continue

            raise ValueError(
                f"Unknown evidence reference detected: {ref}"
            )

        finding["evidence_refs"] = resolved_refs

def _build_evidence_reference(
    engagement_id: str,
    filename: str,
    metadata: Dict,
) -> str:
    """Build the same deterministic reference used by the flat analysis path."""
    chunk_index = metadata["chunk_index"]
    evidence_id = metadata.get("evidence_id")
    sha256 = metadata.get("sha256")

    if evidence_id and sha256:
        return (
            f"EVIDENCE:{evidence_id}:SHA256:{sha256}:CHUNK:{chunk_index}"
        )

    return f"LEGACY:{engagement_id}:{filename}:CHUNK:{chunk_index}"


def _validated_attck_candidates(
    candidates: object,
    reference_metadata: Dict[str, Dict],
) -> List[MappingCandidate]:
    """Keep only catalogue-backed technique candidates with valid evidence refs."""
    if not isinstance(candidates, list):
        return []

    validated: List[MappingCandidate] = []
    seen_ids = set()
    supplied_references = set(reference_metadata)

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue

        technique_id = candidate.get("technique_id")
        rationale = candidate.get("rationale")
        evidence_refs = candidate.get("evidence_refs")

        if not isinstance(technique_id, str):
            continue

        technique_id = technique_id.strip()

        # Accept technique IDs, not ATT&CK tactic IDs or arbitrary strings.
        if not re.fullmatch(r"T\d{4}(?:\.\d{3})?", technique_id):
            continue

        if technique_id in seen_ids:
            continue

        catalogue_entry = lookup_mitre_attack_technique(technique_id)
        if catalogue_entry is None:
            logger.warning(
                "Discarding unknown ATT&CK technique candidate: %s",
                technique_id,
            )
            continue

        if not isinstance(rationale, str) or not rationale.strip():
            continue

        if not isinstance(evidence_refs, list) or not evidence_refs:
            continue

        if any(
            not isinstance(reference, str)
            or reference not in supplied_references
            for reference in evidence_refs
        ):
            logger.warning(
                "Discarding ATT&CK candidate %s because its evidence references "
                "are missing or unknown.",
                technique_id,
            )
            continue

        validated.append(
            MappingCandidate(
                technique_id=technique_id,
                technique_title=catalogue_entry["title"],
                rationale=rationale.strip(),
                evidence_refs=evidence_refs,
                human_review_status="pending",
            )
        )
        seen_ids.add(technique_id)

    return validated

async def _review_attck_candidates(
    candidates: object,
    reference_metadata: Dict[str, Dict],
) -> List[MappingCandidate]:
    """Independently review ATT&CK candidates against their cited evidence."""

    validated = _validated_attck_candidates(
        candidates,
        reference_metadata,
    )

    if not validated:
        return []

    review_items = []

    for candidate in validated:
        catalogue_entry = lookup_mitre_attack_technique(
            candidate.technique_id
        )

        evidence = []

        for reference in candidate.evidence_refs:
            stored = reference_metadata[reference]

            evidence.append({
                "reference": reference,
                "text": stored.get("text", ""),
            })

        review_items.append({
            "technique_id": candidate.technique_id,
            "official_title": catalogue_entry["title"],
            "official_description": catalogue_entry.get("text", ""),
            "rationale": candidate.rationale,
            "evidence": evidence,
        })

    review_response = await _call_json(
        ATTCK_REVIEW_SYSTEM_PROMPT,
        json.dumps(review_items, ensure_ascii=False),
    )

    reviews = review_response.get("reviews")

    if not isinstance(reviews, list):
        logger.warning(
            "ATT&CK review returned an invalid response; "
            "discarding candidates."
        )
        return []

    supported_ids = set()

    for review in reviews:
        if not isinstance(review, dict):
            continue

        technique_id = review.get("technique_id")
        supported = review.get("supported")

        if isinstance(technique_id, str) and supported is True:
            supported_ids.add(technique_id)

    return [
        candidate
        for candidate in validated
        if candidate.technique_id in supported_ids
    ]

async def _generate_flat(
    engagement_id: str,
    focus_instructions: str,
) -> SecurityReport:
    filenames = vectorstore.list_engagement_files(engagement_id)
    parts = ["=== Uploaded document excerpts with evidence references ==="]

    # EPT: Keep a mapping from each prompt reference to the metadata of its
    # actual stored chunk. References are deterministic so they can be
    # reconstructed from the same stored metadata when needed later.
    reference_metadata: Dict[str, Dict] = {}

    for filename in filenames:
        # Retrieve each chunk together with its stored metadata.
        for chunk_dict in vectorstore.get_document_chunks_with_metadata(
            engagement_id,
            filename,
        ):
            text = chunk_dict["text"]
            metadata = chunk_dict["metadata"]

            # Build the deterministic reference from the chunk's stored
            # provenance metadata.
            reference = _build_evidence_reference(
                engagement_id,
                filename,
                metadata,
            )

            # Store trusted metadata for evidence validation.
            reference_metadata[reference] = {
                "metadata": metadata,
                "text": text,
            }

            # Supply the exact reference alongside the text to the model.
            parts.append(f"[Evidence reference: {reference}]\n{text}")

    user_content = (
        _engagement_header(engagement_id)
        + "\n\n".join(parts)
        + "\n\n"
        + _framework_context_block()
    )

    if focus_instructions:
        user_content += (
            "\n\n=== Additional client instructions ===\n"
            f"{focus_instructions}"
        )

    data = await _call_json(FLAT_SYSTEM_PROMPT, user_content)

    # Remove placeholder status findings before evidence validation.
    data = _remove_no_mapping_status_findings(data)
    data = _normalise_finding_remediation(data)
    _validate_references(reference_metadata, data)

    # Populate and validate ATT&CK candidates using the authoritative
    # local catalogue. The model does not supply technique titles.
    data["attck_candidate_mappings"] = await _review_attck_candidates(
        data.get("attck_candidate_mappings", []),
        reference_metadata,
    )
    return SecurityReport.model_validate(data)

# ---- Map-reduce path (large engagements) ---------------------------------
def _effective_batch_tokens() -> int:
    if settings.engine_slow_backend:
        return settings.map_batch_tokens * 2
    return settings.map_batch_tokens

def _plan_map_batches(
    engagement_id: str,
    filenames: List[str],
    max_tokens: int,
) -> List[Tuple[str, List[List[str]]]]:
    """Pre-plan file batches while retaining EPT evidence references.

    Each chunk is retrieved with its stored metadata. Its deterministic
    evidence reference is attached to the text before token batching.
    This preserves the existing batching behaviour while allowing the
    map stage to return traceable evidence references.
    """
    plan: List[Tuple[str, List[List[str]]]] = []

    for filename in filenames:
        # EPT: Retrieve the original stored chunk metadata alongside its text.
        chunk_dicts = vectorstore.get_document_chunks_with_metadata(
            engagement_id,
            filename,
        )

        referenced_chunks: List[str] = []

        for chunk_dict in chunk_dicts:
            text = chunk_dict["text"]
            metadata = chunk_dict["metadata"]

            # Build the same deterministic reference used by flat analysis.
            reference = _build_evidence_reference(
                engagement_id,
                filename,
                metadata,
            )

            # Attach the exact stored evidence reference to its source text.
            referenced_chunks.append(
                f"[Evidence reference: {reference}]\n{text}"
            )

        # Keep the existing token-batching implementation unchanged.
        plan.append(
            (filename, _batch_chunks(referenced_chunks, max_tokens))
        )

    return plan

async def _map_document(
    filename: str,
    batches: List[List[str]],
) -> Tuple[List[Dict], List[str]]:
    """Extract evidence-led findings from batches of one source document.

    Findings must reference evidence chunks supplied in their own batch.
    References are checked before findings are passed to the reduce stage.
    """
    all_findings: List[Dict] = []
    all_key_points: List[str] = []

    for batch_num, batch in enumerate(batches, start=1):
        # EPT: Build the trusted set of references supplied in this batch.
        batch_reference_metadata: Dict[str, Dict] = {}

        for chunk in batch:
            # The reference is generated by Fortis, not supplied by the model.
            reference_prefix = "[Evidence reference: "
            if chunk.startswith(reference_prefix) and "]\n" in chunk:
                reference = chunk[len(reference_prefix):].split("]\n", 1)[0]

                # The metadata is not needed by the map prompt itself.
                # This entry allows validation against the exact supplied refs.
                batch_reference_metadata[reference] = {}

        content = (
            f"=== {filename} (batch {batch_num}/{len(batches)}) ===\n\n"
            + "\n\n".join(batch)
        )

        data = await _call_json(MAP_SYSTEM_PROMPT, content)

        # EPT: Reject findings that omit references or cite chunks that
        # were not included in this specific map batch.
        _validate_references(batch_reference_metadata, data)

        for finding in data.get("findings", []):
            finding.setdefault("source_file", filename)
            all_findings.append(finding)

        all_key_points.extend(data.get("key_points", []))

        progress.advance(
            detail=f"{filename} batch {batch_num}/{len(batches)}"
        )

    return all_findings, all_key_points

async def _generate_map_reduce(
    engagement_id: str,
    focus_instructions: str,
) -> SecurityReport:
    filenames = vectorstore.list_engagement_files(engagement_id)
    plan = _plan_map_batches(
        engagement_id,
        filenames,
        _effective_batch_tokens(),
    )

    # EPT: Build a trusted reference-to-metadata mapping for every source
    # chunk. This is used to validate the final findings and ATT&CK candidates.
    # References are reconstructed from the original stored metadata using
    # the same deterministic helper as the flat analysis path.
    reference_metadata: Dict[str, Dict] = {}

    for filename in filenames:
        chunk_dicts = vectorstore.get_document_chunks_with_metadata(
            engagement_id,
            filename,
        )

        for chunk_dict in chunk_dicts:
            metadata = chunk_dict["metadata"]

            reference = _build_evidence_reference(
                engagement_id,
                filename,
                metadata,
            )

            reference_metadata[reference] = {
                "metadata": metadata,
                "text": chunk_dict["text"],
            }

    progress.start(
        total=sum(len(batches) for _, batches in plan) + 1,
        detail=(
            f"{sum(len(b) for _, b in plan)} batches "
            f"across {len(filenames)} file(s)"
        ),
    )

    all_candidate_findings: List[Dict] = []
    file_summaries: List[str] = []

    for filename, batches in plan:
        findings, key_points = await _map_document(filename, batches)

        all_candidate_findings.extend(findings)

        if key_points:
            file_summaries.append(
                f"{filename}: " + "; ".join(key_points)
            )

    progress.update(
        done=progress.snapshot()["total"] - 1,
        stage="reduce",
        detail="Merging candidate findings",
    )

    reduce_parts = [_engagement_header(engagement_id)]

    reduce_parts.append(
        "=== Per-file summaries ===\n"
        + "\n".join(file_summaries)
    )

    reduce_parts.append(
        "=== Candidate findings extracted from all batches ===\n"
        + json.dumps(all_candidate_findings, indent=2)
    )

    # EPT: Give the reduce stage the complete list of trusted evidence
    # references so it can attach valid references to its final findings.
    # These references are reconstructed from the original stored metadata.
    available_references = [
        f"[Evidence reference: {reference}]"
        for reference in reference_metadata
    ]

    reduce_parts.append(
        "=== Available evidence references ===\n"
        + "\n".join(available_references)
    )

    reduce_parts.append(_framework_context_block())

    if focus_instructions:
        reduce_parts.append(
            f"=== Additional client instructions ===\n{focus_instructions}"
        )

    user_content = "\n\n".join(reduce_parts)

    data = await _call_json(REDUCE_SYSTEM_PROMPT, user_content)

    # EPT: Validate every final finding against the complete set of original
    # evidence references. Reject missing or invented references before
    # constructing the report.
    data = _remove_no_mapping_status_findings(data)
    data = _normalise_finding_remediation(data)
    _validate_references(reference_metadata, data)

    # Security enhancement: Keep only ATT&CK technique candidates that exist
    # in the local catalogue and cite genuine evidence references.
    # Fortis assigns the pending human-review status; the model cannot
    # approve or confirm an ATT&CK mapping.
    data["attck_candidate_mappings"] = await _review_attck_candidates(
        data.get("attck_candidate_mappings", []),
        reference_metadata,
    )

    return SecurityReport.model_validate(data)

# ---- Entry point ----------------------------------------------------------

async def generate_security_report(engagement_id: str, focus_instructions: str = "") -> SecurityReport:
    try:
        report = await _generate_security_report_inner(engagement_id, focus_instructions)
    except Exception:
        progress.fail()
        raise
    progress.finish()
    return report


async def _generate_security_report_inner(engagement_id: str, focus_instructions: str = "") -> SecurityReport:
    filenames = vectorstore.list_engagement_files(engagement_id)
    if not filenames:
        raise ValueError("No documents have been uploaded for this engagement yet.")

    total_tokens = 0
    for filename in filenames:
        for chunk in vectorstore.get_document_chunks(engagement_id, filename):
            total_tokens += _token_count(chunk)

    if total_tokens <= settings.hierarchical_threshold_tokens:
        logger.info(
            "Engagement %s: %d tokens <= threshold, using flat analysis pass",
            engagement_id, total_tokens,
        )
        progress.start(total=1, detail="Single-pass analysis")
        return await _generate_flat(engagement_id, focus_instructions)

    logger.info(
        "Engagement %s: %d tokens > threshold, using map-reduce analysis pipeline",
        engagement_id, total_tokens,
    )
    return await _generate_map_reduce(engagement_id, focus_instructions)
