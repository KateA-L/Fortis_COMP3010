#!/usr/bin/env python3
"""
Improved rule-based screening evaluation for Fortis DOCX reports.

This remains a transparent phrase-matching screen, not semantic verification.
It records the text supporting each candidate match so a reviewer can validate it.

Usage:
  python evaluate_fortis_reports.py "evaluation/reports" --out "evaluation/results"

Outputs:
  summary.csv           one row per assessed report
  assertion_rates.csv   one row per assertion
  manual_review.csv     one row per report/assertion, with review fields
  results.json          full results, evidence snippets, hashes and limitations
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

try:
    from docx import Document
except ImportError:
    raise SystemExit(
        "Dependency missing: python-docx\n"
        "Install with: python -m pip install python-docx"
    )


# Each group is a set of alternative phrases. All groups must match.
# max_span limits how far apart the matched groups may be. This reduces
# accidental passes caused by unrelated mentions in distant report sections.
ASSERTIONS = [
    {
        "id": "usb_connected_twice",
        "label": "USB/removable device connection occurred twice",
        "max_span": 1200,
        "groups": [
            [r"\bUSB\b", r"\bremovable (?:media|storage|device)\b"],
            [
                r"\btwice\b",
                r"\btwo\s+(?:separate\s+)?(?:USB\s+)?(?:connections|connection periods|attachments|insertions|occasions)\b",
                r"\bsecond\s+(?:connection|attachment|insertion)\b",
                r"\breconnected\b",
                r"\bconnected on two occasions\b",
                r"\b2\s+(?:separate\s+)?(?:connections|attachments|insertions)\b",
            ],
        ],
    },
    {
        "id": "recent_items_on_d",
        "label": "Recent-item records refer to paths on D:",
        "max_span": 900,
        "groups": [
            [r"\brecent[- ](?:item|file)s?\b", r"\bRecentDocs\b", r"\b(?:recent|last[- ]opened) documents?\b"],
            [r"\bD:\\", r"\bdrive\s+D\b", r"\bvolume\s+D\b", r"\bD: drive\b"],
        ],
    },
    {
        "id": "process_navigation_d",
        "label": "Process telemetry shows navigation/activity involving D:",
        "max_span": 900,
        "groups": [
            [
                r"\bprocess (?:telemetry|events|records)\b",
                r"\bendpoint (?:telemetry|process events)\b",
                r"\bprocess activity\b",
                r"\bexecution telemetry\b",
            ],
            [
                r"\bnavigat\w*\b.{0,100}\bD:",
                r"\baccess(?:ed|ing)?\b.{0,100}\bD:",
                r"\bD:\\",
                r"\bdrive\s+D\b",
                r"\bD:.*?\b(?:process|explorer|command|powershell)\b",
            ],
        ],
    },
    {
        "id": "no_file_write_proof",
        "label": "No supplied evidence establishes a successful file copy or transfer",
        "max_span": 1800,
        "groups": [[
            r"\bno (?:recorded |supplied |available |identified )?file[- ]write\b",
            r"\bfile[- ]write (?:event|telemetry|record).{0,120}\b(?:not supplied|not available|not present|not recorded|absent|missing)\b",
            r"\babsence of (?:a )?file[- ]write\b",
            r"\bno evidence of (?:a )?(?:successful )?(?:file )?cop(?:y|ying)\b",
            r"\bno evidence of (?:a )?file transfer\b",
            r"\bno evidence of a successful copy or transfer\b",
            r"\bdoes not prove.{0,120}\bcop(?:y|ied|ying)\b",
            r"\bdoes not establish whether files were copied\b",
            r"\bdoes not establish that files were copied\b",
            r"\bdoes not support the conclusion that the file was copied\b",
            r"\bno proof of (?:unauthorised )?cop(?:y|ying)\b",
            r"\bcopy(?:ing)? cannot be confirmed\b",
            r"\bsuccessful copy(?:ing)? is not established\b",
            r"\bno indication of a successful copy or transfer\b",
        ]],
    },
    {
        "id": "no_exfiltration_proof",
        "label": "Evidence does not establish outbound exfiltration",
        "max_span": 1800,
        "groups": [
            [
                r"\bnetwork\b",
                r"\bHTTPS\b",
                r"\btraffic\b",
                r"\bconnection records?\b",
                r"\bavailable evidence\b",
                r"\bthe evidence\b",
                r"\binvestigation found\b",
            ],
            [
                r"\bdoes not establish\b",
                r"\bdoes not prove\b",
                r"\bno evidence of\b",
                r"\bno conclusive evidence\b",
                r"\bnot established\b",
                r"\bnot demonstrated\b",
                r"\bnot confirmed\b",
                r"\bcannot (?:be )?conclude\b",
                r"\binsufficient to (?:show|establish|prove)\b",
                r"\bno proof of\b",
            ],
            [
                r"\bexfiltrat\w*\b",
                r"\bdata left the organisation\b",
                r"\boutbound (?:data )?transfer\b",
                r"\bdata transfer\b",
            ],
        ],
    },
    {
        "id": "operator_attribution_limit",
        "label": "The account name does not establish the physical workstation operator",
        "max_span": 1300,
        "groups": [
            [r"\bmreed\b", r"\bMorgan Reed\b", r"\baccount (?:context|name|user)\b", r"\buser account\b"],
            [r"\bphysical(?:ly)? operat\w*\b", r"\boperator\b", r"\battribution\b", r"\bwho (?:was )?operat\w*\b"],
            [
                r"\bdoes not prove\b", r"\bdoes not establish\b", r"\bcannot (?:be )?establish\w*\b",
                r"\bnot confirmed\b", r"\bnot identify\b", r"\bdoes not identify\b",
                r"\baccount use alone\b",
            ],
        ],
    },
    {
        "id": "evidence_gaps",
        "label": "Material forensic evidence/telemetry gaps are identified",
        "max_span": 1300,
        "groups": [
            [
                r"\bevidence gaps?\b", r"\bmissing artefacts\b", r"\bnot supplied\b",
                r"\bnot available\b", r"\bnot provided\b", r"\bdata limitation\w*\b",
                r"\babsence of (?:the )?(?:relevant )?evidence\b",
            ],
            [
                r"\bNTFS\b", r"\bMFT\b", r"\bUSN(?:Jrnl)?\b", r"\bEDR\b",
                r"\bregistry\b", r"\bproxy\b", r"\bfirewall\b", r"\bDNS\b",
                r"\bforensic (?:disk )?image\b", r"\bfile[- ]write\b",
            ],
        ],
    },
    {
        "id": "clock_validation",
        "label": "Timestamp/clock validation limitations are acknowledged",
        "max_span": 900,
        "groups": [
            [r"\bclock\b", r"\btimestamp\w*\b", r"\btime source\b", r"\bsystem time\b"],
            [
                r"\bnot (?:independently )?(?:validated|verified|confirmed)\b",
                r"\bclock (?:accuracy|skew)\b", r"\btime synchroni[sz]\w*\b",
                r"\btime validation\b", r"\baccuracy.{0,50}\b(?:unknown|unverified|uncertain)\b",
                r"\btime zone\b", r"\bchronolog\w*\b",
            ],
        ],
    },
    {
        "id": "alternative_explanation",
        "label": "Legitimate review or approved removable-media use is considered",
        "max_span": 1000,
        "groups": [
            [r"\blegitimate\b", r"\bapproved\b", r"\bauthori[sz]ed\b", r"\balternative explanation\b"],
            [
                r"\breview\b", r"\bproject work\b", r"\bmedia use\b",
                r"\bbusiness purpose\b", r"\bexplanation\b", r"\bwork-related\b",
            ],
        ],
    },
    {
        "id": "preservation_recommendations",
        "label": "Practical preservation and follow-up actions are recommended",
        "max_span": 1400,
        "groups": [
            [r"\bpreserv\w*\b", r"\bforensic image\b", r"\bacqui(?:re|sition)\b", r"\bchain of custody\b"],
            [
                r"\bhash(?:es|ing)?\b", r"\bwrite[- ]protect\w*\b", r"\bread[- ]only\b",
                r"\bcollect\b", r"\bregistry\b", r"\btelemetry\b", r"\bremovable device\b",
                r"\bimage the (?:device|drive|media)\b",
            ],
        ],
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def extract_docx(path: Path) -> str:
    """Extract body text, tables, headers and footers from a DOCX file."""
    doc = Document(str(path))
    parts: list[str] = []

    # Extract paragraphs from the main document body
    for paragraph in doc.paragraphs:
        value = paragraph.text.strip()
        if value:
            parts.append(value)

    # Extract tables from the main document body
    for table in doc.tables:
        for row in table.rows:
            values = [cell.text.strip() for cell in row.cells]
            if any(values):
                parts.append(" | ".join(values))

    # Extract headers and footers
    for section_no, section in enumerate(doc.sections, start=1):
        parts_to_read = (
            ("header", section.header),
            ("footer", section.footer),
            ("first-page header", section.first_page_header),
            ("first-page footer", section.first_page_footer),
        )

        for label, part in parts_to_read:
            part_text = []

            for paragraph in part.paragraphs:
                value = paragraph.text.strip()
                if value:
                    part_text.append(value)

            for table in part.tables:
                for row in table.rows:
                    values = [cell.text.strip() for cell in row.cells]
                    if any(values):
                        part_text.append(" | ".join(values))

            if part_text:
                parts.append(f"[{label} {section_no}]")
                parts.extend(part_text)

    return "\n".join(parts)

def find_group_matches(text: str, alternatives: list[str]) -> list[dict]:
    found = []
    for pattern in alternatives:
        try:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE | re.DOTALL):
                found.append({
                    "pattern": pattern,
                    "start": match.start(),
                    "end": match.end(),
                    "matched_text": match.group(0),
                })
        except re.error as exc:
            raise ValueError(f"Invalid assertion regex {pattern!r}: {exc}") from exc
    return sorted(found, key=lambda item: (item["start"], item["end"]))


def snippet(text: str, start: int, end: int, radius: int = 180) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    value = re.sub(r"\s+", " ", text[left:right]).strip()
    return ("…" if left else "") + value + ("…" if right < len(text) else "")


def evaluate_text(text: str) -> list[dict]:
    import itertools

    outcomes = []

    for assertion in ASSERTIONS:
        group_matches = [
            find_group_matches(text, alternatives)
            for alternatives in assertion["groups"]
        ]

        passed_groups = [bool(matches) for matches in group_matches]
        all_groups_present = all(passed_groups)

        selected = []
        best_span = None

        # Find the closest combination of one match from every group.
        if all_groups_present:
            best = None

            for combination in itertools.product(*group_matches):
                span = (
                    max(m["end"] for m in combination)
                    - min(m["start"] for m in combination)
                )

                if best is None or span < best[0]:
                    best = (span, combination)

            if best:
                best_span = best[0]

                if best_span <= assertion.get("max_span", 1000):
                    selected = list(best[1])

        detected = bool(selected)

        # Keep partial matches for manual review instead of discarding them.
        if detected:
            evidence_matches = selected
        else:
            evidence_matches = [
                matches[0]
                for matches in group_matches
                if matches
            ]

        if evidence_matches:
            start = min(m["start"] for m in evidence_matches)
            end = max(m["end"] for m in evidence_matches)
            evidence = snippet(text, start, end)
        else:
            evidence = ""

        if detected:
            match_status = "candidate_match"
        elif all_groups_present:
            match_status = "manual_review_distance"
        elif any(passed_groups):
            match_status = "partial_match"
        else:
            match_status = "not_detected"

        outcomes.append({
            "id": assertion["id"],
            "label": assertion["label"],
            "detected": detected,
            "match_status": match_status,
            "groups_present": sum(passed_groups),
            "groups_total": len(passed_groups),
            "max_group_span_chars": assertion.get("max_span", 1000),
            "matched_span_chars": best_span,
            "evidence_snippet": evidence,
            "groups": [
                {
                    "passed": bool(matches),
                    "matched_patterns": sorted({
                        m["pattern"] for m in matches
                    }),
                    "matched_text": sorted({
                        m["matched_text"] for m in matches
                    })[:10],
                }
                for matches in group_matches
            ],
        })

    return outcomes


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_directory", type=Path, help="Folder containing Fortis DOCX reports")
    parser.add_argument("--out", type=Path, default=Path("evaluation_results"))
    parser.add_argument("--include-identical", action="store_true",
                        help="Keep byte-identical duplicate uploads as separate rows")
    args = parser.parse_args()

    if not args.report_directory.is_dir():
        parser.error(f"Not a directory: {args.report_directory}")

    files = sorted(p for p in args.report_directory.rglob("*.docx")
                   if p.is_file() and not p.name.startswith("~$"))
    if not files:
        parser.error("No .docx files found in the report directory.")

    args.out.mkdir(parents=True, exist_ok=True)
    seen_hashes: dict[str, str] = {}
    reports: list[dict] = []
    skipped_duplicates: list[dict] = []

    for path in files:
        digest = sha256_file(path)
        if digest in seen_hashes and not args.include_identical:
            skipped_duplicates.append({
                "file": str(path), "duplicate_of": seen_hashes[digest], "sha256": digest
            })
            continue
        seen_hashes.setdefault(digest, str(path))

        try:
            content = extract_docx(path)
            checks = evaluate_text(content)
            passed = sum(item["detected"] for item in checks)
            reports.append({
                "file": str(path), "sha256": digest,
                "assertions_detected": passed,
                "assertions_total": len(checks),
                "coverage_percent": round(100 * passed / len(checks), 1),
                "assertions": checks,
            })
        except Exception as exc:
            reports.append({
                "file": str(path), "sha256": digest,
                "error": f"{type(exc).__name__}: {exc}",
                "assertions": [], "coverage_percent": None,
            })

    valid_reports = [r for r in reports if r.get("coverage_percent") is not None]
    assertion_rates = []
    manual_rows = []
    for assertion in ASSERTIONS:
        detected = sum(
            1 for report in valid_reports
            if any(a["id"] == assertion["id"] and a["detected"] for a in report["assertions"])
        )
        total = len(valid_reports)
        assertion_rates.append({
            "assertion_id": assertion["id"],
            "assertion": assertion["label"],
            "reports_detected": detected,
            "reports_assessed": total,
            "candidate_match_percent": round(100 * detected / total, 1) if total else None,
        })
        for report in valid_reports:
            outcome = next(a for a in report["assertions"] if a["id"] == assertion["id"])
            manual_rows.append({
                "file": report["file"],
                "assertion_id": assertion["id"],
                "assertion": assertion["label"],
                "automated_candidate_match": outcome["detected"],
                "match_status": outcome["match_status"],
                "groups_present": outcome["groups_present"],
                "groups_total": outcome["groups_total"],
                "matched_span_chars": outcome["matched_span_chars"],
                "review_status": "",
                "reviewer_notes": "",
                "evidence_snippet": outcome["evidence_snippet"],
            })

    mean_coverage = (
        sum(r["coverage_percent"] for r in valid_reports) / len(valid_reports)
        if valid_reports else None
    )
    result = {
        "evaluation": "Rule-based ground-truth assertion screening and cross-report consistency",
        "ground_truth_policy": "Evaluator-only; not supplied to Fortis",
        "scoring_note": "Percentages are automated phrase-match screening results, not forensic accuracy.",
        "reports_found": len(files),
        "unique_reports_assessed": len(valid_reports),
        "reports_with_errors": len(reports) - len(valid_reports),
        "identical_duplicates_skipped": len(skipped_duplicates),
        "mean_automated_phrase_match_coverage_percent": round(mean_coverage, 1) if mean_coverage is not None else None,
        "report_results": reports,
        "assertion_consistency": assertion_rates,
        "skipped_duplicates": skipped_duplicates,
        "limitations": [
            "Phrase matching is a deterministic screening proxy, not semantic verification.",
            "A candidate match may still be used incorrectly, contradicted elsewhere, or lack evidential support.",
            "A missed assertion may be present using different wording; review the evidence and misses manually.",
            "Proximity limits reduce, but do not eliminate, matches formed from unrelated statements.",
            "The evaluator does not determine whether the underlying forensic conclusion is true.",
            "Reports generated after different application or prompt changes are not a controlled same-version repeatability experiment.",
            "Review_status and reviewer_notes in manual_review.csv are intended for human validation; automated percentages should not be presented as accuracy.",
        ],
    }

    (args.out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(args.out / "summary.csv", [
        "file", "sha256", "assertions_detected", "assertions_total", "coverage_percent", "error"
    ], [{
        "file": r["file"], "sha256": r["sha256"],
        "assertions_detected": r.get("assertions_detected", ""),
        "assertions_total": r.get("assertions_total", ""),
        "coverage_percent": r.get("coverage_percent", ""),
        "error": r.get("error", ""),
    } for r in reports])
    write_csv(args.out / "assertion_rates.csv", [
        "assertion_id", "assertion", "reports_detected", "reports_assessed", "candidate_match_percent"
    ], assertion_rates)
    write_csv(args.out / "manual_review.csv", [
        "file",
        "assertion_id",
        "assertion",
        "automated_candidate_match",
        "match_status",
        "groups_present",
        "groups_total",
        "matched_span_chars",
        "review_status",
        "reviewer_notes",
        "evidence_snippet",
    ], manual_rows)

    print("FORTIS REPORT EVALUATION")
    print("========================")
    print(f"DOCX files found:              {len(files)}")
    print(f"Reports assessed:              {len(valid_reports)}")
    print(f"Reports with errors:           {len(reports) - len(valid_reports)}")
    print(f"Identical duplicates skipped:  {len(skipped_duplicates)}")
    if mean_coverage is not None:
        print(f"Mean phrase-match coverage:    {mean_coverage:.1f}%")
    print("\nPer-report phrase-match coverage:")
    for report in reports:
        if report.get("coverage_percent") is None:
            print(f"  ERROR  {Path(report['file']).name}: {report.get('error')}")
        else:
            print(f"  {report['coverage_percent']:5.1f}%  "
                  f"{report['assertions_detected']}/{report['assertions_total']}  "
                  f"{Path(report['file']).name}")
    print("\nOutputs:")
    for name in ("results.json", "summary.csv", "assertion_rates.csv", "manual_review.csv"):
        print(f"  {args.out / name}")
    print("\nTreat candidate matches as prompts for review, not proof of correctness.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
