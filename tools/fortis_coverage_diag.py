#!/usr/bin/env python3
"""
Fortis evidence-coverage diagnostic.

Runs the existing report-generation pipeline once and records counts only.
It does not change prompts, settings, stored evidence, or report-generation code.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe tools\\fortis_coverage_diag.py YOUR_ENGAGEMENT_ID
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import analysis, vectorstore  # noqa: E402


def evidence_reference(engagement_id: str, filename: str, metadata: dict) -> str:
    """Mirror core.analysis._build_evidence_reference exactly."""
    chunk_index = metadata["chunk_index"]
    evidence_id = metadata.get("evidence_id")
    sha256 = metadata.get("sha256")
    if evidence_id and sha256:
        return f"EVIDENCE:{evidence_id}:SHA256:{sha256}:CHUNK:{chunk_index}"
    return f"LEGACY:{engagement_id}:{filename}:CHUNK:{chunk_index}"


async def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure evidence coverage through one Fortis report run."
    )
    parser.add_argument("engagement_id", help="Existing Fortis engagement ID")
    parser.add_argument(
        "--output",
        help="Optional JSON output path (default: reports/coverage_<engagement>.json)",
    )
    args = parser.parse_args()
    engagement_id = args.engagement_id

    # Keep console output focused on the diagnostic rather than verbose app logs.
    logging.basicConfig(level=logging.WARNING)

    filenames = vectorstore.list_engagement_files(engagement_id)
    if not filenames:
        print(f"No evidence files found for engagement: {engagement_id}", file=sys.stderr)
        return 2

    # Inventory once, before the report run. The same reference builder used by
    # analysis.py lets us map final references back to their source filenames.
    source_chunks: dict[str, dict[str, Any]] = {}
    file_chunk_counts: dict[str, int] = {}
    retrieval_errors: list[dict[str, str]] = []

    for filename in filenames:
        try:
            chunks = vectorstore.get_document_chunks_with_metadata(
                engagement_id, filename
            )
        except Exception as exc:
            retrieval_errors.append(
                {"filename": filename, "error": f"{type(exc).__name__}: {exc}"}
            )
            continue

        file_chunk_counts[filename] = len(chunks)
        for chunk in chunks:
            ref = evidence_reference(engagement_id, filename, chunk["metadata"])
            source_chunks[ref] = {
                "filename": filename,
                "chunk_index": chunk["metadata"].get("chunk_index"),
            }

    # Capture the real execution path and batch plan without changing it.
    original_plan = analysis._plan_map_batches
    original_call_json = analysis._call_json
    original_call_once = analysis._call_json_once

    metrics: dict[str, Any] = {
        "analysis_path": "not determined",
        "model_request_attempts": 0,
        "logical_model_requests": 0,
        "requests_by_stage": Counter(),
        "successful_requests_by_stage": Counter(),
        "failed_requests_by_stage": Counter(),
        "map_batches_planned": 0,
        "map_batches_completed": 0,
        "map_batches_failed": 0,
        "map_candidate_findings": 0,
        "map_candidate_findings_by_file": {},
        "reduce_input_candidate_findings": None,
        "flat_output_findings": None,
    }
    active_stage = {"name": "other"}

    def observed_plan(*call_args, **call_kwargs):
        plan = original_plan(*call_args, **call_kwargs)
        metrics["analysis_path"] = "map-reduce"
        metrics["map_batches_planned"] = sum(len(batches) for _, batches in plan)
        metrics["batch_plan"] = [
            {
                "filename": filename,
                "batch_count": len(batches),
                "chunks_per_batch": [len(batch) for batch in batches],
                "tokens_per_batch": [
                    sum(analysis._token_count(chunk) for chunk in batch)
                    for batch in batches
                ],
            }
            for filename, batches in plan
        ]
        return plan

    async def observed_call_json(system_prompt, user_content):
        if system_prompt is analysis.FLAT_SYSTEM_PROMPT:
            stage = "flat"
            metrics["analysis_path"] = "flat"
        elif system_prompt is analysis.MAP_SYSTEM_PROMPT:
            stage = "map"
        elif system_prompt is analysis.REDUCE_SYSTEM_PROMPT:
            stage = "reduce"
        elif system_prompt is analysis.ATTCK_REVIEW_SYSTEM_PROMPT:
            stage = "attck_review"
        else:
            stage = "other"

        active_stage["name"] = stage
        metrics["logical_model_requests"] += 1
        metrics["requests_by_stage"][stage] += 1

        # Count candidate findings supplied to the reduce stage. This is the
        # actual JSON payload produced by the map stage, not a second analysis.
        if stage == "reduce":
            marker = "=== Candidate findings extracted from all batches ===\n"
            start = user_content.find(marker)
            if start >= 0:
                start += len(marker)
                end_marker = "\n\n=== Available evidence references ==="
                end = user_content.find(end_marker, start)
                if end >= 0:
                    try:
                        payload = json.loads(user_content[start:end])
                        if isinstance(payload, list):
                            metrics["reduce_input_candidate_findings"] = len(payload)
                    except json.JSONDecodeError:
                        pass

        try:
            result = await original_call_json(system_prompt, user_content)
            metrics["successful_requests_by_stage"][stage] += 1

            if stage == "map" and isinstance(result, dict):
                findings = result.get("findings", [])
                if isinstance(findings, list):
                    metrics["map_candidate_findings"] += len(findings)
            elif stage == "flat" and isinstance(result, dict):
                findings = result.get("findings", [])
                if isinstance(findings, list):
                    metrics["flat_output_findings"] = len(findings)

            return result
        except Exception:
            metrics["failed_requests_by_stage"][stage] += 1
            raise
        finally:
            active_stage["name"] = "other"

    async def observed_call_once(*call_args, **call_kwargs):
        metrics["model_request_attempts"] += 1
        return await original_call_once(*call_args, **call_kwargs)

    # Patch only in memory for this process. Original project files are untouched.
    analysis._plan_map_batches = observed_plan
    analysis._call_json = observed_call_json
    analysis._call_json_once = observed_call_once

    report = None
    run_error = None
    try:
        report = await analysis.generate_security_report(engagement_id)
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
    finally:
        analysis._plan_map_batches = original_plan
        analysis._call_json = original_call_json
        analysis._call_json_once = original_call_once

    findings = []
    attck_candidates = []
    final_refs: set[str] = set()
    referenced_files: set[str] = set()
    refs_by_file: dict[str, set[str]] = {}

    if report is not None:
        findings = report.findings
        attck_candidates = report.attck_candidate_mappings or []
        for finding in findings:
            for ref in (finding.evidence_refs or []):
                final_refs.add(ref)
                source = source_chunks.get(ref)
                if source:
                    filename = source["filename"]
                    referenced_files.add(filename)
                    refs_by_file.setdefault(filename, set()).add(ref)

    all_files = set(filenames)
    uncovered_files = sorted(all_files - referenced_files)
    unknown_final_refs = sorted(ref for ref in final_refs if ref not in source_chunks)

    result = {
        "diagnostic": "Fortis evidence coverage",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "engagement_id": engagement_id,
        "status": "completed" if report is not None else "failed",
        "error": run_error,
        "evidence_inventory": {
            "registered_files": len(filenames),
            "retrieved_files": len(file_chunk_counts),
            "retrieval_failures": retrieval_errors,
            "total_chunks": sum(file_chunk_counts.values()),
            "chunks_by_file": file_chunk_counts,
        },
        "analysis": {
            "path": metrics["analysis_path"],
            "map_batches_planned": metrics["map_batches_planned"],
            "map_batches_completed": metrics["successful_requests_by_stage"]["map"],
            "map_batches_failed": metrics["failed_requests_by_stage"]["map"],
            "batch_plan": metrics.get("batch_plan", []),
            "logical_model_requests": metrics["logical_model_requests"],
            "model_request_attempts_including_retries": metrics["model_request_attempts"],
            "requests_by_stage": dict(metrics["requests_by_stage"]),
            "successful_requests_by_stage": dict(metrics["successful_requests_by_stage"]),
            "failed_requests_by_stage": dict(metrics["failed_requests_by_stage"]),
            "map_candidate_findings": metrics["map_candidate_findings"],
            "reduce_input_candidate_findings": metrics["reduce_input_candidate_findings"],
            "flat_model_output_findings": metrics["flat_output_findings"],
        },
        "final_report": {
            "generated": report is not None,
            "finding_count": len(findings),
            "attck_candidate_count": len(attck_candidates),
            "distinct_final_evidence_references": len(final_refs),
            "final_evidence_references": sorted(final_refs),
            "source_files_represented": sorted(referenced_files),
            "source_file_coverage_count": len(referenced_files),
            "source_file_coverage_percent": (
                round(100 * len(referenced_files) / len(filenames), 1)
                if filenames else 0.0
            ),
            "unreferenced_source_files": uncovered_files,
            "references_not_in_initial_inventory": unknown_final_refs,
            "references_by_source_file": {
                filename: sorted(refs)
                for filename, refs in sorted(refs_by_file.items())
            },
        },
        "interpretation_notes": [
            "A source file without a final finding reference is not automatically missed; it may provide context, corroboration or limitations.",
            "Map batch completion counts successful map-stage logical requests; a request may include one retry after malformed JSON.",
            "Candidate counts are observations from model responses, not a judgement of finding quality.",
            "ATT&CK candidates are reported separately and are not counted as security findings.",
            "This diagnostic makes one normal report-generation run and does not perform extra LLM analysis.",
        ],
    }

    output_path = (
        Path(args.output)
        if args.output
        else ROOT / "reports" / f"coverage_{engagement_id}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nFORTIS EVIDENCE COVERAGE")
    print("=" * 30)
    print(f"Engagement:                 {engagement_id}")
    print(f"Run status:                 {result['status']}")
    print(f"Analysis path:              {metrics['analysis_path']}")
    print(f"Evidence files:             {len(filenames)}")
    print(f"Retrieved files:            {len(file_chunk_counts)}")
    print(f"Evidence chunks:            {sum(file_chunk_counts.values())}")
    if metrics["analysis_path"] == "map-reduce":
        print(f"Map batches planned:        {metrics['map_batches_planned']}")
        print(f"Map batches completed:      {metrics['successful_requests_by_stage']['map']}")
        print(f"Map batches failed:         {metrics['failed_requests_by_stage']['map']}")
        print(f"Map candidate findings:     {metrics['map_candidate_findings']}")
        print(f"Candidates sent to reduce:  {metrics['reduce_input_candidate_findings']}")
    print(f"Model request attempts:     {metrics['model_request_attempts']}")
    print(f"Final findings:             {len(findings)}")
    print(f"ATT&CK candidates:          {len(attck_candidates)}")
    print(f"Evidence refs in findings:  {len(final_refs)}")
    print(
        f"Source files represented:   {len(referenced_files)}/{len(filenames)} "
        f"({result['final_report']['source_file_coverage_percent']}%)"
    )
    if uncovered_files:
        print("\nFiles without a final finding reference:")
        for filename in uncovered_files:
            print(f"  - {filename}")
    if run_error:
        print(f"\nReport-generation error: {run_error}")
    print(f"\nJSON results: {output_path}")
    return 0 if report is not None else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
