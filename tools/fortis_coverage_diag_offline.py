#!/usr/bin/env python3
"""Fortis evidence coverage diagnostic.

Default mode is offline and does NOT call the LLM:
  .\.venv\Scripts\python.exe tools\fortis_coverage_diag.py ENGAGEMENT_ID

Optional real report run (requires a loadable local model):
  .\.venv\Scripts\python.exe tools\fortis_coverage_diag.py ENGAGEMENT_ID --run-model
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import analysis, vectorstore  # noqa: E402
from core.config import settings  # noqa: E402


def inventory(engagement_id: str) -> dict:
    filenames = vectorstore.list_engagement_files(engagement_id)
    if not filenames:
        raise ValueError(f"No evidence files found for engagement: {engagement_id}")

    chunks_by_file = {}
    refs = {}
    retrieval_errors = []
    metadata_errors = []
    duplicate_refs = []

    for filename in filenames:
        try:
            chunks = vectorstore.get_document_chunks_with_metadata(
                engagement_id, filename
            )
        except Exception as exc:
            retrieval_errors.append({
                "filename": filename,
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue

        chunks_by_file[filename] = len(chunks)
        for chunk in chunks:
            meta = chunk.get("metadata") or {}
            try:
                ref = analysis._build_evidence_reference(
                    engagement_id, filename, meta
                )
            except Exception as exc:
                metadata_errors.append({
                    "filename": filename,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue
            if ref in refs:
                duplicate_refs.append(ref)
            refs[ref] = {
                "filename": filename,
                "chunk_index": meta.get("chunk_index"),
                "evidence_id_present": bool(meta.get("evidence_id")),
                "sha256_present": bool(meta.get("sha256")),
                "characters": len(chunk.get("text") or ""),
                "tokens_estimate": analysis._token_count(chunk.get("text") or ""),
            }

    total_tokens = sum(x["tokens_estimate"] for x in refs.values())
    threshold = settings.hierarchical_threshold_tokens
    path = "flat" if total_tokens <= threshold else "map-reduce"
    batch_plan = []

    if path == "map-reduce":
        planned = analysis._plan_map_batches(
            engagement_id, filenames, analysis._effective_batch_tokens()
        )
        for filename, batches in planned:
            batch_plan.append({
                "filename": filename,
                "batch_count": len(batches),
                "chunks_per_batch": [len(batch) for batch in batches],
                "tokens_per_batch": [
                    sum(analysis._token_count(chunk) for chunk in batch)
                    for batch in batches
                ],
                "references_per_batch": [
                    [
                        chunk[len("[Evidence reference: "):].split("]", 1)[0]
                        for chunk in batch
                        if chunk.startswith("[Evidence reference: ")
                    ]
                    for batch in batches
                ],
            })

    return {
        "registered_files": len(filenames),
        "retrieved_files": len(chunks_by_file),
        "retrieval_failures": retrieval_errors,
        "total_chunks": sum(chunks_by_file.values()),
        "chunks_by_file": chunks_by_file,
        "distinct_evidence_references": len(refs),
        "duplicate_evidence_references": sorted(set(duplicate_refs)),
        "metadata_errors": metadata_errors,
        "total_text_tokens_estimate": total_tokens,
        "hierarchical_threshold_tokens": threshold,
        "analysis_path_selected": path,
        "map_batch_token_limit": (
            analysis._effective_batch_tokens() if path == "map-reduce" else None
        ),
        "map_batches_planned": sum(x["batch_count"] for x in batch_plan),
        "batch_plan": batch_plan,
        "reference_inventory": refs,
    }


async def model_run(engagement_id: str) -> dict:
    """Run the real pipeline only when explicitly requested."""
    originals = (
        analysis._call_json,
        analysis._call_json_once,
        analysis._plan_map_batches,
    )
    counts = {
        "logical_requests": 0,
        "attempts": 0,
        "requests_by_stage": Counter(),
        "successes_by_stage": Counter(),
        "failures_by_stage": Counter(),
        "map_candidate_findings": 0,
        "flat_output_findings": None,
        "reduce_input_candidate_findings": None,
    }

    def stage_for(prompt):
        if prompt is analysis.FLAT_SYSTEM_PROMPT:
            return "flat"
        if prompt is analysis.MAP_SYSTEM_PROMPT:
            return "map"
        if prompt is analysis.REDUCE_SYSTEM_PROMPT:
            return "reduce"
        if prompt is analysis.ATTCK_REVIEW_SYSTEM_PROMPT:
            return "attck_review"
        return "other"

    async def observed_once(*args, **kwargs):
        counts["attempts"] += 1
        try:
            return await originals[1](*args, **kwargs)
        except Exception as exc:
            counts["last_attempt_error"] = f"{type(exc).__name__}: {exc}"
            raise

    async def observed_json(prompt, content):
        stage = stage_for(prompt)
        counts["logical_requests"] += 1
        counts["requests_by_stage"][stage] += 1

        if stage == "reduce":
            marker = "=== Candidate findings extracted from all batches ===\n"
            end_marker = "\n\n=== Available evidence references ==="
            start = content.find(marker)
            if start >= 0:
                start += len(marker)
                end = content.find(end_marker, start)
                if end >= 0:
                    try:
                        candidates = json.loads(content[start:end])
                        if isinstance(candidates, list):
                            counts["reduce_input_candidate_findings"] = len(candidates)
                    except json.JSONDecodeError:
                        pass

        try:
            result = await originals[0](prompt, content)
            counts["successes_by_stage"][stage] += 1
            if stage == "map" and isinstance(result, dict):
                items = result.get("findings", [])
                if isinstance(items, list):
                    counts["map_candidate_findings"] += len(items)
            if stage == "flat" and isinstance(result, dict):
                items = result.get("findings", [])
                if isinstance(items, list):
                    counts["flat_output_findings"] = len(items)
            return result
        except Exception as exc:
            counts["failures_by_stage"][stage] += 1
            counts["pipeline_error"] = f"{type(exc).__name__}: {exc}"
            raise

    analysis._call_json = observed_json
    analysis._call_json_once = observed_once
    report = None
    try:
        report = await analysis.generate_security_report(engagement_id)
    except Exception as exc:
        counts["pipeline_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        analysis._call_json = originals[0]
        analysis._call_json_once = originals[1]
        analysis._plan_map_batches = originals[2]

    for key in ("requests_by_stage", "successes_by_stage", "failures_by_stage"):
        counts[key] = dict(counts[key])
    counts["generated"] = report is not None
    if report is not None:
        counts["final_findings"] = len(report.findings)
        counts["final_evidence_references"] = sorted({
            ref for finding in report.findings
            for ref in (finding.evidence_refs or [])
        })
        counts["attck_candidates"] = len(report.attck_candidate_mappings or [])
    return counts


async def main() -> int:
    parser = argparse.ArgumentParser(description="Fortis evidence coverage diagnostic")
    parser.add_argument("engagement_id")
    parser.add_argument("--output")
    parser.add_argument(
        "--run-model",
        action="store_true",
        help="Also run report generation; requires a working local GGUF model.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    try:
        evidence = inventory(args.engagement_id)
    except Exception as exc:
        print(f"Offline inventory failed: {type(exc).__name__}: {exc}")
        return 2

    result = {
        "diagnostic": "Fortis evidence coverage",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "engagement_id": args.engagement_id,
        "mode": "offline_inventory",
        "status": "completed",
        "evidence_inventory": evidence,
        "model_run": None,
        "interpretation_notes": [
            "Offline mode does not call the LLM and cannot measure model-produced findings.",
            "The batch plan shows which source chunks are prepared for map calls; it does not prove model comprehension.",
            "A file without a final finding reference is not automatically missed; it may provide context, corroboration or limitations.",
            "Finding count is not expected to equal evidence-file count.",
            "Use --run-model only when the selected local model is available and loadable.",
        ],
    }

    if args.run_model:
        result["mode"] = "offline_inventory_plus_model_run"
        result["model_run"] = await model_run(args.engagement_id)
        result["status"] = (
            "completed" if result["model_run"]["generated"] else "model_run_failed"
        )

    # Keep the JSON manageable; reference_inventory is useful for auditing.
    output = (
        Path(args.output) if args.output
        else ROOT / "reports" / f"coverage_{args.engagement_id}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nFORTIS EVIDENCE COVERAGE")
    print("=" * 30)
    print(f"Engagement:                 {args.engagement_id}")
    print(f"Status:                     {result['status']}")
    print(f"Mode:                       {result['mode']}")
    print(f"Evidence files:             {evidence['registered_files']}")
    print(f"Retrieved files:            {evidence['retrieved_files']}")
    print(f"Evidence chunks:            {evidence['total_chunks']}")
    print(f"Estimated text tokens:      {evidence['total_text_tokens_estimate']}")
    print(f"Analysis path selected:     {evidence['analysis_path_selected']}")
    if evidence["analysis_path_selected"] == "map-reduce":
        print(f"Map batch token limit:      {evidence['map_batch_token_limit']}")
        print(f"Map batches planned:        {evidence['map_batches_planned']}")
        for item in evidence["batch_plan"]:
            print(
                f"  {item['filename']}: {item['batch_count']} batch(es), "
                f"{sum(item['chunks_per_batch'])} chunk(s)"
            )
    if args.run_model:
        m = result["model_run"]
        print("\nMODEL RUN")
        print(f"Logical requests:           {m['logical_requests']}")
        print(f"Actual attempts:            {m['attempts']}")
        print(f"Successful stages:          {m['successes_by_stage']}")
        print(f"Failed stages:              {m['failures_by_stage']}")
        print(f"Map candidate findings:     {m['map_candidate_findings']}")
        print(f"Candidates sent to reduce:  {m['reduce_input_candidate_findings']}")
        print(f"Flat output findings:       {m['flat_output_findings']}")
        print(f"Final findings:             {m.get('final_findings', 'not generated')}")
        if m.get("pipeline_error"):
            print(f"Pipeline error:             {m['pipeline_error']}")
        if m.get("last_attempt_error"):
            print(f"Last attempt error:         {m['last_attempt_error']}")
    print(f"\nJSON results: {output}")
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
