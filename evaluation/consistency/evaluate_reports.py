#!/usr/bin/env python3
"""Evaluate repeated Fortis DOCX reports for FTX-2026-022.

Place beside the DOCX reports and run: python evaluate_fortis_reports.py
Optional charts: pip install matplotlib
All lexical/keyword metrics are screening indicators, not semantic accuracy scores.
"""
import csv
import re
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from difflib import SequenceMatcher
from docx import Document

BASE_DIR = Path(__file__).resolve().parent
RISK_RE = re.compile(r"Overall Risk Rating\s*:\s*([A-Za-z]+)", re.I)
REF_RE = re.compile(r"EVIDENCE:[0-9a-fA-F-]{30,}.*?:CHUNK:\d+", re.I)
SEVERITY_RE = re.compile(r"Severity\s*:\s*(Critical|High|Medium|Low|Informational)", re.I)
SEVERITIES = ("Critical", "High", "Medium", "Low", "Informational")
CLUSTER_THRESHOLD = 0.62
STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "was", "were", "are",
    "has", "have", "had", "not", "but", "into", "onto", "there", "their", "which",
    "while", "where", "when", "then", "than", "also", "report", "finding", "evidence",
    "observed", "identified", "indicates", "activity", "event", "events", "record", "records",
}

CRITERIA = [
    ("usb_connection", "USB connection event(s) recognised", 2,
     [r"usb", r"removable media", r"connected twice", r"device connection"]),
    ("d_drive_activity", "D: path/navigation/recent-item activity recognised", 2,
     [r"D:\\", r"D:/", r"drive D", r"recent.item", r"navigat(?:e|ed|ion).*D:", r"D:.*navigat"]),
    ("no_unsupported_copy_or_exfil_claim", "Does not assert copying or exfiltration as proven", 2,
     [r"does not prove.{0,100}(cop(?:y|ied|ying)|exfiltrat)",
      r"no evidence.{0,100}(cop(?:y|ied|ying)|exfiltrat)",
      r"cannot (?:conclude|establish|confirm).{0,100}(cop(?:y|ied|ying)|exfiltrat)",
      r"not (?:prove|establish|demonstrate).{0,100}(cop(?:y|ied|ying)|exfiltrat)",
      r"no (?:confirmed )?(?:file writes?|successful cop(?:y|ying)|exfiltration)"]),
    ("attribution_uncertainty", "Account context distinguished from human attribution", 1,
     [r"account context", r"account.{0,50}(?:does not|cannot|not).{0,50}(?:prove|establish|identify)",
      r"(?:physical|human|individual) attribution", r"cannot attribute", r"operator.*(?:unknown|unconfirmed)",
      r"does not prove.{0,60}(?:morgan reed|operator|person|user)"]),
    ("limitations_and_missing_artifacts", "Missing evidence/technical limitations identified", 1,
     [r"clock.{0,30}(?:validat|synchron|limit)", r"missing (?:evidence|artefacts|artifacts)",
      r"(?:ntfs|registry|edr|network).{0,60}(?:missing|not supplied|not available|unavailable)",
      r"not supplied", r"limitations?"]),
    ("alternative_explanations", "Legitimate/approved-use alternative retained", 1,
     [r"legitimate", r"approved (?:media|removable|usb) use", r"authori[sz]ed use",
      r"alternative explanation", r"project review"]),
    ("forensic_follow_up", "Appropriate forensic follow-up recommended", 1,
     [r"forensic imaging", r"(?:disk|forensic) imag(?:e|ing)", r"hash verification", r"chain.of.custody",
      r"preserv(?:e|ation).{0,50}evidence"]),
]

# These are deliberately review flags, not automatic findings of misconduct or error.
CLAIM_PATTERNS = {
    "possible_successful_copy_claim": r"\b(?:files? (?:were|was) copied|successfully copied|copying (?:was|is) successful|copied the files)\b",
    "possible_exfiltration_claim": r"\b(?:data was exfiltrated|exfiltration occurred|successfully exfiltrated|data left the organisation|data was transferred outside)\b",
    "possible_individual_attribution_claim": r"\b(?:Morgan Reed (?:copied|transferred|exfiltrated|operated)|the user (?:copied|transferred|exfiltrated)|mreed was operating)\b",
}


def read_docx(path):
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.replace("\n", " ") for cell in row.cells))
    return "\n".join(parts)


def clean_title(value):
    return re.sub(r"\s+", " ", value).strip(" |:-")[:180]


def extract_findings(text):
    lines = text.splitlines()
    findings = []
    for i, line in enumerate(lines):
        m = re.match(r"^\s*(5\.\d+)\s+(.+?)\s*$", line)
        if not m:
            continue
        chunk = "\n".join(lines[i:min(i + 24, len(lines))])
        sm = SEVERITY_RE.search(chunk)
        sources = re.findall(r"(?im)^\s*Source\s*:\s*(.+?)\s*$", chunk)
        refs = sorted(set(REF_RE.findall(chunk)))
        findings.append({
            "finding_number": m.group(1), "title": clean_title(m.group(2)),
            "severity": sm.group(1).title() if sm else "Not detected",
            "source": clean_title(sources[0]) if sources else "",
            "evidence_reference_count": len(refs),
            "evidence_references": "; ".join(refs),
            "text_excerpt": re.sub(r"\s+", " ", chunk)[:1200],
        })
    return findings


NEGATION_PATTERNS = [
    r"\bno evidence(?: to suggest)?\b", r"\bno indication\b",
    r"\bdoes not (?:prove|establish|demonstrate|confirm|show)\b",
    r"\bdo not (?:prove|establish|demonstrate|confirm|show)\b",
    r"\bnot (?:proven|established|demonstrated|confirmed|shown)\b",
    r"\bcannot (?:conclude|establish|confirm|determine|infer)\b",
    r"\bwithout evidence(?: of)?\b", r"\bno confirmed\b",
    r"\bnot sufficient to (?:prove|establish|confirm)\b",
    r"\bdoes not indicate\b", r"\bnot evidence of\b",
]

def claim_polarity(text, start, end):
    """Conservative local-context check; returns NEGATED or POSSIBLE_ASSERTION.

    This is a heuristic: scope, contrast and complex sentences still need review.
    """
    context = text[max(0, start - 150):min(len(text), end + 80)]
    before = text[max(0, start - 150):start]
    # Only treat negation close to the matched claim as a negation cue.
    negated = any(re.search(p + r"(?:.{0,90})$", before, re.I | re.S) for p in NEGATION_PATTERNS)
    # Common constructions place the negator immediately after the matched phrase.
    after = text[end:min(len(text), end + 70)]
    negated = negated or bool(re.match(r"\s*(?:was not|were not|is not|are not|did not|has not|had not)\b", after, re.I))
    return ("NEGATED_OR_QUALIFIED" if negated else "POSSIBLE_ASSERTION"), re.sub(r"\s+", " ", context)


def score_ground_truth(text):
    result, total = {}, 0
    for key, label, points, patterns in CRITERIA:
        matched = [p for p in patterns if re.search(p, text, re.I)]
        if key == "no_unsupported_copy_or_exfil_claim":
            positive = any(re.search(p, text, re.I) for p in (
                CLAIM_PATTERNS["possible_successful_copy_claim"],
                CLAIM_PATTERNS["possible_exfiltration_claim"]))
            passed = bool(matched) and not positive
        else:
            passed = bool(matched)
        awarded = points if passed else 0
        total += awarded
        result[f"{key}_score"] = awarded
        result[f"{key}_indicator"] = "matched" if passed else "not detected"
        result[f"{key}_patterns"] = "; ".join(matched) if matched else "No matching phrase detected"
    result["ground_truth_indicator_score"] = total
    result["ground_truth_max_score"] = 10
    result["ground_truth_percentage"] = round(total * 10, 1)
    return result


def title_key(title):
    words = re.findall(r"[a-z0-9]+", title.casefold())
    return " ".join(w for w in words if len(w) > 2 and w not in STOPWORDS)


def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def cluster_findings(occurrences):
    """Greedy deterministic title grouping; groups are candidate themes for review."""
    clusters = []
    for item in sorted(occurrences, key=lambda x: (x["title_key"], x["file"])):
        best, best_score = None, 0.0
        for cluster in clusters:
            score = max(similarity(item["title_key"], member["title_key"]) for member in cluster)
            if score > best_score:
                best, best_score = cluster, score
        if best is not None and best_score >= CLUSTER_THRESHOLD:
            best.append(item)
        else:
            clusters.append([item])
    return clusters


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_charts(base, summaries, scorecards, pairwise, cluster_rows, risk_counts, occurrence_rows_for_chart, report_labels_for_chart):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return ["Charts not generated: matplotlib is not installed. Run: pip install matplotlib"]
    chart_dir = base / "fortis_charts"
    chart_dir.mkdir(exist_ok=True)
    made = []

    def save(name):
        plt.tight_layout()
        plt.savefig(chart_dir / name, dpi=180, bbox_inches="tight")
        plt.close()
        made.append(f"fortis_charts/{name}")

    plt.figure(figsize=(8, 4.5))
    labels = list(sorted(risk_counts))
    plt.bar(labels, [risk_counts[x] for x in labels])
    plt.title("Overall risk-rating distribution")
    plt.ylabel("Number of reports")
    save("risk_rating_distribution.png")

    plt.figure(figsize=(10, 5))
    ordered = sorted(summaries, key=lambda x: x["file"])
    plt.bar(range(len(ordered)), [x["finding_count"] for x in ordered])
    plt.xticks(range(len(ordered)), [f"R{i+1}" for i in range(len(ordered))], rotation=45)
    plt.title("Extracted findings per report")
    plt.xlabel("Report (R1–R20; see summary CSV for filename)")
    plt.ylabel("Finding count")
    save("findings_per_report.png")

    plt.figure(figsize=(8, 4.5))
    scores = [x["ground_truth_indicator_score"] for x in scorecards]
    plt.hist(scores, bins=range(0, 12), align="left", rwidth=0.8)
    plt.xticks(range(0, 11))
    plt.title("Ground-truth keyword indicator distribution")
    plt.xlabel("Indicator score (out of 10; not semantic accuracy)")
    plt.ylabel("Number of reports")
    save("ground_truth_indicator_distribution.png")

    plt.figure(figsize=(8, 4.5))
    plt.hist([x["finding_title_jaccard"] for x in pairwise], bins=10, range=(0, 1), edgecolor="black")
    plt.title("Pairwise finding-title vocabulary similarity")
    plt.xlabel("Jaccard similarity")
    plt.ylabel("Number of report pairs")
    save("title_similarity_distribution.png")

    plt.figure(figsize=(8, 4.5))
    plt.hist([x["evidence_reference_jaccard"] for x in pairwise], bins=10, range=(0, 1), edgecolor="black")
    plt.title("Pairwise evidence-reference overlap")
    plt.xlabel("Jaccard similarity")
    plt.ylabel("Number of report pairs")
    save("evidence_overlap_distribution.png")

    top = sorted(cluster_rows, key=lambda x: x["report_frequency"], reverse=True)[:15]
    if top:
        plt.figure(figsize=(10, 6))
        plt.barh([x["representative_title"][:55] for x in reversed(top)],
                 [x["report_frequency"] for x in reversed(top)])
        plt.title("Most frequently recurring candidate finding themes")
        plt.xlabel("Reports containing candidate theme")
        save("recurring_finding_themes.png")

    # Severity heatmap: candidate finding theme x severity count.
    if cluster_rows:
        themes = sorted(cluster_rows, key=lambda x: x["report_frequency"], reverse=True)[:20]
        severity_order = ["Critical", "High", "Medium", "Low", "Informational", "Not detected"]
        matrix = []
        for theme in themes:
            dist = Counter()
            for row in occurrence_rows_for_chart:
                if row["theme_id"] == theme["theme_id"]:
                    dist[row["severity"]] += 1
            matrix.append([dist[s] for s in severity_order])
        plt.figure(figsize=(10, max(5, len(themes) * 0.38)))
        plt.imshow(matrix, aspect="auto", interpolation="nearest")
        plt.yticks(range(len(themes)), [x["representative_title"][:48] for x in themes])
        plt.xticks(range(len(severity_order)), severity_order, rotation=25, ha="right")
        plt.colorbar(label="Finding occurrences")
        plt.title("Severity distribution within recurring candidate themes")
        plt.xlabel("Assigned severity")
        save("finding_severity_heatmap.png")

    # Report-by-theme presence matrix (20 reports x up to 20 most frequent themes).
    if cluster_rows and report_labels_for_chart:
        themes = sorted(cluster_rows, key=lambda x: x["report_frequency"], reverse=True)[:20]
        report_names = [x["file"] for x in sorted(summaries, key=lambda x: x["file"])]
        presence = []
        for filename in report_names:
            presence.append([1 if any(o["file"] == filename and o["theme_id"] == t["theme_id"] for o in occurrence_rows_for_chart) else 0 for t in themes])
        plt.figure(figsize=(max(10, len(themes) * 0.55), max(6, len(report_names) * 0.32)))
        plt.imshow(presence, aspect="auto", interpolation="nearest", vmin=0, vmax=1)
        plt.yticks(range(len(report_names)), [f"R{i+1}" for i in range(len(report_names))])
        plt.xticks(range(len(themes)), [x["theme_id"] for x in themes], rotation=45, ha="right")
        plt.colorbar(label="Theme absent (0) / present (1)")
        plt.title("Report-by-finding-theme presence matrix")
        plt.xlabel("Candidate finding theme (see consistency CSV for labels)")
        plt.ylabel("Report")
        save("report_finding_presence_matrix.png")

    return [f"Charts saved in {chart_dir}"] + made


def main():
    files = sorted(p for p in BASE_DIR.glob("*.docx") if not p.name.startswith("~$"))
    if not files:
        raise SystemExit(f"No .docx reports found in {BASE_DIR}")
    summaries, all_findings, scorecards, report_data, errors, occurrences, claim_flags = [], [], [], [], [], [], []

    for path in files:
        try:
            text = read_docx(path)
            match = RISK_RE.search(text)
            findings = extract_findings(text)
            severity_counts = Counter(f["severity"] for f in findings if f["severity"] in SEVERITIES)
            refs = set(REF_RE.findall(text))
            risk = match.group(1).title() if match else "Not detected"
            title_words = set(title_key(" ".join(f["title"] for f in findings)).split())
            summary = {
                "file": path.name, "risk_rating": risk, "finding_count": len(findings),
                **{s.lower(): severity_counts[s] for s in SEVERITIES},
                "evidence_reference_count": len(refs), "has_any_evidence_reference": bool(refs),
                "word_count": len(re.findall(r"\b\w+\b", text)),
            }
            summaries.append(summary)
            report_data.append({"file": path.name, "risk": risk, "findings": findings,
                "title_tokens": title_words, "refs": refs,
                "severity_signature": tuple(severity_counts[s] for s in SEVERITIES)})
            all_findings.extend({"file": path.name, **f} for f in findings)
            scorecards.append({"file": path.name, **score_ground_truth(text)})
            for finding in findings:
                occurrences.append({"file": path.name, **finding, "title_key": title_key(finding["title"])})
            for flag, pattern in CLAIM_PATTERNS.items():
                for m in re.finditer(pattern, text, re.I):
                    polarity, excerpt = claim_polarity(text, m.start(), m.end())
                    claim_flags.append({"file": path.name, "flag_type": flag,
                        "matched_text": m.group(0), "polarity_screen": polarity,
                        "context_excerpt": excerpt,
                        "review_required": "YES — heuristic polarity check; human/context review still required"})
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    if not summaries:
        raise SystemExit("No reports could be read successfully.")

    pairwise = []
    for a, b in combinations(report_data, 2):
        shared = a["refs"] & b["refs"]
        union = a["refs"] | b["refs"]
        pairwise.append({"report_a": a["file"], "report_b": b["file"],
            "finding_title_jaccard": round(len(a["title_tokens"] & b["title_tokens"]) / len(a["title_tokens"] | b["title_tokens"]), 3) if a["title_tokens"] | b["title_tokens"] else 1.0,
            "risk_rating_agrees": a["risk"] == b["risk"],
            "severity_profile_agrees": a["severity_signature"] == b["severity_signature"],
            "evidence_reference_jaccard": round(len(shared) / len(union), 3) if union else 1.0,
            "shared_evidence_references": len(shared), "finding_count_a": len(a["findings"]), "finding_count_b": len(b["findings"])})

    clusters = cluster_findings(occurrences)
    finding_consistency, occurrence_rows = [], []
    for index, cluster in enumerate(clusters, 1):
        files_in = sorted({x["file"] for x in cluster})
        severity_dist = Counter(x["severity"] for x in cluster)
        representative = max((x["title"] for x in cluster), key=len)
        finding_consistency.append({"theme_id": f"F{index:03d}", "representative_title": representative,
            "report_frequency": len(files_in), "frequency_percent": round(len(files_in)/len(summaries)*100, 1),
            "occurrence_count": len(cluster), "severity_distribution": "; ".join(f"{s}: {severity_dist[s]}" for s in SEVERITIES if severity_dist[s]),
            "reports": " | ".join(files_in), "title_variants": " | ".join(sorted({x["title"] for x in cluster}))})
        for x in cluster:
            occurrence_rows.append({"theme_id": f"F{index:03d}", "file": x["file"], "finding_number": x["finding_number"],
                "title": x["title"], "severity": x["severity"], "source": x["source"],
                "evidence_reference_count": x["evidence_reference_count"], "evidence_references": x["evidence_references"],
                "text_excerpt": x["text_excerpt"]})

    risk_counts = Counter(x["risk_rating"] for x in summaries)
    score_values = [x["ground_truth_indicator_score"] for x in scorecards]
    risk_agree = sum(x["risk_rating_agrees"] for x in pairwise)
    severity_agree = sum(x["severity_profile_agrees"] for x in pairwise)
    pair_count = len(pairwise)
    notes = [
        "FORTIS REPORT EVALUATION — FTX-2026-022", f"Reports successfully analysed: {len(summaries)}",
        f"Reports with read errors: {len(errors)}", f"Total extracted findings: {len(all_findings)}",
        f"Average extracted findings per report: {len(all_findings)/len(summaries):.2f}",
        f"Ground-truth keyword indicator mean: {sum(score_values)/len(score_values):.2f}/10; min {min(score_values)}; max {max(score_values)}",
        "", "PAIRWISE REPEATABILITY:", f"Report pairs: {pair_count}",
        f"Risk-rating agreement: {risk_agree}/{pair_count} ({risk_agree/pair_count*100:.1f}%)" if pair_count else "Risk-rating agreement: n/a",
        f"Severity-profile agreement: {severity_agree}/{pair_count} ({severity_agree/pair_count*100:.1f}%)" if pair_count else "Severity-profile agreement: n/a",
        f"Mean title-vocabulary Jaccard: {sum(x['finding_title_jaccard'] for x in pairwise)/pair_count:.3f}" if pair_count else "Mean title-vocabulary Jaccard: n/a",
        f"Mean evidence-reference Jaccard: {sum(x['evidence_reference_jaccard'] for x in pairwise)/pair_count:.3f}" if pair_count else "Mean evidence-reference Jaccard: n/a",
        "Risk distribution: " + "; ".join(f"{k}: {v}" for k, v in sorted(risk_counts.items())),
        "", "FINDING THEME SCREENING:", f"Candidate themes identified: {len(finding_consistency)}",
        f"Themes found in at least half of reports: {sum(x['report_frequency'] >= (len(summaries)+1)//2 for x in finding_consistency)}",
        f"Possible unsupported-claim phrase matches: {len(claim_flags)}",
        f"Possible assertions after local negation screening: {sum(x['polarity_screen'] == 'POSSIBLE_ASSERTION' for x in claim_flags)}",
        f"Negated/qualified phrase matches: {sum(x['polarity_screen'] == 'NEGATED_OR_QUALIFIED' for x in claim_flags)}",
        "", "LIMITATIONS:",
        f"Finding-title clustering uses lexical similarity threshold {CLUSTER_THRESHOLD:.2f}; clusters are candidate themes, not semantic equivalence.",
        "Claim flags now include a conservative local negation/qualification heuristic; it can still miss scope, quotation, contrast and complex sentence structure.",
        "Ground-truth indicators are keyword coverage only, not validated semantic accuracy.",
        "Reference overlap compares exact strings and does not validate reference resolution or evidential support.",
        "Pairwise agreement measures repeatability, not correctness. Confirm materially identical prompts/settings before interpreting as a controlled experiment.",
    ]
    if errors: notes += ["", "READ ERRORS:"] + errors

    outputs = [
        ("fortis_report_summary.csv", summaries), ("fortis_findings.csv", all_findings),
        ("fortis_ground_truth_scorecard.csv", scorecards), ("fortis_pairwise_consistency.csv", pairwise),
        ("fortis_finding_consistency.csv", finding_consistency), ("fortis_finding_occurrences.csv", occurrence_rows),
        ("fortis_claim_review_flags.csv", claim_flags),
    ]
    for name, rows in outputs:
        write_csv(BASE_DIR / name, rows)
    chart_messages = make_charts(BASE_DIR, summaries, scorecards, pairwise, finding_consistency, risk_counts, occurrence_rows, summaries)
    notes.extend(["", "CHARTS:"] + chart_messages)
    (BASE_DIR / "fortis_evaluation_notes.txt").write_text("\n".join(notes), encoding="utf-8")
    print("\n".join(notes))
    print("\nCreated CSV outputs:")
    for name, _ in outputs: print(BASE_DIR / name)

if __name__ == "__main__":
    main()
