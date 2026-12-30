
import os
import tempfile
from datetime import datetime

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

from .schema import SecurityReport, SEVERITY_ORDER
from .charts import render_severity_chart
from ..structured import is_valid_mermaid

SEVERITY_COLORS = {
    "Critical": RGBColor(0x8B, 0x00, 0x00),
    "High": RGBColor(0xC0, 0x39, 0x2B),
    "Medium": RGBColor(0xE6, 0x7E, 0x22),
    "Low": RGBColor(0x21, 0x87, 0x38),
    "Informational": RGBColor(0x5D, 0x6D, 0x7E),
}

NAVY = RGBColor(0x0B, 0x1F, 0x3A)
SLATE = RGBColor(0x5D, 0x6D, 0x7E)


def _add_title_slide(prs, report: SecurityReport):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = report.title
    slide.shapes.title.text_frame.paragraphs[0].font.size = Pt(36)
    subtitle = slide.placeholders[1]
    subtitle.text = (
        f"Cybersecurity Assessment — "
        f"{datetime.now().strftime('%d %B %Y')}"
    )
    return slide


def _add_bullet_slide(prs, heading: str, bullets: list, sub=None):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = heading
    body = slide.placeholders[1].text_frame
    body.clear()
    first = True

    if sub:
        body.text = sub
        first = False

    for bullet in bullets:
        paragraph = (
            body.paragraphs[0]
            if first
            else body.add_paragraph()
        )
        paragraph.text = str(bullet)
        paragraph.level = 0
        first = False

    return slide


def _add_finding_slide(prs, idx: int, finding):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = f"Finding {idx}: {finding.title}"

    body = slide.placeholders[1].text_frame
    body.clear()
    body.word_wrap = True

    paragraph = body.paragraphs[0]
    run = paragraph.add_run()
    run.text = f"Severity: {finding.severity}"
    run.font.bold = True
    run.font.color.rgb = SEVERITY_COLORS.get(
        finding.severity,
        RGBColor(0, 0, 0),
    )

    if finding.source_file:
        paragraph = body.add_paragraph()
        paragraph.text = f"Source: {finding.source_file}"

    if finding.framework and finding.control_id:
        paragraph = body.add_paragraph()
        paragraph.text = (
            f"Mapped control: {finding.framework} — "
            f"{finding.control_id}"
        )

    paragraph = body.add_paragraph()
    paragraph.text = f"Description: {finding.description}"

    paragraph = body.add_paragraph()
    paragraph.text = f"Remediation: {finding.remediation}"

    evidence_refs = getattr(finding, "evidence_refs", None) or []
    paragraph = body.add_paragraph()
    paragraph.text = (
        "Evidence references: "
        + (", ".join(str(ref) for ref in evidence_refs)
           if evidence_refs else "Not specified")
    )

    return slide


def _add_attck_candidate_slides(prs, report: SecurityReport):
    """
    Add MITRE ATT&CK candidate mappings to the presentation.

    Candidate mappings are presented as analyst-review items,
    not as confirmed attacker attribution.
    """
    mappings = getattr(report, "attck_candidate_mappings", None) or []

    if not mappings:
        _add_bullet_slide(
            prs,
            "MITRE ATT&CK Assessment",
            [
                "No MITRE ATT&CK candidate mappings were identified "
                "in the generated assessment.",
                "Absence of a mapping does not establish that "
                "no adversary technique occurred.",
            ],
        )
        return

    disclaimer = (
        "These are candidate technique mappings for analyst review. "
        "They are not confirmed attacker attribution."
    )

    # Use separate slides to keep the content readable.
    for index, mapping in enumerate(mappings, start=1):
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = (
            f"MITRE ATT&CK Candidate {index}: "
            f"{mapping.technique_id}"
        )

        body = slide.placeholders[1].text_frame
        body.clear()
        body.word_wrap = True

        paragraph = body.paragraphs[0]
        paragraph.text = disclaimer
        for run in paragraph.runs:
            run.font.italic = True
            run.font.color.rgb = SLATE
            run.font.size = Pt(12)

        paragraph = body.add_paragraph()
        paragraph.text = (
            f"Technique: {mapping.technique_title}"
        )

        paragraph = body.add_paragraph()
        paragraph.text = f"Technique ID: {mapping.technique_id}"

        paragraph = body.add_paragraph()
        paragraph.text = f"Rationale: {mapping.rationale}"

        evidence_refs = mapping.evidence_refs or []
        paragraph = body.add_paragraph()
        paragraph.text = (
            "Supporting evidence: "
            + (", ".join(str(ref) for ref in evidence_refs)
               if evidence_refs else "Not specified")
        )

        paragraph = body.add_paragraph()
        paragraph.text = (
            f"Review status: {mapping.human_review_status}"
        )

        for paragraph in body.paragraphs:
            paragraph.space_after = Pt(8)
            for run in paragraph.runs:
                run.font.size = Pt(14)


def render_pptx(report: SecurityReport, output_path: str) -> str:
    prs = Presentation()

    _add_title_slide(prs, report)

    _add_bullet_slide(
        prs,
        "Executive Summary",
        [
            report.executive_summary,
            f"Overall Risk Rating: {report.overall_risk_rating}",
        ],
    )

    _add_bullet_slide(
        prs,
        "Scope & Context",
        [
            report.client_context,
            report.scope,
        ],
    )

    sorted_findings = sorted(
        report.findings,
        key=lambda finding: (
            SEVERITY_ORDER.index(finding.severity)
            if finding.severity in SEVERITY_ORDER
            else 99
        ),
    )

    severity_counts = {}
    for finding in sorted_findings:
        severity_counts[finding.severity] = (
            severity_counts.get(finding.severity, 0) + 1
        )

    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Findings Overview"

    severity_table_shape = slide.shapes.add_table(
        6,
        2,
        Inches(0.5),
        Inches(1.5),
        Inches(9),
        Inches(2),
    )
    severity_table = severity_table_shape.table
    severity_table.columns[0].width = Inches(3)
    severity_table.columns[1].width = Inches(2)

    header_cells = severity_table.rows[0].cells
    header_cells[0].text = "Severity"
    header_cells[1].text = "Count"

    for cell in header_cells:
        for paragraph in cell.text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.bold = True

    for index, severity in enumerate(SEVERITY_ORDER, start=1):
        row = severity_table.rows[index]
        row.cells[0].text = severity
        row.cells[1].text = str(
            severity_counts.get(severity, 0)
        )

        color = SEVERITY_COLORS.get(
            severity,
            RGBColor(0, 0, 0),
        )

        for paragraph in row.cells[0].text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.color.rgb = color
                run.font.bold = True

    tmpdir = tempfile.mkdtemp()
    chart_path = None

    try:
        severity_path = os.path.join(
            tmpdir,
            "severity.png",
        )

        severity_result = render_severity_chart(
            report,
            severity_path,
        )

        if severity_result:
            slide.shapes.add_picture(
                severity_result,
                Inches(5),
                Inches(3.5),
                width=Inches(4),
            )
            chart_path = severity_result

        if not sorted_findings:
            _add_bullet_slide(
                prs,
                "Findings",
                [
                    "No findings identified in the reviewed material."
                ],
            )

        elif len(sorted_findings) <= 10:
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            slide.shapes.title.text = "Findings Summary"

            findings_table_shape = slide.shapes.add_table(
                len(sorted_findings) + 1,
                4,
                Inches(0.5),
                Inches(1.5),
                Inches(9),
                Inches(5),
            )
            findings_table = findings_table_shape.table

            findings_table.columns[0].width = Inches(0.5)
            findings_table.columns[1].width = Inches(4)
            findings_table.columns[2].width = Inches(1.5)
            findings_table.columns[3].width = Inches(3)

            header_cells = findings_table.rows[0].cells
            header_cells[0].text = "#"
            header_cells[1].text = "Finding"
            header_cells[2].text = "Severity"
            header_cells[3].text = "Framework"

            for cell in header_cells:
                for paragraph in cell.text_frame.paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True

            for index, finding in enumerate(
                sorted_findings,
                start=1,
            ):
                row = findings_table.rows[index]
                row.cells[0].text = str(index)
                row.cells[1].text = (
                    finding.title[:50]
                    if len(finding.title) > 50
                    else finding.title
                )
                row.cells[2].text = finding.severity

                color = SEVERITY_COLORS.get(
                    finding.severity,
                    RGBColor(0, 0, 0),
                )

                for paragraph in row.cells[2].text_frame.paragraphs:
                    for run in paragraph.runs:
                        run.font.color.rgb = color

                framework_text = (
                    f"{finding.framework} — {finding.control_id}"
                    if finding.framework and finding.control_id
                    else "—"
                )
                row.cells[3].text = framework_text

        else:
            top_10 = sorted_findings[:10]

            slide = prs.slides.add_slide(prs.slide_layouts[5])
            slide.shapes.title.text = "Findings Summary (Top 10)"

            findings_table_shape = slide.shapes.add_table(
                11,
                4,
                Inches(0.5),
                Inches(1.5),
                Inches(9),
                Inches(5),
            )
            findings_table = findings_table_shape.table

            findings_table.columns[0].width = Inches(0.5)
            findings_table.columns[1].width = Inches(4)
            findings_table.columns[2].width = Inches(1.5)
            findings_table.columns[3].width = Inches(3)

            header_cells = findings_table.rows[0].cells
            header_cells[0].text = "#"
            header_cells[1].text = "Finding"
            header_cells[2].text = "Severity"
            header_cells[3].text = "Framework"

            for cell in header_cells:
                for paragraph in cell.text_frame.paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True

            for index, finding in enumerate(top_10, start=1):
                row = findings_table.rows[index]
                row.cells[0].text = str(index)
                row.cells[1].text = (
                    finding.title[:50]
                    if len(finding.title) > 50
                    else finding.title
                )
                row.cells[2].text = finding.severity

                color = SEVERITY_COLORS.get(
                    finding.severity,
                    RGBColor(0, 0, 0),
                )

                for paragraph in row.cells[2].text_frame.paragraphs:
                    for run in paragraph.runs:
                        run.font.color.rgb = color

                framework_text = (
                    f"{finding.framework} — {finding.control_id}"
                    if finding.framework and finding.control_id
                    else "—"
                )
                row.cells[3].text = framework_text

        # Detailed finding slides include evidence references.
        for index, finding in enumerate(sorted_findings, start=1):
            _add_finding_slide(prs, index, finding)

        _add_bullet_slide(
            prs,
            "Recommendations",
            report.recommendations_summary,
        )

        # Include ATT&CK candidate mappings, where available.
        _add_attck_candidate_slides(prs, report)

        if report.diagram and is_valid_mermaid(report.diagram):
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            title = slide.shapes.title
            title.text = "Architecture Diagram (source)"

            body = slide.placeholders[1].text_frame
            body.clear()
            body.word_wrap = True

            paragraph = body.paragraphs[0]

            for index, line in enumerate(
                report.diagram.splitlines()
            ):
                if index == 0:
                    paragraph.text = line
                else:
                    paragraph = body.add_paragraph()
                    paragraph.text = line

                for run in paragraph.runs:
                    run.font.name = "Courier New"
                    run.font.size = Pt(9)

        prs.save(output_path)

    finally:
        if chart_path:
            try:
                os.remove(chart_path)
            except OSError:
                pass

        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

    return output_path
