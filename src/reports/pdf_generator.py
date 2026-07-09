"""
pdf_generator.py

Generates a professional, shareable PDF report for a single fraud-risk
prediction, including the top contributing factors from SHAP. Built
with ReportLab so it runs anywhere without a browser/HTML renderer.
"""

from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_RISK_COLORS = {
    "High": colors.HexColor("#D32F2F"),
    "Medium": colors.HexColor("#F9A825"),
    "Low": colors.HexColor("#2E7D32"),
}


class PDFReportGenerator:
    """Builds a PDF summary report for one fraud-detection prediction."""

    def __init__(self, output_dir: Path = Config.REPORTS_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.styles = getSampleStyleSheet()

    def generate(
        self,
        job_title: str,
        prediction: dict,
        top_factors: list,
        job_posting: dict = None,
        filename: str = None,
    ) -> Path:
        """
        Create a PDF report and return its path.

        Args:
            job_title: title of the job posting being reported on.
            prediction: dict with keys fraud_probability, is_fraudulent, risk_level.
            top_factors: list of {"feature", "impact", "direction"} dicts from SHAP.
            job_posting: optional raw posting fields to include for reference.
            filename: optional explicit output filename.

        Returns:
            Path to the generated PDF file.
        """
        filename = filename or f"fraud_report_{datetime.now():%Y%m%d_%H%M%S}.pdf"
        output_path = self.output_dir / filename

        doc = SimpleDocTemplate(str(output_path), pagesize=A4,
                                 topMargin=2 * cm, bottomMargin=2 * cm)
        story = []

        story.extend(self._build_header(job_title))
        story.extend(self._build_verdict_section(prediction))
        story.extend(self._build_factors_section(top_factors))
        if job_posting:
            story.extend(self._build_posting_details(job_posting))
        story.extend(self._build_footer())

        doc.build(story)
        logger.info("PDF report generated: %s", output_path)
        return output_path

    def _build_header(self, job_title: str) -> list:
        title_style = ParagraphStyle(
            "TitleStyle", parent=self.styles["Title"], fontSize=20, spaceAfter=4,
        )
        subtitle_style = ParagraphStyle(
            "Subtitle", parent=self.styles["Normal"], fontSize=10, textColor=colors.grey,
        )
        return [
            Paragraph(Config.APP_TITLE, title_style),
            Paragraph("Fraud Risk Assessment Report", subtitle_style),
            Paragraph(f"Job Title: <b>{job_title or 'N/A'}</b>", self.styles["Normal"]),
            Paragraph(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}", subtitle_style),
            Spacer(1, 0.6 * cm),
        ]

    def _build_verdict_section(self, prediction: dict) -> list:
        risk_level = prediction.get("risk_level", "Low")
        probability = prediction.get("fraud_probability", 0.0)
        verdict = "FRAUDULENT" if prediction.get("is_fraudulent") else "LEGITIMATE"

        table_data = [
            ["Verdict", verdict],
            ["Risk Level", risk_level],
            ["Fraud Probability", f"{probability * 100:.1f}%"],
        ]
        table = Table(table_data, colWidths=[6 * cm, 8 * cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F5F5F5")),
            ("TEXTCOLOR", (1, 1), (1, 1), _RISK_COLORS.get(risk_level, colors.black)),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
        ]))
        return [table, Spacer(1, 0.6 * cm)]

    def _build_factors_section(self, top_factors: list) -> list:
        elements = [Paragraph("Top Contributing Factors", self.styles["Heading2"])]

        if not top_factors:
            elements.append(Paragraph("No explainability data available.", self.styles["Normal"]))
            return elements + [Spacer(1, 0.6 * cm)]

        table_data = [["Feature", "Direction", "Impact"]]
        for factor in top_factors:
            table_data.append([
                str(factor.get("feature", "")),
                str(factor.get("direction", "")),
                f"{factor.get('impact', 0):+.4f}",
            ])

        table = Table(table_data, colWidths=[7 * cm, 4 * cm, 3 * cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#37474F")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFAFA")]),
        ]))
        elements.append(table)
        elements.append(Spacer(1, 0.6 * cm))
        return elements

    def _build_posting_details(self, job_posting: dict) -> list:
        elements = [Paragraph("Job Posting Details", self.styles["Heading2"])]
        display_fields = ["location", "employment_type", "required_experience",
                           "required_education", "industry", "function"]
        for field_name in display_fields:
            value = job_posting.get(field_name)
            if value:
                elements.append(Paragraph(f"<b>{field_name.replace('_', ' ').title()}:</b> {value}",
                                           self.styles["Normal"]))
        elements.append(Spacer(1, 0.6 * cm))
        return elements

    def _build_footer(self) -> list:
        note_style = ParagraphStyle("Note", parent=self.styles["Normal"], fontSize=8, textColor=colors.grey)
        return [Paragraph(
            "This report was generated automatically by HireSafe AI and is intended "
            "to assist human review, not replace it.", note_style,
        )]
