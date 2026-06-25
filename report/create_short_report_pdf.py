from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "iasnlp_tone_modeling_report_preview.pdf"


def styles():
    base = getSampleStyleSheet()
    base.add(
        ParagraphStyle(
            name="TitleX",
            parent=base["Title"],
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            spaceAfter=8,
        )
    )
    base.add(
        ParagraphStyle(
            name="BodyX",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=12.2,
            spaceAfter=6,
        )
    )
    base.add(
        ParagraphStyle(
            name="H1X",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=12.2,
            leading=15,
            spaceBefore=8,
            spaceAfter=4,
        )
    )
    base.add(
        ParagraphStyle(
            name="SmallX",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.8,
            leading=9.5,
            textColor=colors.HexColor("#52606d"),
        )
    )
    return base


def p(text: str, st, name: str = "BodyX") -> Paragraph:
    return Paragraph(text, st[name])


def table(data, widths=None):
    tbl = Table(data, colWidths=widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f5")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("LEADING", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#ccd5dd")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return tbl


def scaled_image(path: Path, width: float) -> Image:
    with PILImage.open(path) as im:
        w, h = im.size
    return Image(str(path), width=width, height=width * h / w)


def build():
    st = styles()
    seg = pd.read_csv(ROOT / "outputs" / "segment_features.csv")
    data = [
        ["Metric", "Value"],
        ["Pitch files", "233"],
        ["Modeled regions", "909"],
        ["Total / voiced duration", "342.49 s / 171.51 s"],
        ["Tone counts", "f=562, r=309, h=21, l=17"],
        ["Pitch-prominent candidates", "182 / 909 (20.0%)"],
        ["Segment PCA variance, PC1+PC2", "59.7%"],
        ["Main caveat", "No manual labels; results are descriptive, not accuracy."],
    ]

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        leftMargin=0.58 * inch,
        rightMargin=0.58 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.48 * inch,
        title="IASNLP Tone Modeling Short Report Preview",
    )

    story = [
        p("Speaker-Normalized Tone Modeling from Stylized Pitch Contours", st, "TitleX"),
        p("<b>Abstract.</b> Pitch contours encode emphasis, prominence, and tonal movement, but raw F0 varies across speakers. We normalize pitch into semitone deviation, stylize voiced regions with piecewise polynomial fitting, assign compact tone labels, and visualize speaker-normalized representations. On 233 pitch files, the pipeline models 909 regions and identifies interpretable rising/falling patterns and pitch-prominence candidates. The current results are descriptive because manual tone labels are not yet available.", st),
        p("1. Problem", st, "H1X"),
        p("The aim is to preserve tonal shape while reducing speaker-specific pitch range effects. Raw pitch is converted from Hertz to relative semitones using each file's median voiced pitch. Unvoiced frames are treated as missing pitch, not low pitch.", st),
        p("2. Method", st, "H1X"),
        p("For each voiced region, the pipeline fits a stylized contour by minimizing squared error between normalized pitch and a piecewise polynomial approximation. With degree 1, each piece is a line. The resulting stylized region is labeled rising, falling, high, or low using end-to-start movement and mean level.", st),
        p("3. Results", st, "H1X"),
        table(data, widths=[2.0 * inch, 4.5 * inch]),
        Spacer(1, 0.1 * inch),
        scaled_image(ROOT / "outputs" / "report_key_results.png", 6.7 * inch),
        p("Figure: Key outputs: tone distribution, stylization complexity, segment PCA, and threshold sensitivity.", st, "SmallX"),
        p("4. Insights", st, "H1X"),
        p("Most regions are simple: 654/909 use K=1, meaning a single line often captures local tonal movement after segmentation. With the default threshold of 0.16 semitones, dynamic labels dominate: 95.8% of regions are rising or falling. This reveals that threshold calibration is central; increasing the threshold produces many more level high/low labels. PCA separates many rising and falling regions because movement, slope, and range dominate the compact features.", st),
        p("5. Future Work", st, "H1X"),
        p("Add raw audio, energy and duration features, syllable boundaries, and human tone/prominence annotations. Tune the movement threshold against labels and evaluate tone sequences using Levenshtein distance. Use speaker-held-out evaluation once speaker metadata is available.", st),
        p("Note: this is a preview PDF. For submission, paste the LaTeX draft into the official ACL template and replace the repository footnote with the final GitHub URL.", st, "SmallX"),
    ]
    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    build()
