from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from tone_modeling_pipeline import (
    FRAME_SHIFT_SECONDS,
    dataset_summary,
    load_pitch_tracks,
    parse_k_values,
    run_pipeline,
)


OUTPUT_DIR = Path("outputs")
PDF_PATH = Path("tone_modeling_deep_dive_report.pdf")


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def fmt(value: object, digits: int = 3) -> str:
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def make_threshold_sensitivity_plot(segments: pd.DataFrame) -> pd.DataFrame:
    thresholds = [0.16, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
    rows: list[dict[str, object]] = []

    for threshold in thresholds:
        tones = []
        for row in segments.itertuples(index=False):
            if row.delta_st > threshold:
                tones.append("r")
            elif row.delta_st < -threshold:
                tones.append("f")
            else:
                tones.append("h" if row.mean_st >= 0 else "l")
        counts = pd.Series(tones).value_counts()
        rows.append(
            {
                "movement_threshold_st": threshold,
                "h": int(counts.get("h", 0)),
                "l": int(counts.get("l", 0)),
                "r": int(counts.get("r", 0)),
                "f": int(counts.get("f", 0)),
                "dynamic_fraction": float((counts.get("r", 0) + counts.get("f", 0)) / len(tones)),
            }
        )

    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(OUTPUT_DIR / "threshold_sensitivity.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    bottom = np.zeros(len(sensitivity))
    colors_by_tone = {"h": "#2f70b7", "l": "#6a8f3a", "r": "#d2842f", "f": "#b83a4b"}
    x = sensitivity["movement_threshold_st"].astype(str)
    for tone in ["h", "l", "r", "f"]:
        values = sensitivity[tone].to_numpy()
        ax.bar(x, values, bottom=bottom, label=tone, color=colors_by_tone[tone])
        bottom += values
    ax.set_title("Tone labels under different movement thresholds")
    ax.set_xlabel("Movement threshold in semitones")
    ax.set_ylabel("Number of regions")
    ax.legend(title="Tone", ncol=4, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "threshold_sensitivity.png", dpi=160)
    plt.close(fig)
    return sensitivity


def make_duration_delta_plot(segments: pd.DataFrame) -> None:
    colors_by_tone = {"h": "#2f70b7", "l": "#6a8f3a", "r": "#d2842f", "f": "#b83a4b"}
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for tone in ["h", "l", "r", "f"]:
        group = segments[segments["tone"] == tone]
        ax.scatter(
            group["duration_s"],
            group["delta_st"],
            s=20,
            alpha=0.70,
            color=colors_by_tone[tone],
            label=tone,
        )
    ax.axhline(0.16, color="#444444", linestyle="--", linewidth=1, label="+/-0.16 st")
    ax.axhline(-0.16, color="#444444", linestyle="--", linewidth=1)
    ax.set_title("Tone rule geometry: duration versus pitch movement")
    ax.set_xlabel("Segment duration (seconds)")
    ax.set_ylabel("Stylized pitch change, end - start (semitones)")
    ax.grid(alpha=0.25)
    ax.legend(title="Tone", loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "duration_delta_tone_geometry.png", dpi=160)
    plt.close(fig)


def story_styles() -> dict[str, ParagraphStyle]:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCenter",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=28,
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubtitleCenter",
            parent=styles["BodyText"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#47515c"),
            fontSize=11,
            leading=15,
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="H1x",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            spaceBefore=8,
            spaceAfter=10,
            textColor=colors.HexColor("#1f252b"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="H2x",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            spaceBefore=10,
            spaceAfter=6,
            textColor=colors.HexColor("#2f4f57"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Bodyx",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.2,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Smallx",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=10.8,
            textColor=colors.HexColor("#4f5b66"),
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            leading=10.5,
            textColor=colors.HexColor("#5c6773"),
            spaceBefore=3,
            spaceAfter=9,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CodeBlock",
            parent=styles["Code"],
            fontName="Courier",
            fontSize=7.8,
            leading=10,
            leftIndent=8,
            rightIndent=8,
            spaceBefore=5,
            spaceAfter=7,
        )
    )
    return styles


def p(text: str, styles: dict[str, ParagraphStyle], style: str = "Bodyx") -> Paragraph:
    return Paragraph(text, styles[style])


def bullets(items: list[str], styles: dict[str, ParagraphStyle]) -> ListFlowable:
    return ListFlowable(
        [ListItem(p(item, styles), bulletColor=colors.HexColor("#2f6f73")) for item in items],
        bulletType="bullet",
        leftIndent=14,
        bulletFontSize=7,
        spaceAfter=7,
    )


def table(data: list[list[object]], col_widths: list[float] | None = None, font_size: float = 7.8) -> Table:
    string_data = [[fmt(cell) for cell in row] for row in data]
    tbl = Table(string_data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf0f3")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1f252b")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 2.2),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cfd7df")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafb")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def image(path: Path, width: float, caption: str, styles: dict[str, ParagraphStyle]) -> list[object]:
    with PILImage.open(path) as im:
        img_w, img_h = im.size
    height = width * img_h / img_w
    return [Image(str(path), width=width, height=height), p(caption, styles, "Caption")]


def code_block(text: str, styles: dict[str, ParagraphStyle]) -> Preformatted:
    block = Preformatted(text.strip(), styles["CodeBlock"])
    return block


def page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#6b7680"))
    canvas.drawRightString(7.5 * inch, 0.42 * inch, f"Page {doc.page}")
    canvas.drawString(0.72 * inch, 0.42 * inch, "Tone modeling deep dive")
    canvas.restoreState()


def build_report() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    result = run_pipeline(output_dir=OUTPUT_DIR, make_plots=True)
    tracks = load_pitch_tracks("Pitch.zip")
    k_values = parse_k_values("k_values.txt")
    summary = dataset_summary(tracks, k_values)
    segments = result["segments"].copy()
    utterances = result["utterances"].copy()
    threshold_sensitivity = make_threshold_sensitivity_plot(segments)
    make_duration_delta_plot(segments)

    tone_counts = segments["tone"].value_counts().reindex(["h", "l", "r", "f"]).fillna(0).astype(int)
    prominent_count = int(segments["pitch_prominent"].sum())
    segment_pca_total = float(np.sum(result["segment_pca_explained"]))
    utterance_pca_total = float(np.sum(result["utterance_pca_explained"]))

    styles = story_styles()
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        rightMargin=0.62 * inch,
        leftMargin=0.62 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.62 * inch,
        title="Tone Modeling Deep Dive Report",
        author="Generated from local IASNLP repository",
    )
    story: list[object] = []
    full_width = 7.25 * inch
    half_width = 3.45 * inch

    story.append(p("Tone Modeling From Stylized Pitch Contours", styles, "TitleCenter"))
    story.append(
        p(
            "Beginner-to-expert teaching report with math, implementation details, and real results from the local repository.",
            styles,
            "SubtitleCenter",
        )
    )
    story.append(
        table(
            [
                ["Item", "Real result from this repo"],
                ["Pitch files", summary["pitch_files"]],
                ["Total duration represented", f"{summary['total_seconds']:.2f} seconds"],
                ["Voiced duration", f"{summary['voiced_seconds']:.2f} seconds"],
                ["Modeled regions", summary["segments"]],
                ["Pitch median", f"{summary['pitch_median_hz']:.2f} Hz"],
                ["Pitch 5th to 95th percentile", f"{summary['pitch_p05_hz']:.2f} Hz to {summary['pitch_p95_hz']:.2f} Hz"],
                ["Pitch-prominent regions", f"{prominent_count} of {len(segments)} ({pct(prominent_count / len(segments))})"],
                ["Segment PCA variance in first two axes", pct(segment_pca_total)],
                ["Utterance PCA variance in first two axes", pct(utterance_pca_total)],
            ],
            col_widths=[2.4 * inch, 4.6 * inch],
            font_size=8.4,
        )
    )
    story.append(Spacer(1, 0.12 * inch))
    story.append(
        p(
            "Important research caveat: the repository contains pitch tracks and segment/K metadata, not raw speech audio or manual ground-truth tone labels. Therefore this report gives an unsupervised and rule-based tonal analysis. It does not claim supervised accuracy.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(p("1. The intuition first", styles, "H1x"))
    story.append(
        p(
            "A pitch contour is a time series that follows how high or low the speaker's voice is over time. In speech science this is usually the fundamental frequency, F0. The local pitch files store one F0 value every 10 ms. Positive values are voiced pitch in Hertz; zero means the frame is unvoiced.",
            styles,
        )
    )
    story.append(
        p(
            "The scientific problem is that speakers do not share the same raw pitch range. A similar emphasis pattern can be spoken around 100 Hz by one speaker and around 220 Hz by another. So the pipeline tries to keep relative movement, such as rising or falling, while reducing dependence on raw speaker range.",
            styles,
        )
    )
    story.append(bullets(
        [
            "Beginner view: detect whether the voice goes up, goes down, stays high, or stays low.",
            "Intermediate view: convert raw Hz into a speaker-normalized pitch scale, simplify the contour, then classify movement.",
            "Research view: estimate a compact, speaker-independent representation of tonal events and compare those events in low-dimensional feature spaces.",
        ],
        styles,
    ))
    story.append(p("The whole pipeline in one line", styles, "H2x"))
    story.append(
        code_block(
            """
speech or pitch file -> F0 frames -> voicing mask -> speaker normalization
-> voiced regions -> DP piecewise polynomial stylization
-> tone labels and prominence features -> compact vectors -> PCA/t-SNE
            """,
            styles,
        )
    )

    story.append(p("2. Notation used in the math", styles, "H1x"))
    story.append(
        table(
            [
                ["Symbol", "Meaning"],
                ["i", "Frame index. One frame is 10 ms in this project."],
                ["Delta t", "Frame shift, 0.01 seconds."],
                ["x_i", "Raw pitch at frame i in Hz. x_i = 0 means unvoiced."],
                ["v_i", "Voicing mask. v_i = 1 if x_i > 0, else 0."],
                ["r_u", "Reference pitch for utterance u, implemented as median voiced F0."],
                ["y_i", "Speaker-normalized pitch in semitones."],
                ["s = (a, b)", "A voiced region from start frame a to end frame b."],
                ["K", "Number of polynomial pieces used to stylize one region."],
                ["p", "Polynomial order. The pipeline defaults to p = 1, a line segment."],
                ["z_i", "Stylized normalized pitch after polynomial fitting."],
            ],
            col_widths=[1.25 * inch, 5.9 * inch],
        )
    )

    story.append(p("3. Data representation", styles, "H1x"))
    story.append(
        p(
            "Each pitch file is a sequence of numbers. With a 10 ms frame shift, frame i corresponds approximately to time t_i = i * 0.01 seconds. If a file has N frames, it covers about N * 0.01 seconds.",
            styles,
        )
    )
    story.append(code_block("X = [x_0, x_1, ..., x_{N-1}],   x_i in Hz,   Delta t = 0.01 s", styles))
    story.append(
        table(
            [
                ["Dataset property", "Value"],
                ["Pitch files", summary["pitch_files"]],
                ["Total frames", summary["total_frames"]],
                ["Mean frames per file", f"{summary['mean_frames_per_file']:.2f}"],
                ["Voiced frames", summary["voiced_frames"]],
                ["Pitch min / median / max", f"{summary['pitch_min_hz']:.2f} / {summary['pitch_median_hz']:.2f} / {summary['pitch_max_hz']:.2f} Hz"],
            ],
            col_widths=[2.6 * inch, 4.4 * inch],
        )
    )
    story.extend(image(OUTPUT_DIR / "example_stylization.png", full_width, "Example from Pitch/1a.txt. Grey is normalized pitch; red is the stylized contour used for tone modeling.", styles))
    story.append(PageBreak())

    story.append(p("4. Voicing and missing values", styles, "H1x"))
    story.append(
        p(
            "Pitch is physically meaningful only for voiced speech. The pitch tracker stores unvoiced frames as zero. For analysis, zeros are treated as missing pitch, not as real low pitch.",
            styles,
        )
    )
    story.append(code_block(
        """
v_i = 1 if x_i > 0 else 0
raw voiced pitch = {x_i : v_i = 1}
unvoiced frames are excluded from pitch-level statistics
        """,
        styles,
    ))
    story.append(
        p(
            "During polynomial fitting we need a contiguous numeric curve inside a voiced region. If a few missing values occur inside a region, the implementation linearly interpolates them only for fitting. This avoids making the polynomial solver fail. The original raw voicing information is still kept as a feature called voiced_fraction.",
            styles,
        )
    )

    story.append(p("5. Speaker normalization", styles, "H1x"))
    story.append(
        p(
            "Raw Hz is not directly comparable across speakers. The pipeline converts pitch to semitone deviation from each utterance's median voiced pitch. A semitone is a musical/logarithmic unit. This is useful because human pitch perception and many intonation differences are closer to logarithmic than linear in Hz.",
            styles,
        )
    )
    story.append(code_block(
        """
r_u = median({x_i : x_i > 0}) for one utterance u
y_i = 12 * log2(x_i / r_u), if x_i > 0
y_i = missing, if x_i = 0
        """,
        styles,
    ))
    story.append(
        p(
            "Interpretation: y_i = 0 means the current frame is at the utterance median. y_i = +12 means one octave above the median. y_i = -12 means one octave below the median. After this conversion, the model works with relative pitch height and movement.",
            styles,
        )
    )

    story.append(p("6. Segment boundaries and K", styles, "H1x"))
    story.append(
        p(
            "The file k_values.txt gives regions inside each pitch file. Each row has a start frame, end frame, estimated K, and used K. K is the number of polynomial pieces used to approximate that region. A larger K means the contour is allowed to bend more.",
            styles,
        )
    )
    k_dist = k_values["k_used"].value_counts().sort_index()
    story.append(
        table(
            [["K_used", "Number of regions", "Fraction"]]
            + [[int(k), int(count), pct(count / len(k_values))] for k, count in k_dist.items()],
            col_widths=[1.4 * inch, 2.0 * inch, 1.6 * inch],
        )
    )
    story.extend(image(OUTPUT_DIR / "k_distribution.png", half_width * 1.55, "Most regions are represented with K = 1, so most local contours are modeled as a single line.", styles))
    story.append(PageBreak())

    story.append(p("7. Piecewise polynomial stylization", styles, "H1x"))
    story.append(
        p(
            "Stylization is the step that turns a noisy pitch track into a simpler shape. The paper in the repository frames this as an optimization problem: among all possible ways to divide the contour into K pieces and fit polynomial functions, choose the one with the smallest squared error.",
            styles,
        )
    )
    story.append(p("7.1 Fixed segment least squares", styles, "H2x"))
    story.append(
        p(
            "Suppose we already know a local boundary from frame a to frame b. Let n be the number of frames in that local piece. For a polynomial of order p, create a design matrix V. For p = 1, every row is [1, tau], where tau is normalized time from 0 to 1 inside the piece.",
            styles,
        )
    )
    story.append(code_block(
        """
For one candidate piece:
  z_i = theta_0 + theta_1 * tau_i + ... + theta_p * tau_i^p

Matrix form:
  y = V theta + error

Least-squares solution:
  theta_hat = (V^T V)^(-1) V^T y

Candidate cost:
  C(a, b) = sum_i (y_i - z_i)^2
        """,
        styles,
    ))
    story.append(p("7.2 Dynamic programming over boundaries", styles, "H2x"))
    story.append(
        p(
            "The hard part is not only fitting a line; it is choosing the best boundaries. Dynamic programming solves this by reusing smaller optimal solutions. D[k, b] means the minimum squared error for modeling frames up to b with k pieces.",
            styles,
        )
    )
    story.append(code_block(
        """
D(1, b) = C(0, b)
D(k, b) = min_a [ D(k - 1, a - 1) + C(a, b) ]

Backtracking the minimizing a values gives the piece boundaries.
        """,
        styles,
    ))
    story.append(
        p(
            "The original paper also includes continuity constraints at boundaries. The implemented analysis pipeline uses a transparent unconstrained segmented least-squares core. That keeps the fitted pieces easy to inspect and is sufficient for exploratory tone modeling. If the next research step is synthesis quality, continuity constraints should be added.",
            styles,
        )
    )

    story.append(p("8. Tone classification math", styles, "H1x"))
    story.append(
        p(
            "After stylization, each region has a clean curve z. We summarize the region by its first valid stylized value, last valid stylized value, duration, average level, and movement.",
            styles,
        )
    )
    story.append(code_block(
        """
T = (end_frame - start_frame + 1) * Delta t
Delta z = z_last - z_first
slope a = Delta z / T
movement slope threshold = delta / T

Equivalent decision:
  if Delta z >  delta: tone = r
  if Delta z < -delta: tone = f
  otherwise:
      if mean(z) >= 0: tone = h
      else:            tone = l
        """,
        styles,
    ))
    story.append(
        p(
            "The current run uses delta = 0.16 semitones. Because this is a small movement threshold, most regions become dynamic rising or falling labels rather than level high or low labels.",
            styles,
        )
    )
    story.append(
        table(
            [["Tone", "Count", "Fraction", "Meaning"]]
            + [
                ["h", tone_counts["h"], pct(tone_counts["h"] / len(segments)), "Level and high"],
                ["l", tone_counts["l"], pct(tone_counts["l"] / len(segments)), "Level and low"],
                ["r", tone_counts["r"], pct(tone_counts["r"] / len(segments)), "Rising movement"],
                ["f", tone_counts["f"], pct(tone_counts["f"] / len(segments)), "Falling movement"],
            ],
            col_widths=[0.8 * inch, 1.1 * inch, 1.1 * inch, 3.8 * inch],
        )
    )
    story.extend(image(OUTPUT_DIR / "tone_distribution.png", half_width * 1.45, "Estimated tone counts using delta = 0.16 semitones.", styles))
    story.append(PageBreak())

    story.append(p("9. Why threshold matters", styles, "H1x"))
    story.append(
        p(
            "The movement threshold is a modeling assumption. Smaller thresholds call tiny pitch changes rising/falling. Larger thresholds reserve rising/falling labels for stronger pitch movement. The same stylized contours can therefore yield different label inventories.",
            styles,
        )
    )
    story.extend(image(OUTPUT_DIR / "threshold_sensitivity.png", full_width * 0.88, "Sensitivity of tone labels to the movement threshold. This should be tuned against human labels when annotations become available.", styles))
    story.append(
        table(
            [["Threshold st", "h", "l", "r", "f", "Dynamic fraction"]]
            + [
                [
                    row.movement_threshold_st,
                    int(row.h),
                    int(row.l),
                    int(row.r),
                    int(row.f),
                    pct(row.dynamic_fraction),
                ]
                for row in threshold_sensitivity.itertuples(index=False)
            ],
            col_widths=[1.1 * inch, 0.72 * inch, 0.72 * inch, 0.72 * inch, 0.72 * inch, 1.45 * inch],
        )
    )
    story.extend(image(OUTPUT_DIR / "duration_delta_tone_geometry.png", full_width * 0.88, "The tone rule is almost a threshold on end-to-start pitch change. Duration affects slope, but delta/T compared to delta_threshold/T cancels to a delta threshold.", styles))
    story.append(PageBreak())

    story.append(p("10. Pitch-prominence proxy", styles, "H1x"))
    story.append(
        p(
            "Prominence means that a syllable or region stands out. True prominence is multimodal: pitch, duration, loudness, spectral clarity, and linguistic position can all matter. The current repository only has pitch tracks, so the report uses a pitch-only proxy. Treat it as an exploratory signal, not a final prominence label.",
            styles,
        )
    )
    story.append(code_block(
        """
For each region compute robust z-scores:
  z_max     from max normalized pitch
  z_range   from pitch range
  z_delta   from pitch movement
  z_slope   from slope magnitude
  z_duration from duration

score = 0.35*z_max + 0.25*z_range
        + 0.20*abs(z_delta) + 0.10*abs(z_slope)
        + 0.10*z_duration

pitch_prominent = score >= 80th percentile
        """,
        styles,
    ))
    story.append(
        p(
            f"Real result: {prominent_count} of {len(segments)} regions are marked pitch-prominent, about {pct(prominent_count / len(segments))}.",
            styles,
        )
    )
    story.extend(image(OUTPUT_DIR / "pitch_prominence_distribution.png", full_width * 0.84, "Distribution of the pitch-prominence score. Red bars are regions above the 80th percentile cutoff.", styles))
    top_prominent = segments.sort_values("pitch_prominence_score", ascending=False).head(8)
    story.append(
        table(
            [["File", "Seg", "Tone", "Start s", "End s", "Range st", "Delta st", "Score"]]
            + [
                [
                    row.file,
                    int(row.segment),
                    row.tone,
                    row.start_s,
                    row.end_s,
                    row.range_st,
                    row.delta_st,
                    row.pitch_prominence_score,
                ]
                for row in top_prominent.itertuples(index=False)
            ],
            col_widths=[1.25 * inch, 0.45 * inch, 0.45 * inch, 0.65 * inch, 0.65 * inch, 0.7 * inch, 0.7 * inch, 0.7 * inch],
            font_size=7.2,
        )
    )

    story.append(p("11. Compact representations", styles, "H1x"))
    story.append(
        p(
            "A single region is represented by numeric features: duration, K, voiced fraction, start and end level, pitch movement, slope, mean level, range, and prominence score. A full file is represented by summary features: tone proportions, tone transitions, average movement, and prominence fraction.",
            styles,
        )
    )
    story.append(code_block(
        """
Segment vector example:
  [duration, K, voiced_fraction, start_st, end_st,
   delta_st, slope_st_per_s, mean_st, range_st, prominence_score]

Utterance vector example:
  [num_segments, mean_duration, prominent_fraction,
   fraction_h, fraction_l, fraction_r, fraction_f,
   transition_hh, transition_hr, ..., transition_ff]
        """,
        styles,
    ))
    seg_stats = segments[["duration_s", "k_used", "voiced_fraction", "delta_st", "slope_st_per_s", "range_st", "pitch_prominence_score"]].describe().loc[["mean", "std", "min", "50%", "max"]]
    story.append(
        table(
            [["Feature", "Mean", "Std", "Min", "Median", "Max"]]
            + [
                [
                    col,
                    seg_stats.loc["mean", col],
                    seg_stats.loc["std", col],
                    seg_stats.loc["min", col],
                    seg_stats.loc["50%", col],
                    seg_stats.loc["max", col],
                ]
                for col in seg_stats.columns
            ],
            col_widths=[1.65 * inch, 0.86 * inch, 0.86 * inch, 0.86 * inch, 0.86 * inch, 0.86 * inch],
            font_size=7.2,
        )
    )
    story.append(PageBreak())

    story.append(p("12. PCA: what the axes mean", styles, "H1x"))
    story.append(
        p(
            "PCA is a linear method for finding the directions of greatest variation in the feature matrix. Before PCA, each feature is standardized so that large-unit features do not dominate.",
            styles,
        )
    )
    story.append(code_block(
        """
Given feature matrix X:
  X_std[:, j] = (X[:, j] - mean_j) / std_j
  covariance S = (X_std^T X_std) / (n - 1)
  eigenvectors of S are principal directions
  PC scores = X_std * eigenvectors
        """,
        styles,
    ))
    story.append(
        p(
            f"Real segment result: PC1 explains {pct(result['segment_pca_explained'][0])}, PC2 explains {pct(result['segment_pca_explained'][1])}, together {pct(segment_pca_total)}. Real utterance result: PC1 and PC2 together explain {pct(utterance_pca_total)}.",
            styles,
        )
    )
    story.extend(image(OUTPUT_DIR / "segment_pca.png", half_width * 1.55, "Segment-level PCA colored by tone label. Falling and rising regions separate partly because delta and slope are strong features.", styles))
    story.extend(image(OUTPUT_DIR / "utterance_pca.png", half_width * 1.55, "Utterance-level PCA. Each point is one pitch file; color shows the fraction of pitch-prominent regions.", styles))
    story.append(PageBreak())

    story.append(p("13. t-SNE: local neighborhoods", styles, "H1x"))
    story.append(
        p(
            "t-SNE is a nonlinear visualization method. It tries to keep nearby points nearby after projecting to two dimensions. It is useful for visual exploration, but distances between far-away clusters should not be overinterpreted.",
            styles,
        )
    )
    story.append(code_block(
        """
High-level idea:
  1. Convert pairwise distances in original feature space into neighbor probabilities.
  2. Place points in 2D.
  3. Move 2D points until neighbor probabilities are similar.

Use t-SNE for pattern discovery, not as proof of class separability.
        """,
        styles,
    ))
    story.extend(image(OUTPUT_DIR / "segment_tsne.png", full_width * 0.88, "Segment-level t-SNE generated from the real segment feature matrix.", styles))

    story.append(p("14. Evaluation when labels are available", styles, "H1x"))
    story.append(
        p(
            "The local tone-modeling document proposes Levenshtein distance for sequence evaluation. This is appropriate because predicted and reference tone sequences may differ in length. The distance counts substitutions, insertions, and deletions.",
            styles,
        )
    )
    story.append(code_block(
        """
Reference:  G = [g_1, g_2, ..., g_M]
Prediction: P = [p_1, p_2, ..., p_N]

D(i, j) = min(
  D(i - 1, j) + 1,                 deletion
  D(i, j - 1) + 1,                 insertion
  D(i - 1, j - 1) + cost           substitution/match
)

cost = 0 if g_i = p_j else 1
Tone error rate = edit_distance / number_of_reference_tones
        """,
        styles,
    ))
    story.append(
        p(
            "Because this repository has no manual reference labels, this report does not compute a tone error rate. The next research milestone is to add aligned syllable/tone labels and tune the movement threshold against them.",
            styles,
        )
    )
    story.append(PageBreak())

    story.append(p("15. What an intern should remember", styles, "H1x"))
    story.append(bullets(
        [
            "Pitch/F0 is a time series of voiced vibration frequency, not a value for every sound.",
            "Zeros in these files mean unvoiced, not low pitch.",
            "Raw Hz is speaker-dependent; semitone normalization makes contours more comparable.",
            "Stylization removes micro-fluctuations while preserving broad tonal shape.",
            "DP finds low-error polynomial boundaries rather than guessing them uniformly.",
            "Tone labels here are rule-based: movement first, level second.",
            "Prominence here is only pitch-based because the repo lacks energy and raw audio.",
            "PCA explains linear variance; t-SNE shows local neighborhoods and should be interpreted cautiously.",
            "Without ground-truth labels, the right result is an analysis pipeline, not an accuracy claim.",
        ],
        styles,
    ))
    story.append(p("16. Recommended next research steps", styles, "H1x"))
    story.append(bullets(
        [
            "Add raw speech recordings and extract F0 with Praat, RAPT, pyworld, or librosa.pyin using the same 10 ms hop.",
            "Add syllable boundaries and manual prominence/tone annotations.",
            "Tune the movement threshold delta by validation against human labels.",
            "Add intensity and duration features for a stronger prominence model.",
            "Implement the continuity-constrained DP variant from the paper for closer paper fidelity.",
            "Report Levenshtein tone error rate and per-tone confusion once labels exist.",
            "If speaker IDs are available, evaluate speaker independence by training on some speakers and testing on held-out speakers.",
        ],
        styles,
    ))
    story.append(p("Generated artifacts", styles, "H2x"))
    story.append(
        table(
            [
                ["Artifact", "Purpose"],
                ["tone_modeling_pipeline.py", "Reusable implementation of loading, normalization, stylization, tone labeling, features, PCA, and plots."],
                ["tone_modeling_end_to_end.ipynb", "Executed notebook with embedded analysis images."],
                ["outputs/segment_features.csv", "One row per modeled region."],
                ["outputs/utterance_representations.csv", "One compact vector per pitch file."],
                ["tone_modeling_deep_dive_report.pdf", "This teaching report."],
            ],
            col_widths=[2.2 * inch, 4.8 * inch],
        )
    )

    doc.build(story, onFirstPage=page_number, onLaterPages=page_number)
    print(f"Wrote {PDF_PATH.resolve()}")


if __name__ == "__main__":
    build_report()
