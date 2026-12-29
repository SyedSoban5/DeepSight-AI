
from io import BytesIO
from datetime import datetime

import cv2
import numpy as np

from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    KeepTogether
)


def image_to_buffer(image_array, convert_bgr=False):
    """Convert a NumPy image into an in-memory PNG."""

    array = np.asarray(image_array)

    if convert_bgr:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)

    image = PILImage.fromarray(array.astype(np.uint8))

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return buffer


def generate_pdf_report(
    filename,
    prediction,
    confidence,
    real_probability,
    fake_probability,
    original,
    heatmap,
    overlay
):

    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#2563EB"),
        fontSize=22,
        spaceAfter=10
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#1E40AF"),
        spaceBefore=15,
        spaceAfter=8
    )

    story = []

    # Title
    story.append(
        Paragraph("DeepSight AI", title_style)
    )

    story.append(
        Paragraph(
            "Deepfake Image Investigation Report",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 15))

    # Report information
    report_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    story.append(
        Paragraph("1. Investigation Information", heading_style)
    )

    information = [
        ["Field", "Details"],
        ["Image Filename", str(filename)],
        ["Investigation Date", report_time],
        ["Detection Model", "ResNet50"],
        ["Prediction", str(prediction)],
        ["Prediction Confidence", f"{confidence:.2f}%"]
    ]

    info_table = Table(
        information,
        colWidths=[2 * inch, 4 * inch]
    )

    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E40AF")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(info_table)
    story.append(Spacer(1, 15))

    # Probabilities
    story.append(
        Paragraph("2. Prediction Analysis", heading_style)
    )

    probabilities = [
        ["Metric", "Probability"],
        ["REAL", f"{real_probability:.2f}%"],
        ["FAKE", f"{fake_probability:.2f}%"]
    ]

    probability_table = Table(
        probabilities,
        colWidths=[3 * inch, 3 * inch]
    )

    probability_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E40AF")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(probability_table)
    story.append(Spacer(1, 15))

    # Visual explanation
    story.append(
        Paragraph("3. Visual Investigation", heading_style)
    )

    original_buffer = image_to_buffer(original)
    heatmap_buffer = image_to_buffer(
        heatmap,
        convert_bgr=True
    )
    overlay_buffer = image_to_buffer(overlay)

    original_pdf_image = Image(
        original_buffer,
        width=1.7 * inch,
        height=1.7 * inch
    )

    heatmap_pdf_image = Image(
        heatmap_buffer,
        width=1.7 * inch,
        height=1.7 * inch
    )

    overlay_pdf_image = Image(
        overlay_buffer,
        width=1.7 * inch,
        height=1.7 * inch
    )

    visual_table = Table([
        [
            original_pdf_image,
            heatmap_pdf_image,
            overlay_pdf_image
        ],
        [
            "Original Image",
            "Grad-CAM Heatmap",
            "Highlighted Overlay"
        ]
    ], colWidths=[2 * inch, 2 * inch, 2 * inch])

    visual_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTSIZE", (0, 1), (-1, 1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
    ]))

    story.append(visual_table)
    story.append(Spacer(1, 20))

    # Disclaimer
    story.append(
        Paragraph("4. Important Disclaimer", heading_style)
    )

    story.append(
        Paragraph(
            "This report contains predictions generated by an AI "
            "classification model. Prediction confidence is not a "
            "guarantee of authenticity. Grad-CAM visualizations show "
            "regions associated with the model's prediction and do "
            "not independently prove image manipulation. Results "
            "should be interpreted with additional investigation.",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Generated by DeepSight AI",
            styles["Italic"]
        )
    )

    document.build(story)

    pdf_buffer.seek(0)

    return pdf_buffer
