import cv2
import numpy as np
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import Table, TableStyle
from reportlab.lib.utils import ImageReader


def _np_gray_to_png_bytes(img_gray_2d: np.ndarray) -> bytes:
    """Convert 2D gray numpy image to PNG bytes."""
    if img_gray_2d is None:
        return b""
    if img_gray_2d.dtype != np.uint8:
        img_gray_2d = np.clip(img_gray_2d, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img_gray_2d)
    return buf.tobytes() if ok else b""


def _np_rgb_to_png_bytes(img_rgb: np.ndarray) -> bytes:
    """Convert RGB numpy image to PNG bytes."""
    if img_rgb is None:
        return b""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    return buf.tobytes() if ok else b""


def _birads_to_index(birads_text: str) -> int:
    """Convert BIRADS text to bar index."""
    if not birads_text:
        return 1
    if "BIRADS 2" in birads_text:
        return 2
    if "BIRADS 3" in birads_text:
        return 3
    if "BIRADS 4" in birads_text:
        return 4
    if "BIRADS 5" in birads_text:
        return 5
    # default
    return 1


def _draw_birads_bar(c: canvas.Canvas, x, y, w, h, active_idx: int):
    """Draw BI-RADS bar 0..5 with a marker."""
    labels = ["0", "1", "2", "3", "4", "5"]
    bar_colors = [colors.lightgrey, colors.green, colors.green, colors.yellow, colors.orange, colors.red]

    box_w = w / 6.0
    for i in range(6):
        c.setFillColor(bar_colors[i])
        c.rect(x + i * box_w, y, box_w, h, fill=1, stroke=1)
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 10)
        c.drawCentredString(x + i * box_w + box_w / 2, y + h / 2 - 4, labels[i])

    # marker triangle
    if 0 <= active_idx <= 5:
        tri_x = x + active_idx * box_w + box_w / 2
        c.setFillColor(colors.black)
        c.setStrokeColor(colors.black)
        c.line(tri_x, y + h + 8, tri_x - 6, y + h + 18)
        c.line(tri_x, y + h + 8, tri_x + 6, y + h + 18)
        c.line(tri_x - 6, y + h + 18, tri_x + 6, y + h + 18)


def build_pdf_report(
    patient_info: dict,
    img_raw_gray: np.ndarray,
    overlay_rgb: np.ndarray,
    res: dict,
    created_time: str,
    duct_result: dict = None,
) -> bytes:
    """
    Create 1-page BI-RADS style PDF report.
    Returns PDF bytes.
    """
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    W, H = A4

    # =======================
    # HEADER
    # =======================
    c.setFont("Helvetica-Bold", 14)
    c.setFillColor(colors.black)
    c.drawString(2 * cm, H - 2 * cm, "BI-RADS Score for Ultrasound - Final Report")
    c.setStrokeColor(colors.black)
    c.line(2 * cm, H - 2.2 * cm, W - 2 * cm, H - 2.2 * cm)

    # =======================
    # PATIENT INFO
    # =======================
    c.setFont("Helvetica-Bold", 11)
    c.drawString(2 * cm, H - 3.2 * cm, "Patient Information")
    c.setFont("Helvetica", 9)

    lines = [
        ("Patient Name", patient_info.get("name", "")),
        ("Patient ID", patient_info.get("pid", "")),
        ("Age", patient_info.get("age", "")),
        ("Scan Date/Time", created_time),
        ("Notes", patient_info.get("notes", "")),
    ]

    y = H - 3.8 * cm
    for k, v in lines:
        c.setFont("Helvetica-Bold", 9)
        c.drawString(2 * cm, y, f"{k}:")
        c.setFont("Helvetica", 9)
        c.drawString(6 * cm, y, str(v)[:70])
        y -= 0.55 * cm

    c.setStrokeColor(colors.grey)
    c.line(2 * cm, y, W - 2 * cm, y)
    y -= 0.8 * cm

    # =======================
    # IMAGES
    # =======================
    c.setFont("Helvetica-Bold", 11)
    c.drawString(2 * cm, y, "Ultrasound Scan & Segmentation")
    y -= 0.5 * cm

    raw_png = _np_gray_to_png_bytes(cv2.resize(img_raw_gray, (512, 512)))
    ov_png = _np_rgb_to_png_bytes(cv2.resize(overlay_rgb, (512, 512)))

    img_w = 7.6 * cm
    img_h = 7.6 * cm

    if raw_png:
        c.drawImage(ImageReader(BytesIO(raw_png)), 2 * cm, y - img_h, width=img_w, height=img_h, mask="auto")
        c.setFont("Helvetica", 9)
        c.drawString(2 * cm, y - img_h - 0.35 * cm, "Original Scan")

    if ov_png:
        c.drawImage(ImageReader(BytesIO(ov_png)), 10.2 * cm, y - img_h, width=img_w, height=img_h, mask="auto")
        c.setFont("Helvetica", 9)
        c.drawString(10.2 * cm, y - img_h - 0.35 * cm, "Mask Overlay (Green)")

    y = y - img_h - 1.2 * cm

    # =======================
    # OUTCOME
    # =======================
    c.setFont("Helvetica-Bold", 11)
    c.drawString(2 * cm, y, "Outcome")
    y -= 0.6 * cm

    if res is None:
        outcome = "Normal / Healthy Tissue (No lesion detected)"
        birads_text = "BIRADS 1 (Negative)"
        note = "LOW RISK"
        active = 1
    else:
        outcome = res.get("Status", "Lesion Detected")
        birads_text = res.get("BIRADS", "")
        note = "BENIGN-LIKE PATTERN"
        active = _birads_to_index(birads_text)

    c.setFont("Helvetica", 10)
    c.drawString(2 * cm, y, f"Result: {outcome}")
    y -= 0.55 * cm
    c.drawString(2 * cm, y, f"Classification: {birads_text}")
    y -= 0.55 * cm
    c.drawString(2 * cm, y, f"Clinical Note: {note}")
    y -= 0.9 * cm

    # =======================
    # BI-RADS BAR
    # =======================
    c.setFont("Helvetica-Bold", 10)
    c.drawString(2 * cm, y, "BI-RADS Scale (0-5)")
    y -= 0.45 * cm
    _draw_birads_bar(c, x=2 * cm, y=y, w=12 * cm, h=0.9 * cm, active_idx=active)
    y -= 1.5 * cm

    # =======================
    # DILATED DUCT DETECTION
    # =======================
    c.setFont("Helvetica-Bold", 11)
    c.drawString(2 * cm, y, "Dilated Duct Detection")
    y -= 0.55 * cm

    if duct_result:
        duct_status = duct_result.get("Dilated Ducts", "Not Detected")
        duct_conf   = duct_result.get("Duct Confidence", "Low")
        duct_count  = duct_result.get("Duct Count", 0)
    else:
        duct_status = "Not Detected"
        duct_conf   = "Low"
        duct_count  = 0

    # Color-coded status
    if duct_status == "Detected":
        c.setFillColor(colors.red)
    else:
        c.setFillColor(colors.darkgreen)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(2 * cm, y, f"Status: {duct_status}")
    c.setFillColor(colors.black)
    y -= 0.5 * cm

    c.setFont("Helvetica", 9)
    c.drawString(2 * cm, y, f"Detection Confidence: {duct_conf}")
    y -= 0.45 * cm
    c.drawString(2 * cm, y, f"Tubular Candidates Found: {duct_count}")
    y -= 0.45 * cm

    note_text = (
        "Dilated ducts are anechoic tubular structures. "
        "Detection is based on morphological image analysis. Clinical correlation is advised."
    )
    c.setFont("Helvetica-Oblique", 8)
    c.setFillColor(colors.grey)
    c.drawString(2 * cm, y, note_text[:105])
    c.setFillColor(colors.black)
    y -= 0.9 * cm

    # =======================
    # PARAMETERS TABLE
    # =======================
    c.setFont("Helvetica-Bold", 11)
    c.drawString(2 * cm, y, "Morphological Parameters")
    y -= 0.4 * cm

    if res is None:
        table_data = [["Feature", "Value"], ["—", "No lesion region detected"]]
    else:
        table_data = [
            ["Feature", "Value"],
            ["Area", res.get("Area", "")],
            ["Length", res.get("Length", "")],
            ["Width", res.get("Width", "")],
            ["Density", str(res.get("Density", ""))],
            ["Compactness", str(res.get("Compactness", ""))],
            ["Orientation", res.get("Orientation", "")],
            ["Shape", res.get("Shape", "")],
            ["Margins", res.get("Margins", "")],
            ["Benign-like Score", f"{res.get('Prob', '')}%"],
            ["Dilated Ducts", duct_result.get("Dilated Ducts", "N/A") if duct_result else "N/A"],
        ]

    tbl = Table(table_data, colWidths=[6 * cm, 8 * cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    tbl_w, tbl_h = tbl.wrapOn(c, W - 4 * cm, 8 * cm)
    tbl.drawOn(c, 2 * cm, y - tbl_h)
    y = y - tbl_h - 0.8 * cm

    # =======================
    # DISCLAIMER
    # =======================
    c.setFont("Helvetica-Bold", 10)
    c.drawString(2 * cm, y, "Disclaimer")
    y -= 0.45 * cm
    c.setFont("Helvetica", 8)

    disclaimer = (
        "This report is generated by an AI-based research prototype for educational purposes. "
        "It does NOT replace clinical diagnosis. Final interpretation must be done by a qualified doctor."
    )

    max_chars = 105
    for i in range(0, len(disclaimer), max_chars):
        c.drawString(2 * cm, y, disclaimer[i:i + max_chars])
        y -= 0.4 * cm

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.read()