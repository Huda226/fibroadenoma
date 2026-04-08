import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime
from skimage import measure

from preprocessing import process_image
from segmentation import get_segmentation_unet
from classification import (
    load_mobilenet,
    crop_roi_from_mask,
    classify_roi_no_normal,
)
from features import calculate_diagnosis
from report_pdf import build_pdf_report

from storage import (
    save_pdf_report,
    list_patients,
    list_patient_reports,
    read_report_bytes,
    delete_patient_folder,
    delete_report_file,
)

# -------------------------
# Streamlit config
# -------------------------
st.set_page_config(page_title="Breast US AI System", layout="wide")
st.title("🩺 Breast Ultrasound AI System")

# -------------------------
# Weights
# -------------------------
UNET_WEIGHTS = "weights/unet_best.pth"
MOBILENET_WEIGHTS = "weights/mobilenetv2_best.pth"

if not os.path.exists(UNET_WEIGHTS):
    st.error(f"U-Net weights not found: {UNET_WEIGHTS}")
    st.stop()

if not os.path.exists(MOBILENET_WEIGHTS):
    st.error(f"MobileNet weights not found: {MOBILENET_WEIGHTS}")
    st.stop()

mobilenet = load_mobilenet(MOBILENET_WEIGHTS)

# -------------------------
# Page nav
# -------------------------
page = st.sidebar.radio("📌 Menu", ["Run Diagnosis", "Saved Data"], index=0)

# -------------------------
# Helpers
# -------------------------
def read_uploaded_grayscale(uploaded_file) -> np.ndarray:
    b = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    return cv2.imdecode(b, cv2.IMREAD_GRAYSCALE)

def to_binary_mask(mask_gray: np.ndarray) -> np.ndarray:
    _, thr = cv2.threshold(mask_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (thr > 0).astype(np.uint8)

# -------------------------
# Session state for folder navigation
# -------------------------
if "selected_patient_folder" not in st.session_state:
    st.session_state.selected_patient_folder = None


# =========================================================
# PAGE 1: RUN DIAGNOSIS
# =========================================================
if page == "Run Diagnosis":
    st.subheader("✅ Run Diagnosis")

    st.sidebar.markdown("---")
    st.sidebar.header("📁 Upload")
    img_file = st.sidebar.file_uploader("Upload Ultrasound Image", type=["png", "jpg", "jpeg"])

    st.sidebar.markdown("---")
    mode = st.sidebar.radio("Segmentation Mode", ["Auto (U-Net)", "Manual (Upload Mask)"], index=0)

    mask_file = None
    if mode == "Manual (Upload Mask)":
        mask_file = st.sidebar.file_uploader("Upload Mask (same image)", type=["png", "jpg", "jpeg"])
        st.sidebar.caption("Mask should be binary (white lesion / black background).")

    st.sidebar.markdown("---")
    st.sidebar.subheader("🧾 Patient Info (for saving/report)")
    p_name = st.sidebar.text_input("Patient Name", "")
    p_id = st.sidebar.text_input("Patient ID", "")
    p_age = st.sidebar.text_input("Age", "")
    p_note = st.sidebar.text_area("Notes", "", height=70)

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Auto U-Net Settings")
    unet_thr = st.sidebar.slider("Segmentation threshold", 0.10, 0.90, 0.50, 0.05)
    min_area = st.sidebar.slider("Min lesion area (px²)", 0, 8000, 200, 50)
    min_sol = st.sidebar.slider("Min solidity (U-Net filter)", 0.40, 0.98, 0.50, 0.01)
    min_max_prob = st.sidebar.slider("Min global confidence (U-Net)", 0.10, 0.95, 0.30, 0.05)

    st.sidebar.markdown("---")
    st.sidebar.subheader("✅ Normal-vs-Abnormal Gates")
    LESION_AREA_MIN = st.sidebar.slider("Lesion area gate (px on 256)", 10, 800, 140, 10)
    CONF_GATE = st.sidebar.slider("U-Net max prob gate", 0.10, 0.99, 0.70, 0.05)
    SOL_GATE = st.sidebar.slider("Shape solidity gate", 0.30, 0.98, 0.78, 0.02)
    CLS_GATE = st.sidebar.slider("Classifier confidence gate", 0.30, 0.99, 0.65, 0.05)

    show_debug = st.sidebar.checkbox("Show debug", value=False)

    if not img_file:
        st.info("Upload an ultrasound image from the sidebar to start.")
        st.stop()

    img_raw = read_uploaded_grayscale(img_file)
    if img_raw is None:
        st.error("Could not read uploaded image.")
        st.stop()

    img_256 = process_image(img_raw)
    debug = {}

    # --------------- Segmentation ---------------
    if mode == "Auto (U-Net)":
        final_mask_256, region, debug = get_segmentation_unet(
            img_for_model=img_256,
            weights_path=UNET_WEIGHTS,
            threshold=unet_thr,
            min_area=min_area,
            min_solidity=min_sol,
            min_max_prob=min_max_prob,
        )
    else:
        if mask_file is None:
            st.error("Manual mode selected: Please upload a mask file.")
            st.stop()

        mask_gray = read_uploaded_grayscale(mask_file)
        if mask_gray is None:
            st.error("Could not read uploaded mask.")
            st.stop()

        mask01 = to_binary_mask(mask_gray)

        if mask01.shape != img_raw.shape:
            mask01 = cv2.resize(mask01, (img_raw.shape[1], img_raw.shape[0]), interpolation=cv2.INTER_NEAREST)

        final_mask_256 = cv2.resize(mask01, (256, 256), interpolation=cv2.INTER_NEAREST).astype(np.uint8)

        labels = measure.label(final_mask_256)
        props = measure.regionprops(labels)
        region = max(props, key=lambda r: r.area) if props else None

        debug = {"reason": "manual_mask_used", "global_max_prob": 1.0}

    mask_area = int(final_mask_256.sum())
    unet_max_prob = float(debug.get("global_max_prob", 0.0))
    region_solidity = float(getattr(region, "solidity", 0.0)) if region is not None else 0.0

    # --------------- ROI crop ---------------
    mask_orig = cv2.resize(final_mask_256, (img_raw.shape[1], img_raw.shape[0]), interpolation=cv2.INTER_NEAREST)
    roi = crop_roi_from_mask(img_raw, mask_orig, pad=15)

    # --------------- Strong gating ---------------
    lesion_present = (
        (region is not None) and
        (mask_area >= LESION_AREA_MIN) and
        (unet_max_prob >= CONF_GATE) and
        (region_solidity >= SOL_GATE)
    )

    if not lesion_present:
        pred_label = "Normal"
        conf = 1.0
        probs = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        pred_label, conf, probs = classify_roi_no_normal(mobilenet, roi, device="cpu")
        if conf < CLS_GATE:
            pred_label = "Normal"
            conf = 1.0
            probs = np.array([1.0, 0.0, 0.0], dtype=float)
            debug["note"] = f"forced_normal_low_cls_conf (conf<{CLS_GATE})"

    # --------------- Features ---------------
    res = calculate_diagnosis(region, img_256)
    if res is None:
        res = {
            "Status": "No lesion detected",
            "Prob": 0.0,
            "BIRADS": "—",
            "Area": "—",
            "Length": "—",
            "Width": "—",
            "Density": "—",
            "Compactness": "—",
            "Orientation": "—",
            "Shape": "—",
            "Margins": "—",
        }

    res["Status"] = f"Prediction: {pred_label}"
    res["Prob"] = round(conf * 100, 2)
    res["BIRADS"] = f"Confidence: {conf:.3f}"

    # --------------- Overlay ---------------
    base_rgb = cv2.cvtColor(img_256, cv2.COLOR_GRAY2RGB)
    overlay = base_rgb.copy()
    overlay[final_mask_256 == 1] = [0, 255, 0]
    blended = cv2.addWeighted(base_rgb, 0.7, overlay, 0.3, 0)

    # --------------- PDF bytes ---------------
    patient_info = {"name": p_name, "pid": p_id, "age": p_age, "notes": p_note}
    created_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    pdf_bytes = build_pdf_report(
        patient_info=patient_info,
        img_raw_gray=img_raw,
        overlay_rgb=blended,
        res=res,
        created_time=created_time,
    )

    # --------------- UI ---------------
    tab1, tab2 = st.tabs(["📋 Results", "🔬 Visuals"])

    with tab1:
        c1, c2 = st.columns([1.4, 1])

        with c1:
            st.image(img_raw, caption="Uploaded Ultrasound Image", use_container_width=True)

        with c2:
            st.subheader("Prediction")
            st.write(f"**Prediction:** {pred_label}")
            st.write(f"**Confidence:** {conf * 100:.1f}%")
            st.write(f"**Mask Area (256x256):** {mask_area}")
            st.write(f"**U-Net max prob:** {unet_max_prob * 100:.1f}%")
            st.write(f"**Solidity:** {region_solidity:.3f}")

            dfp = pd.DataFrame({
                "Class": ["Normal", "benign", "malignant"],
                "Probability (%)": [round(float(probs[0]) * 100, 2), round(float(probs[1]) * 100, 2), round(float(probs[2]) * 100, 2)]
            })
            st.table(dfp)

            st.markdown("---")
            st.subheader("📄 Report")

            st.download_button(
                "⬇️ Download PDF Report",
                data=pdf_bytes,
                file_name=f"ultrasound_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
            )

            st.markdown("---")
            st.subheader("💾 Save Report to Patient Folder")

            folder_key = p_name.strip() or p_id.strip() or "Unknown_Patient"
            if st.button("Save this report"):
                saved_path = save_pdf_report(folder_key, pdf_bytes, prefix="ultrasound_report")
                st.success(f"Saved ✅\n{saved_path}")

            if show_debug:
                st.markdown("---")
                st.write("Debug:", debug)

    with tab2:
        a, b = st.columns(2)
        with a:
            st.image(blended, caption="Mask Overlay (256×256)", use_container_width=True)
        with b:
            st.image(roi, caption="ROI cropped using mask", use_container_width=True)


# =========================================================
# PAGE 2: SAVED DATA (folder-style UI + delete)
# =========================================================
else:
    st.subheader("📂 Saved Data")

    # Folder-like styling
    st.markdown(
        """
        <style>
        .folder-row button {
            width: 100% !important;
            text-align: left !important;
            border: 1px solid #e6e6e6 !important;
            padding: 10px 14px !important;
            border-radius: 6px !important;
            margin: 4px 0 !important;
            background: white !important;
            font-size: 16px !important;
        }
        .folder-row button:hover {
            border-color: #cfcfcf !important;
            background: #fafafa !important;
        }
        .muted {
            color: #6b6b6b;
            font-size: 13px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    patients = list_patients()
    if len(patients) == 0:
        st.info("No saved patient folders found yet.\n\nSave a report first from 'Run Diagnosis'.")
        st.stop()

    # ---------- Folder list ----------
    if st.session_state.selected_patient_folder is None:
        st.write("### Patients (Folders)")

        for p in patients:
            st.markdown('<div class="folder-row">', unsafe_allow_html=True)
            if st.button(f"📁  {p}", key=f"folder_{p}"):
                st.session_state.selected_patient_folder = p
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            '<div class="muted">Folders are stored in: <b>saved_data/&lt;PatientName&gt;/</b></div>',
            unsafe_allow_html=True
        )

    # ---------- Inside a folder ----------
    else:
        selected_patient = st.session_state.selected_patient_folder

        top1, top2, top3 = st.columns([1, 4, 2])
        with top1:
            if st.button("⬅ Back"):
                st.session_state.selected_patient_folder = None
                st.rerun()
        with top2:
            st.write(f"### 📁 {selected_patient}")
        with top3:
            st.write("")

        reports = list_patient_reports(selected_patient)
        if len(reports) == 0:
            st.warning("No reports found inside this patient folder.")
        else:
            st.write("#### Reports")
            selected_report = st.selectbox("Select report", reports)
            pdf_data = read_report_bytes(selected_patient, selected_report)

            st.download_button(
                label="⬇️ Download Selected Report",
                data=pdf_data,
                file_name=selected_report,
                mime="application/pdf",
            )

            st.markdown("---")
            st.subheader("🗑️ Delete Selected Report")

            colA, colB = st.columns([2, 3])
            with colA:
                confirm_report = st.checkbox("I confirm delete selected report", value=False)
            with colB:
                if st.button("Delete Selected Report 🗑️"):
                    if not confirm_report:
                        st.error("Please tick confirmation checkbox first.")
                    else:
                        ok = delete_report_file(selected_patient, selected_report)
                        if ok:
                            st.success("Selected report deleted ✅")
                            st.rerun()
                        else:
                            st.error("Report file not found.")

        st.markdown("---")
        st.subheader("🗑️ Delete Entire Patient Folder")

        confirm_folder = st.checkbox(f"I confirm delete folder: {selected_patient}", value=False)
        if st.button("DELETE ENTIRE FOLDER 🗑️", type="primary"):
            if not confirm_folder:
                st.error("Please tick confirmation checkbox first.")
            else:
                ok = delete_patient_folder(selected_patient)
                if ok:
                    st.success("Folder deleted ✅")
                    st.session_state.selected_patient_folder = None
                    st.rerun()
                else:
                    st.error("Folder not found.")