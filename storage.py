import os
import re
import shutil
from datetime import datetime

BASE_DIR = "saved_data"  # root folder where all patients will be saved


def safe_folder_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return "Unknown_Patient"

    # Keep letters, numbers, underscore, dash, and spaces
    name = re.sub(r"[^a-zA-Z0-9_\- ]+", "", name)
    name = name.replace(" ", "_")
    return name[:60] if len(name) > 60 else name


def ensure_patient_folder(patient_name: str) -> str:
    folder = safe_folder_name(patient_name)
    path = os.path.join(BASE_DIR, folder)
    os.makedirs(path, exist_ok=True)
    return path


def save_pdf_report(patient_name: str, pdf_bytes: bytes, prefix: str = "report") -> str:
    """
    Saves PDF to: saved_data/<PatientName>/report_YYYYMMDD_HHMMSS.pdf
    Returns the saved file path.
    """
    patient_dir = ensure_patient_folder(patient_name)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{ts}.pdf"
    save_path = os.path.join(patient_dir, filename)

    with open(save_path, "wb") as f:
        f.write(pdf_bytes)

    return save_path


def list_patients() -> list:
    if not os.path.exists(BASE_DIR):
        return []
    patients = [
        d for d in os.listdir(BASE_DIR)
        if os.path.isdir(os.path.join(BASE_DIR, d))
    ]
    patients.sort()
    return patients


def list_patient_reports(patient_folder: str) -> list:
    """
    patient_folder is folder name inside saved_data/
    """
    patient_dir = os.path.join(BASE_DIR, patient_folder)
    if not os.path.exists(patient_dir):
        return []
    files = [f for f in os.listdir(patient_dir) if f.lower().endswith(".pdf")]
    files.sort(reverse=True)
    return files


def read_report_bytes(patient_folder: str, report_file: str) -> bytes:
    path = os.path.join(BASE_DIR, patient_folder, report_file)
    with open(path, "rb") as f:
        return f.read()


def delete_patient_folder(patient_folder: str) -> bool:
    """
    Deletes entire folder: saved_data/<patient_folder>/
    """
    patient_dir = os.path.join(BASE_DIR, patient_folder)
    if not os.path.exists(patient_dir):
        return False
    shutil.rmtree(patient_dir)
    return True


def delete_report_file(patient_folder: str, report_file: str) -> bool:
    """
    Deletes one report PDF inside patient folder.
    """
    path = os.path.join(BASE_DIR, patient_folder, report_file)
    if not os.path.exists(path):
        return False
    os.remove(path)
    return True