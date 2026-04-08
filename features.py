import cv2
import numpy as np


def detect_dilated_ducts(img_256: np.ndarray) -> dict:
    """
    Detects dilated ducts in a 256x256 preprocessed grayscale ultrasound image
    using image processing (no extra model).

    Dilated ducts appear as dark, elongated tubular/anechoic structures.
    Strategy:
      1. Threshold for anechoic (dark) regions.
      2. Morphological cleanup.
      3. Filter connected components by elongation (aspect ratio) and size.
      4. If elongated dark tubular regions found → likely dilated ducts.

    Returns dict with:
      - "Dilated Ducts": "Detected" | "Not Detected"
      - "Duct Confidence": "High" | "Moderate" | "Low"
      - "Duct Count": int  (number of tubular candidates found)
    """
    if img_256 is None:
        return {"Dilated Ducts": "Not Detected", "Duct Confidence": "Low", "Duct Count": 0}

    # Step 1: Threshold dark anechoic regions (ducts are hypoechoic/anechoic)
    # Otsu gives a global threshold; ducts are significantly darker
    _, otsu = cv2.threshold(img_256, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Step 2: Morphological cleanup — remove tiny noise, connect broken tubular parts
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT,    (1, 9))  # vertical-ish close
    cleaned = cv2.morphologyEx(otsu,   cv2.MORPH_OPEN,  kernel_open,  iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # Step 3: Connected component analysis
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

    duct_candidates = 0
    max_aspect      = 0.0

    for i in range(1, num_labels):          # skip background label 0
        w   = stats[i, cv2.CC_STAT_WIDTH]
        h   = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        if area < 80:                        # too small — noise
            continue

        aspect = max(w, h) / (min(w, h) + 1e-6)   # elongation ratio
        extent = area / (w * h + 1e-6)             # how filled the bounding box is

        # Tubular / elongated: aspect ratio > 2.5, not too blob-like
        if aspect >= 2.5 and extent < 0.75:
            duct_candidates += 1
            if aspect > max_aspect:
                max_aspect = aspect

    # Step 4: Confidence scoring
    if duct_candidates >= 3 or max_aspect >= 5.0:
        confidence = "High"
    elif duct_candidates >= 1 or max_aspect >= 2.5:
        confidence = "Moderate"
    else:
        confidence = "Low"

    detected = duct_candidates >= 1

    return {
        "Dilated Ducts": "Detected" if detected else "Not Detected",
        "Duct Confidence": confidence if detected else "Low",
        "Duct Count": duct_candidates,
    }


def calculate_diagnosis(region, img_256):
    """
    region: skimage.measure.regionprops object (computed on 256x256 mask)
    img_256: processed image (256x256, uint8)
    Returns dict for GUI/PDF.
    """
    if region is None:
        return None

    area = float(region.area)
    length = float(getattr(region, "major_axis_length", 0.0))
    width  = float(getattr(region, "minor_axis_length", 0.0))

    perim = float(getattr(region, "perimeter", 0.0))
    compactness = (4.0 * np.pi * area) / (perim ** 2 + 1e-6) if perim > 0 else 0.0

    orientation = abs(float(getattr(region, "orientation", 0.0)) * (180.0 / np.pi))
    ecc = float(getattr(region, "eccentricity", 0.0))
    sol = float(getattr(region, "solidity", 0.0))

    shape = "Oval" if ecc >= 0.65 else "Round"
    margins = "Smooth" if sol >= 0.85 else "Irregular"

    # intensity/density
    try:
        coords = region.coords
        region_mean = float(np.mean(img_256[coords[:, 0], coords[:, 1]]))
    except Exception:
        region_mean = float(np.mean(img_256))

    birads = "2 (Benign-like)" if (margins == "Smooth" and shape in ["Oval", "Round"]) else "4 (Suspicious)"

    return {
        "Status": "Lesion detected",
        "BIRADS": birads,
        "Area": int(area),
        "Length": round(length, 1),
        "Width": round(width, 1),
        "Density": round(region_mean, 2),
        "Compactness": round(float(compactness), 3),
        "Orientation": f"{round(float(orientation), 1)}°",
        "Shape": shape,
        "Margins": margins,
        "Prob": 0.0,  # app.py overwrites with MobileNet confidence
    }