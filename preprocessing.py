import cv2
import numpy as np

def process_image(img_gray: np.ndarray) -> np.ndarray:
    """
    Training-like preprocessing:
    median blur + CLAHE + gaussian blur + resize 256x256
    """
    if img_gray is None:
        raise ValueError("process_image: img_gray is None")

    img = img_gray.copy()

    # 1) Speckle reduction
    img = cv2.medianBlur(img, 3)

    # 2) Contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # 3) Slight smoothing
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # 4) U-Net input size
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    return img
