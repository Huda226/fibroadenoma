import cv2
import numpy as np
import torch
import torch.nn as nn
import streamlit as st
import torchvision
import torchvision.transforms as T

ID_TO_CLASS = {0: "Normal", 1: "benign", 2: "malignant"}

@st.cache_resource
def load_mobilenet(weights_path: str):
    model = torchvision.models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 3)

    ckpt = torch.load(weights_path, map_location="cpu")

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()

    return model


_tf = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
])


def enhance_for_cls(img_gray: np.ndarray) -> np.ndarray:
    img = cv2.medianBlur(img_gray, 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def crop_roi_from_mask(img_gray: np.ndarray, mask01: np.ndarray, pad: int = 15):

    ys, xs = np.where(mask01 > 0)

    if len(xs) == 0 or len(ys) == 0:
        h, w = img_gray.shape
        sz = int(min(h, w) * 0.6)
        y1 = (h - sz) // 2
        x1 = (w - sz) // 2
        return img_gray[y1:y1+sz, x1:x1+sz]

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img_gray.shape[1]-1, x2 + pad)
    y2 = min(img_gray.shape[0]-1, y2 + pad)

    return img_gray[y1:y2+1, x1:x2+1]


def classify_roi(model, roi_gray: np.ndarray, device="cpu"):

    if roi_gray is None or roi_gray.size == 0:
        return "Normal", 1.0, np.array([1.0,0.0,0.0])

    roi_gray = enhance_for_cls(roi_gray)

    roi3 = cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2RGB)
    x = _tf(roi3).unsqueeze(0).to(device)

    model = model.to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_id = int(np.argmax(probs))

    return ID_TO_CLASS[pred_id], float(probs[pred_id]), probs


# ⭐ NEW FUNCTION
def classify_roi_no_normal(model, roi_gray: np.ndarray, device="cpu"):
    """
    If lesion exists -> only benign vs malignant allowed
    """

    label, conf, probs = classify_roi(model, roi_gray, device)

    p_b = float(probs[1])
    p_m = float(probs[2])

    s = p_b + p_m + 1e-9
    p_b /= s
    p_m /= s

    if p_m >= p_b:
        return "malignant", p_m, np.array([0.0, p_b, p_m])
    else:
        return "benign", p_b, np.array([0.0, p_b, p_m])