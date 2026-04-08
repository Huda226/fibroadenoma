import cv2
import numpy as np
import torch
from skimage import measure

from unet_model import load_unet_model

def get_segmentation_unet(
    img_for_model: np.ndarray,          # ✅ 256x256 grayscale image (uint8)
    weights_path: str,
    threshold: float = 0.50,
    min_area: int = 900,
    min_solidity: float = 0.75,
    min_max_prob: float = 0.65,
):
    """
    Auto segmentation using U-Net.

    Input:
      img_for_model: 256x256 uint8 grayscale image (already preprocessed)
    Output:
      final_mask_256: uint8 mask (0/1) shape (256,256)
      region: regionprops object or None
      debug: dict
    """

    if img_for_model is None:
        return np.zeros((256, 256), dtype=np.uint8), None, {"reason": "img_for_model is None"}

    # ensure size
    if img_for_model.shape != (256, 256):
        img_for_model = cv2.resize(img_for_model, (256, 256), interpolation=cv2.INTER_AREA)

    x = img_for_model.astype(np.float32) / 255.0
    x_t = torch.from_numpy(x).unsqueeze(0).unsqueeze(0)  # (1,1,256,256)

    model = load_unet_model(weights_path)

    with torch.no_grad():
        logits = model(x_t)
        prob = torch.sigmoid(logits).squeeze().cpu().numpy().astype(np.float32)

    max_prob = float(prob.max())
    mask = (prob >= threshold).astype(np.uint8)

    # cleanup morphology
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    labels = measure.label(mask)
    regions = measure.regionprops(labels)

    debug = {
        "global_max_prob": max_prob,
        "global_mean_prob": float(prob.mean()),
        "threshold": float(threshold),
    }

    if max_prob < min_max_prob:
        debug["reason"] = f"rejected_low_conf (max_prob<{min_max_prob})"
        return np.zeros((256, 256), dtype=np.uint8), None, debug

    if not regions:
        debug["reason"] = "no_region"
        return np.zeros((256, 256), dtype=np.uint8), None, debug

    # filter by area + solidity
    candidates = []
    for r in regions:
        if r.area < min_area:
            continue
        if r.solidity < min_solidity:
            continue
        candidates.append(r)

    if not candidates:
        debug["reason"] = "rejected_by_filters"
        return np.zeros((256, 256), dtype=np.uint8), None, debug

    best = max(candidates, key=lambda r: r.area)
    final_mask_256 = (labels == best.label).astype(np.uint8)

    debug.update({
        "reason": "region_selected",
        "area": int(best.area),
        "solidity": float(best.solidity),
    })

    return final_mask_256, best, debug