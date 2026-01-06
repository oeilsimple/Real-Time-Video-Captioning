import cv2
import numpy as np
from typing import List


def draw_boxes(image_bgr: np.ndarray, boxes: np.ndarray, labels: List[str], scores=None) -> np.ndarray:
    img = image_bgr.copy()
    if boxes is None or len(boxes) == 0:
        return img
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = labels[i] if i < len(labels) else "obj"
        score = scores[i] if (scores is not None and i < len(scores)) else None
        txt = f"{label}{f' {score:.2f}' if score is not None else ''}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), (0, 255, 0), -1)
        cv2.putText(img, txt, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return img