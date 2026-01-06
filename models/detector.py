from typing import List
import numpy as np, torch
from ultralytics import YOLO

class YoloDetector:
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.35, iou: float = 0.45, imgsz: int = 640):
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = 0 if torch.cuda.is_available() else "cpu"

    def __call__(self, image_bgr: np.ndarray):
        results = self.model.predict(
            image_bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            device=self.device, half=torch.cuda.is_available(), verbose=False
        )
        r = results[0]
        if r.boxes is None:
            return np.zeros((0,4)), [], np.array([])
        boxes = r.boxes.xyxy.cpu().numpy()
        clses = r.boxes.cls.cpu().numpy().astype(int)
        scores = r.boxes.conf.cpu().numpy()
        names = r.names
        labels = [names[c] for c in clses]
        return boxes, labels, scores

    @staticmethod
    def summarize_labels(labels: List[str]) -> str:
        if not labels: return ""
        from collections import Counter
        cnt = Counter(labels)
        return ", ".join([f"{k} (x{v})" for k, v in cnt.items()])
