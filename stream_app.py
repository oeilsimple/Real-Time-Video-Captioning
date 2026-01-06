import time
import threading
import cv2
import numpy as np
from PIL import Image

from utils.enhance import enhance_frame
from models.detector import YoloDetector
from models.captioner import GitCaptioner
from utils.visualize import draw_boxes
from llm.refiner import CaptionRefiner

# Init models
detector = YoloDetector("yolov8n.pt", conf=0.25, iou=0.45)
captioner = GitCaptioner("microsoft/git-large")
refiner = CaptionRefiner(backend="hf", model="tiiuae/falcon-rw-1b")  # smaller model

cap = cv2.VideoCapture(0)
assert cap.isOpened(), "Cannot open webcam"

last_caption = ""
last_overlay = None
last_t = 0.0
TARGET_FPS = 3
refined_caption = ""
refine_thread = None


def refine_caption_async(summary, raw):
    global refined_caption
    try:
        refined_caption = refiner.refine(summary, raw)
    except Exception as e:
        refined_caption = raw


try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.time()
        if now - last_t >= 1.0 / TARGET_FPS:
            # Optional: enhance frame
            # frame = enhance_frame(frame)

            # 1. Detect objects
            boxes, labels, scores = detector(frame)
            overlay = draw_boxes(frame, boxes, labels, scores)

            # 2. Caption
            from collections import Counter
            cnt = Counter(labels)
            detected_summary = ", ".join([f"{k} (x{v})" for k, v in cnt.items()]) if cnt else ""
            hint = ("Describe the scene clearly. Mention these detected objects if present: "
                    f"{detected_summary}. If nothing relevant is detected, describe key elements you see.")
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            raw = captioner.generate(pil, hint=hint, max_new_tokens=40)

            # 3. Start background thread to refine
            refine_thread = threading.Thread(target=refine_caption_async, args=(detected_summary, raw))
            refine_thread.start()

            last_overlay = overlay
            last_t = now

        vis = (last_overlay if last_overlay is not None else frame).copy()
        if refined_caption:
            txt = refined_caption[:140]
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(vis, (0, 0), (max(tw + 20, vis.shape[1]), th + 20), (0, 0, 0), -1)
            cv2.putText(vis, txt, (10, th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Detection + Captioning (Streaming)", vis)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
