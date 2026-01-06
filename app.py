import time
import cv2
import numpy as np
from PIL import Image
import gradio as gr

from models.detector import YoloDetector
from models.captioner import GitCaptioner
from utils.visualize import draw_boxes
from llm.refiner import CaptionRefiner
# optional CLIP fix for mislabels (person↔robot, book↔laptop). Comment out if you haven't added it.
try:
    from utils.rerank import CLIPReRanker
    reranker = CLIPReRanker()
except Exception:
    reranker = None

# --------- Streaming settings ----------
MAX_W = 768          # downscale width for speed (keeps aspect)
DETECT_FPS = 6       # YOLO rate (Hz)
CAPTION_FPS = 1.2    # caption/LLM rate (Hz)
CONF = 0.35
IOU = 0.45

# --- Models (use lighter captioner for live) ---
detector = YoloDetector(weights="yolov8n.pt", conf=CONF, iou=IOU, imgsz=640)
captioner = GitCaptioner(model_name="microsoft/git-base")  # lighter than git-large
refiner = CaptionRefiner(backend="hf", model="Qwen/Qwen2.5-1.5B-Instruct")

# --- Streaming state ---
_last_overlay = None
_last_caption = "warming up…"
_t_last_detect = 0.0
_t_last_caption = 0.0
_last_boxes = None
_last_labels = None

def to_pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

def _resize_for_speed(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w <= MAX_W: 
        return bgr
    scale = MAX_W / float(w)
    return cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

def process(image: np.ndarray):
    global _last_overlay, _last_caption, _t_last_detect, _t_last_caption, _last_boxes, _last_labels
    if image is None:
        return None, "No image"

    # ensure BGR uint8 + downscale
    if image.dtype != np.uint8:
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    image_bgr = _resize_for_speed(image_bgr)

    now = time.time()

    # 1) DETECTION at ~DETECT_FPS
    if now - _t_last_detect >= 1.0 / DETECT_FPS:
        boxes, labels, scores = detector(image_bgr)

        # (optional) CLIP re-rank for typical confusions
        if reranker is not None and len(labels):
            labels = reranker.rerank(image_bgr, boxes, labels)

        overlay = draw_boxes(image_bgr, boxes, labels, scores)
        _last_overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        _last_boxes, _last_labels = boxes, labels
        _t_last_detect = now

    # 2) CAPTION/LLM at ~CAPTION_FPS (cheaper refresh)
    if (_last_labels is not None) and (now - _t_last_caption >= 1.0 / CAPTION_FPS):
        detected_summary = detector.summarize_labels(_last_labels)
        hint = (
            "One sentence, factual, use counts, no room/brand guesses. "
            f"Detected: {detected_summary or 'none'}."
        )
        # IMPORTANT: keep max_new_tokens short for speed
        caption_raw = captioner.generate(to_pil(image_bgr), hint=hint, max_new_tokens=24)
        _last_caption = refiner.refine(detected_summary, caption_raw)
        _t_last_caption = now

    if _last_overlay is None:
        # first frames before any result
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), "warming up…"
    return _last_overlay, _last_caption



def build_demo():
    with gr.Blocks(title="Detection + Captioning (Streaming)") as demo:
        gr.Markdown(
            "# 🧭 Object Detection + Captioning (YOLOv8 + GIT + HF LLM)\n"
            "Webcam is **live**; raise an object and wait up to ~1s for caption update."
        )
        with gr.Tabs():
            with gr.TabItem("Webcam (Live)"):
                cam = gr.Image(sources=["webcam"], type="numpy", label="Webcam", streaming=True)
                cam_out_img = gr.Image(type="numpy", label="Detections")
                cam_out_txt = gr.Textbox(label="Caption", lines=3)
                cam.stream(fn=process, inputs=cam, outputs=[cam_out_img, cam_out_txt])

            with gr.TabItem("Upload (Single Image)"):
                up = gr.Image(sources=["upload"], type="numpy", label="Upload an image")
                up_out_img = gr.Image(type="numpy", label="Detections")
                up_out_txt = gr.Textbox(label="Caption", lines=3)
                run_btn = gr.Button("Run on Image")
                run_btn.click(fn=process, inputs=up, outputs=[up_out_img, up_out_txt])
                up.change(fn=process, inputs=up, outputs=[up_out_img, up_out_txt])
    return demo


if __name__ == "__main__":
    demo = build_demo().queue()

    demo.launch()
