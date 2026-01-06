# Real-Time Video Captioning for Scene Understanding
**YOLOv8 + Vision-Language Models + LLM Refinement**

## Overview
This project implements a **real-time video scene understanding system** that combines **YOLOv8 object detection**, **vision-language captioning**, and **LLM-based caption refinement** to generate concise, factual, and context-aware descriptions of live video streams.

The system is designed for **low-latency streaming**, supports **webcam and video file inputs**, and is **LLM-agnostic**, enabling caption refinement using **local Hugging Face models**, **Ollama**, or **optional OpenAI APIs**.

The primary goal is to produce **grounded, non-hallucinatory captions** that strictly reflect detected visual content, even under **motion blur, low-light conditions, and noisy frames**.

---

## Key Features
- Real-time object detection using **YOLOv8 (Ultralytics)**
- Vision-language captioning with **Microsoft GIT**
- LLM-based caption refinement (HF / Ollama / OpenAI)
- Motion-aware prompting for improved action descriptions
- Frame enhancement (denoising, contrast normalization, gamma correction)
- CLIP-based label re-ranking to reduce misclassifications
- Streaming-first, low-latency architecture
- Webcam, video file, and image upload support
- Custom dataset and task-specific prompting

---

## System Architecture
```
Video / Webcam Stream
        │
        ▼
(Optional) Frame Enhancement
        │
        ▼
YOLOv8 Object Detection
        │
        ▼
Object Summary + Motion Analysis
        │
        ▼
Vision-Language Captioning (GIT)
        │
        ▼
LLM Caption Refinement (HF / Ollama / OpenAI)
        │
        ▼
Annotated Video + Natural Language Caption
```

---

## Installation

### 1. Create Environment
```bash
conda create -n video-captioning python=3.10
conda activate video-captioning
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

> CUDA is used automatically if available. CPU-only execution is supported.

---

## Usage

### Live Webcam Demo (Gradio)
```bash
python app.py
```

### Real-Time OpenCV Pipeline
```bash
python video_stream.py --source 0
```

### Process a Video File
```bash
python video_stream.py --source input.mp4 --out output.mp4
```

Press **q** to exit.

---

## Captioning Strategy
- Single-sentence captions (≤ 18 words)
- Object-grounded using detection summaries
- No hallucinated rooms, brands, or emotions
- Motion-aware prompting for human actions
- LLM refinement improves fluency without adding facts

---

## LLM Backends

### Hugging Face (Default – Local)
- Qwen2.5, Falcon, and other instruction-tuned models
- CPU/GPU auto-detection
- No external API required

### Ollama (Local Server)
- Fully offline inference
- Supports LLaMA, Mistral, Qwen, etc.
- Ideal for privacy-preserving deployments

### OpenAI (Optional)
- GPT-based refinement when API key is provided
- Not required for system operation

---

## Performance
- Detection FPS: ~6–10 (YOLOv8n)
- Caption refresh: ~1 Hz
- Caption relevance: **85%+** across varied scenes
- Optimized for stable real-time streaming

---

## Applications
- Assistive vision systems
- Smart surveillance
- Human–computer interaction
- Robotics perception
- Video analytics
- Accessibility tools

---

## Future Work
- Temporal caption smoothing
- Subtitle (SRT) export
- Multi-sentence narratives
- Audio-visual fusion
- Edge-device deployment

---

## Tech Stack
- YOLOv8
- Hugging Face Transformers
- Ollama
- OpenAI API (optional)
- CLIP
- OpenCV
- PyTorch
- Gradio
