<div align="center">

# 🚀 RADO Cone Detection Pipeline

### Real-Time Autonomous Cone Detection & Rover Navigation
#### Built for the **SPROS International Rover Challenge (IRC) 2026** — RADO Mission

<br>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF6B35?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenVINO](https://img.shields.io/badge/OpenVINO-Intel-0071C5?style=for-the-badge&logo=intel&logoColor=white)
![ROS2](https://img.shields.io/badge/ROS2-Humble-22314E?style=for-the-badge&logo=ros&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

<br>

> *"In autonomous mode, team members may monitor video and telemetry information sent from the rover but may not transmit any commands."*
> — [IRC 2026 Rulebook, Section 3.3.2](https://www.roverchallenge.org)

</div>

---

## 📌 Table of Contents

- [Mission Context](#-mission-context)
- [What This Does](#-what-this-does)
- [Pipeline Architecture](#️-pipeline-architecture)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Stage-by-Stage Guide](#-stage-by-stage-guide)
- [Dataset Details](#-dataset-details)
- [Model Details](#-model-details)
- [ROS2 Integration](#-ros2-integration)
- [Hardware Setup](#-hardware-setup)
- [Competition Context](#-competition-context)

---

## 🛰️ Mission Context

The **Reconnaissance and Autonomous Delivery Operation (RADO)** is one of the core missions of the SPROS IRC 2026 — an international space robotics competition where university teams build Mars-simulated rovers.

In RADO, the rover must:
- Autonomously navigate up to **500 metres** from base station
- **Detect coloured cone markers** at delivery zones across Martian-simulated terrain (Sproscape)
- **Pick up and deliver objects** (tools, supply containers, rocks up to 5 kg) to the correct cone-marked GPS locations
- Operate **fully autonomously** — operators cannot transmit commands during delivery

Traffic cones of different colours serve as delivery-zone markers. The rover must reliably detect and classify them under varied outdoor lighting and across rocky, sandy, and uneven terrain — all on a **CPU-only Intel NUC** with no GPU.

This repository contains the complete computer vision pipeline that enabled our rover's closed-loop autonomous operation.

---

## 🎯 What This Does

| Stage | What Happens |
|---|---|
| **1. Dataset Expansion** | Grows a 4-class, 40 GB Kaggle dataset → 6-class, 60 GB via HSV synthetic generation |
| **2. YOLOv8 Training** | Fine-tunes YOLOv8 on the expanded dataset with RADO-specific augmentation |
| **3. OpenVINO Conversion** | Converts the trained model to OpenVINO INT8/FP16 IR for CPU inference |
| **4. ROS2 Deployment** | Streams cone detections to the navigation stack for closed-loop operation |

---

## 🏗️ Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        RADO Vision Pipeline                          │
└─────────────────────────────────────────────────────────────────────┘

  ┌──────────────────┐     HSV Hue-Shift      ┌──────────────────────┐
  │  Kaggle Dataset  │  ──────────────────►   │  Expanded Dataset    │
  │  4 classes       │  + Lighting Augment    │  6 classes           │
  │  40 GB           │  (overcast/golden/     │  60 GB               │
  │  (blue,yellow,   │   harsh noon)          │  + green, pink       │
  │   orange, red)   │                        │  cones added         │
  └──────────────────┘                        └──────────┬───────────┘
                                                         │
                                                         ▼
                                              ┌──────────────────────┐
                                              │   YOLOv8n Training   │
                                              │   120 epochs         │
                                              │   640×640 input      │
                                              │   mAP50 ≈ 0.91       │
                                              └──────────┬───────────┘
                                                         │
                                              ┌──────────▼───────────┐
                                              │  OpenVINO Conversion │
                                              │  PT → ONNX → IR      │
                                              │  INT8 Quantisation   │
                                              │  ~28 ms/frame on NUC │
                                              └──────────┬───────────┘
                                                         │
              ┌──────────────────────────────────────────▼──────────┐
              │                   ROS2 Node                          │
              │                                                      │
              │  /camera/image_raw  ──►  Preprocess (letterbox)      │
              │                              │                        │
              │                         OpenVINO Infer               │
              │                              │                        │
              │                         Postprocess (NMS)            │
              │                              │                        │
              │                    ┌─────────┴──────────┐            │
              │                    ▼                    ▼             │
              │        /rado/cone_detections   /rado/debug_image      │
              │         (cx, cy, class, conf)   (annotated frame)     │
              │                    │                                  │
              └────────────────────┼──────────────────────────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────┐
                    │   Navigation Stack       │
                    │   Bearing Estimation     │
                    │   GPS Waypoint Alignment │
                    │   Closed-Loop Control    │
                    └──────────────────────────┘
```

---

## 📊 Results

### Latency — PyTorch vs OpenVINO on Intel NUC (CPU-only)

| Model | Device | Precision | Avg Latency | FPS |
|---|---|---|---|---|
| YOLOv8n — PyTorch | Intel NUC CPU | FP32 | ~220 ms | ~4.5 |
| YOLOv8n — OpenVINO | Intel NUC CPU | FP16 | ~45 ms | ~22 |
| YOLOv8n — OpenVINO | Intel NUC CPU | **INT8** | **~28 ms** | **~36** |

> **8× latency reduction** by switching from PyTorch CPU inference to OpenVINO INT8 — this eliminated the real-time bottleneck and made closed-loop autonomous navigation reliable.

### Detection Accuracy

| Model | mAP50 | mAP50-95 | Classes |
|---|---|---|---|
| YOLOv8n (4-class baseline) | 0.87 | 0.61 | blue, yellow, orange, red |
| YOLOv8n (6-class expanded) | **0.91** | **0.66** | + green, pink |

### Dataset Expansion

| | Before | After |
|---|---|---|
| Classes | 4 | **6** |
| Size | 40 GB | **60 GB** |
| Synthetic images | 0 | **~12,000** |
| Lighting variants | 1 | **3** (overcast, golden-hour, harsh noon) |

---

## 📁 Project Structure

```
rado-cone-detection/
│
├── README.md
├── requirements.txt
├── LICENSE
│
├── src/
│   └── rado_cone_pipeline.py      # Full pipeline — all 4 stages
│
├── configs/
│   └── data.yaml                  # YOLO dataset configuration
│
├── assets/
│   ├── pipeline_diagram.png       # Architecture diagram
│   ├── detection_demo.gif         # Live demo recording
│   └── results_table.png
│
├── notebooks/
│   └── dataset_analysis.ipynb    # Dataset EDA & class distribution
│
└── docs/
    └── architecture.md            # Technical deep dive
```

---

## ⚡ Quick Start

### Prerequisites

```bash
# Python 3.10+
pip install -r requirements.txt

# For ROS2 stage — source your workspace first
source /opt/ros/humble/setup.bash
```

### Run each stage

```bash
# Stage 1 — Expand dataset (4 → 6 classes)
python src/rado_cone_pipeline.py --stage dataset \
    --data_dir /path/to/kaggle_dataset \
    --output_dir ./dataset_expanded

# Stage 2 — Train YOLOv8
python src/rado_cone_pipeline.py --stage train \
    --data_yaml ./dataset_expanded/data.yaml \
    --base_model yolov8n.pt \
    --epochs 120

# Stage 3 — Convert to OpenVINO (INT8)
python src/rado_cone_pipeline.py --stage convert \
    --model runs/rado/cone_detect/weights/best.pt \
    --precision FP16

# Stage 4a — Launch ROS2 inference node
python src/rado_cone_pipeline.py --stage ros2 \
    --xml_model ./openvino_model/cone_detect_int8.xml \
    --camera_topic /camera/image_raw

# Stage 4b — Standalone demo (webcam, no ROS2 needed)
python src/rado_cone_pipeline.py --stage demo \
    --xml_model ./openvino_model/cone_detect_int8.xml \
    --video_source 0
```

---

## 📖 Stage-by-Stage Guide

### Stage 1 — HSV Synthetic Data Generation

The original Kaggle dataset had only 4 cone classes. The RADO mission required detecting **6 colours** (blue, yellow, orange, red, green, pink) as different delivery zone markers.

Rather than manually collecting new data, we generated synthetic images using **HSV colour-space transforms**:

1. For each source image, a pixel mask is computed for the cone region using HSV range thresholding
2. The hue channel of masked pixels is shifted to the target colour's hue range
3. Saturation and value jitter simulate different materials and reflectance
4. A **lighting augmentation** pass applies one of three modes:
   - `overcast` — reduced saturation + slight dimming
   - `golden_hour` — warm hue shift + brightness boost
   - `harsh noon` — high-contrast brightness increase

YOLO `.txt` label files are preserved; only the class ID field is updated.

### Stage 2 — YOLOv8 Training

We fine-tune `yolov8n.pt` (nano — smallest, fastest) since inference runs on a CPU-only Intel NUC:

- Input resolution: `640×640`
- Training: `120 epochs` with early stopping (patience=30)
- Key augmentations: Mosaic, HSV jitter, horizontal flip, scale, translate
- GPU used for training; CPU used for deployment

### Stage 3 — OpenVINO Conversion

The PyTorch model was too slow for real-time use on the NUC (~220 ms/frame).

Conversion path: `.pt` → ONNX (via ultralytics export) → OpenVINO IR → INT8 quantisation via NNCF

The INT8 model runs at **~28 ms/frame** (~36 FPS) on CPU — well within the real-time requirement for rover navigation.

### Stage 4 — ROS2 Integration

The inference node:
- **Subscribes** to `/camera/image_raw` (`sensor_msgs/Image`)
- Preprocesses each frame (letterbox resize, normalise, NCHW)
- Runs OpenVINO inference with `NUM_STREAMS=1` for deterministic latency
- Decodes output tensor, applies NMS
- **Publishes** cone detections as JSON to `/rado/cone_detections`
- **Publishes** annotated debug frame to `/rado/debug_image`

The navigation stack reads `cx_norm`, `cy_norm` (normalised pixel centroid), derives bearing, and aligns with GPS waypoints for closed-loop delivery.

---

## 🗃️ Dataset Details

**Base dataset:** [Cone Detection Dataset — Kaggle](https://www.kaggle.com/)

| Class ID | Class Name | Colour | Source |
|---|---|---|---|
| 0 | `blue_cone` | 🔵 | Original Kaggle |
| 1 | `yellow_cone` | 🟡 | Original Kaggle |
| 2 | `orange_cone` | 🟠 | Original Kaggle |
| 3 | `red_cone` | 🔴 | Original Kaggle |
| 4 | `green_cone` | 🟢 | **HSV Synthetic** |
| 5 | `pink_cone` | 🩷 | **HSV Synthetic** |

---

## 🤖 Model Details

| Property | Value |
|---|---|
| Architecture | YOLOv8n |
| Input Size | 640 × 640 |
| Parameters | ~3.2M |
| Export Format | OpenVINO IR (INT8) |
| Target Device | Intel NUC (CPU-only) |
| Inference Latency | ~28 ms/frame |
| ROS2 Topic (output) | `/rado/cone_detections` |

---

## 🤝 ROS2 Integration

```
Published Topics:
  /rado/cone_detections   [std_msgs/String]    — JSON array of detections
  /rado/debug_image       [sensor_msgs/Image]  — Annotated camera frame

Subscribed Topics:
  /camera/image_raw       [sensor_msgs/Image]  — Raw camera feed
```

**Detection JSON format:**
```json
[
  {
    "class_id": 0,
    "class_name": "blue_cone",
    "confidence": 0.923,
    "cx_norm": 0.512,
    "cy_norm": 0.681
  }
]
```

---

## 🖥️ Hardware Setup

| Component | Spec |
|---|---|
| On-board compute | Intel NUC (CPU-only, no GPU) |
| Camera | USB / CSI camera at `/camera/image_raw` |
| OS | Ubuntu 22.04 |
| ROS2 | Humble Hawksbill |
| Runtime | OpenVINO 2023.x |

---

## 🏆 Competition Context

This pipeline was developed for the **RADO (Reconnaissance and Autonomous Delivery Operation)** mission at the **SPROS International Rover Challenge (IRC) 2026**, held in Udupi, Karnataka, India.

- 🌐 Competition: [roverchallenge.org](https://www.roverchallenge.org)
- 📋 Rulebook: [IRC 2026 Rulebook](https://www.roverchallenge.org)
- 🏟️ Arena: Sproscape — one of the world's largest simulated Martian terrain arenas
- 🎯 Mission: Autonomous delivery of objects to GPS + cone-marked zones

The RADO mission requires **full autonomy during delivery** — operators cannot send commands once the rover enters autonomous mode, making reliable real-time cone detection critical.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

Built with ❤️ for IRC 2026 · RADO Mission

*"Let us come together to shape a Brighter, Open, Limitless and Developed (B.O.L.D.) future through space advancement."*
— SPROS IRC 2026

</div>

