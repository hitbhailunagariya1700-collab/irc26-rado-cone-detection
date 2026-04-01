
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml


CONE_CLASSES: Dict[int, Dict] = {
    0: {"name": "blue_cone",    "hsv_lo": (100, 120, 80),  "hsv_hi": (130, 255, 255), "bgr": (255,  80,   0)},
    1: {"name": "yellow_cone",  "hsv_lo": ( 20,  80, 80),  "hsv_hi": ( 35, 255, 255), "bgr": (  0, 220, 220)},
    2: {"name": "orange_cone",  "hsv_lo": (  5,  80, 80),  "hsv_hi": ( 18, 255, 255), "bgr": (  0, 140, 255)},
    3: {"name": "red_cone",     "hsv_lo": (  0, 100, 80),  "hsv_hi": (  8, 255, 255), "bgr": (  0,   0, 200)},
# ── Two new classes added via HSV synthetic generation ──────────────────
    4: {"name": "green_cone",   "hsv_lo": ( 45, 100, 60),  "hsv_hi": ( 75, 255, 255), "bgr": (  0, 180,   0)},
    5: {"name": "pink_cone",    "hsv_lo": (155,  40, 120),  "hsv_hi": (175, 180, 255), "bgr": (200,  80, 200)},
}

NUM_CLASSES = len(CONE_CLASSES)
CLASS_NAMES = [CONE_CLASSES[i]["name"] for i in range(NUM_CLASSES)]


# DATASET EXPANSION (HSV Synthetic Data Generation)

class HSVDatasetExpander:

    def __init__(
        self,
        src_dir: str,
        dst_dir: str,
        new_classes: List[int] = [4, 5],
        augment_multiplier: int = 4,
        seed: int = 42,
    ):
        self.src_dir = Path(src_dir)
        self.dst_dir = Path(dst_dir)
        self.new_classes = new_classes
        self.aug_mult = augment_multiplier
        random.seed(seed)
        np.random.seed(seed)

    # ------------------------------------------------------------------
    def _cone_mask(self, hsv_img: np.ndarray, class_id: int) -> np.ndarray:
        """Return binary mask covering pixels belonging to cone class_id."""
        lo = np.array(CONE_CLASSES[class_id]["hsv_lo"], dtype=np.uint8)
        hi = np.array(CONE_CLASSES[class_id]["hsv_hi"], dtype=np.uint8)
        mask = cv2.inRange(hsv_img, lo, hi)
        # Red wraps around 0 → also check upper range
        if class_id == 3:
            lo2, hi2 = np.array([172, 100, 80], np.uint8), np.array([180, 255, 255], np.uint8)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv_img, lo2, hi2))
        return mask

    # ------------------------------------------------------------------
    def _shift_cone_hue(
        self,
        bgr: np.ndarray,
        src_class: int,
        tgt_class: int,
        jitter: float = 0.08,
    ) -> np.ndarray:
        """
        Hue-shift pixels matching src_class cone colour to tgt_class colour.
        Also applies slight saturation / value jitter for realism.
        """
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int32)
        mask = self._cone_mask(hsv.astype(np.uint8), src_class)

        # Target hue: midpoint of destination class range
        tgt_lo = CONE_CLASSES[tgt_class]["hsv_lo"][0]
        tgt_hi = CONE_CLASSES[tgt_class]["hsv_hi"][0]
        tgt_hue = int((tgt_lo + tgt_hi) / 2)

        src_lo = CONE_CLASSES[src_class]["hsv_lo"][0]
        src_hi = CONE_CLASSES[src_class]["hsv_hi"][0]
        src_hue = int((src_lo + src_hi) / 2)

        delta_h = tgt_hue - src_hue
        sat_scale = 1.0 + random.uniform(-jitter, jitter)
        val_scale = 1.0 + random.uniform(-jitter, jitter)

        out = hsv.copy()
        cone_px = mask > 0
        out[cone_px, 0] = np.clip(hsv[cone_px, 0] + delta_h, 0, 179)
        out[cone_px, 1] = np.clip(hsv[cone_px, 1] * sat_scale, 0, 255)
        out[cone_px, 2] = np.clip(hsv[cone_px, 2] * val_scale, 0, 255)

        return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def _lighting_augment(self, bgr: np.ndarray) -> np.ndarray:
        """Simulate varied Sproscape lighting: overcast / golden-hour / harsh."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        mode = random.choice(["overcast", "golden", "harsh"])
        if mode == "overcast":
            hsv[:, :, 1] *= random.uniform(0.55, 0.80)
            hsv[:, :, 2] *= random.uniform(0.75, 0.90)
        elif mode == "golden":
            hsv[:, :, 0] = np.clip(hsv[:, :, 0] + random.randint(5, 12), 0, 179)
            hsv[:, :, 2] *= random.uniform(0.90, 1.10)
        else:  # harsh
            hsv[:, :, 2] *= random.uniform(1.05, 1.20)
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def _remap_labels(self, label_txt: str, old_id: int, new_id: int) -> str:
        """Update class IDs in a YOLO .txt label file."""
        lines = []
        for line in label_txt.strip().split("\n"):
            parts = line.split()
            if parts and int(parts[0]) == old_id:
                parts[0] = str(new_id)
            lines.append(" ".join(parts))
        return "\n".join(lines)

    def expand(self) -> None:
        """
        Main expansion loop:
          1. Copy the original dataset to dst_dir.
          2. For each new class (green=4, pink=5), generate synthetic images
             from all 4 source classes by HSV-shifting + lighting augment.
          3. Write new images + updated label files.
        """
        print(f"[DatasetExpander] Copying source dataset → {self.dst_dir} …")
        if self.dst_dir.exists():
            shutil.rmtree(self.dst_dir)
        shutil.copytree(self.src_dir, self.dst_dir)

        for split in ["train", "val"]:
            img_dir = self.dst_dir / "images" / split
            lbl_dir = self.dst_dir / "labels" / split
            if not img_dir.exists():
                continue

            images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
            print(f"[DatasetExpander] {split}: {len(images)} source images found")

            generated = 0
            for tgt_class in self.new_classes:
                for src_class in range(4):  # original 4 classes
                    src_images = [
                        p for p in images
                        if (lbl_dir / p.with_suffix(".txt").name).exists()
                        and str(src_class) in
                        (lbl_dir / p.with_suffix(".txt").name).read_text()[:1]
                    ]
                    if not src_images:
                        # Fallback: sample from all images
                        src_images = random.sample(images, min(50, len(images)))

                    for _ in range(self.aug_mult):
                        img_path = random.choice(src_images)
                        lbl_path = lbl_dir / img_path.with_suffix(".txt").name

                        bgr = cv2.imread(str(img_path))
                        if bgr is None:
                            continue

                        # HSV hue shift + lighting augmentation
                        syn = self._shift_cone_hue(bgr, src_class, tgt_class)
                        syn = self._lighting_augment(syn)

                        # Unique filename
                        stem = f"syn_c{tgt_class}_from{src_class}_{generated:06d}"
                        out_img = img_dir / f"{stem}.jpg"
                        out_lbl = lbl_dir / f"{stem}.txt"

                        cv2.imwrite(str(out_img), syn, [cv2.IMWRITE_JPEG_QUALITY, 92])

                        # Update class labels
                        if lbl_path.exists():
                            old_txt = lbl_path.read_text()
                            new_txt = self._remap_labels(old_txt, src_class, tgt_class)
                        else:
                            new_txt = ""
                        out_lbl.write_text(new_txt)
                        generated += 1

            print(f"[DatasetExpander] {split}: {generated} synthetic images generated")

        self._write_yaml()

    def _write_yaml(self) -> None:
        """Write a YOLO-compatible data.yaml for the expanded dataset."""
        data = {
            "path": str(self.dst_dir.resolve()),
            "train": "images/train",
            "val":   "images/val",
            "nc":    NUM_CLASSES,
            "names": CLASS_NAMES,
        }
        yaml_path = self.dst_dir / "data.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        print(f"[DatasetExpander] data.yaml written → {yaml_path}")


# YOLOv8 TRAINING

class YOLOv8Trainer:
    

    DEFAULT_HYPERPARAMS = {
        "model":       "yolov8n.pt",   # nano = fastest on NUC; swap to 's' for accuracy
        "epochs":       120,
        "imgsz":        640,
        "batch":        16,
        "lr0":          0.005,
        "lrf":          0.01,
        "momentum":     0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3,
        "mosaic":       1.0,
        "hsv_h":        0.015,
        "hsv_s":        0.7,
        "hsv_v":        0.4,
        "degrees":      5.0,
        "translate":    0.1,
        "scale":        0.5,
        "fliplr":       0.5,
        "flipud":       0.0,
        "device":       "0",            # GPU; use 'cpu' on NUC for debugging
        "workers":      8,
        "project":      "runs/rado",
        "name":         "cone_detect",
        "exist_ok":     True,
        "patience":     30,
        "save_period":  10,
        "val":          True,
    }

    def __init__(self, data_yaml: str, **kwargs):
        self.data_yaml = data_yaml
        self.hp = {**self.DEFAULT_HYPERPARAMS, **kwargs}

    def train(self) -> str:
        """Launch YOLOv8 training and return path to best weights."""
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("[Trainer] ultralytics not found. Run: pip install ultralytics")

        print(f"[Trainer] Loading base model: {self.hp['model']}")
        model = YOLO(self.hp["model"])

        print("[Trainer] Starting training …")
        results = model.train(
            data=self.data_yaml,
            epochs=self.hp["epochs"],
            imgsz=self.hp["imgsz"],
            batch=self.hp["batch"],
            lr0=self.hp["lr0"],
            lrf=self.hp["lrf"],
            momentum=self.hp["momentum"],
            weight_decay=self.hp["weight_decay"],
            warmup_epochs=self.hp["warmup_epochs"],
            mosaic=self.hp["mosaic"],
            hsv_h=self.hp["hsv_h"],
            hsv_s=self.hp["hsv_s"],
            hsv_v=self.hp["hsv_v"],
            degrees=self.hp["degrees"],
            translate=self.hp["translate"],
            scale=self.hp["scale"],
            fliplr=self.hp["fliplr"],
            flipud=self.hp["flipud"],
            device=self.hp["device"],
            workers=self.hp["workers"],
            project=self.hp["project"],
            name=self.hp["name"],
            exist_ok=self.hp["exist_ok"],
            patience=self.hp["patience"],
            save_period=self.hp["save_period"],
            val=self.hp["val"],
        )

        best = Path(self.hp["project"]) / self.hp["name"] / "weights" / "best.pt"
        print(f"[Trainer] Training complete. Best weights → {best}")
        return str(best)

    def validate(self, weights: str) -> None:
        """Run validation on the saved best weights."""
        from ultralytics import YOLO
        model = YOLO(weights)
        metrics = model.val(data=self.data_yaml, imgsz=self.hp["imgsz"])
        print(f"[Trainer] mAP50: {metrics.box.map50:.4f}  |  mAP50-95: {metrics.box.map:.4f}")


# OPENVINO CONVERSION & OPTIMISATION

class OpenVINOConverter:
  
    def __init__(self, model_path: str, output_dir: str = "openvino_model"):
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_to_openvino(self, precision: str = "FP16") -> Path:
        """
        Step 1: Export .pt → ONNX → OpenVINO IR via ultralytics export.
        Ultralytics handles the ONNX intermediate automatically.
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("[Converter] ultralytics not found.")

        print(f"[Converter] Exporting {self.model_path.name} → OpenVINO ({precision}) …")
        model = YOLO(str(self.model_path))
        model.export(
            format="openvino",
            imgsz=640,
            half=(precision == "FP16"),
            dynamic=False,
            simplify=True,
        )
        # ultralytics puts the IR next to the .pt file
        ir_dir = self.model_path.parent / (self.model_path.stem + "_openvino_model")
        xml_file = next(ir_dir.glob("*.xml"), None)
        if xml_file is None:
            sys.exit("[Converter] Export failed – no .xml found.")
        print(f"[Converter] IR model → {xml_file}")
        return xml_file

    def quantise_int8(
        self,
        xml_path: Path,
        calibration_dir: str,
        num_calib_images: int = 300,
    ) -> Path:
        try:
            import nncf
            from openvino.runtime import Core
        except ImportError:
            print("[Converter] NNCF / OpenVINO runtime not available – skipping INT8.")
            return xml_path

        print("[Converter] Applying INT8 quantisation …")
        ie = Core()
        model = ie.read_model(str(xml_path))

        calib_images = list(Path(calibration_dir).rglob("*.jpg"))[:num_calib_images]
        if len(calib_images) < 10:
            print("[Converter] Too few calibration images – skipping INT8.")
            return xml_path

        def transform_fn(img_path: str) -> np.ndarray:
            img = cv2.imread(str(img_path))
            img = cv2.resize(img, (640, 640))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            return np.expand_dims(img.transpose(2, 0, 1), axis=0)

        dataset = nncf.Dataset(calib_images, transform_fn)
        quantised = nncf.quantize(model, dataset, preset=nncf.QuantizationPreset.MIXED)

        out_xml = self.output_dir / "cone_detect_int8.xml"
        from openvino.runtime import serialize
        serialize(quantised, str(out_xml))
        print(f"[Converter] INT8 model → {out_xml}")
        return out_xml

    def benchmark(self, xml_path: Path, n_iters: int = 200) -> None:
        """Quick CPU latency benchmark on a random frame."""
        try:
            from openvino.runtime import Core
        except ImportError:
            print("[Converter] OpenVINO runtime not installed – skipping benchmark.")
            return

        ie = Core()
        compiled = ie.compile_model(str(xml_path), "CPU")
        infer_req = compiled.create_infer_request()

        dummy = np.random.rand(1, 3, 640, 640).astype(np.float32)
        # Warm-up
        for _ in range(5):
            infer_req.infer({0: dummy})

        t0 = time.perf_counter()
        for _ in range(n_iters):
            infer_req.infer({0: dummy})
        elapsed = (time.perf_counter() - t0) / n_iters * 1000

        print(f"[Converter] Avg inference latency on CPU: {elapsed:.1f} ms/frame "
              f"({1000/elapsed:.1f} FPS)")


# ROS2 INFERENCE NODE
 

class RADOConeDetectorNode:
    

    # Minimum detection confidence to publish
    CONF_THRESHOLD = 0.45
    # Minimum bounding-box area (px²) to filter out tiny false positives
    MIN_BOX_AREA   = 800

    def __init__(self, xml_model_path: str, camera_topic: str = "/camera/image_raw"):
        self.xml_model_path = xml_model_path
        self.camera_topic   = camera_topic
        self._compiled_model = None
        self._infer_request  = None
        self._input_shape    = (640, 640)

        # Image → NUC pipeline timing stats
        self._frame_count  = 0
        self._total_ms     = 0.0

    def _load_model(self) -> None:
        try:
            from openvino.runtime import Core
        except ImportError:
            sys.exit("[RADO Node] openvino-runtime not installed.")

        ie = Core()
        # Prefer NUM_STREAMS = 1 for deterministic latency on NUC
        ie.set_property("CPU", {"NUM_STREAMS": "1", "INFERENCE_NUM_THREADS": "4"})
        self._compiled_model = ie.compile_model(self.xml_model_path, "CPU")
        self._infer_request  = self._compiled_model.create_infer_request()
        print(f"[RADO Node] OpenVINO model loaded: {self.xml_model_path}")

    def _preprocess(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Letterbox resize → normalise → NCHW float32."""
        h, w = bgr_frame.shape[:2]
        scale = min(self._input_shape[0] / h, self._input_shape[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = cv2.resize(bgr_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((*self._input_shape, 3), 114, dtype=np.uint8)
        pad_y = (self._input_shape[0] - new_h) // 2
        pad_x = (self._input_shape[1] - new_w) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        blob = canvas.astype(np.float32) / 255.0
        return np.expand_dims(blob.transpose(2, 0, 1), axis=0), scale, pad_x, pad_y

    def _postprocess(
        self,
        raw_output: np.ndarray,
        orig_h: int,
        orig_w: int,
        scale: float,
        pad_x: int,
        pad_y: int,
    ) -> List[Dict]:
        """
        Decode YOLOv8 output tensor [1, 84, 8400] → list of detections.
        Each detection: {class_id, class_name, conf, cx, cy, x1, y1, x2, y2}
        cx/cy are normalised [0..1] image coordinates sent to navigation.
        """
        # raw_output shape: [1, num_classes+4, num_anchors]
        preds = raw_output[0]          # [84, 8400]
        boxes  = preds[:4].T           # [8400, 4]  cx,cy,w,h in input-space
        scores = preds[4:].T           # [8400, 6]

        confs  = scores.max(axis=1)
        cls_ids = scores.argmax(axis=1)
        mask   = confs >= self.CONF_THRESHOLD

        detections = []
        for box, conf, cls_id in zip(boxes[mask], confs[mask], cls_ids[mask]):
            cx_in, cy_in, w_in, h_in = box

            # Remove letterbox padding and rescale to original frame
            cx_orig = (cx_in - pad_x) / scale
            cy_orig = (cy_in - pad_y) / scale
            w_orig  = w_in  / scale
            h_orig  = h_in  / scale

            x1 = int(cx_orig - w_orig / 2)
            y1 = int(cy_orig - h_orig / 2)
            x2 = int(cx_orig + w_orig / 2)
            y2 = int(cy_orig + h_orig / 2)

            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area < self.MIN_BOX_AREA:
                continue

            detections.append({
                "class_id":   int(cls_id),
                "class_name": CLASS_NAMES[int(cls_id)],
                "conf":       float(conf),
                "cx":         cx_orig / orig_w,   # normalised [0..1]
                "cy":         cy_orig / orig_h,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })

        # NMS
        detections = self._nms(detections, iou_threshold=0.45)
        return detections

    @staticmethod
    def _nms(dets: List[Dict], iou_threshold: float = 0.45) -> List[Dict]:
        """Simple class-agnostic greedy NMS."""
        if not dets:
            return []
        dets = sorted(dets, key=lambda d: d["conf"], reverse=True)
        kept = []
        for d in dets:
            suppressed = False
            for k in kept:
                inter_x1 = max(d["x1"], k["x1"])
                inter_y1 = max(d["y1"], k["y1"])
                inter_x2 = min(d["x2"], k["x2"])
                inter_y2 = min(d["y2"], k["y2"])
                inter_w  = max(0, inter_x2 - inter_x1)
                inter_h  = max(0, inter_y2 - inter_y1)
                inter    = inter_w * inter_h
                area_d   = (d["x2"]-d["x1"]) * (d["y2"]-d["y1"])
                area_k   = (k["x2"]-k["x1"]) * (k["y2"]-k["y1"])
                iou      = inter / (area_d + area_k - inter + 1e-6)
                if iou > iou_threshold:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(d)
        return kept

    def _annotate(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """Draw bounding boxes, labels, and confidence on the debug frame."""
        out = frame.copy()
        for d in detections:
            bgr = CONE_CLASSES[d["class_id"]]["bgr"]
            cv2.rectangle(out, (d["x1"], d["y1"]), (d["x2"], d["y2"]), bgr, 2)
            label = f"{d['class_name']}  {d['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (d["x1"], d["y1"] - th - 6),
                          (d["x1"] + tw + 4, d["y1"]), bgr, -1)
            cv2.putText(out, label, (d["x1"] + 2, d["y1"] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    
    def run_ros2(self) -> None:
        """
        Full ROS2 node loop. Requires a sourced ROS2 (Humble / Iron) workspace.
        Publishes:
          /rado/cone_detections  – std_msgs/String  (JSON list of detections)
          /rado/debug_image      – sensor_msgs/Image (annotated frame)
        """
        try:
            import rclpy
            from rclpy.node import Node
            from sensor_msgs.msg import Image
            from std_msgs.msg import String
            from cv_bridge import CvBridge
        except ImportError:
            sys.exit("[RADO Node] ROS2 / cv_bridge not found. Source your workspace.")

        import json

        self._load_model()

        class _InternalNode(Node):
            def __init__(inner_self):
                super().__init__("rado_cone_detector")
                inner_self.bridge    = CvBridge()
                inner_self.pub_dets  = inner_self.create_publisher(
                    String, "/rado/cone_detections", 10)
                inner_self.pub_debug = inner_self.create_publisher(
                    Image, "/rado/debug_image", 10)
                inner_self.sub = inner_self.create_subscription(
                    Image, self.camera_topic, inner_self.image_cb, 10)
                inner_self.get_logger().info(
                    f"RADO Cone Detector ready | topic: {self.camera_topic}")

            def image_cb(inner_self, msg: Image) -> None:
                t0 = time.perf_counter()

                bgr = inner_self.bridge.imgmsg_to_cv2(msg, "bgr8")
                orig_h, orig_w = bgr.shape[:2]

                blob, scale, pad_x, pad_y = self._preprocess(bgr)
                self._infer_request.infer({0: blob})
                raw = self._infer_request.get_output_tensor(0).data.copy()

                dets = self._postprocess(raw, orig_h, orig_w, scale, pad_x, pad_y)

                # Publish detections as JSON
                payload = json.dumps([{
                    "class_id":   d["class_id"],
                    "class_name": d["class_name"],
                    "confidence": round(d["conf"], 3),
                    "cx_norm":    round(d["cx"], 4),
                    "cy_norm":    round(d["cy"], 4),
                } for d in dets])
                inner_self.pub_dets.publish(String(data=payload))

                # Publish annotated debug image
                ann = self._annotate(bgr, dets)
                inner_self.pub_debug.publish(
                    inner_self.bridge.cv2_to_imgmsg(ann, "bgr8"))

                elapsed_ms = (time.perf_counter() - t0) * 1000
                self._total_ms    += elapsed_ms
                self._frame_count += 1
                if self._frame_count % 30 == 0:
                    avg = self._total_ms / self._frame_count
                    inner_self.get_logger().info(
                        f"Inference avg: {avg:.1f} ms | "
                        f"Cones detected: {len(dets)} | "
                        f"Classes: {[d['class_name'] for d in dets]}")

        rclpy.init()
        node = _InternalNode()
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            rclpy.shutdown()

    def run_standalone(self, video_source: int | str = 0) -> None:
        """
        Standalone demo (no ROS2) using a webcam or video file.
        Useful for testing the inference stack on the Intel NUC before
        integrating with the full ROS2 navigation stack.
        """
        self._load_model()
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            sys.exit(f"[RADO Node] Cannot open video source: {video_source}")

        print("[RADO Node] Running standalone inference – press Q to quit …")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()
            h, w = frame.shape[:2]
            blob, scale, pad_x, pad_y = self._preprocess(frame)
            self._infer_request.infer({0: blob})
            raw = self._infer_request.get_output_tensor(0).data.copy()
            dets = self._postprocess(raw, h, w, scale, pad_x, pad_y)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            ann = self._annotate(frame, dets)
            cv2.putText(ann, f"{elapsed_ms:.1f} ms  |  {len(dets)} cones",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("RADO Cone Detector", ann)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()




def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RADO Mission – Cone Detection Pipeline (IRC 2026)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--stage", required=True,
                   choices=["dataset", "train", "convert", "ros2", "demo"],
                   help="Pipeline stage to run")

    # Stage 1
    p.add_argument("--data_dir",   default="./dataset",
                   help="[dataset] Source dataset directory (4-class Kaggle)")
    p.add_argument("--output_dir", default="./dataset_expanded",
                   help="[dataset] Output directory for expanded 6-class dataset")
    p.add_argument("--aug_mult",   type=int, default=4,
                   help="[dataset] Synthetic images per (src_class × tgt_class) pair")

    # Stage 2
    p.add_argument("--data_yaml", default="./dataset_expanded/data.yaml",
                   help="[train] Path to YOLO data.yaml")
    p.add_argument("--base_model", default="yolov8n.pt",
                   help="[train] YOLOv8 base model (n/s/m/l)")
    p.add_argument("--epochs",    type=int, default=120)
    p.add_argument("--device",    default="0", help="[train] 'cpu' or GPU id")

    # Stage 3
    p.add_argument("--model",     default="runs/rado/cone_detect/weights/best.pt",
                   help="[convert] Path to trained .pt model")
    p.add_argument("--precision", default="FP16", choices=["FP32", "FP16"],
                   help="[convert] OpenVINO export precision")
    p.add_argument("--calib_dir", default="./dataset_expanded/images/val",
                   help="[convert] Calibration images for INT8 (optional)")

    # Stage 4
    p.add_argument("--xml_model",     default="./openvino_model/cone_detect_int8.xml",
                   help="[ros2/demo] Path to OpenVINO IR .xml file")
    p.add_argument("--camera_topic",  default="/camera/image_raw",
                   help="[ros2] ROS2 camera topic")
    p.add_argument("--video_source",  default="0",
                   help="[demo] Webcam index or video file path")

    return p


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    # Dataset expansion 
    if args.stage == "dataset":
        print("=" * 60)
        print(" STAGE 1 – HSV Synthetic Dataset Expansion")
        print("=" * 60)
        expander = HSVDatasetExpander(
            src_dir=args.data_dir,
            dst_dir=args.output_dir,
            new_classes=[4, 5],
            augment_multiplier=args.aug_mult,
        )
        expander.expand()
        print("[Done] Dataset expanded from 4 → 6 classes.")

    # Training
    elif args.stage == "train":
        print("=" * 60)
        print(" STAGE 2 – YOLOv8 Training")
        print("=" * 60)
        trainer = YOLOv8Trainer(
            data_yaml=args.data_yaml,
            model=args.base_model,
            epochs=args.epochs,
            device=args.device,
        )
        best = trainer.train()
        trainer.validate(best)

    # OpenVINO conversion
    elif args.stage == "convert":
        print("=" * 60)
        print(" STAGE 3 – OpenVINO Conversion & Quantisation")
        print("=" * 60)
        converter = OpenVINOConverter(
            model_path=args.model,
            output_dir="./openvino_model",
        )
        xml = converter.export_to_openvino(precision=args.precision)
        xml = converter.quantise_int8(xml, calibration_dir=args.calib_dir)
        converter.benchmark(xml)

    # ROS2 node 
    elif args.stage == "ros2":
        print("=" * 60)
        print(" STAGE 4 – ROS2 Inference Node")
        print("=" * 60)
        node = RADOConeDetectorNode(
            xml_model_path=args.xml_model,
            camera_topic=args.camera_topic,
        )
        node.run_ros2()

    # webcam 
    elif args.stage == "demo":
        print("=" * 60)
        print(" DEMO – Standalone Inference (no ROS2 required)")
        print("=" * 60)
        src = int(args.video_source) if args.video_source.isdigit() else args.video_source
        node = RADOConeDetectorNode(xml_model_path=args.xml_model)
        node.run_standalone(video_source=src)


if __name__ == "__main__":
    main()