"""Time one decoded 640x640 validation image at a time on the CPU."""
import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

ROOT = Path(__file__).resolve().parent
MODELS = {
    "PyTorch FP32": ["capped.pt"],
    "ONNX FP32": ["capped.onnx"],
    "OpenVINO FP32": ["fp32/model.xml", "fp32/model.bin"],
    "OpenVINO INT8": ["int8/model.xml", "int8/model.bin"],
}
THREADS = 4


def configure():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)


def read_frame(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (640, 640, 3):
        raise ValueError(f"Expected 640x640 BGR frame: {path}")
    return image


def preprocess(frame):
    rgb = np.ascontiguousarray(frame.transpose(2, 0, 1)[::-1])
    return torch.from_numpy(rgb).unsqueeze(0).float().div_(255)


def backend(name):
    path = ROOT / "models" / MODELS[name][0]
    if name == "PyTorch FP32":
        model = YOLO(path).model.float().eval().fuse(verbose=False)
        return lambda x: model(x)[0]
    if name == "ONNX FP32":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        return lambda x: torch.from_numpy(session.run(None, {input_name: x.numpy()})[0])
    import openvino as ov
    core = ov.Core()
    compiled = core.compile_model(str(path), "CPU", {
        "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32",
        "INFERENCE_NUM_THREADS": THREADS, "NUM_STREAMS": "1",
    })
    request = compiled.create_infer_request()
    def forward(x):
        request.infer({0: x.numpy()}, share_inputs=True)
        return torch.from_numpy(request.get_output_tensor().data)
    return forward


@torch.inference_mode()
def detect(forward, image, conf):
    raw = forward(preprocess(image))
    if tuple(raw.shape) != (1, 7, 8400):
        raise ValueError(f"Unexpected YOLO output {raw.shape}")
    boxes = non_max_suppression(raw, conf_thres=conf, iou_thres=0.70, max_det=100, nc=3)[0]
    boxes[:, :4].clamp_(0, 640)
    return boxes


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def measure_block(name, round_id, output):
    configure()
    cases = sorted((ROOT / "sample").glob("*.png"))
    if len(cases) != 48:
        raise ValueError("Expected the 48 supplied validation frames")
    frames = [read_frame(path) for path in cases]
    order = list(range(len(cases)))
    random.Random(42 + round_id).shuffle(order)
    forward = backend(name)
    for i in order[:12]:
        detect(forward, frames[i], 0.25)
    rows = []
    for i in order:
        start = time.perf_counter_ns()
        boxes = detect(forward, frames[i], 0.25)
        ms = (time.perf_counter_ns() - start) / 1e6
        rows.append(dict(format=name, round=round_id+1, image=cases[i].name, ms=ms, boxes=len(boxes)))
    output.write_text(json.dumps(rows), encoding="utf-8")


def run(output):
    import importlib.metadata as md
    output.mkdir(parents=True, exist_ok=True)
    names = list(MODELS)
    measurements = []
    with tempfile.TemporaryDirectory(dir=output) as temp:
        block = Path(temp) / "block.json"
        for round_id in range(4):
            for name in names[round_id:] + names[:round_id]:
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--block", name,
                                "--round-id", str(round_id), "--output", str(block)], check=True)
                measurements.extend(json.loads(block.read_text(encoding="utf-8")))
                print(f"Round {round_id+1}/4: {name}", flush=True)
    rows = []
    for name, paths in MODELS.items():
        times = np.array([r["ms"] for r in measurements if r["format"] == name])
        size = sum((ROOT / "models" / p).stat().st_size for p in paths)
        rows.append(dict(format=name, measured=len(times), median_ms=np.median(times),
                         p95_ms=np.percentile(times, 95), mean_ms=np.mean(times),
                         fps=1000/np.mean(times), file_MiB=size/(1024**2)))
    write_csv(output / "latency_raw.csv", measurements)
    write_csv(output / "latency.csv", rows)
    cpu = platform.processor()
    if os.name == "nt":
        cpu = subprocess.check_output(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True).strip() or cpu
    info = dict(cpu=cpu, os=platform.platform(), python=platform.python_version(), threads=THREADS,
                batch=1, width=640, height=640, confidence=0.25, nms_iou=0.70, max_det=100,
                warmup_per_block=12, rounds=4, frames_per_round=48, fresh_process_per_block=True, fps_definition="1000 / mean milliseconds",
                scope="Decoded BGR frame through RGB normalization, CPU inference, NMS and coordinate clipping",
                versions={p:md.version(p) for p in ("torch","torchvision","ultralytics","opencv-python","numpy","onnxruntime","openvino")})
    (output / "machine.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "timing")
    parser.add_argument("--block", choices=list(MODELS))
    parser.add_argument("--round-id", type=int)
    args = parser.parse_args()
    if args.block:
        measure_block(args.block, args.round_id, args.output)
    else:
        run(args.output)
