"""PharmaVision inference endpoint (Vercel Python function).

GET  /api/predict  -> health check / warm-up (loads the model if the instance is cold)
POST /api/predict  -> body = raw PNG bytes (224 x 224 crop), returns {"logits": [..], "inference_ms": n}
"""
import io
import json
import os
import time
from http.server import BaseHTTPRequestHandler

import numpy as np
import onnxruntime as ort
from PIL import Image

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
MAX_BYTES = 4 * 1024 * 1024  # Vercel request bodies are capped at ~4.5 MB

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model.onnx")

# Loaded once per function instance (at cold start), then reused by every request.
_opts = ort.SessionOptions()
_opts.intra_op_num_threads = min(2, os.cpu_count() or 1)
session = ort.InferenceSession(MODEL_PATH, _opts, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
session.run(None, {input_name: np.zeros((1, 3, SIZE, SIZE), dtype=np.float32)})  # warm-up


def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    if img.size != (SIZE, SIZE):
        img = img.resize((SIZE, SIZE), Image.BICUBIC)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])  # [1, 3, 224, 224]


class handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"status": "ok"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = 0
        if length <= 0:
            return self._send(400, {"error": "Empty request"})
        if length > MAX_BYTES:
            return self._send(413, {"error": "Image too large"})

        data = self.rfile.read(length)
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception:
            return self._send(400, {"error": "Invalid image"})

        start = time.perf_counter()
        out = session.run(None, {input_name: preprocess(img)})[0]
        ms = (time.perf_counter() - start) * 1000
        self._send(200, {"logits": [float(x) for x in out.reshape(-1)], "inference_ms": round(ms)})
