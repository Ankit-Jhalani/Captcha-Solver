"""
Captcha OCR - Flask API
========================
Endpoints:
    POST /predict        - Upload single image, get captcha text
    POST /predict/batch  - Upload multiple images, get all results
    GET  /health         - Health check
"""

import os
import io

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
MODEL_PATH = "/home/ankit/Desktop/captchaService/GST_Captcha_code/captcha_model.pth"
HOST       = "0.0.0.0"
PORT       = 5000
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
# ─────────────────────────────────────────────


class CRNN(nn.Module):
    def __init__(self, num_classes, img_h=50):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, img_h, 182)
            feat  = self.cnn(dummy)
            _, C, H, _ = feat.shape
            rnn_input  = C * H

        self.rnn = nn.LSTM(rnn_input, 256, num_layers=2,
                           bidirectional=True, batch_first=False)
        self.fc  = nn.Linear(512, num_classes)

    def forward(self, x):
        feat = self.cnn(x)
        B, C, H, W = feat.shape
        feat = feat.permute(3, 0, 1, 2)
        feat = feat.view(W, B, C * H)
        out, _ = self.rnn(feat)
        return self.fc(out)


def ctc_greedy_decode(log_probs, idx2char):
    pred_ids = log_probs.argmax(dim=1).tolist()
    chars, prev = [], None
    for idx in pred_ids:
        if idx != 0 and idx != prev:
            chars.append(idx2char.get(str(idx), "?"))
        prev = idx
    return "".join(chars)


def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    ckpt  = torch.load(model_path, map_location=DEVICE)
    model = CRNN(ckpt["num_classes"], ckpt["img_h"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    idx2char = {str(k): v for k, v in ckpt["idx2char"].items()}
    transform = transforms.Compose([
        transforms.Resize((ckpt["img_h"], ckpt["img_w"])),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    print(f"✓ Model loaded  |  device={DEVICE}  |  classes={ckpt['num_classes']}")
    return model, idx2char, transform


def predict_pil(model, idx2char, transform, pil_img):
    img = pil_img.convert("L")
    x   = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        log_probs = model(x).log_softmax(2)
    return ctc_greedy_decode(log_probs[:, 0, :].cpu(), idx2char)


# ── Flask App ─────────────────────────────────

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

model, idx2char, transform = load_model(MODEL_PATH)


@app.after_request
def after_request(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/health", methods=["GET", "OPTIONS"])
def health():
    return jsonify({"status": "ok", "device": DEVICE})


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict_single():
    if request.method == "OPTIONS":
        return jsonify({}), 200
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No 'image' field in request"}), 400
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"success": False, "error": "Empty filename"}), 400
    try:
        img  = Image.open(io.BytesIO(file.read()))
        text = predict_pil(model, idx2char, transform, img)
        return jsonify({"success": True, "text": text, "filename": file.filename})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/predict/batch", methods=["POST", "OPTIONS"])
def predict_batch():
    if request.method == "OPTIONS":
        return jsonify({}), 200
    files = request.files.getlist("images")
    if not files:
        return jsonify({"success": False, "error": "No 'images' files in request"}), 400
    results = []
    for file in files:
        try:
            img  = Image.open(io.BytesIO(file.read()))
            text = predict_pil(model, idx2char, transform, img)
            results.append({"filename": file.filename, "text": text})
        except Exception as e:
            results.append({"filename": file.filename, "text": None, "error": str(e)})
    return jsonify({"success": True, "results": results, "count": len(results)})


if __name__ == "__main__":
    print(f"Starting Captcha OCR API  ->  http://localhost:{PORT}")
    app.run(host=HOST, port=PORT, debug=False)
