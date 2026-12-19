"""
Facial emotion of the signer over time (the second branch of the multimodal fusion).

Self-contained on purpose: emotion_fer/ has its own config.py / models.py, which would clash with
this project's modules, so only its trained checkpoint is used here.

    er = EmotionRecognizer()                     # best model from emotion_fer/results/best.json
    timeline = er.video_timeline("signing.mp4")  # [{'t': seconds, 'probs': array|None}, ...]
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

EMOTION_DIR = Path(__file__).resolve().parent / "emotion_fer"
CASCADE = "haarcascade_frontalface_default.xml"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG = 112


def available() -> bool:
    return any((EMOTION_DIR / "checkpoints").glob("*.pt")) if (EMOTION_DIR / "checkpoints").is_dir() else False


def _pick_checkpoint(name: Optional[str]) -> Path:
    ckpt_dir = EMOTION_DIR / "checkpoints"
    if name is None:
        best = EMOTION_DIR / "results" / "best.json"
        name = json.loads(best.read_text())["best"] if best.exists() else "ferplus_soft"
    path = ckpt_dir / f"{name}.pt"
    if not path.exists():
        found = sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.is_dir() else []
        if not found:
            raise FileNotFoundError(f"No emotion checkpoint in {ckpt_dir}. Train it first "
                                    "(colab/Emotion_FER_Training.ipynb) and copy the .pt files there.")
        path = found[0]
    return path


class EmotionRecognizer:
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        path = _pick_checkpoint(model_name)
        state = torch.load(path, map_location=self.device)
        self.classes: List[str] = state["classes"]
        net = models.resnet18(weights=None)
        net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, len(self.classes)))
        net.load_state_dict(state["state_dict"])
        self.model = net.to(self.device).eval()
        self.model_name = state.get("mode", path.stem)
        self.cascade = self._load_cascade()

    @staticmethod
    def _load_cascade():
        candidates = [EMOTION_DIR / "data" / CASCADE]
        data = getattr(cv2, "data", None)
        if data is not None and getattr(data, "haarcascades", None):
            candidates.append(Path(data.haarcascades) / CASCADE)
        for p in candidates:
            if p.is_file():
                cc = cv2.CascadeClassifier(str(p))
                if not cc.empty():
                    return cc
        raise FileNotFoundError(f"{CASCADE} not found; put it in {EMOTION_DIR / 'data'}")

    # ---------------------------------------------------------------- single frame
    def find_face(self, bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Largest face in the frame (the signer), or None."""
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        side = max(30, min(gray.shape) // 12)
        faces = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(side, side))
        if len(faces) == 0:
            return None
        return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))

    def _prepare(self, bgr: np.ndarray, box) -> np.ndarray:
        x, y, w, h = box
        m = int(0.05 * w)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
        gray = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)       # FER2013 resolution
        gray = cv2.resize(gray, (IMG, IMG), interpolation=cv2.INTER_CUBIC)
        rgb = np.repeat(gray[..., None].astype(np.float32) / 255.0, 3, axis=2)
        return ((rgb - MEAN) / STD).transpose(2, 0, 1)

    @torch.no_grad()
    def classify_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """(N,3,112,112) float crops -> (N, classes) probabilities, averaged with a mirrored copy (flip TTA)."""
        x = torch.from_numpy(np.stack(crops)).to(self.device)
        p = (self.model(x).softmax(1) + self.model(torch.flip(x, dims=[3])).softmax(1)) / 2
        return p.cpu().numpy()

    # ---------------------------------------------------------------- whole video
    def video_timeline(self, video_path: str, sample_fps: float = 5.0, max_samples: int = 600,
                       progress=None) -> List[Dict]:
        """
        Emotion probabilities of the signer's face, sampled sample_fps times per second.
        Frames with no detectable face get probs=None.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and 1 < fps < 240 else 30.0
        step = max(1, int(round(fps / sample_fps)))
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1)

        times, crops, idx = [], [], []   # idx: position in `times` of each classified crop
        i = 0
        while len(times) < max_samples:
            ok = cap.grab()
            if not ok:
                break
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                times.append(i / fps)
                box = self.find_face(frame)
                if box is not None:
                    crops.append(self._prepare(frame, box))
                    idx.append(len(times) - 1)
                if progress is not None:
                    progress(0.8 * min(1.0, i / total))   # reading + face finding = 80 %, classifying = 20 %
            i += 1
        cap.release()

        probs = [None] * len(times)
        for s in range(0, len(crops), 64):
            for j, p in zip(idx[s:s + 64], self.classify_crops(crops[s:s + 64])):
                probs[j] = p
            if progress is not None:
                progress(0.8 + 0.2 * min(1.0, (s + 64) / len(crops)))
        return [{"t": t, "probs": p} for t, p in zip(times, probs)]

    # ---------------------------------------------------------------- summaries
    def summarize(self, timeline: List[Dict], start: float = 0.0, end: float = float("inf")) -> Optional[Dict]:
        """Mean emotion over [start, end] seconds -> {'emotion', 'confidence', 'probs'}, or None if no face seen."""
        ps = [f["probs"] for f in timeline if f["probs"] is not None and start <= f["t"] <= end]
        if not ps:
            return None
        mean = np.mean(ps, axis=0)
        k = int(mean.argmax())
        return {"emotion": self.classes[k], "confidence": float(mean[k]), "frames": len(ps),
                "probs": {c: round(float(v), 4) for c, v in zip(self.classes, mean)}}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python emotion_recognizer.py video.mp4")
    er = EmotionRecognizer()
    tl = er.video_timeline(sys.argv[1])
    print(f"model: {er.model_name}; faces found in {sum(f['probs'] is not None for f in tl)}/{len(tl)} samples")
    print("overall:", er.summarize(tl))
