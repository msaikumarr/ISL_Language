"""Test photos (or a webcam) with OpenCV face detection + the best trained model.

  python predict.py photo.jpg [more.jpg ...]       # saves <name>_emotion.jpg and prints a sentence
  python predict.py --webcam                       # live; press q to quit
  python predict.py photo.jpg --model ferplus      # force a specific model
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
import config as C
from data_utils import eval_transform
from models import build_model
from sentence import describe_scene

COLORS = {"Angry": (0, 0, 255), "Disgust": (0, 140, 0), "Fear": (180, 0, 180), "Happy": (0, 200, 0),
          "Sad": (255, 100, 0), "Surprise": (0, 200, 255), "Neutral": (200, 200, 200)}


class EmotionDetector:
    def __init__(self, model_name=None, ckpt=None):
        if ckpt is None:
            if model_name is None:
                best = C.RESULT_DIR / "best.json"
                model_name = json.loads(best.read_text())["best"] if best.exists() else "ferplus_soft"
            ckpt = C.CKPT_DIR / f"{model_name}.pt"
        if not Path(ckpt).exists():
            sys.exit(f"Checkpoint not found: {ckpt}\nTrain first (python train.py) or copy the .pt there.")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        st = torch.load(ckpt, map_location=self.device)
        self.model = build_model(pretrained=False)
        self.model.load_state_dict(st["state_dict"]); self.model.to(self.device).eval()
        self.classes, self.name = st["classes"], st.get("mode", str(model_name))
        self.tf = eval_transform()
        self.cascade = self._load_cascade()

    @staticmethod
    def _load_cascade():
        name = "haarcascade_frontalface_default.xml"
        for p in (C.DATA_DIR / name, Path(getattr(cv2.data, "haarcascades", "")) / name):
            if p.is_file():
                cc = cv2.CascadeClassifier(str(p))
                if not cc.empty():
                    return cc
        sys.exit(f"Haar cascade not found. Download it into {C.DATA_DIR}:\n"
                 f"https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/{name}")

    def detect(self, bgr):
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        h, w = gray.shape
        faces = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(max(30, min(h, w) // 12),) * 2)
        return sorted([tuple(map(int, f)) for f in faces], key=lambda f: f[0])  # left -> right

    @torch.no_grad()
    def classify(self, bgr, box):
        x, y, w, h = box
        m = int(0.05 * w)
        crop = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
        crop = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)   # match FER2013 resolution
        t = self.tf(Image.fromarray(crop, mode="L")).unsqueeze(0).to(self.device)
        p = (self.model(t).softmax(1) + self.model(torch.flip(t, dims=[3])).softmax(1)) / 2  # flip TTA
        return p[0].cpu().numpy()

    def analyse(self, bgr):
        """-> annotated image, list of (box, probs), sentence"""
        out, results = bgr.copy(), []
        for box in self.detect(bgr):
            probs = self.classify(bgr, box)
            results.append((box, probs))
            label = self.classes[int(probs.argmax())]
            x, y, w, h = box
            col = COLORS[label]
            cv2.rectangle(out, (x, y), (x + w, y + h), col, max(2, out.shape[1] // 300))
            txt = f"{label} {probs.max():.0%}"
            sc = max(0.5, out.shape[1] / 1000)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
            cv2.rectangle(out, (x, max(0, y - th - 10)), (x + tw + 6, y), col, -1)
            cv2.putText(out, txt, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 2, cv2.LINE_AA)
        return out, results, describe_scene([p for _, p in results], self.classes)


def wrap(text, width=70):
    import textwrap
    return textwrap.wrap(text, width)


def run_webcam(det):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open webcam.")
    last = ""
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out, _, sentence = det.analyse(frame)
        for i, line in enumerate(wrap(sentence, 60)[:3]):
            cv2.putText(out, line, (10, out.shape[0] - 15 - 22 * (2 - i)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
        if sentence != last:
            print(sentence); last = sentence
        cv2.imshow("Emotion (q to quit)", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--model", choices=list(C.EXPERIMENTS), help="default: best from compare.py")
    ap.add_argument("--ckpt", help="path to a .pt checkpoint")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--show", action="store_true", help="open a window with the result")
    a = ap.parse_args()
    det = EmotionDetector(a.model, a.ckpt)
    print(f"Using model: {det.name} on {det.device}")
    if a.webcam:
        return run_webcam(det)
    if not a.images:
        ap.error("give at least one image path, or use --webcam")
    for path in a.images:
        img = cv2.imread(path)
        if img is None:
            print(f"{path}: could not read image"); continue
        out, res, sentence = det.analyse(img)
        dst = Path(path).with_name(Path(path).stem + "_emotion.jpg")
        cv2.imwrite(str(dst), out)
        print(f"\n{path}  ({len(res)} face(s)) -> {dst}")
        for i, (_, p) in enumerate(res, 1):
            print(f"  face {i}: " + ", ".join(f"{c} {v:.0%}" for c, v in zip(det.classes, p)))
        print("  Sentence:", sentence)
        if a.show:
            cv2.imshow("result", out); cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
