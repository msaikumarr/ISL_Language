"""
Sign recognition from landmark sequences or videos with the trained word classifier:
a continuous sequence is split into signs at the rests between them
(utils/segmentation.py) and every sign is classified.

Usage:
    python recognizer.py --video path/to/video.mp4                    # signs + sentence (local model)
    python recognizer.py --video path/to/video.mp4 --sentence claude  # sentence with Claude
    python recognizer.py --video path/to/video.mp4 --sentence none    # signs only
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config, Config
from data.include_dataset import include_dirs
from data.preprocessing import FeatureNormalizer
from data.sign_dataset import collate_signs
from models.sign_classifier import SignClassifier
from utils.segmentation import find_sign_segments
from utils.training_utils import load_checkpoint


class SignRecognizer:
    """
    Args:
        subset: INCLUDE subset the classifier was trained on (labels and checkpoint location)
        checkpoint: classifier checkpoint (default: include<subset>/checkpoints/best_classifier.pt)
    """

    def __init__(self, config: Optional[Config] = None, subset: int = 50,
                 device: Optional[str] = None, checkpoint: Optional[str] = None):
        self.config = config or get_config()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        dirs = include_dirs(self.config, subset)
        with open(os.path.join(dirs['output'], 'labels.json'), 'r', encoding='utf-8') as f:
            self.labels = json.load(f)

        self.model = SignClassifier(self.config.model, len(self.labels)).to(self.device)
        load_checkpoint(self.model, checkpoint or os.path.join(dirs['checkpoints'], 'best_classifier.pt'),
                        device=self.device)
        self.model.eval()
        self.normalizer = FeatureNormalizer(self.config)
        self._extractor = None

    @torch.no_grad()
    def classify(self, clips: List[np.ndarray], top_k: int = 5) -> List[Dict]:
        """Word for each clip of normalised base features (one sign per clip)."""
        if not clips:
            return []
        inputs = [torch.from_numpy(self.normalizer.add_temporal_derivatives(
            self.normalizer.add_hand_shape(c.astype(np.float32)))) for c in clips]
        features, lengths, _ = collate_signs([(x, 0) for x in inputs])
        probs = torch.softmax(self.model(features.to(self.device), lengths), dim=1).cpu()
        top = probs.topk(min(top_k, len(self.labels)), dim=1)
        return [{
            'word': self.labels[int(idx[0])],
            'confidence': float(p[0]),
            'top': [(self.labels[int(i)], round(float(q), 4)) for q, i in zip(p, idx)],
        } for p, idx in zip(top.values, top.indices)]

    def recognize(self, features: np.ndarray, **segmentation) -> List[Dict]:
        """
        Split a sequence of normalised base features into signs and classify
        each one. Keyword arguments override find_sign_segments' thresholds.
        """
        segments = find_sign_segments(features, self.config, **segmentation)
        results = self.classify([features[s:e] for s, e in segments])
        for (start, end), r in zip(segments, results):
            r['start'], r['end'] = start, end
        return results

    def video_features(self, video_path: str, progress=None) -> np.ndarray:
        """Normalised base features of a whole video (no frame cap: a sentence can be long)."""
        if self._extractor is None:
            from data.feature_extraction import MediaPipeExtractor
            self._extractor = MediaPipeExtractor(self.config.mediapipe, self.config.paths.mediapipe_models_dir)
        landmarks, _ = self._extractor.extract_video_landmarks(
            video_path, target_fps=self.config.preprocessing.target_fps, max_frames=None, progress=progress)
        return self.normalizer.normalize_features(self._extractor.landmarks_to_array(landmarks))

    def recognize_video(self, video_path: str) -> List[Dict]:
        return self.recognize(self.video_features(video_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recognise the signs in a video")
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--subset', type=int, default=50, choices=[50, 263])
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--sentence', type=str, default='local', choices=['local', 'claude', 'none'],
                        help='Language model that turns the signs into a sentence')
    args = parser.parse_args()

    recognizer = SignRecognizer(subset=args.subset, device=args.device)
    fps = recognizer.config.preprocessing.target_fps
    signs = recognizer.recognize_video(args.video)
    for s in signs:
        alternatives = ", ".join(f"{w} {p:.0%}" for w, p in s['top'][1:3])
        print(f"{s['start'] / fps:5.1f}-{s['end'] / fps:5.1f}s  {s['word']:<14} {s['confidence']:.0%}  (also: {alternatives})")
    print("Signs:   ", " | ".join(s['word'] for s in signs) if signs else "(no signs found)")

    if signs and args.sentence != 'none':
        from sentence_builder import SentenceBuilder
        builder = SentenceBuilder(args.sentence)
        print("Sentence:", builder.build(signs))
        if builder.last_error:
            print(f"(language model unavailable, plain sentence used: {builder.last_error})")
