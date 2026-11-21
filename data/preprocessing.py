"""
Data preprocessing pipeline for sign videos.

Feature extraction (slow, MediaPipe) is done once per video and saved as
normalised base features of shape (frames, 144). Augmentation and temporal
derivatives are applied on the fly in the Dataset, so every epoch sees a
different augmentation and the saved features can be reused across splits.
"""

import os
import re
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config, Config, FACE_NOSE, FACE_EYE_OUTER, FACE_MIRROR_PAIRS


class FeatureNormalizer:
    """
    Normalize pose and hand features using shoulder-centered coordinates.
    """

    def __init__(self, config: Config):
        self.config = config
        self.preprocessing = config.preprocessing
        self.mediapipe = config.mediapipe

        # Pose landmarks order: [11, 12, 13, 14, 15, 16] = [L_shoulder, R_shoulder, ...]
        self.left_shoulder_idx = 0 * 3
        self.right_shoulder_idx = 1 * 3

        self.num_pose_landmarks = len(self.mediapipe.pose_landmarks_indices)
        self.pose_dim = self.num_pose_landmarks * 3
        self.hand_dim = self.mediapipe.num_hand_landmarks * 3

        face = list(self.mediapipe.face_landmarks_indices) if self.mediapipe.use_face else []
        self.num_face_landmarks = len(face)
        self.face_start = self.num_pose_landmarks + 2 * self.mediapipe.num_hand_landmarks
        if face:
            self.face_nose = face.index(FACE_NOSE)
            self.face_eyes = tuple(face.index(i) for i in FACE_EYE_OUTER)

    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        """
        Centre every landmark on the per-frame mid-shoulder point and divide
        by the video's median inter-shoulder distance. Missing hands (all
        zeros) stay zero.

        Args:
            features: Raw features of shape (num_frames, 144)
        """
        if len(features) == 0:
            return features

        num_frames = len(features)
        points = features.reshape(num_frames, -1, 3).astype(np.float32)

        left_shoulder = points[:, self.left_shoulder_idx // 3]
        right_shoulder = points[:, self.right_shoulder_idx // 3]

        if self.preprocessing.normalize_to_shoulder:
            center = (left_shoulder + right_shoulder) / 2
        else:
            center = np.zeros((num_frames, 3), dtype=np.float32)

        if self.preprocessing.use_inter_shoulder_scaling:
            # One scale per video (median shoulder width) - a per-frame scale
            # explodes on frames where the shoulders are mis-detected
            widths = np.linalg.norm(left_shoulder - right_shoulder, axis=1)
            widths = widths[widths > 1e-6]
            video_scale = float(np.median(widths)) if len(widths) else 1.0
            scale = np.full(num_frames, video_scale, dtype=np.float32)
        else:
            scale = np.ones(num_frames, dtype=np.float32)

        present = np.any(points != 0, axis=2, keepdims=True)
        normalized = (points - center[:, None, :]) / scale[:, None, None]
        normalized = np.where(present, normalized, 0.0)

        return normalized.reshape(num_frames, -1).astype(np.float32)

    def add_hand_shape(self, features: np.ndarray) -> np.ndarray:
        """
        Append local shape features (num_frames, 279) -> (num_frames, 540):
          * each hand relative to its wrist, divided by the wrist-to-middle-knuckle distance
          * the face relative to the nose tip, divided by the outer-eye-corner distance
        Missing hands/faces and missing landmarks stay zero.
        """
        if not getattr(self.preprocessing, 'use_hand_shape', False):
            return features
        num_frames = len(features)
        points = features.reshape(num_frames, -1, 3)
        num_hand = self.mediapipe.num_hand_landmarks
        groups = [
            (self.num_pose_landmarks, num_hand, 0, (0, 9)),
            (self.num_pose_landmarks + num_hand, num_hand, 0, (0, 9)),
        ]
        if self.num_face_landmarks and points.shape[1] > self.face_start:
            groups.append((self.face_start, self.num_face_landmarks, self.face_nose, self.face_eyes))
        parts = [features]
        for start, count, origin, (a, b) in groups:
            group = points[:, start:start + count]
            ref = group[:, origin:origin + 1]
            size = np.linalg.norm(group[:, b] - group[:, a], axis=1)
            size = np.where(size > 1e-6, size, 1.0)
            shape = (group - ref) / size[:, None, None]
            present = np.any(group != 0, axis=2, keepdims=True) & np.any(ref != 0, axis=2, keepdims=True)
            parts.append(np.where(present, shape, 0.0).reshape(num_frames, -1))
        return np.concatenate(parts, axis=1).astype(np.float32)

    def add_temporal_derivatives(self, features: np.ndarray) -> np.ndarray:
        """
        Append velocity and acceleration features.

        Args:
            features: Normalized features of shape (num_frames, base_features)

        Returns:
            Features of shape (num_frames, base_features * 3)
        """
        parts = [features]
        if self.preprocessing.use_velocity:
            velocity = np.zeros_like(features)
            velocity[1:] = features[1:] - features[:-1]
            parts.append(velocity)
        if self.preprocessing.use_acceleration:
            acceleration = np.zeros_like(features)
            if len(features) > 2:
                acceleration[2:] = features[2:] - 2 * features[1:-1] + features[:-2]
            parts.append(acceleration)
        return np.concatenate(parts, axis=1).astype(np.float32)


class DataAugmenter:
    """
    Data augmentation applied to normalised base features (frames, 144).
    """

    def __init__(self, config: Config):
        self.config = config
        self.preprocessing = config.preprocessing

    def augment(self, features: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        augmented = self._mirror(features, rng)
        augmented = self._temporal_scale(augmented, rng)
        augmented = self._spatial_transform(augmented, rng)
        augmented = self._add_spatial_noise(augmented, rng)
        augmented = self._landmark_dropout(augmented, rng)
        augmented = self._time_mask(augmented, rng)
        return augmented.astype(np.float32)

    def _mirror(self, features: np.ndarray, rng) -> np.ndarray:
        """
        Flip left/right: negate x (features are centred on the shoulders) and
        swap left/right pose points and the two hands.
        """
        if rng.random() >= getattr(self.preprocessing, 'mirror_prob', 0.0):
            return features
        mp_cfg = self.config.mediapipe
        num_pose = len(mp_cfg.pose_landmarks_indices)
        num_hand = mp_cfg.num_hand_landmarks
        points = features.reshape(len(features), -1, 3).copy()
        present = np.any(points != 0, axis=2)
        points[..., 0] = np.where(present, -points[..., 0], 0.0)
        # Pose points come in (left, right) pairs: shoulders, elbows, wrists
        pose_order = [i ^ 1 for i in range(num_pose)]
        hand_order = list(range(num_pose + num_hand, num_pose + 2 * num_hand)) + \
            list(range(num_pose, num_pose + num_hand))
        face_order = []
        face_start = num_pose + 2 * num_hand
        if points.shape[1] > face_start:
            face = list(mp_cfg.face_landmarks_indices)
            mirror = {i: i for i in face}
            for a, b in FACE_MIRROR_PAIRS:
                mirror[a], mirror[b] = b, a
            face_order = [face_start + face.index(mirror[i]) for i in face]
        points = points[:, pose_order + hand_order + face_order]
        return points.reshape(len(features), -1)

    def _temporal_scale(self, features: np.ndarray, rng) -> np.ndarray:
        """Random speed change by resampling the sequence."""
        scale_min, scale_max = self.preprocessing.temporal_scale_range
        num_frames = len(features)
        new_num_frames = max(2, int(round(num_frames * rng.uniform(scale_min, scale_max))))
        if new_num_frames == num_frames or num_frames < 2:
            return features

        old_t = np.linspace(0, 1, num_frames)
        new_t = np.linspace(0, 1, new_num_frames)
        # Keep "missing" (zero) hands missing rather than interpolating towards zero
        nearest = np.clip(np.round(new_t * (num_frames - 1)).astype(int), 0, num_frames - 1)
        resampled = np.stack([np.interp(new_t, old_t, features[:, i]) for i in range(features.shape[1])], axis=1)
        missing = features[nearest] == 0
        resampled[missing] = 0
        return resampled

    def _spatial_transform(self, features: np.ndarray, rng) -> np.ndarray:
        """Small random rotation (in the image plane) and scaling around the shoulder centre."""
        angle = np.deg2rad(rng.uniform(-10, 10))
        scale = rng.uniform(0.9, 1.1)
        rot = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ], dtype=np.float32) * scale
        points = features.reshape(len(features), -1, 3)
        present = np.any(points != 0, axis=2, keepdims=True)
        points = np.where(present, points @ rot.T, 0.0)
        return points.reshape(len(features), -1)

    def _add_spatial_noise(self, features: np.ndarray, rng) -> np.ndarray:
        """Gaussian noise on detected landmarks only."""
        noise = rng.normal(0, self.preprocessing.spatial_noise_std, features.shape)
        return np.where(features != 0, features + noise, 0.0)

    def _landmark_dropout(self, features: np.ndarray, rng) -> np.ndarray:
        """Randomly zero out individual landmarks."""
        p = self.preprocessing.dropout_landmarks_prob
        if p <= 0:
            return features
        points = features.reshape(len(features), -1, 3).copy()
        drop = rng.random(points.shape[:2]) < p
        points[drop] = 0
        return points.reshape(len(features), -1)

    def _time_mask(self, features: np.ndarray, rng) -> np.ndarray:
        """Blank one random span of frames (as if the signer was not detected)."""
        max_len = int(len(features) * getattr(self.preprocessing, 'time_mask_max_frac', 0.0))
        if max_len < 1 or rng.random() >= getattr(self.preprocessing, 'time_mask_prob', 0.0):
            return features
        span = rng.integers(1, max_len + 1)
        start = rng.integers(0, len(features) - span + 1)
        features = features.copy()
        features[start:start + span] = 0
        return features


def feature_filename(sample: Dict) -> str:
    """File name for a sample's features (independent of which split it is in)."""
    name = sample.get('sample_id') or f"{sample['folder_name']}/{sample['video_filename']}"
    name = os.path.splitext(name)[0]
    return re.sub(r'[^\w\-]+', '_', name).strip('_') + ".npy"


def feature_path_for(sample: Dict, config: Config) -> str:
    return os.path.join(config.paths.features_dir, feature_filename(sample))


def video_path_for(sample: Dict, config: Config) -> str:
    """Resolve a sample's video, relative to the configured videos folder."""
    if sample.get('video_relpath'):
        return os.path.join(config.paths.videos_dir, *sample['video_relpath'].split('/'))
    return sample['video_path']


def preprocess_video(
    video_path: str,
    config: Config,
    extractor,
    normalizer: FeatureNormalizer,
) -> Tuple[np.ndarray, Dict]:
    """
    Extract and normalise base features (frames, 144) for one video.
    """
    from data.feature_extraction import extract_features_from_video

    features, metadata = extract_features_from_video(video_path, config, extractor)

    if len(features) < config.preprocessing.min_video_length:
        metadata['skipped'] = True
        metadata['skip_reason'] = 'too_short'
        return features, metadata
    if metadata['valid_frames'] == 0:
        metadata['skipped'] = True
        metadata['skip_reason'] = 'no_pose_detected'
        return features, metadata

    features = normalizer.normalize_features(features)
    metadata['processed_shape'] = list(features.shape)
    metadata['skipped'] = False
    return features, metadata


# --- multiprocessing helpers -------------------------------------------------

_worker_state = {}


def _init_worker():
    from data.feature_extraction import MediaPipeExtractor
    config = get_config()
    _worker_state['config'] = config
    _worker_state['extractor'] = MediaPipeExtractor(config.mediapipe, config.paths.mediapipe_models_dir)
    _worker_state['normalizer'] = FeatureNormalizer(config)


def _process_one(job: Tuple[str, str]) -> Dict:
    video_path, out_path = job
    try:
        features, metadata = preprocess_video(
            video_path, _worker_state['config'], _worker_state['extractor'], _worker_state['normalizer']
        )
        if not metadata.get('skipped'):
            tmp_path = out_path[:-4] + ".tmp.npy"
            np.save(tmp_path, features)
            os.replace(tmp_path, out_path)
        metadata.pop('video_path', None)
        return {'video': video_path, **metadata}
    except Exception as e:
        return {'video': video_path, 'skipped': True, 'skip_reason': f'error: {e}'}


def preprocess_dataset(
    config: Config,
    splits: Dict[str, List[Dict]],
    num_workers: int = 1,
    overwrite: bool = False,
) -> Dict[str, int]:
    """
    Extract features for every video in the splits. Videos whose feature file
    already exists are skipped, so this can be re-run after an interruption.
    """
    os.makedirs(config.paths.features_dir, exist_ok=True)

    jobs = []
    seen = set()
    for samples in splits.values():
        for sample in samples:
            out_path = feature_path_for(sample, config)
            if out_path in seen:
                continue
            seen.add(out_path)
            if overwrite or not os.path.exists(out_path):
                jobs.append((video_path_for(sample, config), out_path))

    print(f"{len(seen)} videos in splits, {len(seen) - len(jobs)} already extracted, {len(jobs)} to do")

    log_path = os.path.join(config.paths.features_dir, "extraction_log.json")
    log = {}
    if os.path.exists(log_path):
        with open(log_path, 'r', encoding='utf-8') as f:
            log = json.load(f)

    def record(result):
        # folder/file: the same file name can appear in several word folders
        key = '/'.join(os.path.normpath(result['video']).split(os.sep)[-2:])
        log[key] = result
        if len(log) % 25 == 0:
            _save_log(log, log_path)

    if jobs:
        if num_workers > 1:
            import multiprocessing as mp_
            with mp_.Pool(num_workers, initializer=_init_worker) as pool:
                for result in tqdm(pool.imap_unordered(_process_one, jobs), total=len(jobs), desc="Extracting"):
                    record(result)
        else:
            _init_worker()
            for job in tqdm(jobs, desc="Extracting"):
                record(_process_one(job))
        _save_log(log, log_path)

    skipped = {k: v.get('skip_reason') for k, v in log.items() if v.get('skipped')}
    if skipped:
        print(f"Skipped {len(skipped)} videos:")
        for name, reason in list(skipped.items())[:20]:
            print(f"  {name}: {reason}")

    stats = {}
    for split_name, samples in splits.items():
        stats[split_name] = sum(os.path.exists(feature_path_for(s, config)) for s in samples)
        print(f"{split_name:>8}: {stats[split_name]}/{len(samples)} videos have features")
    return stats


def _save_log(log, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(log, f, indent=1, default=str)
