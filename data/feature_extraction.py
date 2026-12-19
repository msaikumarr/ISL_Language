"""
MediaPipe feature extraction for sign language videos.
Extracts pose, hand and face landmarks with the MediaPipe Tasks API
(PoseLandmarker + HandLandmarker + FaceLandmarker). The legacy
`mp.solutions.holistic` API was removed from recent MediaPipe releases.
"""

import os
# Silence MediaPipe/TFLite info logs (must be set before mediapipe is imported)
os.environ.setdefault('GLOG_minloglevel', '2')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import urllib.request
import cv2
import numpy as np
try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    mp = None
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config, Config, MediaPipeConfig, PathConfig


MODEL_URLS = {
    'pose': "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    'hand': "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task",
    'face': "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task",
}

# Full-body pose indices of the wrists, used to tell the two hands apart
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
POSE_LEFT_ELBOW = 13
POSE_RIGHT_ELBOW = 14
POSE_NOSE = 0
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12

# The face is small in these videos, so it is detected in a square crop of the
# full-resolution frame around the pose nose, this many shoulder widths wide
FACE_CROP_SHOULDER_WIDTHS = 1.0

# A hand the whole-frame detector missed is searched again in a full-resolution
# crop this many shoulder widths wide, centred a bit beyond the pose wrist
# (along the forearm), if the pose sees that wrist inside the frame
HAND_CROP_SHOULDER_WIDTHS = 1.0
HAND_CROP_FOREARM_SHIFT = 0.4
HAND_CROP_MIN_VISIBILITY = 0.5

# Frames are downscaled to this width before landmark detection (landmarks are
# normalised, so this only affects speed)
MAX_FRAME_WIDTH = 640


def check_mediapipe_available():
    """Check if MediaPipe is available and raise informative error if not."""
    if not MEDIAPIPE_AVAILABLE:
        raise ImportError(
            "MediaPipe is required for feature extraction but is not installed.\n"
            "Install it with: pip install mediapipe"
        )


def ensure_model_files(models_dir: str) -> Dict[str, str]:
    """Download the MediaPipe .task model files if they are not present."""
    os.makedirs(models_dir, exist_ok=True)
    paths = {}
    for name, url in MODEL_URLS.items():
        path = os.path.join(models_dir, os.path.basename(url))
        if not os.path.exists(path):
            print(f"Downloading MediaPipe {name} model to {path} ...")
            tmp_path = path + ".part"
            urllib.request.urlretrieve(url, tmp_path)
            os.replace(tmp_path, path)
        paths[name] = path
    return paths


@dataclass
class LandmarkData:
    """Container for extracted landmarks from a single frame."""
    pose_landmarks: Optional[np.ndarray] = None  # Shape: (num_landmarks, 3)
    left_hand_landmarks: Optional[np.ndarray] = None  # Shape: (21, 3)
    right_hand_landmarks: Optional[np.ndarray] = None  # Shape: (21, 3)
    face_landmarks: Optional[np.ndarray] = None  # Shape: (num_face_landmarks, 3)
    hand_from_crop: bool = False  # A hand was only found by the wrist-crop retry
    is_valid: bool = False


class MediaPipeExtractor:
    """
    Extract pose and hand landmarks from videos using MediaPipe Tasks.
    """

    def __init__(self, config: MediaPipeConfig, models_dir: Optional[str] = None):
        check_mediapipe_available()

        self.config = config
        self.pose_indices = config.pose_landmarks_indices
        self.face_indices = list(config.face_landmarks_indices) if config.use_face else []
        self.model_paths = ensure_model_files(models_dir or PathConfig().mediapipe_models_dir)
        self._pose = None
        self._hands = None
        self._hand_crop = None
        self._face = None

    def _open_landmarkers(self):
        """Create fresh landmarkers (VIDEO mode needs increasing timestamps per video)."""
        self.close()
        self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_paths['pose']),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        ))
        self._hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_paths['hand']),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        ))
        if self.config.hand_crop_retry:
            # IMAGE mode: every frame is a different crop, so there is nothing to track
            self._hand_crop = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self.model_paths['hand']),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=self.config.min_detection_confidence,
            ))
        if self.face_indices:
            # IMAGE mode: every frame is a different crop, so there is nothing to track
            self._face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self.model_paths['face']),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=self.config.min_detection_confidence,
            ))

    def close(self):
        for landmarker in (self._pose, self._hands, self._hand_crop, self._face):
            if landmarker is not None:
                landmarker.close()
        self._pose = None
        self._hands = None
        self._hand_crop = None
        self._face = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def extract_frame_landmarks(self, frame: np.ndarray, timestamp_ms: int) -> LandmarkData:
        """
        Extract landmarks from a single BGR frame.

        x is multiplied by width/height so x and y share the same scale.
        """
        full_frame = frame
        h, w = frame.shape[:2]
        if w > MAX_FRAME_WIDTH:
            frame = cv2.resize(frame, (MAX_FRAME_WIDTH, int(h * MAX_FRAME_WIDTH / w)))
            h, w = frame.shape[:2]
        aspect = w / h

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        pose_result = self._pose.detect_for_video(image, timestamp_ms)
        hand_result = self._hands.detect_for_video(image, timestamp_ms)

        def to_array(landmarks):
            arr = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
            arr[:, 0] *= aspect
            arr[:, 2] *= aspect  # z uses roughly the same scale as x
            return arr

        data = LandmarkData()
        pose_all = None
        if pose_result.pose_landmarks:
            pose_all = to_array(pose_result.pose_landmarks[0])
            data.pose_landmarks = pose_all[self.pose_indices]

        hands = [to_array(h_lms) for h_lms in hand_result.hand_landmarks]
        labels = [h[0].category_name for h in hand_result.handedness]
        left, right = self._assign_hands(hands, labels, pose_all)
        if self._hand_crop is not None and pose_result.pose_landmarks:
            pose = pose_result.pose_landmarks[0]
            if left is None:
                left = self._detect_hand_in_crop(full_frame, pose, POSE_LEFT_WRIST, POSE_LEFT_ELBOW, aspect)
                data.hand_from_crop |= left is not None
            if right is None:
                right = self._detect_hand_in_crop(full_frame, pose, POSE_RIGHT_WRIST, POSE_RIGHT_ELBOW, aspect)
                data.hand_from_crop |= right is not None
        data.left_hand_landmarks = left
        data.right_hand_landmarks = right

        if self._face is not None and pose_result.pose_landmarks:
            data.face_landmarks = self._detect_face(full_frame, pose_result.pose_landmarks[0], aspect)

        data.is_valid = data.pose_landmarks is not None
        return data

    def _detect_face(self, frame: np.ndarray, pose_landmarks, aspect: float) -> Optional[np.ndarray]:
        """
        Run the face landmarker on a square crop around the nose and map the
        selected points back to whole-frame coordinates (same scaling as the
        pose and hands: x and z multiplied by width/height).
        """
        H, W = frame.shape[:2]
        nose = pose_landmarks[POSE_NOSE]
        ls, rs = pose_landmarks[POSE_LEFT_SHOULDER], pose_landmarks[POSE_RIGHT_SHOULDER]
        shoulder_px = np.hypot((ls.x - rs.x) * W, (ls.y - rs.y) * H)
        size = int(max(shoulder_px * FACE_CROP_SHOULDER_WIDTHS, 48))
        x0 = int(np.clip(nose.x * W - size / 2, 0, max(W - 1, 0)))
        y0 = int(np.clip(nose.y * H - size / 2, 0, max(H - 1, 0)))
        crop = frame[y0:y0 + size, x0:x0 + size]
        ch, cw = crop.shape[:2]
        if ch < 16 or cw < 16:
            return None

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self._face.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not result.face_landmarks:
            return None
        lms = result.face_landmarks[0]
        pts = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in self.face_indices], dtype=np.float32)
        out = np.empty_like(pts)
        out[:, 0] = (x0 + pts[:, 0] * cw) / W * aspect
        out[:, 1] = (y0 + pts[:, 1] * ch) / H
        out[:, 2] = pts[:, 2] * cw / W * aspect
        return out

    def _detect_hand_in_crop(self, frame: np.ndarray, pose_landmarks, wrist_idx: int,
                             elbow_idx: int, aspect: float) -> Optional[np.ndarray]:
        """
        Look for one hand in a full-resolution crop around a pose wrist and map
        its landmarks back to whole-frame coordinates. Returns None when the
        wrist is outside the frame or the hand found is not at that wrist.
        """
        H, W = frame.shape[:2]
        wrist, elbow = pose_landmarks[wrist_idx], pose_landmarks[elbow_idx]
        visibility = getattr(wrist, 'visibility', None)
        if visibility is not None and visibility < HAND_CROP_MIN_VISIBILITY:
            return None
        if not (0.0 <= wrist.x <= 1.0 and 0.0 <= wrist.y <= 1.0):
            return None

        ls, rs = pose_landmarks[POSE_LEFT_SHOULDER], pose_landmarks[POSE_RIGHT_SHOULDER]
        shoulder_px = np.hypot((ls.x - rs.x) * W, (ls.y - rs.y) * H)
        size = int(min(max(shoulder_px * HAND_CROP_SHOULDER_WIDTHS, 64), W, H))
        cx = (wrist.x + HAND_CROP_FOREARM_SHIFT * (wrist.x - elbow.x)) * W
        cy = (wrist.y + HAND_CROP_FOREARM_SHIFT * (wrist.y - elbow.y)) * H
        x0 = int(np.clip(cx - size / 2, 0, W - size))
        y0 = int(np.clip(cy - size / 2, 0, H - size))
        crop = frame[y0:y0 + size, x0:x0 + size]

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self._hand_crop.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not result.hand_landmarks:
            return None
        pts = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]], dtype=np.float32)

        # The other hand can be in the crop too: keep the hand only if its wrist is at this wrist
        if np.hypot(x0 + pts[0, 0] * size - wrist.x * W, y0 + pts[0, 1] * size - wrist.y * H) > 0.35 * size:
            return None
        out = np.empty_like(pts)
        out[:, 0] = (x0 + pts[:, 0] * size) / W * aspect
        out[:, 1] = (y0 + pts[:, 1] * size) / H
        out[:, 2] = pts[:, 2] * size / W * aspect
        return out

    @staticmethod
    def _assign_hands(hands, labels, pose_all):
        """
        Decide which detected hand is the signer's left and which is the right,
        by matching each hand's wrist to the pose wrists. Falls back to
        MediaPipe's handedness label when no pose was found.
        """
        left = right = None
        if not hands:
            return left, right

        if pose_all is not None:
            lw = pose_all[POSE_LEFT_WRIST, :2]
            rw = pose_all[POSE_RIGHT_WRIST, :2]
            d = [(np.linalg.norm(h[0, :2] - lw), np.linalg.norm(h[0, :2] - rw)) for h in hands]
            if len(hands) == 1:
                if d[0][0] <= d[0][1]:
                    left = hands[0]
                else:
                    right = hands[0]
            else:
                # Two hands: pick the pairing with the smaller total distance
                if d[0][0] + d[1][1] <= d[0][1] + d[1][0]:
                    left, right = hands[0], hands[1]
                else:
                    left, right = hands[1], hands[0]
            return left, right

        for hand, label in zip(hands, labels):
            if label == 'Left' and left is None:
                left = hand
            elif right is None:
                right = hand
        return left, right

    @staticmethod
    def select_frame_indices(
        total_frames: int,
        original_fps: float,
        target_fps: Optional[int],
        max_frames: Optional[int]
    ) -> List[int]:
        """
        Choose which frames to process: resample to target_fps by timestamp,
        then uniformly subsample to max_frames (so long clips keep their ending).
        """
        if target_fps and target_fps < original_fps:
            duration = total_frames / original_fps
            n = max(1, int(round(duration * target_fps)))
            indices = np.linspace(0, total_frames - 1, n)
        else:
            indices = np.arange(total_frames)

        if max_frames and len(indices) > max_frames:
            indices = np.linspace(0, total_frames - 1, max_frames)

        return sorted(set(int(round(i)) for i in indices))

    def extract_video_landmarks(
        self,
        video_path: str,
        target_fps: Optional[int] = None,
        max_frames: Optional[int] = None,
        progress=None
    ) -> Tuple[List[LandmarkData], Dict]:
        """
        Extract landmarks from the sampled frames of a video.
        progress: optional callback called with the fraction done (0-1).

        Returns:
            Tuple of (list of LandmarkData, metadata dict)
        """
        video_path = os.path.abspath(video_path)
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise ValueError(f"Could not open video: {video_path}")

            original_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if total_frames <= 0:
                raise ValueError(f"Invalid video properties: frames={total_frames}")

            wanted = self.select_frame_indices(total_frames, original_fps, target_fps, max_frames)
            wanted_set = set(wanted)
            last_wanted = wanted[-1]

            self._open_landmarkers()
            landmarks_list = []
            frame_idx = 0
            while frame_idx <= last_wanted:
                # grab() skips decoding for frames we don't need
                if not cap.grab():
                    break
                if frame_idx in wanted_set:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    timestamp_ms = int(frame_idx * 1000.0 / original_fps)
                    landmarks_list.append(self.extract_frame_landmarks(frame, timestamp_ms))
                    if progress is not None:
                        progress(len(landmarks_list) / len(wanted))
                frame_idx += 1
        finally:
            cap.release()
            self.close()

        metadata = {
            'video_path': video_path,
            'original_fps': original_fps,
            'target_fps': target_fps,
            'total_original_frames': total_frames,
            'extracted_frames': len(landmarks_list),
            'width': width,
            'height': height,
            'valid_frames': sum(1 for lm in landmarks_list if lm.is_valid),
            'frames_with_hands': sum(
                1 for lm in landmarks_list
                if lm.left_hand_landmarks is not None or lm.right_hand_landmarks is not None
            ),
            'frames_with_hand_from_crop': sum(1 for lm in landmarks_list if lm.hand_from_crop),
            'frames_with_face': sum(1 for lm in landmarks_list if lm.face_landmarks is not None),
        }
        return landmarks_list, metadata

    def landmarks_to_array(
        self,
        landmarks_list: List[LandmarkData],
        fill_missing: bool = True
    ) -> np.ndarray:
        """
        Convert list of LandmarkData to an array of shape (num_frames, 279):
        [pose (6x3), left hand (21x3), right hand (21x3), face (45x3)] flattened
        (no face columns when face extraction is off).
        Missing parts are left as zeros, then (optionally) filled from
        neighbouring frames.
        """
        num_frames = len(landmarks_list)
        pose_dim = len(self.pose_indices) * 3
        hand_dim = self.config.num_hand_landmarks * 3
        face_dim = len(self.face_indices) * 3
        face_start = pose_dim + 2 * hand_dim
        total_dim = face_start + face_dim

        features = np.zeros((num_frames, total_dim), dtype=np.float32)
        masks = np.zeros((num_frames, 4), dtype=bool)  # pose, left, right, face present

        for i, lm in enumerate(landmarks_list):
            if lm.pose_landmarks is not None:
                features[i, :pose_dim] = lm.pose_landmarks.flatten()
                masks[i, 0] = True
            if lm.left_hand_landmarks is not None:
                features[i, pose_dim:pose_dim + hand_dim] = lm.left_hand_landmarks.flatten()
                masks[i, 1] = True
            if lm.right_hand_landmarks is not None:
                features[i, pose_dim + hand_dim:face_start] = lm.right_hand_landmarks.flatten()
                masks[i, 2] = True
            if face_dim and lm.face_landmarks is not None:
                features[i, face_start:] = lm.face_landmarks.flatten()
                masks[i, 3] = True

        if fill_missing:
            slices = [
                slice(0, pose_dim),
                slice(pose_dim, pose_dim + hand_dim),
                slice(pose_dim + hand_dim, face_start),
                slice(face_start, total_dim),
            ]
            # The body and face are always in view, so fill any gap; hands
            # leave the frame, so only short gaps are filled
            max_gaps = [None, 5, 5, None]
            for part, sl in enumerate(slices):
                if sl.stop > sl.start:
                    features[:, sl] = self._interpolate_missing(features[:, sl], masks[:, part],
                                                                max_gap=max_gaps[part])

        return features

    @staticmethod
    def _interpolate_missing(part: np.ndarray, present: np.ndarray, max_gap: Optional[int]) -> np.ndarray:
        """
        Linearly interpolate frames where this body part was not detected.
        For hands only short gaps (<= max_gap frames) are filled: a hand that is
        out of frame for a long time should stay zero.
        """
        if not present.any() or present.all():
            return part
        out = part.copy()
        idx = np.where(present)[0]
        for i in np.where(~present)[0]:
            prev = idx[idx < i]
            nxt = idx[idx > i]
            p = prev[-1] if len(prev) else None
            n = nxt[0] if len(nxt) else None
            if max_gap is not None:
                gap_start = p if p is not None else -1
                gap_end = n if n is not None else len(part)
                if gap_end - gap_start - 1 > max_gap or p is None or n is None:
                    continue
            if p is not None and n is not None:
                alpha = (i - p) / (n - p)
                out[i] = (1 - alpha) * part[p] + alpha * part[n]
            elif p is not None:
                out[i] = part[p]
            else:
                out[i] = part[n]
        return out


def extract_features_from_video(
    video_path: str,
    config: Config,
    extractor: Optional[MediaPipeExtractor] = None
) -> Tuple[np.ndarray, Dict]:
    """
    Extract raw (un-normalised) landmark features from a video file.

    Returns:
        Tuple of (feature array (frames, 279), metadata)
    """
    if extractor is None:
        extractor = MediaPipeExtractor(config.mediapipe, config.paths.mediapipe_models_dir)

    landmarks_list, metadata = extractor.extract_video_landmarks(
        video_path,
        target_fps=config.preprocessing.target_fps,
        max_frames=config.preprocessing.max_video_length
    )
    features = extractor.landmarks_to_array(landmarks_list)
    return features, metadata


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test MediaPipe feature extraction on one video")
    parser.add_argument('--video', type=str, default=None)
    args = parser.parse_args()

    config = get_config()
    extractor = MediaPipeExtractor(config.mediapipe, config.paths.mediapipe_models_dir)

    test_video = args.video
    if test_video is None and os.path.isdir(config.paths.videos_dir):
        for folder in sorted(os.listdir(config.paths.videos_dir)):
            folder_path = os.path.join(config.paths.videos_dir, folder)
            if os.path.isdir(folder_path):
                vids = [f for f in sorted(os.listdir(folder_path)) if f.lower().endswith(('.mp4', '.avi', '.mov'))]
                if vids:
                    test_video = os.path.join(folder_path, vids[0])
                    break

    if test_video:
        print(f"Testing with video: {test_video}")
        features, metadata = extract_features_from_video(test_video, config, extractor)
        print(f"Extracted features shape: {features.shape}")
        print(f"Metadata: {metadata}")
    else:
        print("No test video found. Pass --video or set ISL_VIDEOS_DIR.")
