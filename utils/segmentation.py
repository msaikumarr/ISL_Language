"""
Split a continuous signing sequence into individual signs.

The signer lowers both hands (a short rest) between signs, so a rest is a
stretch of frames where both wrists are low and (optionally) still. Height is
the main cue rather than speed because many signs hold the hands still for a
moment, which a speed-only pause detector would cut in two; the speed
condition keeps signs that move low (e.g. a hand moving down) from being
mistaken for a rest.

Works on normalised base features (shoulder-centred, scaled by shoulder width,
y pointing down), so the thresholds are in shoulder widths below the shoulders.
"""

import numpy as np
from typing import List, Optional, Tuple

from config import Config

# Both wrists lower than this (in shoulder widths below the shoulder line) = resting.
# INCLUDE clips rest at about 1.6 and sign at 0 - 0.9.
REST_WRIST_Y = 1.2
# ...and, while the wrists are only partly lowered (between REST_WRIST_Y and
# FULL_REST_WRIST_Y), moving less than this (shoulder widths per frame,
# averaged over 3 frames). At rest INCLUDE wrists move about 0.01 - 0.03,
# signing hands 0.1 - 0.6. None = height only.
MAX_REST_SPEED = 0.15
# Wrists at least this low are at the resting position: a rest even while still
# moving. A signer who goes quickly from one sign to the next passes through
# the resting position in 1-2 frames, at speed; requiring stillness there would
# merge the two signs.
FULL_REST_WRIST_Y = 1.5
# Raised stretches shorter than this are noise (a twitch, a missed detection)
MIN_SIGN_FRAMES = 4
# Rests shorter than this do not split a sign
MIN_REST_FRAMES = 2
# Rest frames kept on each side of a sign, like the rest at the start and end
# of the training clips
CONTEXT_FRAMES = 3


def wrist_positions(features: np.ndarray, config: Config) -> np.ndarray:
    """(T, 2, 2) x, y of the left and right pose wrists."""
    indices = list(config.mediapipe.pose_landmarks_indices)
    pose = features[:, :len(indices) * 3].reshape(len(features), len(indices), 3)
    return pose[:, [indices.index(15), indices.index(16)], :2]


def wrist_heights(features: np.ndarray, config: Config) -> np.ndarray:
    """(T, 2) y of the left and right pose wrists."""
    return wrist_positions(features, config)[..., 1]


def wrist_speed(features: np.ndarray, config: Config) -> np.ndarray:
    """(T,) speed of the faster wrist, averaged over 3 frames."""
    wrists = wrist_positions(features, config)
    if len(wrists) < 2:
        return np.zeros(len(wrists))
    step = np.linalg.norm(np.diff(wrists, axis=0), axis=2).max(axis=1)
    speed = np.r_[step[0], step]
    return np.convolve(np.pad(speed, 1, mode='edge'), np.ones(3) / 3, mode='valid')


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """[start, end) of each run of True values."""
    padded = np.r_[False, mask, False].astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def find_sign_segments(
    features: np.ndarray,
    config: Config,
    rest_y: float = REST_WRIST_Y,
    max_rest_speed: Optional[float] = MAX_REST_SPEED,
    full_rest_y: float = FULL_REST_WRIST_Y,
    min_sign_frames: int = MIN_SIGN_FRAMES,
    min_rest_frames: int = MIN_REST_FRAMES,
    context: int = CONTEXT_FRAMES,
) -> List[Tuple[int, int]]:
    """
    Frame ranges [start, end) of the signs in a sequence, each widened by
    `context` frames of the surrounding rest (never into a neighbouring sign).
    """
    heights = wrist_heights(features, config)
    raised = (heights < rest_y).any(axis=1)
    if max_rest_speed is not None:
        partly_lowered = (heights < full_rest_y).any(axis=1)
        raised |= partly_lowered & (wrist_speed(features, config) >= max_rest_speed)

    # Close short rests, then drop short raised stretches
    for start, end in _runs(~raised):
        if 0 < start and end < len(raised) and end - start < min_rest_frames:
            raised[start:end] = True
    signs = [(s, e) for s, e in _runs(raised) if e - s >= min_sign_frames]

    widened = []
    for i, (start, end) in enumerate(signs):
        prev_end = signs[i - 1][1] if i > 0 else 0
        next_start = signs[i + 1][0] if i + 1 < len(signs) else len(features)
        # Share a rest between neighbours instead of overlapping them
        left = max(prev_end + (start - prev_end) // 2, start - context) if i > 0 else max(0, start - context)
        right = min(end + (next_start - end) // 2, end + context) if i + 1 < len(signs) else min(len(features), end + context)
        widened.append((int(left), int(right)))
    return widened
