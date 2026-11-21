"""
Configuration for the Indian Sign Language video-to-sentence system
(MediaPipe landmarks -> word signs -> sentence).
Contains all hyperparameters for data processing, model architecture, and training.
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class PathConfig:
    """
    Paths configuration.

    Defaults are relative to the project folder so the same code runs on
    Windows and on Colab. Override any of them with environment variables:
        ISL_VIDEOS_DIR  - folder the samples' video_relpath is relative to
        ISL_OUTPUT_DIR  - where features, checkpoints and logs go
    """
    videos_dir: str = field(default_factory=lambda: os.environ.get(
        "ISL_VIDEOS_DIR", os.path.join(PROJECT_ROOT, "dataset")))

    # MediaPipe Tasks model files (downloaded automatically on first use)
    mediapipe_models_dir: str = field(default_factory=lambda: os.environ.get(
        "ISL_MEDIAPIPE_MODELS_DIR", os.path.join(PROJECT_ROOT, "mediapipe_models")))

    # Output paths
    output_dir: str = field(default_factory=lambda: os.environ.get(
        "ISL_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "outputs")))
    features_dir: str = field(init=False)
    checkpoints_dir: str = field(init=False)
    logs_dir: str = field(init=False)

    def __post_init__(self):
        # Config.__post_init__ picks the folder for the extraction settings
        self.features_dir = os.path.join(self.output_dir, "features")
        self.checkpoints_dir = os.path.join(self.output_dir, "checkpoints")
        self.logs_dir = os.path.join(self.output_dir, "logs")


# Face mesh points used (MediaPipe 478-point face mesh numbering)
FACE_LANDMARKS = (
    # Outer lips
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    # Eyebrows (one side, then the other)
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # Eyes
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    # Nose tip, chin, forehead
    1, 152, 10,
)
FACE_NOSE, FACE_EYE_OUTER = 1, (33, 263)

# Left/right mirror images in the face mesh (points not listed lie on the midline)
FACE_MIRROR_PAIRS = (
    (61, 291), (146, 375), (91, 321), (181, 405), (84, 314),
    (37, 267), (39, 269), (40, 270), (185, 409),
    (70, 300), (63, 293), (105, 334), (66, 296), (107, 336),
    (33, 263), (160, 387), (158, 385), (133, 362), (153, 380), (144, 373),
)


@dataclass
class MediaPipeConfig:
    """MediaPipe landmark extraction configuration."""
    # Model complexity (0, 1, or 2) - lower is faster
    pose_model_complexity: int = 1
    hand_model_complexity: int = 1
    
    # Detection confidence thresholds
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    
    # Landmark indices to extract
    # Pose landmarks: shoulders (11, 12), elbows (13, 14), wrists (15, 16)
    pose_landmarks_indices: List[int] = field(default_factory=lambda: [11, 12, 13, 14, 15, 16])
    
    # Hand landmarks: all 21 keypoints per hand (0-20)
    num_hand_landmarks: int = 21

    # Search a missed hand again in a full-resolution crop around its pose
    # wrist (hands are small in the 1920x1080 videos). ISL_HAND_CROP=0 switches
    # it off, e.g. to keep using features extracted without it.
    hand_crop_retry: bool = field(default_factory=lambda: os.environ.get("ISL_HAND_CROP", "1") != "0")

    # Face: a subset of the 478-point face mesh (mouth, eyebrows, eyes, nose,
    # chin, forehead) for facial expression and mouthing. Off by default: on the
    # ISL-CSLTR test split it lowered exact sentence match from 25% to 19%.
    use_face: bool = False
    face_landmarks_indices: List[int] = field(default_factory=lambda: list(FACE_LANDMARKS))

    # Per frame, stored on disk: [pose (6), left hand (21), right hand (21)] x (x, y, z)
    # = 144 base features (279 with face). Model input adds hand shape (+126; +261
    # with face) and velocity/acceleration (x3): 810 (1620 with face). Both are
    # filled in by Config.__post_init__.
    base_features_per_frame: int = 144
    features_per_frame: int = 432


@dataclass
class PreprocessingConfig:
    """Data preprocessing configuration."""
    # Video processing
    target_fps: int = 15  # Frames are sampled by timestamp down to this rate
    max_video_length: int = 150  # Longer clips are uniformly subsampled (not truncated) to this many frames
    min_video_length: int = 10  # Minimum frames
    
    # Normalization
    normalize_to_shoulder: bool = True  # Use shoulder-centered coordinates
    use_inter_shoulder_scaling: bool = True  # Scale by inter-shoulder distance
    
    # Hand/face shape: hand landmarks relative to the wrist and face landmarks
    # relative to the nose, independent of where the hand/head is - lets the
    # model see handshapes and facial expressions, not just positions
    use_hand_shape: bool = True

    # Temporal derivatives
    use_velocity: bool = True  # First-order derivative
    use_acceleration: bool = True  # Second-order derivative
    
    # Data augmentation
    augment_training: bool = True
    temporal_scale_range: Tuple[float, float] = (0.8, 1.2)
    spatial_noise_std: float = 0.01
    dropout_landmarks_prob: float = 0.1
    time_mask_prob: float = 0.5  # Chance of blanking one random span of frames
    mirror_prob: float = 0.5  # Chance of flipping left/right (as if signed by a left-handed signer)
    time_mask_max_frac: float = 0.1  # Longest span, as a fraction of the clip


@dataclass
class DatasetConfig:
    """Data loading configuration."""
    # Random seed for reproducibility
    random_seed: int = 42

    # Data loading - optimized for 8GB VRAM
    batch_size: int = 16  # Models are small; 16 fits easily in 8GB VRAM
    num_workers: int = 2  # Reduced to save system memory
    pin_memory: bool = True

    # Gradient accumulation to simulate larger batch
    gradient_accumulation_steps: int = 1  # Raise (and lower batch_size) if you hit OOM


@dataclass
class TCNConfig:
    """Temporal Convolutional Network configuration - optimized for 8GB VRAM."""
    input_size: int = 1620  # Set from the feature layout by Config.__post_init__
    hidden_size: int = 128  # Small on purpose: only ~14 training videos per word
    num_layers: int = 4
    kernel_size: int = 3
    dilation_rates: List[int] = field(default_factory=lambda: [1, 2, 4, 8])
    dropout: float = 0.4  # Small datasets: the model overfits easily
    use_batch_norm: bool = True
    use_layer_norm: bool = False


@dataclass
class BiGRUConfig:
    """Bidirectional GRU configuration - optimized for 8GB VRAM."""
    input_size: int = 128  # Must equal TCNConfig.hidden_size
    hidden_size: int = 128  # Small on purpose: only ~14 training videos per word
    num_layers: int = 2
    dropout: float = 0.4
    bidirectional: bool = True


@dataclass
class ModelConfig:
    """Sign recognition model (TCN -> BiGRU encoder) and its training."""
    # Sub-model configs
    tcn: TCNConfig = field(default_factory=TCNConfig)
    bigru: BiGRUConfig = field(default_factory=BiGRUConfig)

    # Training
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    lr_scheduler: str = "cosine"  # Options: "cosine", "step", "plateau"
    warmup_epochs: int = 5
    num_epochs: int = 100
    gradient_clip_norm: float = 5.0
    
    label_smoothing: float = 0.1

    # Early stopping on validation accuracy
    early_stopping_patience: int = 25


@dataclass
class Config:
    """Master configuration class."""
    # Sub-configurations
    paths: PathConfig = field(default_factory=PathConfig)
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    
    # General settings
    device: str = "cuda"  # Options: "cuda", "cpu", "mps"
    mixed_precision: bool = True  # Use FP16 to save VRAM
    debug_mode: bool = False
    log_interval: int = 10  # Log every N batches
    save_interval: int = 5  # Save checkpoint every N epochs
    
    # Memory optimization for 8GB VRAM
    memory_efficient: bool = True
    empty_cache_freq: int = 50  # Clear CUDA cache every N batches
    gradient_checkpointing: bool = False  # Trade compute for memory (enable on small GPUs)
    
    def __post_init__(self):
        mp_cfg, pre = self.mediapipe, self.preprocessing
        hand_dim = 2 * mp_cfg.num_hand_landmarks * 3
        face_dim = len(mp_cfg.face_landmarks_indices) * 3 if mp_cfg.use_face else 0
        mp_cfg.base_features_per_frame = len(mp_cfg.pose_landmarks_indices) * 3 + hand_dim + face_dim
        model_base = mp_cfg.base_features_per_frame
        if pre.use_hand_shape:
            model_base += hand_dim + face_dim
        mp_cfg.features_per_frame = model_base * (1 + pre.use_velocity + pre.use_acceleration)
        self.model.tcn.input_size = mp_cfg.features_per_frame
        # Each extraction setting gets its own folder, so earlier features are kept
        name = "features" + ("_handcrop" if mp_cfg.hand_crop_retry else "") + ("_face" if mp_cfg.use_face else "")
        self.paths.features_dir = os.path.join(self.paths.output_dir, name)

    def create_directories(self):
        """Create all necessary directories."""
        dirs = [
            self.paths.output_dir,
            self.paths.features_dir,
            self.paths.checkpoints_dir,
            self.paths.logs_dir,
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)


# Global configuration instance
def get_config() -> Config:
    """Get the configuration instance."""
    config = Config()
    config.create_directories()
    return config


if __name__ == "__main__":
    # Print configuration for verification
    cfg = get_config()
    print("Configuration loaded successfully!")
    print(f"Output directory: {cfg.paths.output_dir}")
    print(f"Features directory: {cfg.paths.features_dir}")
    print(f"Features per frame: {cfg.mediapipe.features_per_frame}")
    print(f"Batch size: {cfg.dataset.batch_size}")
    print(f"Epochs: {cfg.model.num_epochs}")
