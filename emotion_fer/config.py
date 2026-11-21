"""Shared settings for the emotion-recognition project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

FER2013_CSV = DATA_DIR / "fer2013.csv"        # Kaggle: deadskull7/fer2013
FERPLUS_CSV = DATA_DIR / "fer2013new.csv"     # GitHub: microsoft/FERPlus
FERPLUS_URL = "https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv"

# FER2013 label order (0..6). FER+ columns are re-ordered to match it.
CLASSES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
FERPLUS_VOTE_COLS = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
FERPLUS_DROP_COLS = ["contempt", "unknown", "NF"]   # majority here => row removed

# The three experiments: name -> (label source, class-weight scheme)
EXPERIMENTS = {
    "fer2013":      {"labels": "fer2013", "weights": "none",
                     "desc": "ResNet18, original FER2013 labels"},
    "ferplus":      {"labels": "ferplus", "weights": "full",
                     "desc": "ResNet18, FER+ labels, full inverse-frequency weights"},
    "ferplus_soft": {"labels": "ferplus", "weights": "soft",
                     "desc": "ResNet18, FER+ labels, softened weights (sqrt, clip 0.5-3)"},
}

IMG_SIZE = 112
EPOCHS = 20
BATCH_SIZE = 128
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.1
SEED = 42
MEAN = (0.485, 0.456, 0.406)   # ImageNet stats (input is replicated gray -> RGB)
STD = (0.229, 0.224, 0.225)
