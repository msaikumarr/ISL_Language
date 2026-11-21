"""Loading FER2013 / FER+, class weights, transforms, Dataset."""
import numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
import config as C

SPLITS = {"train": "Training", "val": "PublicTest", "test": "PrivateTest"}


def _parse_pixels(series):
    return np.stack([np.array(p.split(), dtype=np.uint8) for p in series]).reshape(-1, 48, 48)


def load_fer2013_csv():
    cache = C.DATA_DIR / "fer2013_pixels.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["pixels"], z["labels"], z["usage"]
    df = pd.read_csv(C.FER2013_CSV)
    pixels, labels, usage = _parse_pixels(df["pixels"]), df["emotion"].to_numpy(), df["Usage"].to_numpy()
    np.savez_compressed(cache, pixels=pixels, labels=labels, usage=usage)
    return pixels, labels, usage


def load_data(label_source):
    """Returns pixels (N,48,48 uint8), labels (N,), usage (N,) with unusable rows already removed."""
    pixels, labels, usage = load_fer2013_csv()
    if label_source == "fer2013":
        return pixels, labels.astype(np.int64), usage
    plus = pd.read_csv(C.FERPLUS_CSV)
    assert len(plus) == len(pixels), "FER+ and FER2013 row counts differ"
    cols = C.FERPLUS_VOTE_COLS + C.FERPLUS_DROP_COLS
    votes = plus[cols].fillna(0).to_numpy()
    winner = votes.argmax(1)                  # majority vote (ties -> first column)
    keep = winner < len(C.FERPLUS_VOTE_COLS)  # drop contempt / unknown / not-a-face
    return pixels[keep], winner[keep].astype(np.int64), usage[keep]


def split(pixels, labels, usage, name):
    m = usage == SPLITS[name]
    return pixels[m], labels[m]


def class_weights(train_labels, scheme):
    """none -> None; full -> N/(K*n_c); soft -> clip(sqrt(full), 0.5, 3.0)."""
    if scheme == "none":
        return None
    counts = np.maximum(np.bincount(train_labels, minlength=len(C.CLASSES)), 1).astype(np.float64)
    full = counts.sum() / (len(counts) * counts)
    w = full if scheme == "full" else np.clip(np.sqrt(full), 0.5, 3.0)
    return torch.tensor(w, dtype=torch.float32)


def train_transform():
    return T.Compose([
        T.RandomResizedCrop(C.IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),  # also upscales 48 -> 112
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.3, contrast=0.3),
        T.Grayscale(3),
        T.ToTensor(),
        T.Normalize(C.MEAN, C.STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


def eval_transform():
    return T.Compose([
        T.Resize((C.IMG_SIZE, C.IMG_SIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.Grayscale(3), T.ToTensor(), T.Normalize(C.MEAN, C.STD),
    ])


class FERDataset(Dataset):
    def __init__(self, pixels, labels, transform):
        self.x, self.y, self.t = pixels, labels, transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.t(Image.fromarray(self.x[i], mode="L")), int(self.y[i])
