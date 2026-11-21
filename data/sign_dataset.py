"""
PyTorch dataset of isolated sign clips (saved landmark features + word label).
Augmentation and derived features are computed on the fly, so every epoch
sees a different augmentation of each clip.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List

from config import Config
from data.preprocessing import FeatureNormalizer, DataAugmenter, feature_filename


class SignDataset(Dataset):
    """
    Args:
        samples: split entries with 'sample_id' and 'word'
        labels: word list; a sample's class is labels.index(word)
        features_dir: folder of the saved .npy features
        augment: apply training augmentation
    """

    def __init__(self, samples: List[Dict], labels: List[str], config: Config,
                 features_dir: str, augment: bool = False):
        self.label_ids = {w: i for i, w in enumerate(labels)}
        self.items = []
        for s in samples:
            path = os.path.join(features_dir, feature_filename(s))
            if os.path.exists(path) and s['word'] in self.label_ids:
                self.items.append((path, self.label_ids[s['word']]))
        self.missing = len(samples) - len(self.items)
        self.normalizer = FeatureNormalizer(config)
        self.augmenter = DataAugmenter(config) if augment and config.preprocessing.augment_training else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        features = np.load(path).astype(np.float32)
        if self.augmenter is not None:
            features = self.augmenter.augment(features)
        features = self.normalizer.add_temporal_derivatives(self.normalizer.add_hand_shape(features))
        return torch.from_numpy(features), label


def collate_signs(batch):
    """Pad clips to the longest in the batch."""
    features, labels = zip(*batch)
    lengths = torch.tensor([len(f) for f in features], dtype=torch.long)
    padded = torch.zeros(len(features), int(lengths.max()), features[0].shape[1])
    for i, f in enumerate(features):
        padded[i, :len(f)] = f
    return padded, lengths, torch.tensor(labels, dtype=torch.long)
