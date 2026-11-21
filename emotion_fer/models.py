import torch.nn as nn
from torchvision import models
import config as C


def build_model(pretrained=True):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, len(C.CLASSES)))
    return m


def param_groups(m):
    head = list(m.fc.parameters())
    ids = {id(p) for p in head}
    backbone = [p for p in m.parameters() if id(p) not in ids]
    return [{"params": backbone, "lr": C.LR_BACKBONE}, {"params": head, "lr": C.LR_HEAD}]
