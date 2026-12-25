import torch, torch.nn as nn
from torchvision.models import efficientnet_b0

class LungNet(nn.Module):
    # Multi-task: cancer type + estimated stage from one CT slice.
    def __init__(self, n_types=4, n_stages=5, pretrained=False, dropout=0.4):
        super().__init__()
        bb = efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        self.features = bb.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.head_type  = nn.Linear(1280, n_types)
        self.head_stage = nn.Linear(1280, n_stages)
    def forward(self, x):
        f = self.pool(self.features(x)).flatten(1)
        f = self.drop(f)
        return self.head_type(f), self.head_stage(f)
