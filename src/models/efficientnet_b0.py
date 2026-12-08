"""EfficientNetB0 image classifier configured from paper settings."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class EfficientNetB0Classifier(nn.Module):
    """EfficientNetB0 with a configurable paper-style binary classification head."""

    def __init__(
        self,
        *,
        pretrained: bool = True,
        allow_weight_download: bool = False,
        hidden_units: int = 128,
        dropout_before_dense: float = 0.5,
        dropout_after_dense: float = 0.3,
    ) -> None:
        super().__init__()
        if hidden_units <= 0:
            raise ValueError("hidden_units must be positive")
        for value in (dropout_before_dense, dropout_after_dense):
            if not 0.0 <= value < 1.0:
                raise ValueError("dropout probabilities must be in [0, 1)")

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        if weights is not None and not allow_weight_download:
            checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    "ImageNet EfficientNetB0 weights are not cached. Review the official "
                    "torchvision weight URL and rerun with --allow-weight-download to fetch them."
                )
        backbone = efficientnet_b0(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_before_dense),
            nn.Linear(backbone.classifier[1].in_features, hidden_units),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_after_dense),
            nn.Linear(hidden_units, 1),
            nn.Sigmoid(),
        )
        self.pretrained_weights = "IMAGENET1K_V1" if pretrained else None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        pooled = self.avgpool(features).flatten(1)
        return self.classifier(pooled).squeeze(1)

    def configure_initial_stage(self) -> None:
        for parameter in self.features.parameters():
            parameter.requires_grad = False
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

    def configure_fine_tuning(self, unfreeze_last_blocks: int) -> None:
        blocks = list(self.features.children())
        if not 1 <= unfreeze_last_blocks <= len(blocks):
            raise ValueError(f"unfreeze_last_blocks must be between 1 and {len(blocks)}")
        for parameter in self.features.parameters():
            parameter.requires_grad = False
        for block in blocks[-unfreeze_last_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

    def train(self, mode: bool = True) -> "EfficientNetB0Classifier":
        super().train(mode)
        # Keep frozen feature BatchNorm running statistics fixed in either stage.
        for module in self.features.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                if not any(parameter.requires_grad for parameter in module.parameters()):
                    module.eval()
        return self


def build_efficientnet_b0(config: dict[str, object], *, allow_weight_download: bool = False) -> EfficientNetB0Classifier:
    """Construct the configured model; weight downloads require explicit opt-in."""
    if config.get("model_name") != "efficientnet_b0":
        raise ValueError("model.json model_name must be 'efficientnet_b0'")
    if config.get("output_activation") != "sigmoid":
        raise ValueError("Binary paper configuration requires a sigmoid output")
    if config.get("pretrained_weights", "IMAGENET1K_V1") != "IMAGENET1K_V1":
        raise ValueError("Only the documented torchvision IMAGENET1K_V1 weights are supported")
    return EfficientNetB0Classifier(
        pretrained=bool(config.get("pretrained", True)),
        allow_weight_download=allow_weight_download,
        hidden_units=int(config.get("head_hidden_units", 128)),
        dropout_before_dense=float(config.get("head_dropout_before_dense", 0.5)),
        dropout_after_dense=float(config.get("head_dropout_after_dense", 0.3)),
    )
