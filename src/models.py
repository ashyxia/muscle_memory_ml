"""Model architectures, LoRA linear layers, and model factory."""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models


class BasicBlock(nn.Module):
    """Standard ResNet BasicBlock for CIFAR-style ResNet-18."""

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class CIFARResNet18(nn.Module):
    """CIFAR-style ResNet-18 (3x3 conv1 stride 1, no maxpool, stages [64, 128, 256, 512])."""

    def __init__(self, num_classes: int = 10, in_channels: int = 3) -> None:
        super().__init__()
        self.in_planes = 64
        self.feature_dim = 512

        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        return torch.flatten(out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))

    def get_head(self) -> nn.Linear:
        return self.fc

    def reset_head(self, num_classes: int | None = None) -> nn.Linear:
        out_features = self.fc.out_features if num_classes is None else int(num_classes)
        device = self.fc.weight.device
        dtype = self.fc.weight.dtype
        self.fc = nn.Linear(self.feature_dim, out_features).to(device=device, dtype=dtype)
        return self.fc


class MNISTMLP(nn.Module):
    """Simple 2-hidden-layer MLP for Split-MNIST."""

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        input_size: int = 28,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.feature_dim = hidden_dim
        in_dim = in_channels * input_size * input_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))

    def get_head(self) -> nn.Linear:
        return self.fc

    def reset_head(self, num_classes: int | None = None) -> nn.Linear:
        out_features = self.fc.out_features if num_classes is None else int(num_classes)
        device = self.fc.weight.device
        dtype = self.fc.weight.dtype
        self.fc = nn.Linear(self.feature_dim, out_features).to(device=device, dtype=dtype)
        return self.fc


class LoRALinear(nn.Module):
    """Linear layer with frozen base weight/bias and trainable low-rank LoRA adapters."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 8.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank

        self.weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features), requires_grad=False
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features), requires_grad=True)
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank), requires_grad=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        rank: int = 8,
        alpha: float = 8.0,
    ) -> "LoRALinear":
        lora = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rank=rank,
            alpha=alpha,
            bias=linear.bias is not None,
        ).to(device=linear.weight.device, dtype=linear.weight.dtype)
        with torch.no_grad():
            lora.weight.copy_(linear.weight)
            if linear.bias is not None and lora.bias is not None:
                lora.bias.copy_(linear.bias)
        return lora

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        lora_out = (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_out


class LoRABackboneModel(nn.Module):
    """Frozen pretrained backbone with classifier-adjacent LoRA projection and trainable head."""

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int = 10,
        rank: int = 8,
        add_lora_proj: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = int(feature_dim)

        if add_lora_proj:
            self.lora_proj = LoRALinear(
                self.feature_dim,
                self.feature_dim,
                rank=rank,
                alpha=float(rank),
                bias=False,
            )
            with torch.no_grad():
                self.lora_proj.weight.copy_(torch.eye(self.feature_dim))
        else:
            self.lora_proj = nn.Identity()

        self.fc = nn.Linear(self.feature_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.lora_proj(feats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))

    def get_head(self) -> nn.Linear:
        return self.fc

    def reset_head(self, num_classes: int | None = None) -> nn.Linear:
        out_features = self.fc.out_features if num_classes is None else int(num_classes)
        device = self.fc.weight.device
        dtype = self.fc.weight.dtype
        self.fc = nn.Linear(self.feature_dim, out_features).to(device=device, dtype=dtype)
        return self.fc


def get_lora_modules(model: nn.Module) -> Dict[str, LoRALinear]:
    """Return a dict mapping module names to LoRALinear instances."""
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }


def _wrap_vit_last_stage_lora(vit_model: nn.Module, rank: int) -> None:
    """Replace linear projections in the last transformer encoder block with LoRALinear."""
    last_block = vit_model.encoder.layers[-1]
    for name, child in list(last_block.mlp.named_children()):
        if isinstance(child, nn.Linear):
            setattr(last_block.mlp, name, LoRALinear.from_linear(child, rank=rank, alpha=float(rank)))
    if hasattr(last_block, "self_attention") and isinstance(
        getattr(last_block.self_attention, "out_proj", None), nn.Linear
    ):
        last_block.self_attention.out_proj = LoRALinear.from_linear(
            last_block.self_attention.out_proj, rank=rank, alpha=float(rank)
        )


def build_lora_backbone(
    backbone_name: str = "resnet18",
    num_classes: int = 10,
    rank: int = 8,
    pretrained: bool = True,
) -> LoRABackboneModel:
    """Build a frozen pretrained backbone with rank-k LoRA adapters and a trainable linear head."""
    name = backbone_name.lower()
    if name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = tv_models.resnet18(weights=weights)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        for param in backbone.parameters():
            param.requires_grad = False
        return LoRABackboneModel(
            backbone=backbone,
            feature_dim=feature_dim,
            num_classes=num_classes,
            rank=rank,
            add_lora_proj=True,
        )

    if name in ("vit_s_16", "vit_b_16"):
        if name == "vit_s_16" and hasattr(tv_models, "vit_s_16"):
            weights = tv_models.ViT_S_16_Weights.DEFAULT if pretrained else None
            backbone = tv_models.vit_s_16(weights=weights)
        elif hasattr(tv_models, "vit_b_16"):
            weights = tv_models.ViT_B_16_Weights.DEFAULT if pretrained else None
            backbone = tv_models.vit_b_16(weights=weights)
        else:
            raise ValueError(f"VisionTransformer '{backbone_name}' is not available in torchvision.")

        head_layer = backbone.heads.head
        feature_dim = head_layer.in_features
        backbone.heads = nn.Identity()
        for param in backbone.parameters():
            param.requires_grad = False
        _wrap_vit_last_stage_lora(backbone, rank=rank)
        return LoRABackboneModel(
            backbone=backbone,
            feature_dim=feature_dim,
            num_classes=num_classes,
            rank=rank,
            add_lora_proj=False,
        )

    raise ValueError(f"Unsupported LoRA backbone '{backbone_name}'.")


def build_model(arch: str, num_classes: int = 10, **kwargs) -> nn.Module:
    """Model factory supporting 'cifar_resnet18', 'mnist_mlp', and 'lora_resnet18'."""
    key = arch.lower()
    if key == "cifar_resnet18":
        return CIFARResNet18(num_classes=num_classes, **kwargs)
    if key == "mnist_mlp":
        return MNISTMLP(num_classes=num_classes, **kwargs)
    if key == "lora_resnet18":
        return build_lora_backbone(backbone_name="resnet18", num_classes=num_classes, **kwargs)
    raise ValueError(
        f"Unknown architecture '{arch}'. Expected 'cifar_resnet18', 'mnist_mlp', or 'lora_resnet18'."
    )
