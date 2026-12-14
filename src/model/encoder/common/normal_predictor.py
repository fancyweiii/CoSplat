import torch
import torch.nn.functional as F
from torch import Tensor, nn


class NormalResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate"),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class NormalPredictor(nn.Module):
    """Predict the per-view base normal from native image features and rays."""

    def __init__(self, feature_channels: int, hidden_channels: int = 64) -> None:
        super().__init__()
        self.input = nn.Conv2d(
            feature_channels + 3,
            hidden_channels,
            3,
            padding=1,
            padding_mode="replicate",
        )
        self.blocks = nn.Sequential(
            NormalResidualBlock(hidden_channels),
            NormalResidualBlock(hidden_channels),
            NormalResidualBlock(hidden_channels),
        )
        self.output = nn.Sequential(
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 3, 1),
        )
        nn.init.kaiming_normal_(self.output[-1].weight, nonlinearity="linear")
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, features: Tensor, source_rays: Tensor) -> Tensor:
        normal = self.output(
            self.blocks(self.input(torch.cat((features, source_rays), dim=1)))
        )
        return F.normalize(normal, dim=1, eps=1e-6)
