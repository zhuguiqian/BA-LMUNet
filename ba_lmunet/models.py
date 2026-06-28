import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, 2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class LiteMambaBlock(nn.Module):
    """Lightweight spatial state-mixing block used by the released BA-LMUNet.

    The block keeps the implementation dependency-light for reproducible
    experiments while preserving the local-global spatial mixing behavior used
    in the original experiment scripts.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.pw_in = nn.Conv2d(channels, channels * 2, 1)
        self.pw_out = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.1)

    def forward(self, x):
        y = self.dwconv(self.norm(x))
        gate_a, gate_b = self.pw_in(y).chunk(2, dim=1)
        y = gate_a * torch.sigmoid(gate_b)
        y = y + 0.25 * torch.cumsum(y, dim=2) / max(1, y.shape[2])
        y = y + 0.25 * torch.cumsum(y, dim=3) / max(1, y.shape[3])
        return x + self.scale * self.pw_out(y)


class MambaConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, blocks: int = 1):
        super().__init__()
        self.proj = ConvBlock(in_channels, out_channels)
        self.blocks = nn.Sequential(*[LiteMambaBlock(out_channels) for _ in range(blocks)])

    def forward(self, x):
        return self.blocks(self.proj(x))


class VMUNetBackbone(nn.Module):
    def __init__(self, base_channels: int = 24, blocks: int = 1):
        super().__init__()
        b = base_channels
        self.enc1 = ConvBlock(3, b)
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), MambaConvBlock(b, b * 2, blocks))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), MambaConvBlock(b * 2, b * 4, blocks))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), MambaConvBlock(b * 4, b * 8, blocks))
        self.bottleneck = nn.Sequential(nn.MaxPool2d(2), MambaConvBlock(b * 8, b * 16, blocks))

        self.up4 = UpBlock(b * 16, b * 8, b * 8)
        self.up3 = UpBlock(b * 8, b * 4, b * 4)
        self.up2 = UpBlock(b * 4, b * 2, b * 2)
        self.up1 = UpBlock(b * 2, b, b)


class BAFF(nn.Module):
    """Boundary-Aware Feature Fusion module."""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.fuse = ConvBlock(channels, channels)

    def forward(self, x, boundary_logits):
        boundary = torch.sigmoid(boundary_logits)
        boundary = F.interpolate(boundary, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(x * (1.0 + self.alpha * boundary))


class DecoderBoundaryBALMUNet(VMUNetBackbone):
    """Decoder-side boundary variant kept for ablation compatibility.

    This is the early implementation where each decoder stage predicts its
    own boundary logits and uses them for same-scale BAFF modulation.
    """

    def __init__(self, base_channels: int = 24, attention_mode: str = "all", refine: bool = False):
        super().__init__(base_channels=base_channels, blocks=1)
        b = base_channels
        self.attention_mode = attention_mode

        self.boundary4 = nn.Conv2d(b * 8, 1, 1)
        self.boundary3 = nn.Conv2d(b * 4, 1, 1)
        self.boundary2 = nn.Conv2d(b * 2, 1, 1)
        self.boundary1 = nn.Conv2d(b, 1, 1)

        self.baff4 = BAFF(b * 8)
        self.baff3 = BAFF(b * 4)
        self.baff2 = BAFF(b * 2)
        self.baff1 = BAFF(b)

        self.head = nn.Conv2d(b, 1, 1)
        self.refiner = nn.Sequential(ConvBlock(2, b), nn.Conv2d(b, 1, 1)) if refine else None

    def _use_baff(self, stage: str) -> bool:
        return self.attention_mode == "all" or stage in {"d2", "d1"} and self.attention_mode == "late"

    def forward(self, x):
        f1 = self.enc1(x)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        f4 = self.enc4(f3)
        f5 = self.bottleneck(f4)

        d4 = self.up4(f5, f4)
        b4 = self.boundary4(d4)
        if self._use_baff("d4"):
            d4 = self.baff4(d4, b4)

        d3 = self.up3(d4, f3)
        b3 = self.boundary3(d3)
        if self._use_baff("d3"):
            d3 = self.baff3(d3, b3)

        d2 = self.up2(d3, f2)
        b2 = self.boundary2(d2)
        if self._use_baff("d2"):
            d2 = self.baff2(d2, b2)

        d1 = self.up1(d2, f1)
        b1 = self.boundary1(d1)
        if self._use_baff("d1"):
            d1 = self.baff1(d1, b1)

        mask = self.head(d1)
        if self.refiner is not None:
            boundary = F.interpolate(b1, size=mask.shape[-2:], mode="bilinear", align_corners=False)
            mask = mask + self.refiner(torch.cat([mask, boundary], dim=1))
        return {"mask": mask, "boundary": b1}


class EncoderPriorBALMUNet(VMUNetBackbone):
    """BA-LMUNet with encoder-reconstructed boundary prior.

    Encoder features F1-F4 are projected to single-channel boundary logits,
    aligned to the highest resolution, fused into a global boundary prior, and
    injected into decoder features through BAFF. The returned ``boundary`` logit
    is supervised by the morphological boundary target during training.
    """

    def __init__(self, base_channels: int = 24, attention_mode: str = "all", refine: bool = False):
        super().__init__(base_channels=base_channels, blocks=1)
        b = base_channels
        self.attention_mode = attention_mode

        self.enc_boundary1 = nn.Conv2d(b, 1, 1)
        self.enc_boundary2 = nn.Conv2d(b * 2, 1, 1)
        self.enc_boundary3 = nn.Conv2d(b * 4, 1, 1)
        self.enc_boundary4 = nn.Conv2d(b * 8, 1, 1)
        self.boundary_fuse = nn.Sequential(
            nn.Conv2d(4, b, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, b), b),
            nn.SiLU(inplace=True),
            nn.Conv2d(b, 1, 1),
        )

        self.baff4 = BAFF(b * 8)
        self.baff3 = BAFF(b * 4)
        self.baff2 = BAFF(b * 2)
        self.baff1 = BAFF(b)

        self.head = nn.Conv2d(b, 1, 1)
        self.refiner = nn.Sequential(ConvBlock(2, b), nn.Conv2d(b, 1, 1)) if refine else None

    def _use_baff(self, stage: str) -> bool:
        return self.attention_mode == "all" or stage in {"d2", "d1"} and self.attention_mode == "late"

    def _boundary_prior(self, f1, f2, f3, f4):
        size = f1.shape[-2:]
        b1 = self.enc_boundary1(f1)
        b2 = F.interpolate(self.enc_boundary2(f2), size=size, mode="bilinear", align_corners=False)
        b3 = F.interpolate(self.enc_boundary3(f3), size=size, mode="bilinear", align_corners=False)
        b4 = F.interpolate(self.enc_boundary4(f4), size=size, mode="bilinear", align_corners=False)
        return self.boundary_fuse(torch.cat([b1, b2, b3, b4], dim=1))

    def forward(self, x):
        f1 = self.enc1(x)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        f4 = self.enc4(f3)
        f5 = self.bottleneck(f4)

        boundary_prior = self._boundary_prior(f1, f2, f3, f4)

        d4 = self.up4(f5, f4)
        if self._use_baff("d4"):
            d4 = self.baff4(d4, boundary_prior)

        d3 = self.up3(d4, f3)
        if self._use_baff("d3"):
            d3 = self.baff3(d3, boundary_prior)

        d2 = self.up2(d3, f2)
        if self._use_baff("d2"):
            d2 = self.baff2(d2, boundary_prior)

        d1 = self.up1(d2, f1)
        if self._use_baff("d1"):
            d1 = self.baff1(d1, boundary_prior)

        mask = self.head(d1)
        if self.refiner is not None:
            boundary = F.interpolate(boundary_prior, size=mask.shape[-2:], mode="bilinear", align_corners=False)
            mask = mask + self.refiner(torch.cat([mask, boundary], dim=1))
        return {"mask": mask, "boundary": boundary_prior}


BALMUNet = EncoderPriorBALMUNet


def build_model(name: str = "ba_lmunet", **kwargs):
    if name in {"ba_lmunet", "ba_lmunet_encprior"}:
        return EncoderPriorBALMUNet(**kwargs)
    if name == "ba_lmunet_decoder":
        return DecoderBoundaryBALMUNet(**kwargs)
    raise ValueError(f"Unsupported model: {name}")
