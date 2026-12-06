"""
Vision Transformer (ViT) for CIFAR-10 classification.

Owner: Người 1
Reference: Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021.

The model is built from scratch (no timm dependency at runtime) so every
component is visible for the report and analysis modules.
"""

import math
import torch
import torch.nn as nn


# ------------------------------------------------------------------ #
#  Building blocks                                                     #
# ------------------------------------------------------------------ #

class PatchEmbedding(nn.Module):
    """Split an image into non-overlapping patches and linearly project."""

    def __init__(self, image_size=32, patch_size=4, in_channels=3, dim=256):
        super().__init__()
        assert image_size % patch_size == 0, (
            f"image_size ({image_size}) must be divisible by "
            f"patch_size ({patch_size})"
        )
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, dim, kernel_size=patch_size, stride=patch_size,
        )

    def forward(self, x):
        # x: (B, C, H, W) → (B, num_patches, dim)
        return self.proj(x).flatten(2).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    """Standard multi-head self-attention with optional weight output."""

    def __init__(self, dim=256, heads=8, dropout=0.1):
        super().__init__()
        assert dim % heads == 0, f"dim ({dim}) must be divisible by heads ({heads})"
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x, return_attn=False):
        B, N, D = x.shape

        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )                                       # (3, B, heads, N, head_dim)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale   # (B, heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj_drop(self.proj(out))

        if return_attn:
            return out, attn
        return out


class FeedForward(nn.Module):
    """Two-layer MLP: Linear → GELU → Dropout → Linear → Dropout."""

    def __init__(self, dim=256, mlp_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: LN → MSA → res → LN → FFN → res."""

    def __init__(self, dim=256, heads=8, mlp_dim=512, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, mlp_dim, dropout)

    def forward(self, x, return_attn=False):
        if return_attn:
            attn_out, attn_weights = self.attn(self.norm1(x), return_attn=True)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            return x, attn_weights

        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ------------------------------------------------------------------ #
#  Full Vision Transformer                                             #
# ------------------------------------------------------------------ #

class VisionTransformer(nn.Module):
    """
    Vision Transformer for image classification.

    Args:
        image_size:  Input resolution (default 32 for CIFAR-10).
        patch_size:  Patch side length (default 4 → 64 patches).
        in_channels: Number of input channels (default 3).
        num_classes: Number of output classes (default 10).
        dim:         Embedding / hidden dimension (default 256).
        depth:       Number of transformer blocks (default 6).
        heads:       Number of attention heads (default 8).
        mlp_dim:     FFN hidden dimension (default 512).
        dropout:     Dropout rate inside blocks (default 0.1).
        emb_dropout: Dropout after patch + position embedding (default 0.1).
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        dim: int = 256,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
        dropout: float = 0.1,
        emb_dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.pos_drop = nn.Dropout(emb_dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_dim, dropout) for _ in range(depth)]
        )

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        self._init_weights()

    # ----- weight initialisation (follows ViT paper) -----

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_module)

    @staticmethod
    def _init_module(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # ----- forward pass -----

    def forward(self, x, return_attn=False):
        """
        Args:
            x:           (B, C, H, W) input images.
            return_attn: If ``True``, also return per-layer attention maps.

        Returns:
            logits: (B, num_classes).
            attn_weights (optional): list of (B, heads, N, N), length = depth.
        """
        B = x.shape[0]

        x = self.patch_embed(x)                          # (B, P, dim)
        cls = self.cls_token.expand(B, -1, -1)           # (B, 1, dim)
        x = torch.cat([cls, x], dim=1)                   # (B, P+1, dim)
        x = self.pos_drop(x + self.pos_embed)

        attn_weights = []
        for blk in self.blocks:
            if return_attn:
                x, aw = blk(x, return_attn=True)
                attn_weights.append(aw)
            else:
                x = blk(x)

        x = self.norm(x)
        logits = self.head(x[:, 0])                      # CLS token → logits

        if return_attn:
            return logits, attn_weights
        return logits

    # ----- factory from YAML config -----

    @classmethod
    def from_config(cls, config: dict) -> "VisionTransformer":
        """Build a VisionTransformer from a nested or flat config dict."""
        m = config.get("model", config)
        return cls(
            image_size=m.get("image_size", 32),
            patch_size=m.get("patch_size", 4),
            in_channels=m.get("in_channels", 3),
            num_classes=m.get("num_classes", 10),
            dim=m.get("dim", 256),
            depth=m.get("depth", 8),
            heads=m.get("heads", 8),
            mlp_dim=m.get("mlp_dim", 1024),
            dropout=m.get("dropout", 0.1),
            emb_dropout=m.get("emb_dropout", 0.1),
        )


def build_vit(cfg: dict) -> VisionTransformer:
    """Factory function expected by src/train.py."""
    return VisionTransformer.from_config(cfg)

