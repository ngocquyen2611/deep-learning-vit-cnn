"""
Unit tests for Vision Transformer.

Owner: Người 1
Run:   pytest tests/test_vit.py -v
"""

import pytest
import torch
import yaml

from src.models.vit import VisionTransformer


# ================================================================== #
#  Fixtures                                                            #
# ================================================================== #

@pytest.fixture
def small_config():
    """A tiny config so tests run in < 1 s on CPU."""
    return {
        "model": {
            "image_size": 32,
            "patch_size": 4,
            "in_channels": 3,
            "num_classes": 10,
            "dim": 64,
            "depth": 2,
            "heads": 4,
            "mlp_dim": 128,
            "dropout": 0.0,
            "emb_dropout": 0.0,
        }
    }


@pytest.fixture
def model(small_config):
    return VisionTransformer.from_config(small_config)


@pytest.fixture
def dummy_batch():
    return torch.randn(2, 3, 32, 32)


# ================================================================== #
#  Output shape                                                        #
# ================================================================== #

class TestOutputShape:
    def test_logits_shape(self, model, dummy_batch):
        """Logits must be (B, num_classes)."""
        assert model(dummy_batch).shape == (2, 10)

    def test_batch_one(self, model):
        assert model(torch.randn(1, 3, 32, 32)).shape == (1, 10)

    def test_batch_large(self, model):
        assert model(torch.randn(8, 3, 32, 32)).shape == (8, 10)


# ================================================================== #
#  return_attn                                                         #
# ================================================================== #

class TestReturnAttention:
    def test_returns_tuple(self, model, dummy_batch):
        out = model(dummy_batch, return_attn=True)
        assert isinstance(out, tuple) and len(out) == 2

    def test_attn_list_length(self, model, dummy_batch, small_config):
        _, attn_list = model(dummy_batch, return_attn=True)
        assert len(attn_list) == small_config["model"]["depth"]

    def test_attn_tensor_shape(self, model, dummy_batch, small_config):
        _, attn_list = model(dummy_batch, return_attn=True)
        cfg = small_config["model"]
        N = (cfg["image_size"] // cfg["patch_size"]) ** 2 + 1  # patches + CLS
        for aw in attn_list:
            assert aw.shape == (2, cfg["heads"], N, N)

    def test_attn_rows_sum_to_one(self, model, dummy_batch):
        _, attn_list = model(dummy_batch, return_attn=True)
        for aw in attn_list:
            sums = aw.sum(dim=-1)
            assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


# ================================================================== #
#  Parameter count                                                     #
# ================================================================== #

class TestParameters:
    def test_has_trainable_params(self, model):
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n > 0

    def test_count_in_range(self, model):
        """Tiny test model should have 10 k – 10 M parameters."""
        n = sum(p.numel() for p in model.parameters())
        assert 10_000 < n < 10_000_000


# ================================================================== #
#  from_config / YAML round-trip                                       #
# ================================================================== #

class TestFromConfig:
    def test_yaml_round_trip(self, small_config, tmp_path):
        path = tmp_path / "cfg.yaml"
        with open(path, "w") as f:
            yaml.dump(small_config, f)
        with open(path) as f:
            loaded = yaml.safe_load(f)
        m = VisionTransformer.from_config(loaded)
        assert m(torch.randn(1, 3, 32, 32)).shape == (1, 10)

    def test_different_patch_size(self):
        m = VisionTransformer(
            image_size=32, patch_size=8, dim=64, depth=1,
            heads=4, mlp_dim=128,
        )
        assert m(torch.randn(2, 3, 32, 32)).shape == (2, 10)


# ================================================================== #
#  Gradient flow                                                       #
# ================================================================== #

class TestGradients:
    def test_backward(self, model, dummy_batch):
        loss = model(dummy_batch).sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"no grad: {name}"
