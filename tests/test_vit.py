"""
Unit tests for Vision Transformer and analysis utilities.

Run: pytest tests/test_vit.py -v
"""

import pytest
import torch
import yaml

from src.models.vit import VisionTransformer, build_vit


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

    def test_build_vit_matches_train_py_contract(self, small_config):
        m = build_vit(small_config["model"])
        assert isinstance(m, VisionTransformer)
        assert m(torch.randn(2, 3, 32, 32)).shape == (2, 10)


# ================================================================== #
#  Gradient flow & small-batch overfit                                 #
# ================================================================== #

class TestGradients:
    def test_backward(self, model, dummy_batch):
        loss = model(dummy_batch).sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"no grad: {name}"

    def test_overfit_small_batch(self, small_config):
        """ViT should overfit a tiny batch (loss -> ~0)."""
        torch.manual_seed(0)
        m = build_vit(small_config["model"])
        x = torch.randn(4, 3, 32, 32)
        y = torch.tensor([0, 1, 2, 3])
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        criterion = torch.nn.CrossEntropyLoss()

        m.train()
        for _ in range(60):
            opt.zero_grad()
            loss = criterion(m(x), y)
            loss.backward()
            opt.step()

        assert loss.item() < 0.05
        assert (m(x).argmax(dim=1) == y).all()


# ================================================================== #
#  Attention rollout & error analysis                                  #
# ================================================================== #

class TestAnalysisModules:
    def test_attention_rollout_and_visualize(self, small_config, dummy_batch, tmp_path):
        from src.analysis.attention import (
            attention_rollout,
            extract_attention,
            load_vit_from_checkpoint,
            visualize_attention,
        )

        m = build_vit(small_config["model"])
        attn_list = extract_attention(m, dummy_batch, device="cpu")
        rollout = attention_rollout(attn_list)
        num_patches = (32 // 4) ** 2
        assert rollout.shape == (2, num_patches)

        out_png = tmp_path / "attn.png"
        visualize_attention(
            dummy_batch.clamp(0, 1),
            attn_list,
            patch_size=4,
            num_samples=2,
            save_path=str(out_png),
        )
        assert out_png.is_file()

        ckpt_path = tmp_path / "vit_f10_s0.pt"
        torch.save(
            {
                "model_state_dict": m.state_dict(),
                "epoch": 1,
                "val_acc": 10.0,
                "config": {"model": small_config["model"], "model_name": "vit"},
            },
            ckpt_path,
        )
        loaded, _ = load_vit_from_checkpoint(ckpt_path, device="cpu")
        assert loaded(dummy_batch).shape == (2, 10)

    def test_error_analysis_pipeline(self, small_config, tmp_path):
        from torch.utils.data import DataLoader, TensorDataset
        from src.analysis.errors import (
            analyze_top_errors,
            compute_predictions,
            generate_error_report,
            load_model_from_checkpoint,
            plot_confusion_matrix,
            save_error_samples,
        )

        m = build_vit(small_config["model"])
        images = torch.rand(8, 3, 32, 32)
        labels = torch.arange(8) % 10
        loader = DataLoader(TensorDataset(images, labels), batch_size=4)

        preds, trues, probs = compute_predictions(m, loader, device="cpu")
        assert preds.shape == (8,)
        assert trues.shape == (8,)
        assert probs.shape == (8, 10)

        cm_png = tmp_path / "cm.png"
        cm = plot_confusion_matrix(trues, preds, save_path=str(cm_png))
        assert cm.shape == (10, 10)
        assert cm_png.is_file()

        top_errs = analyze_top_errors(trues, preds, top_k=3)
        assert isinstance(top_errs, list)

        err_png = tmp_path / "errors.png"
        save_error_samples(images, trues, preds, num_samples=4, save_path=str(err_png))

        report_json = tmp_path / "errors.json"
        report = generate_error_report(trues, preds, save_path=str(report_json))
        assert "overall_accuracy" in report
        assert report_json.is_file()

        ckpt_path = tmp_path / "vit_f10_s0.pt"
        torch.save(
            {
                "model_state_dict": m.state_dict(),
                "epoch": 1,
                "val_acc": 10.0,
                "config": {"model": small_config["model"], "model_name": "vit"},
            },
            ckpt_path,
        )
        loaded = load_model_from_checkpoint(ckpt_path, device="cpu")
        assert loaded(images[:2]).shape == (2, 10)

