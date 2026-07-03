"""Tests for packed checkpoint save/load cycle."""
import os, json, tempfile, torch, pytest
from cmelt.quant import PackedIntLinear
from cmelt.packed_checkpoint import save_packed_model, load_packed_model, get_packed_memory_estimate


def _make_packed_linear(in_f, out_f, bits, group_size, symmetric, awq_scale=None):
    """Helper: create PackedIntLinear from a float16 base Linear."""
    lin = torch.nn.Linear(in_f, out_f, dtype=torch.float16)
    if awq_scale is not None:
        awq_scale = awq_scale.to(torch.float16)
    return PackedIntLinear(
        lin, bits=bits, group_size=group_size,
        symmetric=symmetric, awq_scale=awq_scale,
        backend="torch_dequant",
    )


class _DummyModel(torch.nn.Module):
    """Minimal model with a few PackedIntLinear modules (float16 base)."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(100, 64)

        self.layer0 = torch.nn.Module()
        self.layer0.q_proj = _make_packed_linear(64, 64, 8, 32, False, awq_scale=torch.randn(64))
        self.layer0.k_proj = _make_packed_linear(64, 64, 4, 64, True)
        self.layer0.v_proj = _make_packed_linear(64, 64, 6, 128, False)

        self.lm_head = _make_packed_linear(64, 100, 8, 32, True, awq_scale=torch.randn(64))

    def forward(self, x):
        x = self.embed(x).to(torch.float16)
        x = self.layer0.q_proj(x)
        x = self.layer0.k_proj(x)
        x = self.layer0.v_proj(x)
        x = self.lm_head(x)
        return x


class _DummyModelNoBias(torch.nn.Module):
    """Model with no bias in linear layers."""

    def __init__(self):
        super().__init__()
        self.fc = PackedIntLinear(
            torch.nn.Linear(32, 16, bias=False, dtype=torch.float16),
            bits=8, group_size=16,
            symmetric=True, backend="torch_dequant",
        )

    def forward(self, x):
        return self.fc(x)


class TestPackedCheckpoint:

    def test_save_load_cycle(self):
        """Save then load packed checkpoint; verify module counts and shapes."""
        model = _DummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save
            save_packed_model(model, tmpdir, model_id="test/dummy")

            # Verify files
            assert os.path.exists(os.path.join(tmpdir, "packed_config.json"))
            st = os.path.join(tmpdir, "packed_tensors.safetensors")
            pt = os.path.join(tmpdir, "packed_tensors.pt")
            assert os.path.exists(st) or os.path.exists(pt)

            # Load into fresh model
            fresh = _DummyModel()
            # Replace packed modules with CPU versions to verify load
            loaded = load_packed_model(fresh, tmpdir, device="cpu")

            # Verify
            n_packed = sum(1 for m in loaded.modules() if isinstance(m, PackedIntLinear))
            assert n_packed == 4, f"Expected 4 packed modules, got {n_packed}"

            # Verify shapes
            for name, cfg in json.load(open(os.path.join(tmpdir, "packed_config.json")))[
                "module_configs"
            ].items():
                assert cfg["in_features"] > 0
                assert cfg["out_features"] > 0

    def test_save_no_bias(self):
        """Save/load cycle for modules without bias."""
        model = _DummyModelNoBias()
        with tempfile.TemporaryDirectory() as tmpdir:
            save_packed_model(model, tmpdir, model_id="test/nobias")
            fresh = _DummyModelNoBias()
            loaded = load_packed_model(fresh, tmpdir, device="cpu")
            n_packed = sum(1 for m in loaded.modules() if isinstance(m, PackedIntLinear))
            assert n_packed == 1

    def test_save_without_awq(self):
        """Save/load module without AWQ scale."""
        linear = torch.nn.Linear(16, 8, dtype=torch.float16)
        packed = PackedIntLinear(
            linear, bits=8, group_size=8, symmetric=True,
            awq_scale=None, backend="torch_dequant",
        )
        model = torch.nn.Sequential(packed)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_packed_model(model, tmpdir, model_id="test/noawq")
            fresh = torch.nn.Sequential(torch.nn.Linear(16, 8))
            loaded = load_packed_model(fresh, tmpdir, device="cpu")
            n_packed = sum(1 for m in loaded.modules() if isinstance(m, PackedIntLinear))
            assert n_packed == 1

    def test_save_without_zero_point(self):
        """Symmetric quantization has no zero_point; verify save/load works."""
        linear = torch.nn.Linear(32, 32, dtype=torch.float16)
        packed = PackedIntLinear(
            linear, bits=4, group_size=16, symmetric=True,
            awq_scale=None, backend="torch_dequant",
        )
        assert packed.zero_point is None
        model = torch.nn.Sequential(packed)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_packed_model(model, tmpdir, model_id="test/nozp")
            fresh = torch.nn.Sequential(torch.nn.Linear(32, 32))
            loaded = load_packed_model(fresh, tmpdir, device="cpu")
            n_packed = sum(1 for m in loaded.modules() if isinstance(m, PackedIntLinear))
            assert n_packed == 1

    def test_forward_correctness(self):
        """Packed model should produce same output after save/load."""
        model = _DummyModel()
        x = torch.randint(0, 100, (2, 8))
        with torch.no_grad():
            out_before = model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_packed_model(model, tmpdir, model_id="test/correctness")
            fresh = _DummyModel()
            # Copy non-packed weights (embedding) to fresh model
            fresh.embed.load_state_dict({"weight": model.embed.weight.data.clone()})
            loaded = load_packed_model(fresh, tmpdir, device="cpu")
            with torch.no_grad():
                out_after = loaded(x.long())

        max_diff = torch.abs(out_before - out_after).max().item()
        assert max_diff < 1e-4, f"Output differs: max_diff={max_diff}"

    def test_memory_estimate(self):
        """get_packed_memory_estimate returns reasonable values."""
        model = _DummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            save_packed_model(model, tmpdir, model_id="test/mem")
            info = get_packed_memory_estimate(tmpdir)
            assert info["original_fp16_mb"] > 0
            assert info["packed_param_mb"] > 0
            assert info["compression_ratio"] > 1.0
            assert 0 < info["memory_reduction_pct"] < 100

    def test_config_format(self):
        """Saved config has correct format_version and metadata."""
        model = _DummyModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            save_packed_model(model, tmpdir, model_id="test/format")
            with open(os.path.join(tmpdir, "packed_config.json")) as f:
                meta = json.load(f)
            assert meta["format_version"] == "1.0"
            assert meta["model_id"] == "test/format"
            assert meta["num_packed_modules"] == 4

            for name, cfg in meta["module_configs"].items():
                assert "bits" in cfg
                assert "group_size" in cfg
                assert "in_features" in cfg
                assert "out_features" in cfg
                assert "tensor_keys" in cfg
                assert cfg["tensor_keys"]


@pytest.mark.slow
class TestPackedCheckpointRealModel:
    """Slow tests for real model loading (requires HF model download)."""

    @pytest.fixture(scope="class")
    def tiny_model(self):
        """Create a minimal saved packed checkpoint."""
        linear = torch.nn.Linear(64, 128, dtype=torch.float16)
        packed = PackedIntLinear(
            linear, bits=8, group_size=32, symmetric=False,
            awq_scale=torch.randn(64, dtype=torch.float16), backend="torch_dequant",
        )
        model = torch.nn.Sequential(packed)
        import tempfile
        d = tempfile.mkdtemp()
        save_packed_model(model, d, model_id="test/tiny")
        return d

    def test_load_tiny(self, tiny_model):
        """Load tiny packed model, verify output."""
        fresh = torch.nn.Sequential(torch.nn.Linear(64, 128, dtype=torch.float16))
        loaded = load_packed_model(fresh, tiny_model, device="cpu")
        x = torch.randn(1, 64, dtype=torch.float16)
        with torch.no_grad():
            out = loaded(x)
        assert out.shape == (1, 128)
        assert torch.isfinite(out).all()
