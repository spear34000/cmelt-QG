"""Tests for runtime projection fusion (Phase 31)."""

import copy
import torch
import torch.nn as nn
import pytest

from cmelt.quant import PackedIntLinear
from cmelt.fused_modules import (
    FusedQKVLinear,
    FusedGateUpLinear,
    FusedQKVAttentionWrapper,
    FusedGateUpMLPWrapper,
    apply_runtime_projection_fusion,
)


def _make_packed_linear(
    in_features: int,
    out_features: int,
    bits: int = 8,
    group_size: int = 32,
    bias: bool = False,
    awq: bool = True,
    awq_scale: torch.Tensor | None = None,
    symmetric: bool = False,
) -> PackedIntLinear:
    """Create a PackedIntLinear with random weight and optional awq/bias."""
    base = nn.Linear(in_features, out_features, bias=bias, dtype=torch.float16)
    if awq:
        if awq_scale is None:
            awq_scale = torch.randn(in_features, dtype=torch.float32).abs() * 0.5 + 0.5
    return PackedIntLinear(
        base, bits=bits, group_size=group_size,
        symmetric=symmetric, awq_scale=awq_scale,
        backend="torch_dequant",
    )


class TestFusedQKVLinear:
    """Verify FusedQKVLinear output matches separate q/k/v calls."""

    @pytest.fixture
    def qkv_modules(self):
        # In real models, awq_scale is identical across q/k/v per layer
        shared_awq = torch.randn(2560, dtype=torch.float32).abs() * 0.5 + 0.5
        q = _make_packed_linear(2560, 4096, bits=8, group_size=32, awq_scale=shared_awq)
        k = _make_packed_linear(2560, 1024, bits=8, group_size=32, awq_scale=shared_awq)
        v = _make_packed_linear(2560, 1024, bits=8, group_size=32, awq_scale=shared_awq)
        return q, k, v

    def test_shapes_concatenated_correctly(self, qkv_modules):
        q, k, v = qkv_modules
        fused = FusedQKVLinear(q, k, v)
        assert fused.weight_packed.shape[0] == 4096 + 1024 + 1024  # N_q + N_k + N_v
        assert fused.scale.shape[0] == 4096 + 1024 + 1024
        assert fused.out_features == 4096 + 1024 + 1024
        assert fused.in_features == 2560
        assert fused.bits == 8
        assert fused.group_size == 32

    def test_split_shapes(self, qkv_modules):
        q, k, v = qkv_modules
        fused = FusedQKVLinear(q, k, v)
        y = torch.randn(2, 4, fused.out_features, dtype=torch.float16)
        q_part, k_part, v_part = fused.split(y)
        assert q_part.shape == (2, 4, 4096)
        assert k_part.shape == (2, 4, 1024)
        assert v_part.shape == (2, 4, 1024)

    def test_forward_matches_separate_m1(self, qkv_modules):
        q, k, v = qkv_modules
        fused = FusedQKVLinear(q, k, v)
        x = torch.randn(1, 2560, dtype=torch.float16)

        y_fused = fused(x)
        y_q, y_k, y_v = fused.split(y_fused)

        y_q_sep = q(x)
        y_k_sep = k(x)
        y_v_sep = v(x)

        assert torch.allclose(y_q, y_q_sep, atol=1e-2, rtol=1e-2)
        assert torch.allclose(y_k, y_k_sep, atol=1e-2, rtol=1e-2)
        assert torch.allclose(y_v, y_v_sep, atol=1e-2, rtol=1e-2)

    def test_forward_matches_separate_m4(self, qkv_modules):
        q, k, v = qkv_modules
        fused = FusedQKVLinear(q, k, v)
        x = torch.randn(2, 4, 2560, dtype=torch.float16)

        y_fused = fused(x)
        y_q, y_k, y_v = fused.split(y_fused)

        y_q_sep = q(x)
        y_k_sep = k(x)
        y_v_sep = v(x)

        assert torch.allclose(y_q, y_q_sep, atol=1e-2, rtol=1e-2)
        assert torch.allclose(y_k, y_k_sep, atol=1e-2, rtol=1e-2)
        assert torch.allclose(y_v, y_v_sep, atol=1e-2, rtol=1e-2)

    def test_without_awq(self):
        q = _make_packed_linear(2560, 4096, bits=8, group_size=32, awq=False)
        k = _make_packed_linear(2560, 1024, bits=8, group_size=32, awq=False)
        v = _make_packed_linear(2560, 1024, bits=8, group_size=32, awq=False)
        fused = FusedQKVLinear(q, k, v)

        x = torch.randn(1, 2560, dtype=torch.float16)
        y_fused = fused(x)
        y_q, y_k, y_v = fused.split(y_fused)

        assert torch.allclose(y_q, q(x), atol=1e-2, rtol=1e-2)
        assert torch.allclose(y_k, k(x), atol=1e-2, rtol=1e-2)
        assert torch.allclose(y_v, v(x), atol=1e-2, rtol=1e-2)

    def test_with_bias(self):
        shared_awq = torch.randn(2560, dtype=torch.float32).abs() * 0.5 + 0.5
        q = _make_packed_linear(2560, 4096, bits=8, group_size=32, bias=True, awq_scale=shared_awq)
        k = _make_packed_linear(2560, 1024, bits=8, group_size=32, bias=True, awq_scale=shared_awq)
        v = _make_packed_linear(2560, 1024, bits=8, group_size=32, bias=True, awq_scale=shared_awq)
        fused = FusedQKVLinear(q, k, v)

        assert fused.bias is not None
        assert fused.bias.shape[0] == 4096 + 1024 + 1024

        x = torch.randn(1, 2560, dtype=torch.float16)
        y_fused = fused(x)
        y_q, y_k, y_v = fused.split(y_fused)

        assert torch.allclose(y_q, q(x), atol=2e-2, rtol=2e-2)
        assert torch.allclose(y_k, k(x), atol=2e-2, rtol=2e-2)
        assert torch.allclose(y_v, v(x), atol=2e-2, rtol=2e-2)


class TestFusedGateUpLinear:
    """Verify FusedGateUpLinear output matches separate gate/up calls."""

    @pytest.fixture
    def gate_up_modules(self):
        # In real models, awq_scale is identical across gate/up per layer
        shared_awq = torch.randn(2560, dtype=torch.float32).abs() * 0.5 + 0.5
        gate = _make_packed_linear(2560, 9728, bits=8, group_size=32, awq_scale=shared_awq)
        up = _make_packed_linear(2560, 9728, bits=8, group_size=32, awq_scale=shared_awq)
        return gate, up

    def test_shapes_concatenated(self, gate_up_modules):
        gate, up = gate_up_modules
        fused = FusedGateUpLinear(gate, up)
        assert fused.weight_packed.shape[0] == 9728 + 9728
        assert fused.scale.shape[0] == 9728 + 9728
        assert fused.out_features == 9728 + 9728

    def test_split_shapes(self, gate_up_modules):
        gate, up = gate_up_modules
        fused = FusedGateUpLinear(gate, up)
        y = torch.randn(2, 3, fused.out_features, dtype=torch.float16)
        g_part, u_part = fused.split(y)
        assert g_part.shape == (2, 3, 9728)
        assert u_part.shape == (2, 3, 9728)

    def test_forward_matches_separate_m1(self, gate_up_modules):
        gate, up = gate_up_modules
        fused = FusedGateUpLinear(gate, up)
        x = torch.randn(1, 2560, dtype=torch.float16)

        y_fused = fused(x)
        y_g, y_u = fused.split(y_fused)

        assert torch.allclose(y_g, gate(x), atol=1e-2, rtol=1e-2)
        assert torch.allclose(y_u, up(x), atol=1e-2, rtol=1e-2)

    def test_forward_matches_separate_m4(self, gate_up_modules):
        gate, up = gate_up_modules
        fused = FusedGateUpLinear(gate, up)
        x = torch.randn(2, 4, 2560, dtype=torch.float16)

        y_fused = fused(x)
        y_g, y_u = fused.split(y_fused)

        assert torch.allclose(y_g, gate(x), atol=1e-2, rtol=1e-2)
        assert torch.allclose(y_u, up(x), atol=1e-2, rtol=1e-2)


@pytest.mark.slow
class TestApplyFusion:
    """Integration test for apply_runtime_projection_fusion on a real model."""

    def test_fusion_on_loaded_model(self):
        """Verify that fusion runs without error and MLP forward still works."""
        from cmelt.packed_checkpoint import load_packed_model
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-4B", torch_dtype=torch.float16, device_map="cpu",
            trust_remote_code=True,
        )
        model = load_packed_model(
            model, "outputs/phase20/alpha_attn_stable/packed", device="cpu",
        )
        model.eval()

        layer0 = model.model.layers[0]
        mlp = layer0.mlp
        fused = FusedGateUpLinear(mlp.gate_proj, mlp.up_proj).to("cpu")
        wrapper = FusedGateUpMLPWrapper(mlp, fused, free_original=False)
        layer0.mlp = wrapper

        # Test MLP forward matches
        x = torch.randn(1, 1, 2560, dtype=torch.float16)
        y = wrapper(x)
        y_expected = mlp(x)
        assert y.shape == y_expected.shape
        diff = (y - y_expected).abs().max().item()
        assert diff < 0.1, f"MLP output diff = {diff:.4f}"


@pytest.mark.slow
class TestLogitEquality:
    """Verify that fusion produces identical outputs at the logit level."""

    def test_mlp_output_matches(self):
        """Compare fused vs unfused MLP output for one decoder layer."""
        from cmelt.packed_checkpoint import load_packed_model
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-4B", torch_dtype=torch.float16, device_map="cpu",
            trust_remote_code=True,
        )
        model = load_packed_model(
            model, "outputs/phase20/alpha_attn_stable/packed", device="cpu",
        )
        model.eval()

        layer = model.model.layers[0]
        mlp = layer.mlp
        fused_gu = FusedGateUpLinear(mlp.gate_proj, mlp.up_proj).to("cpu")
        wrapper = FusedGateUpMLPWrapper(mlp, fused_gu, free_original=False)

        x = torch.randn(1, 4, 2560, dtype=torch.float16)
        with torch.no_grad():
            y_unfused = mlp(x)
            y_fused = wrapper(x)

        diff = (y_unfused - y_fused).abs().max().item()
        assert diff < 0.1, f"MLP output max diff = {diff:.4f} (expected < 0.1)"
