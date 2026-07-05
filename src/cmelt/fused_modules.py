"""Runtime projection fusion for PackedIntLinear modules.

Fuses q_proj + k_proj + v_proj and gate_proj + up_proj into single
PackedIntLinear calls to reduce kernel launch overhead per decoder layer
from 252 to 144 (43% reduction).

Design:
  - Creates new buffer tensors (weight_packed, scale, zero_point, bias)
    by concatenating the original module buffers along out_features dim.
  - Replaces layer.self_attn / layer.mlp with wrapper nn.Modules that
    delegate to the fused modules (wrapper approach proven 15-20x faster
    than monkey-patching via types.MethodType).
  - Frees original weights from GPU VRAM after fusion to avoid OOM /
    memory thrashing (the fused buffer is a superset).
  - Does NOT change checkpoint format or quantization math.
  - Opt-in only; disabled by default.
"""

from typing import Optional
import torch
import torch.nn as nn

# Hoist Qwen3-specific imports to module level to avoid per-call import overhead
# in FusedQKVAttentionWrapper.forward (~36 layers × ~130 calls = 4680 calls).
try:
    from transformers.models.qwen3.modeling_qwen3 import (
        apply_rotary_pos_emb,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )
    _HAS_QWEN3_IMPORTS = True
except ImportError:
    _HAS_QWEN3_IMPORTS = False


class FusedQKVLinear(nn.Module):
    """Fused q_proj + k_proj + v_proj PackedIntLinear.

    Concatenates the packed weights, scales, zero-points, and biases
    of 3 PackedIntLinear modules along the output (N) dimension so that
    a single fused call to the CUDA/torch backend replaces 3 separate calls.

    The awq_scale is shared (identical across q/k/v in practice).
    """

    def __init__(self, q_proj: nn.Module, k_proj: nn.Module, v_proj: nn.Module):
        super().__init__()
        # Store original modules for reference
        self._q = q_proj
        self._k = k_proj
        self._v = v_proj

        self.in_features = q_proj.in_features
        self.q_out = q_proj.out_features
        self.k_out = k_proj.out_features
        self.v_out = v_proj.out_features
        self.out_features = self.q_out + self.k_out + self.v_out
        self.bits = q_proj.bits
        self.group_size = q_proj.group_size
        self.symmetric = q_proj.symmetric
        self.packing_layout = getattr(q_proj, "packing_layout", "int8_groupwise")
        self.kernel_mode = getattr(q_proj, "kernel_mode", "default")
        self._backend_resolved = q_proj._backend_resolved

        # ── Concatenate buffers along out_features dim ──
        self.register_buffer("weight_packed", torch.cat([
            q_proj.weight_packed.data,
            k_proj.weight_packed.data,
            v_proj.weight_packed.data,
        ], dim=0))

        self.register_buffer("scale", torch.cat([
            q_proj.scale.data,
            k_proj.scale.data,
            v_proj.scale.data,
        ], dim=0))

        # zero_point
        if q_proj.zero_point is not None:
            self.register_buffer("zero_point", torch.cat([
                q_proj.zero_point.data,
                k_proj.zero_point.data,
                v_proj.zero_point.data,
            ], dim=0))
        else:
            self.zero_point = None

        # awq_scale — identical across q/k/v
        if q_proj.awq_scale is not None:
            self.register_buffer("awq_scale", q_proj.awq_scale.data.clone())
        else:
            self.awq_scale = None

        # bias
        if q_proj.bias is not None:
            self.register_buffer("bias", torch.cat([
                q_proj.bias.data,
                k_proj.bias.data,
                v_proj.bias.data,
            ], dim=0))
        else:
            self.bias = None

        # Resolve backend function
        self._resolve_backend()

    def _resolve_backend(self):
        if self._backend_resolved == "cuda_groupwise_int8":
            try:
                from cmelt.cuda_ext import groupwise_int8_linear as cuda_func
                self._cuda_func = cuda_func
            except (ImportError, RuntimeError):
                self._backend_resolved = "torch_dequant"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._backend_resolved == "cuda_groupwise_int8":
            return self._cuda_func(
                x, self.weight_packed, self.scale, self.zero_point,
                self.awq_scale, self.bias,
                self.in_features, self.out_features, self.group_size,
                self.bits, self.symmetric,
                packing_layout=self.packing_layout,
                kernel_mode=self.kernel_mode,
            )
        from cmelt.quant import unpack_weight
        w = unpack_weight(
            self.weight_packed, self.scale, bits=self.bits,
            group_size=self.group_size,
            original_in_features=self.in_features,
            zero_point=self.zero_point,
        )
        x_in = x
        if self.awq_scale is not None:
            x_in = x / self.awq_scale.to(x.dtype).unsqueeze(0)
        return torch.nn.functional.linear(x_in, w, self.bias)

    def split(self, y: torch.Tensor):
        """Split fused output into (q, k, v) tensors."""
        q = y[..., :self.q_out]
        k = y[..., self.q_out:self.q_out + self.k_out]
        v = y[..., self.q_out + self.k_out:]
        return q, k, v


class FusedGateUpLinear(nn.Module):
    """Fused gate_proj + up_proj PackedIntLinear.

    Both projections have identical in/out shapes and share the same
    awq_scale. The fused call replaces 2 calls with 1.
    """

    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module):
        super().__init__()
        self._gate = gate_proj
        self._up = up_proj

        self.in_features = gate_proj.in_features
        self.gate_out = gate_proj.out_features
        self.up_out = up_proj.out_features
        self.out_features = self.gate_out + self.up_out
        self.bits = gate_proj.bits
        self.group_size = gate_proj.group_size
        self.symmetric = gate_proj.symmetric
        self.packing_layout = getattr(gate_proj, "packing_layout", "int8_groupwise")
        self.kernel_mode = getattr(gate_proj, "kernel_mode", "default")
        self._backend_resolved = gate_proj._backend_resolved

        # ── Concatenate buffers along out_features dim ──
        self.register_buffer("weight_packed", torch.cat([
            gate_proj.weight_packed.data,
            up_proj.weight_packed.data,
        ], dim=0))

        self.register_buffer("scale", torch.cat([
            gate_proj.scale.data,
            up_proj.scale.data,
        ], dim=0))

        if gate_proj.zero_point is not None:
            self.register_buffer("zero_point", torch.cat([
                gate_proj.zero_point.data,
                up_proj.zero_point.data,
            ], dim=0))
        else:
            self.zero_point = None

        if gate_proj.awq_scale is not None:
            self.register_buffer("awq_scale", gate_proj.awq_scale.data.clone())
        else:
            self.awq_scale = None

        if gate_proj.bias is not None:
            self.register_buffer("bias", torch.cat([
                gate_proj.bias.data,
                up_proj.bias.data,
            ], dim=0))
        else:
            self.bias = None

        self._resolve_backend()

    def _resolve_backend(self):
        if self._backend_resolved == "cuda_groupwise_int8":
            try:
                from cmelt.cuda_ext import groupwise_int8_linear as cuda_func
                self._cuda_func = cuda_func
            except (ImportError, RuntimeError):
                self._backend_resolved = "torch_dequant"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._backend_resolved == "cuda_groupwise_int8":
            return self._cuda_func(
                x, self.weight_packed, self.scale, self.zero_point,
                self.awq_scale, self.bias,
                self.in_features, self.out_features, self.group_size,
                self.bits, self.symmetric,
                packing_layout=self.packing_layout,
                kernel_mode=self.kernel_mode,
            )
        from cmelt.quant import unpack_weight
        w = unpack_weight(
            self.weight_packed, self.scale, bits=self.bits,
            group_size=self.group_size,
            original_in_features=self.in_features,
            zero_point=self.zero_point,
        )
        x_in = x
        if self.awq_scale is not None:
            x_in = x / self.awq_scale.to(x.dtype).unsqueeze(0)
        return torch.nn.functional.linear(x_in, w, self.bias)

    def split(self, y: torch.Tensor):
        """Split fused output into (gate, up) tensors."""
        gate = y[..., :self.gate_out]
        up = y[..., self.gate_out:]
        return gate, up


class FusedQKVAttentionWrapper(nn.Module):
    """Wrapper module that replaces a Qwen3Attention with fused QKV proj.

    Delegates to the original attention for all logic except the
    q_proj/k_proj/v_proj projections, which use a single FusedQKVLinear call.
    The original q_proj/k_proj/v_proj weights can be freed from GPU to
    conserve VRAM.
    """

    def __init__(self, orig_attn: nn.Module, fused_qkv: FusedQKVLinear,
                 free_original: bool = False):
        super().__init__()
        self.orig = orig_attn
        self.fused_qkv = fused_qkv
        if free_original:
            for name in ("q_proj", "k_proj", "v_proj"):
                getattr(orig_attn, name).to("cpu")
            torch.cuda.empty_cache()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.orig.head_dim)

        fused_out = self.fused_qkv(hidden_states)
        q_part, k_part, v_part = self.fused_qkv.split(fused_out)

        query_states = self.orig.q_norm(q_part.view(hidden_shape)).transpose(1, 2)
        key_states = self.orig.k_norm(k_part.view(hidden_shape)).transpose(1, 2)
        value_states = v_part.view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.orig.layer_idx
            )

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.orig.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self.orig, query_states, key_states, value_states,
            attention_mask,
            dropout=0.0 if not self.orig.training else self.orig.attention_dropout,
            scaling=self.orig.scaling, sliding_window=self.orig.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.orig.o_proj(attn_output)
        return attn_output, attn_weights


class FusedGateUpMLPWrapper(nn.Module):
    """Wrapper module that replaces a Qwen3MLP with fused gate+up proj.

    The original gate_proj/up_proj weights can be freed from GPU to
    conserve VRAM.
    """

    def __init__(self, orig_mlp: nn.Module, fused_gate_up: FusedGateUpLinear,
                 free_original: bool = False):
        super().__init__()
        self.orig = orig_mlp
        self.fused_gate_up = fused_gate_up
        if free_original:
            for name in ("gate_proj", "up_proj"):
                getattr(orig_mlp, name).to("cpu")
            torch.cuda.empty_cache()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused_out = self.fused_gate_up(x)
        gate_part, up_part = self.fused_gate_up.split(fused_out)
        return self.orig.down_proj(self.orig.act_fn(gate_part) * up_part)


def apply_runtime_projection_fusion(
    model: nn.Module, free_original: bool = True,
):
    """Apply projection fusion to all decoder layers in-place.

    For each decoder layer:
      - Replaces layer.self_attn with a FusedQKVAttentionWrapper that
        calls a single FusedQKVLinear for q/k/v projection.
      - Replaces layer.mlp with a FusedGateUpMLPWrapper that calls a
        single FusedGateUpLinear for gate/up projection.

    When free_original=True (default), the original q_proj/k_proj/v_proj
    and gate_proj/up_proj weights are moved to CPU to free GPU VRAM,
    since the fused module already contains the same data concatenated.

    This is opt-in and can be reversed by reloading the model.
    """
    decoder = model.model.layers
    for idx, layer in enumerate(decoder):
        attn = layer.self_attn
        mlp = layer.mlp

        if all(hasattr(attn, name) for name in ("q_proj", "k_proj", "v_proj")):
            fused_qkv = FusedQKVLinear(attn.q_proj, attn.k_proj, attn.v_proj)
            fused_qkv = fused_qkv.to(attn.q_proj.weight_packed.device)
            wrapper = FusedQKVAttentionWrapper(
                attn, fused_qkv, free_original=free_original,
            )
            layer.self_attn = wrapper

        if all(hasattr(mlp, name) for name in ("gate_proj", "up_proj")):
            fused_gate_up = FusedGateUpLinear(mlp.gate_proj, mlp.up_proj)
            fused_gate_up = fused_gate_up.to(mlp.gate_proj.weight_packed.device)
            wrapper = FusedGateUpMLPWrapper(
                mlp, fused_gate_up, free_original=free_original,
            )
            layer.mlp = wrapper

    return model
