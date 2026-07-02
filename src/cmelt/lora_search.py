"""
LoRA Search: determine optimal target modules and rank for Phase 3.

Strategy:
    1. Start with a fixed bit plan (from config).
    2. Evaluate which modules cause certificate damage.
    3. Assign ranks based on damage severity.
    4. Returns config for LoraTrainer.

Current implementation: config-driven (search is a future optimization).
"""


def get_lora_config(config: dict) -> dict:
    """Extract LoRA configuration from config dict."""
    lora_cfg = config.get("lora", {})
    distill_cfg = config.get("distill", {})
    train_cfg = config.get("train", {})

    fixed_bits = config.get("quant", {}).get("fixed_bits", {})
    bit_plan = {}
    for module_name, bits in fixed_bits.items():
        if module_name in ("embed_tokens", "lm_head", "norm"):
            continue
        if isinstance(bits, int) and bits >= 6:
            continue
        bit_plan[module_name] = bits

    return {
        "target_modules": lora_cfg.get("target_modules", [
            "gate_proj", "up_proj", "down_proj", "o_proj",
        ]),
        "rank": lora_cfg.get("rank", 8),
        "alpha": lora_cfg.get("alpha", 16),
        "dropout": lora_cfg.get("dropout", 0.05),
        "fixed_bits": fixed_bits,
        "low_bit_modules": bit_plan,
        "trainable_only_lora": lora_cfg.get("trainable_only_lora", True),
        "distill": distill_cfg,
        "train": train_cfg,
    }


def build_lora_bit_plan(config: dict) -> dict:
    """Build a full bit plan from config's fixed_bits."""
    fixed_bits = config.get("quant", {}).get("fixed_bits", {})
    plan = {}
    for module_name, bits in fixed_bits.items():
        plan[module_name] = bits
    return plan
