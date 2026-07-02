"""Activation statistics collection for activation-aware quantization.

Collects per-channel input activation statistics for target Linear modules
during a teacher-forced forward pass over calibration prompts.
"""

import json
import os
import torch
import torch.nn as nn
from tqdm import tqdm
from collections import defaultdict
from typing import Optional


class ActivationStatsCollector:
    """Collect per-channel input activation statistics for target Linear modules.

    Registers forward hooks on target modules, runs teacher-forced forward pass,
    and computes per-channel mean and max absolute activation values.
    """

    def __init__(self, model: nn.Module, target_suffixes: Optional[list[str]] = None):
        if target_suffixes is None:
            target_suffixes = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]
        self.target_suffixes = target_suffixes
        self.activations: dict[str, list[torch.Tensor]] = defaultdict(list)
        self.counts: dict[str, int] = defaultdict(int)
        self.handles = []

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                for suffix in self.target_suffixes:
                    if name.endswith(suffix) or (name == "" and suffix == name):
                        handle = module.register_forward_hook(
                            self._make_hook(name)
                        )
                        self.handles.append(handle)
                        break

    def _make_hook(self, name: str):
        def hook(module, input, output):
            x = input[0].detach().float().abs()
            x_flat = x.view(-1, x.shape[-1])
            mean_abs = x_flat.mean(dim=0)
            max_abs = x_flat.amax(dim=0)
            self.activations[name].append((mean_abs, max_abs))
            self.counts[name] += x_flat.shape[0]
        return hook

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def compute_stats(self) -> dict:
        """Compute per-channel mean and max absolute activation for each module.

        The last dimension of the activation is treated as the "channel" dimension
        (in_features for a Linear module's input).

        Returns:
            dict of module_name -> {
                "mean_abs": (in_features,) float tensor,
                "max_abs": (in_features,) float tensor,
                "num_samples": int,
                "shape": list,
            }
        """
        stats = {}
        for name, pairs in self.activations.items():
            if not pairs:
                continue
            all_means = torch.stack([p[0] for p in pairs])
            all_maxs = torch.stack([p[1] for p in pairs])
            mean_abs = all_means.mean(dim=0)
            max_abs = all_maxs.amax(dim=0)
            stats[name] = {
                "mean_abs": mean_abs,
                "max_abs": max_abs,
                "num_samples": self.counts[name],
                "shape": [int(mean_abs.shape[0])],
            }
        return stats

    def detect_outliers(
        self, stats: dict, threshold: float = 2.0
    ) -> dict[str, torch.Tensor]:
        """Detect outlier channels where mean_abs > threshold * median(mean_abs).

        Args:
            stats: output of compute_stats()
            threshold: multiplier above median to flag as outlier

        Returns:
            dict of module_name -> boolean mask (out_features,) for outlier channels
        """
        outliers = {}
        for name, s in stats.items():
            mean_abs = s["mean_abs"]
            median = mean_abs.median()
            outlier_mask = mean_abs > (threshold * median)
            outliers[name] = outlier_mask
        return outliers


def collect_activation_stats(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    max_length: int = 512,
    device: str = "cuda",
    target_suffixes: Optional[list[str]] = None,
    clear_cache: bool = True,
) -> dict:
    """Collect activation statistics for all target Linear modules.

    Args:
        model: the model
        tokenizer: tokenizer
        prompts: list of calibration prompts
        max_length: max sequence length
        device: device
        target_suffixes: list of module suffixes to target
        clear_cache: clear CUDA cache after each prompt

    Returns:
        dict of module_name -> { "mean_abs": list, "max_abs": list,
                                  "outlier_mask": list, "num_samples": int }
    """
    from cmelt.model_loader import clear_cuda_cache as clear_cache_fn

    collector = ActivationStatsCollector(model, target_suffixes=target_suffixes)
    model.eval()

    for prompt in tqdm(prompts, desc="Collecting activation stats"):
        inputs = tokenizer(
            prompt, return_tensors="pt",
            max_length=max_length, truncation=True, padding=False,
        )
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        with torch.no_grad():
            model(input_ids=input_ids, attention_mask=attention_mask)

        if clear_cache:
            clear_cache_fn()

    stats = collector.compute_stats()
    outliers = collector.detect_outliers(stats, threshold=2.0)
    collector.remove_hooks()

    result = {}
    for name, s in stats.items():
        outlier_mask = outliers.get(name)
        result[name] = {
            "mean_abs": s["mean_abs"].cpu().tolist(),
            "max_abs": s["max_abs"].cpu().tolist(),
            "outlier_mask": outlier_mask.cpu().tolist() if outlier_mask is not None else [],
            "num_samples": s["num_samples"],
            "shape": s["shape"],
        }

    return result


def save_activation_stats(stats: dict, output_dir: str, prefix: str = "activation_stats"):
    """Save activation stats to JSON and PT files."""
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f"{prefix}.json")
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Activation stats JSON saved to {json_path}")

    pt_path = os.path.join(output_dir, f"{prefix}.pt")
    torch.save(stats, pt_path)
    print(f"Activation stats PT saved to {pt_path}")

    return json_path, pt_path


def load_activation_stats(output_dir: str, prefix: str = "activation_stats") -> dict:
    """Load activation stats from PT file."""
    pt_path = os.path.join(output_dir, f"{prefix}.pt")
    if os.path.exists(pt_path):
        return torch.load(pt_path, map_location="cpu")
    json_path = os.path.join(output_dir, f"{prefix}.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            return json.load(f)
    raise FileNotFoundError(f"No activation stats found at {output_dir}/{prefix}.*")


def summarize_activation_stats(stats: dict) -> dict:
    """Generate a summary of activation statistics across modules.

    Args:
        stats: dict from collect_activation_stats or load_activation_stats

    Returns:
        dict with summary info
    """
    summary = {}
    for name, s in stats.items():
        mean_abs = torch.tensor(s["mean_abs"]) if isinstance(s["mean_abs"], list) else s["mean_abs"]
        outlier_mask = torch.tensor(s["outlier_mask"]) if isinstance(s["outlier_mask"], list) else s.get("outlier_mask", torch.zeros(mean_abs.shape, dtype=torch.bool))
        outlier_ratio = float(outlier_mask.float().mean().item()) if outlier_mask.numel() > 0 else 0.0
        summary[name] = {
            "num_channels": int(mean_abs.shape[0]),
            "mean_abs_mean": float(mean_abs.mean().item()),
            "mean_abs_median": float(mean_abs.median().item()),
            "mean_abs_max": float(mean_abs.max().item()),
            "mean_abs_min": float(mean_abs.min().item()),
            "outlier_ratio": outlier_ratio,
            "num_outlier_channels": int(outlier_mask.sum().item()),
        }
    return summary
