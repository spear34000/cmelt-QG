"""
Cumulative rollback search for mixed-bit compression (v2) with statistical hardening.

Reject criteria (v2):
    - direct_decision_cert_rate < min_direct_decision_cert_rate
    - token_agreement < min_token_agreement
    - ppl_delta > max_ppl_delta

Optional Wilson lower bound rejection (v1.6):
    - direct_decision_wilson_lower < min_direct_decision_wilson_lower
    - token_agreement_wilson_lower < min_token_agreement_wilson_lower

lm_head is PRESERVED by default (min_bits=16, excluded from search order).
Use --include-lm-head flag to include it.
"""

import csv
import json
import math
import os
import torch
from typing import Optional
from dataclasses import dataclass, asdict

from cmelt.quant import (
    apply_fake_quant_to_module,
    restore_original_weight,
    get_module_by_name,
)
from cmelt.certificate import (
    direct_decision_cert_rate,
    wilson_lower_bound,
)
from cmelt.metrics import compute_ppl, compute_ppl_delta
from cmelt.logits import BaselineCache
from cmelt.model_loader import get_teacher_logits, clear_cuda_cache


DEFAULT_SEARCH_ORDER = [
    "gate_proj",
    "up_proj",
    "v_proj",
    "o_proj",
    "down_proj",
    "q_proj",
    "k_proj",
]

DEFAULT_BITS = [2, 3, 4, 6, 8]

DEFAULT_MIN_BITS = {
    "embed_tokens": 16,
    "lm_head": 16,
}


@dataclass
class SearchResult:
    module_name: str
    bits: int
    accepted: bool
    reason: str = ""
    direct_decision_cert_rate: float = 0.0
    token_agreement: float = 0.0
    linf_bound_safe_rate: float = 0.0
    ppl: float = 0.0
    ppl_delta: float = 0.0
    post_margin_mean: float = 0.0
    valid_token_count: int = 0
    flipped_token_count: int = 0
    direct_decision_wilson_lower: float = 0.0
    token_agreement_wilson_lower: float = 0.0


class CumulativeSearch:
    """Cumulative rollback search engine (v2, with statistical hardening)."""

    def __init__(
        self,
        model,
        tokenizer,
        config: dict,
        baseline_cache: BaselineCache,
        device: str = "cuda",
        include_lm_head: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.baseline_cache = baseline_cache
        self.device = device

        self.quant_cfg = config.get("quant", {})
        self.cert_cfg = config.get("certificate", {})
        self.min_direct_cert = self.cert_cfg.get("min_direct_decision_cert_rate", 0.990)
        self.min_token_agreement = self.cert_cfg.get("min_token_agreement", 0.990)
        self.min_direct_wilson = self.cert_cfg.get("min_direct_decision_wilson_lower", None)
        self.min_token_wilson = self.cert_cfg.get("min_token_agreement_wilson_lower", None)
        self.max_ppl_delta = self.cert_cfg.get("max_ppl_delta", 0.05)
        self.bits_list = sorted(self.quant_cfg.get("bits", DEFAULT_BITS), reverse=True)
        self.group_size = self.quant_cfg.get("group_size", 128)
        self.min_bits = DEFAULT_MIN_BITS.copy()
        self.min_bits.update(self.quant_cfg.get("min_bits", {}))
        self.search_order = list(self.quant_cfg.get("search_order", DEFAULT_SEARCH_ORDER))
        self.include_lm_head = include_lm_head

        if self.include_lm_head and "lm_head" not in self.search_order:
            self.search_order = self.search_order + ["lm_head"]

        self.accepted: list[SearchResult] = []
        self.rejected: list[SearchResult] = []
        self.bit_plan: dict[str, int] = {}
        self._weight_backups: dict[str, torch.Tensor] = {}
        self._baseline_ppl: Optional[float] = None

    def set_baseline_ppl(self, ppl: float):
        self._baseline_ppl = ppl

    def _get_module_bits_to_try(self, module_name: str) -> list[int]:
        suffix = module_name.split(".")[-1]
        min_bit = 2
        for key, val in self.min_bits.items():
            if key in module_name or key == suffix:
                min_bit = max(min_bit, val)
                break
        if suffix in self.min_bits:
            min_bit = max(min_bit, self.min_bits[suffix])
        bits_to_try = [b for b in self.bits_list if b >= min_bit]
        return sorted(bits_to_try, reverse=True)

    def _find_all_module_names(self, suffix: str) -> list[str]:
        names = []
        for name, module in self.model.named_modules():
            if name.endswith(suffix):
                names.append(name)
        return names

    def run_search(self) -> dict:
        """Run cumulative rollback search using compact cache.

        Each prompt is processed individually (dynamic padding).

        Returns:
            dict with keys: accepted, rejected, bit_plan, all_actions
        """
        clear_cuda_cache()

        all_actions = []

        for search_key in self.search_order:
            module_names = self._find_all_module_names(search_key)
            if not module_names:
                continue

            bits_to_try = self._get_module_bits_to_try(search_key)
            if not bits_to_try:
                continue

            for module_name in module_names:
                current_bits = self.bit_plan.get(module_name, 16)
                for target_bits in bits_to_try:
                    if target_bits >= current_bits:
                        continue

                    result = self._try_action(module_name, target_bits)

                    all_actions.append(asdict(result))

                    if result.accepted:
                        self.accepted.append(result)
                        self.bit_plan[module_name] = target_bits
                        break
                    else:
                        self.rejected.append(result)

            clear_cuda_cache()

        return {
            "accepted": [asdict(r) for r in self.accepted],
            "rejected": [asdict(r) for r in self.rejected],
            "bit_plan": dict(self.bit_plan),
            "all_actions": all_actions,
        }

    def _try_action(
        self,
        module_name: str,
        target_bits: int,
    ) -> SearchResult:
        """Try a single compression action.

        Iterates over each prompt individually (dynamic padding),
        accumulates metrics, then decides accept/reject.
        """
        module = get_module_by_name(self.model, module_name)
        if module is None:
            return SearchResult(
                module_name=module_name, bits=target_bits,
                accepted=False, reason="Module not found",
            )
        if not hasattr(module, "weight"):
            return SearchResult(
                module_name=module_name, bits=target_bits,
                accepted=False, reason="Module has no weight",
            )

        original = apply_fake_quant_to_module(module, target_bits, self.group_size)
        self._weight_backups[module_name] = original

        try:
            cache = self.baseline_cache
            total_valid = 0
            total_dd_safe = 0
            total_agree = 0
            total_loss = 0.0
            total_tokens_ppl = 0
            post_margin_parts = []

            for i in range(cache.num_prompts):
                input_ids = cache.input_ids[i].to(self.device)
                attention_mask = cache.attention_mask[i].to(self.device)
                baseline_top1_ids = cache.baseline_top1_id[i].to(self.device)

                compressed_logits = get_teacher_logits(
                    self.model, input_ids, attention_mask
                )
                active = attention_mask.bool()
                valid_count = int(active.sum().item())
                total_valid += valid_count

                _, post_margin = direct_decision_cert_rate(
                    compressed_logits, baseline_top1_ids
                )
                post_margin_active = post_margin[active]
                dd_safe = (post_margin_active > 0)
                total_dd_safe += int(dd_safe.sum().item())

                agree_mask = compressed_logits.argmax(dim=-1) == baseline_top1_ids
                agree_active = agree_mask[active]
                total_agree += int(agree_active.sum().item())

                # Accumulate loss for PPL
                shift_logits = compressed_logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                loss_fct = torch.nn.CrossEntropyLoss(
                    reduction="sum", ignore_index=self.tokenizer.pad_token_id
                )
                loss = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )
                total_loss += loss.item()
                total_tokens_ppl += int(
                    (shift_labels != self.tokenizer.pad_token_id).sum().item()
                )

                post_margin_parts.append(post_margin_active.cpu())
                del compressed_logits

            valid_token_count = total_valid
            dd_rate = total_dd_safe / total_valid if total_valid > 0 else 0.0
            token_agree_rate = total_agree / total_valid if total_valid > 0 else 0.0
            compressed_ppl = (
                math.exp(total_loss / total_tokens_ppl)
                if total_tokens_ppl > 0 else float("inf")
            )
            ppl_delta = compute_ppl_delta(
                self._baseline_ppl if self._baseline_ppl else compressed_ppl,
                compressed_ppl,
            )

            post_margin_combined = torch.cat(post_margin_parts)
            post_margin_mean = (
                post_margin_combined.float().mean().item()
                if len(post_margin_combined) > 0 else 0.0
            )

            flipped_count = total_valid - total_dd_safe
            dd_wilson = wilson_lower_bound(total_dd_safe, total_valid, z=1.96)
            ta_wilson = wilson_lower_bound(total_agree, total_valid, z=1.96)

            accept = True
            reasons = []

            if dd_rate < self.min_direct_cert:
                accept = False
                reasons.append(f"direct_cert {dd_rate:.4f} < {self.min_direct_cert}")

            if token_agree_rate < self.min_token_agreement:
                accept = False
                reasons.append(f"token_agree {token_agree_rate:.4f} < {self.min_token_agreement}")

            if self.min_direct_wilson is not None and dd_wilson < self.min_direct_wilson:
                accept = False
                reasons.append(f"direct_wilson {dd_wilson:.4f} < {self.min_direct_wilson}")

            if self.min_token_wilson is not None and ta_wilson < self.min_token_wilson:
                accept = False
                reasons.append(f"ta_wilson {ta_wilson:.4f} < {self.min_token_wilson}")

            if self._baseline_ppl is not None and ppl_delta > self.max_ppl_delta:
                accept = False
                reasons.append(f"ppl_delta {ppl_delta:.4f} > {self.max_ppl_delta}")

            reason = "; ".join(reasons) if reasons else ""

            restore_original_weight(module, original)
            return SearchResult(
                module_name=module_name, bits=target_bits,
                accepted=accept, reason=reason,
                direct_decision_cert_rate=dd_rate,
                token_agreement=token_agree_rate,
                linf_bound_safe_rate=0.0,
                ppl=compressed_ppl,
                ppl_delta=ppl_delta,
                post_margin_mean=post_margin_mean,
                valid_token_count=valid_token_count,
                flipped_token_count=flipped_count,
                direct_decision_wilson_lower=dd_wilson,
                token_agreement_wilson_lower=ta_wilson,
            )

        except Exception as e:
            restore_original_weight(module, original)
            return SearchResult(
                module_name=module_name, bits=target_bits,
                accepted=False, reason=f"Error: {str(e)}",
            )


def compute_bit_distribution(results: dict) -> dict:
    """Compute bit distribution stats from search results."""
    accepted = results.get("accepted", [])
    rejected = results.get("rejected", [])
    dist = {}
    for bits in [3, 4, 6, 8, 16]:
        dist[f"accepted_{bits}bit_count"] = sum(
            1 for a in accepted if a.get("bits") == bits
        )
        dist[f"rejected_{bits}bit_count"] = sum(
            1 for a in rejected if a.get("bits") == bits
        )
    # Module type distribution
    type_counts = {}
    for a in accepted:
        mn = a.get("module_name", "")
        for t in ["gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj", "lm_head"]:
            if t in mn:
                type_counts[t] = type_counts.get(t, 0) + 1
                break
    dist["accepted_modules_by_type"] = type_counts
    return dist


def save_search_results(output_dir: str, results: dict):
    """Save search results to JSON files and CSV risk table."""
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "accepted_actions.json"), "w") as f:
        json.dump(results["accepted"], f, indent=2)

    with open(os.path.join(output_dir, "rejected_actions.json"), "w") as f:
        json.dump(results["rejected"], f, indent=2)

    bit_dist = compute_bit_distribution(results)
    with open(os.path.join(output_dir, "bit_distribution.json"), "w") as f:
        json.dump(bit_dist, f, indent=2)
    results["bit_distribution"] = bit_dist

    with open(os.path.join(output_dir, "bit_plan.json"), "w") as f:
        json.dump(results["bit_plan"], f, indent=2)

    all_actions = results.get("all_actions", [])
    with open(os.path.join(output_dir, "module_risk_table.json"), "w") as f:
        json.dump(all_actions, f, indent=2)

    risk_path = os.path.join(output_dir, "module_risk_table.csv")
    fieldnames = [
        "module_name", "bits", "accepted", "reason",
        "direct_decision_cert_rate", "token_agreement",
        "ppl_delta", "valid_token_count", "flipped_token_count",
        "direct_decision_wilson_lower", "token_agreement_wilson_lower",
        "post_margin_mean",
    ]
    with open(risk_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for action in all_actions:
            writer.writerow(action)


def token_agreement(
    compressed_argmax: torch.Tensor,
    baseline_top1_ids: torch.Tensor,
) -> torch.Tensor:
    """Compare argmax between compressed and baseline top-1 ids."""
    return compressed_argmax == baseline_top1_ids
