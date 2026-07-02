"""Tests for activation_stats module."""

import torch
import torch.nn as nn
from cmelt.activation_stats import ActivationStatsCollector


def test_collector_finds_target_modules():
    model = nn.Sequential()
    model.add_module("q_proj", nn.Linear(64, 128))
    model.add_module("k_proj", nn.Linear(64, 128))
    model.add_module("v_proj", nn.Linear(64, 128))
    model.add_module("o_proj", nn.Linear(64, 128))
    model.add_module("gate_proj", nn.Linear(64, 128))
    model.add_module("up_proj", nn.Linear(64, 128))
    model.add_module("down_proj", nn.Linear(64, 128))

    collector = ActivationStatsCollector(model)
    assert len(collector.handles) == 7
    collector.remove_hooks()
    assert len(collector.handles) == 0


def test_collector_captures_activations():
    model = nn.Sequential()
    model.add_module("q_proj", nn.Linear(16, 32))
    collector = ActivationStatsCollector(model)

    x = torch.randn(2, 4, 16)  # (batch, seq_len, in_features)
    model(x)
    model(x)

    assert len(collector.activations) > 0
    for name, acts in collector.activations.items():
        assert len(acts) == 2
    collector.remove_hooks()


def test_compute_stats_shapes():
    model = nn.Sequential()
    model.add_module("q_proj", nn.Linear(16, 32))
    collector = ActivationStatsCollector(model)

    for _ in range(3):
        model(torch.randn(2, 4, 16))

    stats = collector.compute_stats()
    collector.remove_hooks()

    assert len(stats) > 0
    for name, s in stats.items():
        assert "mean_abs" in s
        assert "max_abs" in s
        assert "num_samples" in s
        assert s["num_samples"] > 0


def test_outlier_detection():
    model = nn.Sequential()
    model.add_module("q_proj", nn.Linear(16, 32))
    collector = ActivationStatsCollector(model)

    for _ in range(5):
        model(torch.randn(2, 4, 16))

    stats = collector.compute_stats()
    outliers = collector.detect_outliers(stats, threshold=2.0)
    collector.remove_hooks()

    assert len(outliers) > 0
    for name, mask in outliers.items():
        assert mask.dtype == torch.bool


def test_summarize_activation_stats():
    stats = {
        "test_layer": {
            "mean_abs": [0.1, 0.2, 0.5, 1.0],
            "max_abs": [0.2, 0.4, 0.8, 2.0],
            "outlier_mask": [False, False, True, True],
            "num_samples": 10,
            "shape": [4, 64],
        }
    }
    from cmelt.activation_stats import summarize_activation_stats
    summary = summarize_activation_stats(stats)
    assert "test_layer" in summary
    assert summary["test_layer"]["num_channels"] == 4
    assert summary["test_layer"]["outlier_ratio"] == 0.5
    assert summary["test_layer"]["num_outlier_channels"] == 2
