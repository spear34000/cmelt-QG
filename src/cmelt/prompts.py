"""
Prompt loading and generation for calibration and evaluation.

Loads prompts from JSONL files or generates default prompts
for testing when model files are not available.
"""

import json
import os
from typing import Optional


def load_prompts(path: str, max_count: Optional[int] = None) -> list[str]:
    """Load prompts from a JSONL file.

    Each line should be a JSON object with a 'text' field.

    Args:
        path: path to JSONL file
        max_count: maximum number of prompts to load

    Returns:
        list of prompt strings
    """
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if "text" in data:
                prompts.append(data["text"])
            if max_count is not None and len(prompts) >= max_count:
                break
    return prompts


def get_default_calib_prompts() -> list[str]:
    """Return default calibration prompts for smoke testing."""
    return [
        "Explain the concept of gradient descent in machine learning.",
        "Write a Python function to compute the Fibonacci sequence.",
        "What is the capital of France? Provide a brief history.",
        "Summarize the following article in three sentences.",
        "Write a JSON schema for a user profile object.",
        "Solve the equation 2x + 5 = 13 step by step.",
        "Explain the difference between TCP and UDP protocols.",
        "Write a short story about a robot learning to paint.",
        "Describe the Pythagorean theorem and provide a proof.",
        "List the first 10 prime numbers and explain how to find them.",
        "What are the key features of Python 3.11?",
        "How does a transformer neural network work?",
        "Write a bash script to rename all .txt files to .md in a directory.",
        "Explain quantum computing in simple terms.",
        "Design a REST API for a todo list application.",
    ]


def get_default_eval_prompts() -> list[str]:
    """Return default evaluation prompts for smoke testing."""
    return [
        "Explain the concept of backpropagation in neural networks.",
        "Write a Python class for a binary search tree.",
        "Describe the structure of a typical research paper.",
        "What are the main causes of climate change?",
        "Generate a SQL query to find duplicate email addresses.",
        "Solve the integral of sin(x) from 0 to pi.",
        "Explain the concept of attention in transformer models.",
        "Write a function to check if a string is a palindrome.",
        "What is the difference between gradient descent and stochastic gradient descent?",
    ]
