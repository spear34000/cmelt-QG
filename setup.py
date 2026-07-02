from setuptools import setup, find_packages

setup(
    name="cmelt-qwen3",
    version="0.1.0",
    description="Certified Margin-Energy Low-bit Compression for Qwen3",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.1",
        "transformers>=4.45.0",
        "numpy>=1.24",
        "pyyaml>=6.0",
        "tqdm>=4.64",
        "datasets>=2.14",
    ],
)
