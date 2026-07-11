from setuptools import setup, find_packages

setup(
    name="apex-pinn",
    version="0.1.0",
    description=(
        "APEX-PINN: Adaptive Physics-EXact Neural Networks with "
        "Multi-Architecture Benchmarking for Coupled Multiphysics Systems"
    ),
    author="Astik",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "tensorboard>=2.13.0",
    ],
)
