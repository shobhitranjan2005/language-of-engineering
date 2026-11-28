# Language of Parallelism

An exploratory, reproducible diagnostic laboratory investigating a differentiable, cache-resident architecture for low-dimensional manifold learning and associative memory.

## Core Design

- **Compact Shared State (`G`):** Replaces large, isolated variables with a shared latent matrix tensor (e.g., `64 x 16`) sized to remain resident in L1 cache.
- **Precision-for-Compression Trade-off:** The dimensions of `G` scale directly with required representational precision, making capacity versus speed an explicit architectural parameter.
- **Gated Dynamic Updates:** Applies gated state updates across structured or sparse inputs so independent parallel variable updates remain stable without corrupting shared state.

## Status

Early-stage prototype focused on numerical stability, error-loss convergence, and training feasibility diagnostics in Python.

## Quick Start

```bash
pip install -r requirements.txt
python main.py