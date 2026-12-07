# AGENTS.md

## Context

Starter repo for Stanford CS336 Assignment 1 (Basics): implementing a byte-level BPE tokenizer, modern Transformer language model, optimizer / training utilities, and training loop from scratch in PyTorch. The full spec is in [cs336_assignment1_basics.pdf](cs336_assignment1_basics.pdf).

I am working through this assignment independently as part of my self-directed research bootcamp, picking and choosing which parts to build deeply vs. accelerate or skip. Course grading, submission (`make_submission.sh`), and leaderboard requirements do not apply, though I still use the unit tests to verify correctness.

## Setup

```bash
uv sync
uv run pytest
```

- Python `>=3.12,<3.14` managed by `uv` (`torch~=2.11.0`, `einops`, `einx`, `jaxtyping`, `pytest`, `ruff`, `ty`).
- Optional datasets (TinyStories and OpenWebText subsample) are documented in [README.md](README.md) under `Download data` and go in `data/`.

## Layout

- `cs336_basics/`: implementation package (starter includes `pretokenization_example.py`).
- `tests/adapters.py`: adapter functions connecting `cs336_basics/` implementations to the test suite.
- `tests/test_*.py`: deterministic local unit tests by component:
  - `tests/test_model.py`: Linear, Embedding, RMSNorm, SiLU, SwiGLU, RoPE, SDPA, MHA (with / without RoPE), TransformerBlock, TransformerLM
  - `tests/test_nn_utils.py`: Softmax, Cross-Entropy, Gradient Clipping
  - `tests/test_optimizer.py`: AdamW, Cosine LR schedule
  - `tests/test_data.py`: `get_batch`
  - `tests/test_serialization.py`: Checkpointing (`save_checkpoint`, `load_checkpoint`)
  - `tests/test_tokenizer.py` & `tests/test_train_bpe.py`: Byte-level BPE tokenizer & trainer
- `cs336_assignment1_basics.pdf`: assignment handout (v26.0.3).

## Repo Conventions

- Leave `tests/test_*.py`, `tests/_snapshots/`, and `tests/fixtures/` unchanged; only fill in `tests/adapters.py` to hook up your implementations.
- All unit tests are 100% local, offline, and free: run targeted suites with `uv run pytest tests/test_model.py -k rmsnorm`, and check style / types with `uv run ruff check` and `uv run ty check`.
