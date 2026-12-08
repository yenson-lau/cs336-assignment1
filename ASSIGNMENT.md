# Stanford CS336 Assignment 1 -- Scoped Edition

Self-directed rewrite of [cs336_assignment1_basics.pdf](cs336_assignment1_basics.pdf) (v26.0.3) tailored for maximizing **learning / exhaustion**. Course grading, submission scripts, and leaderboard requirements are omitted; deterministic local `pytest` suites remain the ground-truth verifier.

## Goal & Triage

**Goal:** Build low-anxiety, bottom-up fluency implementing modern Transformer LM primitives, tensor shapes, numerical stability, and optimization mechanics from scratch in PyTorch -- with fast, local, zero-cloud feedback.

- **Build deeply (Milestones 1 - 4 + minimal loop / decoding in 5):** Modern Transformer architecture (`Linear`, `Embedding`, `RMSNorm`, `SiLU`, `SwiGLU`, `RoPE`, `SDPA`, causal `MHA`, pre-norm `TransformerBlock`, `TransformerLM`), numerically stable `softmax` / `cross_entropy`, global L2 `gradient_clipping`, decoupled `AdamW`, cosine LR schedule, and a minimal local train + decode sanity check.
- **Accelerate / unblock (Milestone 5 plumbing):** `get_batch`, `save_checkpoint` / `load_checkpoint`, and `tests/adapters.py` wiring.
- **Optional / deferred (Milestone 6):** Byte-level BPE `Tokenizer` (`encode` / `decode` / streaming `encode_iterable`).
- **Explicitly skipped:** BPE trainer speed optimization (`tests/test_train_bpe.py`, 10GB OpenWebText profiling), full GPU pretraining sweeps, written ablation essays, and the 45-minute B200 leaderboard.

## Conventions & Setup

- Put implementations in `cs336_basics/` (module layout is up to you, e.g. `nn.py`, `model.py`, `optim.py`, `data.py`).
- Wire each component into `tests/adapters.py`. Leave `tests/test_*.py`, `tests/_snapshots/`, and `tests/fixtures/` untouched.
- **No built-in shortcuts** for the modules you are building (`nn.Linear`, `F.linear`, `nn.Embedding`, `F.embedding`, `F.scaled_dot_product_attention`, `F.softmax`, `F.cross_entropy`, `torch.optim.AdamW`, `nn.utils.clip_grad_norm_`). `torch.sigmoid` is explicitly allowed for `SiLU`.
- **Naming tip:** Naming weights `weight` (in `Linear`, `Embedding`, `RMSNorm`) and submodules `w1`, `w2`, `w3`, `ln1`, `ln2`, `attn` (`q_proj`, `k_proj`, `v_proj`, `output_proj`), `ffn`, `token_embeddings`, `layers`, `ln_final`, `lm_head` matches the reference `state_dict` keys used in `tests/adapters.py`.
- Verify style / types anytime with `uv run ruff check` and `uv run ty check`.

---

## Milestone 1 -- Basic Layers

*Handout ref: PDF Sections 3.2.1 - 3.4.2 (pp. 17 - 22).*

### 1.1 `Linear`
- **Interface:** `Linear(in_features: int, out_features: int, device=None, dtype=None)` subclassing `nn.Module`.
- **Math:** $y = x W^\top$ over arbitrary leading batch dimensions `(... d_in) -> (... d_out)`. **No bias term.**
- **Weight:** `self.weight = nn.Parameter(...)` with shape `(out_features, in_features)` (row-major $W$, not $W^\top$).
- **Init:** `torch.nn.init.trunc_normal_` with $\mu = 0$, $\sigma = \sqrt{2 / (d_{\text{in}} + d_{\text{out}})}$, truncated to $[-3\sigma, 3\sigma]$.
- **Adapter:** `run_linear` in `tests/adapters.py`.

### 1.2 `Embedding`
- **Interface:** `Embedding(num_embeddings: int, embedding_dim: int, device=None, dtype=None)` subclassing `nn.Module`.
- **Math:** Index directly into `self.weight` (`shape = (num_embeddings, embedding_dim)`) using integer `token_ids` of shape `(...) -> (... embedding_dim)`.
- **Init:** `torch.nn.init.trunc_normal_` with $\mu = 0$, $\sigma = 1$, truncated to $[-3, 3]$.
- **Adapter:** `run_embedding`.

### 1.3 `RMSNorm`
- **Interface:** `RMSNorm(d_model: int, eps: float = 1e-5, device=None, dtype=None)` subclassing `nn.Module`.
- **Weight:** Learnable gain `self.weight` of shape `(d_model,)`, initialized to ones.
- **Math:** Over the final dimension `d_model` (preserving arbitrary leading dims):
  $$\text{RMSNorm}(a) = \frac{a}{\sqrt{\frac{1}{d_{\text{model}}} \sum_{i=1}^{d_{\text{model}}} a_i^2 + \varepsilon}} \odot g$$
- **Numerical invariant:** Upcast input `x` to `torch.float32` before squaring / normalizing, then cast the result back to `x.dtype`.
- **Adapter:** `run_rmsnorm`.

### 1.4 `silu`
- **Math:** $\text{SiLU}(x) = x \cdot \sigma(x)$ using `torch.sigmoid(x)`.
- **Adapter:** `run_silu`.

### 1.5 `SwiGLU`
- **Interface:** `SwiGLU(d_model: int, d_ff: int | None = None, device=None, dtype=None)` subclassing `nn.Module`.
- **Math:** Using your `Linear` module (`w1`, `w3`: `d_model -> d_ff`; `w2`: `d_ff -> d_model`):
  $$\text{SwiGLU}(x) = W_2 \bigl(\text{SiLU}(W_1 x) \odot W_3 x\bigr)$$
- **Inner dim convention:** Accept explicit `d_ff` (passed by tests). If `d_ff is None`, default to $\frac{8}{3} d_{\text{model}}$ rounded to a multiple of 64.
- **Adapter:** `run_swiglu`.

**Verify Milestone 1:**
```bash
uv run pytest tests/test_model.py -k "linear or embedding or rmsnorm or silu or swiglu"
```

---

## Milestone 2 -- Attention & RoPE

*Handout ref: PDF Sections 3.4.3 - 3.4.5 (pp. 22 - 26). Optional concept refresh: CS336 Lecture 3 (Architectures & Hyperparameters).*

### 2.1 `softmax`
- **Interface:** `softmax(x: Tensor, dim: int) -> Tensor`.
- **Numerical invariant:** Subtract `x.amax(dim=dim, keepdim=True)` before `exp` to prevent overflow (`inf / inf = NaN`).
- **Adapter:** `run_softmax`.

### 2.2 `scaled_dot_product_attention`
- **Interface:** `scaled_dot_product_attention(Q, K, V, mask=None)` supporting arbitrary leading batch / head dims:
  - `Q`: `(..., queries, d_k)`, `K`: `(..., keys, d_k)`, `V`: `(..., keys, d_v)` -> output `(..., queries, d_v)`.
  - `mask`: optional boolean tensor `(..., queries, keys)` where **`True` = attend** and **`False` = mask out** (set pre-softmax score to `-inf` where `mask` is `False`).
- **Math:**
  $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$
- **Adapter:** `run_scaled_dot_product_attention`.

### 2.3 `RotaryPositionalEmbedding` (RoPE)
- **Interface:**
  - `__init__(self, theta: float, d_k: int, max_seq_len: int, device=None)`
  - `forward(self, x: Tensor, token_positions: Tensor) -> Tensor` where `x` has shape `(..., seq_len, d_k)` and `token_positions` has shape `(..., seq_len)`.
- **Math:** Rotate adjacent element pairs $(x_{2k}, x_{2k+1})$ for $k \in \{0, \dots, d_k/2 - 1\}$ at position $i$ by angle $\theta_{i, k} = i \cdot \Theta^{-2k / d_k}$:
  $$\begin{pmatrix} x'_{2k} \\ x'_{2k+1} \end{pmatrix} = \begin{pmatrix} \cos \theta_{i,k} & -\sin \theta_{i,k} \\ \sin \theta_{i,k} & \cos \theta_{i,k} \end{pmatrix} \begin{pmatrix} x_{2k} \\ x_{2k+1} \end{pmatrix}$$
- **Implementation notes:** No learnable parameters. Precompute `cos` / `sin` tables of shape `(max_seq_len, d_k // 2)` (or `(max_seq_len, d_k)`) and store with `self.register_buffer(..., persistent=False)`. Slice using `token_positions`.
- **Adapter:** `run_rope`.

### 2.4 Causal `MultiHeadSelfAttention` (with and without RoPE)
- **Interface:** `MultiHeadSelfAttention(d_model: int, num_heads: int, rope: RotaryPositionalEmbedding | None = None, device=None, dtype=None)` with `d_k = d_v = d_model // num_heads`.
- **Projections:** Four `Linear` projections (`q_proj`, `k_proj`, `v_proj`, `output_proj`), each `(d_model, d_model)`. Compute Q, K, V across all heads in batched matmuls (do not loop over heads).
- **Head layout invariant:** Weight rows are grouped by head (`(num_heads, d_k)` flattened to `d_model`), so reshape projected tensors from `(..., seq_len, num_heads * d_k)` -> `(..., num_heads, seq_len, d_k)`.
- **RoPE:** When enabled, apply RoPE to `Q` and `K` (not `V`) per head, treating the head dimension as a batch dimension. If `token_positions` is `None`, default to `torch.arange(seq_len, device=x.device)`.
- **Causal mask:** Token $i$ attends only to $j \le i$ (lower-triangular `True` mask of shape `(seq_len, seq_len)`).
- **Adapters:** `run_multihead_self_attention` and `run_multihead_self_attention_with_rope`.

**Verify Milestone 2:**
```bash
uv run pytest tests/test_nn_utils.py -k softmax && uv run pytest tests/test_model.py -k "attention or rope"
```

---

## Milestone 3 -- Full Transformer LM

*Handout ref: PDF Sections 3.1, 3.4, 3.5 (pp. 14 - 16, 26 - 27).*

### 3.1 `TransformerBlock` (Pre-Norm)
- **Interface:** `TransformerBlock(d_model: int, num_heads: int, d_ff: int, rope: RotaryPositionalEmbedding | None = None, ...)` (or construct RoPE from `max_seq_len`, `theta`).
- **Forward:**
  1. $y = x + \text{MHA}(\text{RMSNorm}_1(x))$
  2. $z = y + \text{SwiGLU}(\text{RMSNorm}_2(y))$
- **Expected `state_dict` keys:** `ln1.weight`, `attn.{q_proj,k_proj,v_proj,output_proj}.weight`, `ln2.weight`, `ffn.{w1,w2,w3}.weight`.
- **Adapter:** `run_transformer_block`.

### 3.2 `TransformerLM`
- **Interface:** `TransformerLM(vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float, ...)`.
- **Forward:**
  `token_embeddings(in_indices)` -> `num_layers` x `TransformerBlock` -> `ln_final` (`RMSNorm`) -> `lm_head` (`Linear(d_model, vocab_size)`). Returns raw unnormalized logits `(batch, seq_len, vocab_size)`.
- **Notes:** Weights of `token_embeddings` and `lm_head` are **not** tied. Must handle sequences shorter than `context_length` (verified by `test_transformer_lm_truncated_input`). A single shared `RoPE` module can be reused across all layers.
- **Expected `state_dict` keys:** `token_embeddings.weight`, `layers.{i}.*`, `ln_final.weight`, `lm_head.weight`.
- **Adapter:** `run_transformer_lm`.

**Verify Milestone 3:**
```bash
uv run pytest tests/test_model.py
```

---

## Milestone 4 -- Loss & Optimization

*Handout ref: PDF Sections 4.1 - 4.5 (pp. 28 - 34).*

### 4.1 `cross_entropy`
- **Interface:** `cross_entropy(inputs: Tensor, targets: Tensor) -> Tensor` where `inputs` has shape `(..., vocab_size)` and `targets` has shape `(...)`.
- **Math:** Average negative log-likelihood across all batch / leading elements:
  $$\ell_i = -\log \text{softmax}(o_i)[y_i] = -o_i[y_i] + \max_a o_i[a] + \log \sum_a \exp\bigl(o_i[a] - \max_b o_i[b]\bigr)$$
- **Numerical invariant:** Subtract max logit before `exp` and cancel `log` / `exp` on the target logit directly (do not compute `log(softmax(o))`).
- **Adapter:** `run_cross_entropy`.

### 4.2 `gradient_clipping`
- **Interface:** `gradient_clipping(parameters: Iterable[nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> None`.
- **Math:** Compute the **global** $\ell_2$ norm $\|g\|_2 = \sqrt{\sum_{p \in \text{params}, p.\text{grad} \neq \text{None}} \|p.\text{grad}\|_2^2}$. If $\|g\|_2 > M$, scale every `p.grad` **in-place** by $\frac{M}{\|g\|_2 + \varepsilon}$.
- **Adapter:** `run_gradient_clipping`.

### 4.3 `AdamW`
- **Interface:** Subclass `torch.optim.Optimizer` with signature:
  `__init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)`
- **Algorithm (per parameter $\theta$ with non-`None` grad $g$, step $t$ starting at 1):**
  1. $\alpha_t \leftarrow \alpha \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}$
  2. $\theta \leftarrow \theta - \alpha \lambda \theta$ *(decoupled weight decay using raw $\alpha$)*
  3. $m \leftarrow \beta_1 m + (1 - \beta_1) g$
  4. $v \leftarrow \beta_2 v + (1 - \beta_2) g^2$
  5. $\theta \leftarrow \theta - \alpha_t \frac{m}{\sqrt{v} + \varepsilon}$
- **Implementation notes:** Store `t`, `m`, `v` in `self.state[p]`; wrap parameter updates in `@torch.no_grad()` (or `with torch.no_grad():`) and mutate `p` in-place.
- **Adapter:** `get_adamw_cls`.

### 4.4 `get_lr_cosine_schedule`
- **Interface:** `get_lr_cosine_schedule(it: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int, cosine_cycle_iters: int) -> float`.
- **Formula:**
  - If $t < T_w$: $\alpha_t = \frac{t}{T_w} \alpha_{\max}$
  - If $T_w \le t \le T_c$: $\alpha_t = \alpha_{\min} + \frac{1}{2}\left(1 + \cos\!\left(\frac{t - T_w}{T_c - T_w} \pi\right)\right)(\alpha_{\max} - \alpha_{\min})$
  - If $t > T_c$: $\alpha_t = \alpha_{\min}$
- **Adapter:** `run_get_lr_cosine_schedule`.

**Verify Milestone 4:**
```bash
uv run pytest tests/test_nn_utils.py tests/test_optimizer.py
```

---

## Milestone 5 -- Minimal End-to-End Loop (Clean Off-Ramp)

*Handout ref: PDF Sections 5 - 6 (pp. 34 - 38).*

### 5.1 Data Loader & Checkpointing *(Accelerate / Unblock)*
- **`get_batch(dataset: np.ndarray, batch_size: int, context_length: int, device: str)`:** Sample `batch_size` random start indices $i \in [0, n - m - 1]$, return `(x, y)` as `torch.long` tensors of shape `(batch_size, context_length)` on `device`, where `y[b] = dataset[i+1 : i+m+1]`. Adapter: `run_get_batch`.
- **`save_checkpoint(model, optimizer, iteration, out)` / `load_checkpoint(src, model, optimizer) -> int`:** Serialize / restore `model.state_dict()`, `optimizer.state_dict()`, and `iteration` via `torch.save` / `torch.load`. Adapters: `run_save_checkpoint`, `run_load_checkpoint`.

**Verify plumbing:**
```bash
uv run pytest tests/test_data.py tests/test_serialization.py
```

### 5.2 Minimal Local Training Sanity Run + Decoding *(Build Deeply)*
- **Training loop:** A small local script (CPU or Apple Silicon `mps`) running your `TransformerLM` + `cross_entropy` + `gradient_clipping` + `AdamW` + `get_lr_cosine_schedule` + `get_batch` on a tiny token stream (either a small slice of TinyStories or a toy corpus via `tiktoken`) to verify end-to-end forward, backward, grad clipping, checkpoint roundtrip, and smooth loss descent.
- **Decoding (`generate`):** Autoregressively sample from `TransformerLM` logits at the last position until `<|endoftext|>` or `max_new_tokens`, supporting:
  - **Temperature scaling:** `softmax(logits / temperature)`
  - **Top-p (nucleus) sampling:** sort probabilities descending, keep the smallest prefix with cumulative probability $\ge p$, renormalize, and sample.

> This is the planned **clean off-ramp** for Assignment 1. Everything below is optional.

---

## Milestone 6 (Optional) -- Byte-Level BPE Tokenizer

*Handout ref: PDF Section 2.6 (pp. 10 - 12). Only tackle if you want hands-on byte-level tokenization practice after the PyTorch core is done.*

- **Interface:** `Tokenizer` class with:
  - `__init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None)` (append any missing special tokens to `vocab`).
  - `from_files(cls, vocab_filepath, merges_filepath, special_tokens=None)`
  - `encode(self, text: str) -> list[int]` -- split on special tokens first (longest match first for overlapping tokens), GPT-2 regex pretokenize each chunk, apply merges in creation order.
  - `encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]` -- lazy generator for memory-bounded streaming over large files.
  - `decode(self, ids: list[int]) -> str` -- concatenate token bytes and decode UTF-8 with `errors="replace"`.
- **Adapter:** `get_tokenizer`.

**Verify Milestone 6:**
```bash
uv run pytest tests/test_tokenizer.py
```

---

## Explicitly Skipped

- **`train_bpe` speed optimization (`tests/test_train_bpe.py`, OpenWebText 10GB):** Heavy Python / heap / multiprocessing micro-optimization grind with low RE / RS leverage.
- **Full GPU pretraining sweeps, written ablation essays (Section 7), and the 45-minute B200 leaderboard:** Save compute budget and energy for downstream RL / agent training (`cmu-agents/assignment-3`) and scoped `projects/`.
