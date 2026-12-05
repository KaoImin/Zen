# Building an LLM system from scratch

Version v2.0, prepared December 5, 2026. The plan runs for 26 weeks, from December 7, 2026 to June 6, 2027.

- Track A covers model and algorithm research.
- Track B covers GPU and inference systems engineering.
- Both tracks use Arch Linux on WSL2 on a Windows machine with one NVIDIA GeForce RTX 4090 (24 GB of VRAM).
- The reference project is [Lyra-326M](https://github.com/luka0x12/Lyra).

## Contents

1. [Goals and Scope](#1-goals-and-scope)
2. [Track Overview and Course Coverage](#2-track-overview-and-course-coverage)
3. [Schedule, Time Commitment, and Risk Management](#3-schedule-time-commitment-and-risk-management)
4. [Setting Up WSL Arch and the RTX 4090](#4-setting-up-wsl-arch-and-the-rtx-4090)
5. [Repository and Shared Infrastructure](#5-repository-and-shared-infrastructure)
6. [The 26-Week Plan](#6-the-26-week-plan)
7. [Milestones and Acceptance Criteria](#7-milestones-and-acceptance-criteria)
8. [Experiment Matrix, Test Standards, and Performance Evaluation](#8-experiment-matrix-test-standards-and-performance-evaluation)
9. [Single-GPU Resource Budget](#9-single-gpu-resource-budget)
10. [Reading Lyra and Mapping the Gaps](#10-reading-lyra-and-mapping-the-gaps)
11. [Readings and References](#11-readings-and-references)
12. [Weekly Reviews, Final Deliverables, and Next Steps](#12-weekly-reviews-final-deliverables-and-next-steps)

## 1. Goals and Scope

### 1.1 What Both Tracks Deliver in Six Months

Build, test, and benchmark an LLM system whose components you can explain from first principles. Keep enough evidence for someone else to reproduce the results.

- Track A starts with a tokenizer trained on raw text and a decoder-only Transformer that you pretrain yourself. Run small-scale scaling-law experiments and compare supervised fine-tuning (SFT), direct preference optimization (DPO), and reinforcement learning with verifiable rewards (RLVR) on the same base model. Then build an agent harness that manages state, calls tools, verifies results, and evaluates its own outputs.
- In Track B, start with standard attention in Triton, then tile it in the style of FlashAttention using online softmax. Split prefill from decode and add a contiguous KV cache before paging it. A basic scheduler and continuous batching let the serving API stream responses for several requests.
Share the tokenizer, model API, checkpoint format, data versions, evaluation harness, logs, and performance metrics across both tracks. Link each experiment to its Git commit and configuration. At the end, present a live demo and write an English-language research report with plots, ablations, failure records, and scripts to reproduce the results.

The six-month target is a teaching and research prototype with verifiable results for each component. A production engine on the scale of vLLM, research-grade large-model capabilities, and a mature long-horizon agent are outside that scope. Reserve another 3–6 months for optimization, stability, and compatibility work.

### 1.2 Scope Decisions

1. Check correctness before timing an optimization. Compare each kernel's output with a PyTorch reference, and evaluate training changes with a fixed validation set and experiment configuration.
2. Train the main model from scratch at around 100M parameters. If it falls short on a DPO, RLVR, or agent task, use a separate public small base model to check whether the method works. Attribute each result to the model that produced it and track each model's tokenizer and weight format separately.
3. Use Lyra as a reference. Its learned absolute positional embeddings and multi-head attention (MHA) differ from the `rope_gqa` architecture, and it lacks an efficient KV cache. Keep `lyra_compatible` separate and load Lyra weights only into a compatible architecture.
4. Cover the full model curriculum, from tokenization and Transformers through pretraining, scaling laws, SFT, DPO, RLVR, and agents. Spend most of the systems time on Triton and FlashAttention, KV caching, scheduling, and benchmarks.
5. In model training, optimize the parameters. In engine development, implement and test the runtime, then profile and optimize it.

### 1.3 Acceptance Criteria and Evidence

| Deliverable | Minimum Acceptance Criterion | Evidence |
|---|---|---|
| Tokenizer | Train a BPE tokenizer, verify encode/decode round trips, and preserve special tokens | Unit tests, vocabulary, and compression-ratio report |
| Transformer | Verify causal behavior and gradients, and overfit a small sample | Correctness tests and loss curves |
| Pretraining | Complete a controlled pretraining run for an approximately 100M-parameter model from random initialization | Model weights, training logs, and validation set |
| Scaling laws | Collect controlled observations for at least 3 model sizes × 2 training budgets | Data tables, fitted curves, errors, and limitations |
| SFT | Implement assistant-only masking correctly and compare results with the base model | Training script, response samples, and evaluation |
| DPO | Implement the loss and train a model, then evaluate preference metrics against a reference policy | Loss unit tests and evaluation on chosen/rejected response pairs |
| RLVR | Implement verifiable rewards, rollouts, and policy updates, and check for reward hacking | Verifier, rollout traces, and accuracy comparisons |
| Agent harness | Enforce a tool allowlist and handle state, execution tracing, termination, and failures | Task pass rate and trace logs |
| Triton | Implement several basic kernels and a tiled attention forward pass | Unit tests and VRAM and latency benchmarks |
| KV cache and paged attention | Match cached and uncached outputs and allocate and reclaim blocks correctly | Logit comparisons and memory logs |
| Scheduler and serving | Admit and retire multiple requests, stream outputs, and handle cancellation and errors | Concurrency tests and TTFT/TPOT report |
| Final report | Document the question, hypothesis, methods, experiments, results, and limitations | Technical report and reproduction guide |

## 2. Track Overview and Course Coverage

### 2.1 How the Tracks Converge in One Repository

```mermaid
flowchart TD
  R[Raw Text / Raw Dump] --> TK[Tokenizer + Data Versioning]
  TK --> M[Model Architecture]
  M --> PT[Pretraining]
  PT --> SC[Scaling Law Experiments]
  PT --> SFT[SFT]
  SFT --> DPO[DPO]
  SFT --> RLVR[RLVR]
  DPO --> E[Evaluation Harness]
  RLVR --> E
  E --> AG[Agent Harness / Self-Judge]
  M --> CK[Shared Checkpoint & Model API]
  PT --> CK
  SFT --> CK
  CK --> INF[Inference Runtime]
  INF --> PF[Prefill & Decode]
  PF --> KV[KV Cache]
  KV --> PAGED[Paged KV / Block Table]
  PAGED --> SCHED[Scheduler / Continuous Batching]
  SCHED --> SERVE[Serving API]
  KERNEL[Triton / CUDA Kernel Lab] --> INF
  KERNEL --> PF
  E --> REPORT[Experiments / Research Report]
  SERVE --> REPORT
  AG --> REPORT
```

### 2.2 Mapping the Plan to the Course Requirements

| Course Requirement | Track A | Track B | Schedule | Approach |
|---|---|---|---|---|
| Build a tokenizer and Transformer from scratch and train an approximately 0.1B-parameter model | Lead | Support GPU benchmarking | W1–W12 | Implement and train the model from scratch |
| Write a Triton attention kernel and measure training and inference gains | Integrate with training and validate correctness | Lead | W3–W14 | Implement the forward pass and optionally the backward pass. Measure training gains once the backward pass is implemented. |
| Process a raw data dump, clean the data, and fit and extrapolate a scaling law | Lead | Supply compute and throughput measurements | W5–W12 | Fit over a limited range and report extrapolation uncertainty |
| Compare SFT, DPO, and RLVR on the same base model | Lead | Support efficient generation and sampling for rewards | W13–W19 | Fix data splits and evaluations, then document controlled comparisons |
| Build a verifiable environment, harness, long-horizon agent, and self-judge | Lead | Support serving and scheduling | W20–W24 | Use small tasks that require multiple steps. Evaluate the agent's ability to manage a sequence of actions separately from context length. |
| Work in a team of 2–3, write a NeurIPS-style report, and demo in W16 | Simulate distinct roles as a solo developer | Supply systems measurements | W16 prototype, W26 final demo | Use a paper format for the solo project. A solo project can only partially reproduce the team requirement. |
| Assignments 40%, project 60% | Run weekly experiments | Integrate the system end to end | Throughout | Keep weekly records and assess the integrated system |

The course screenshot specifies the NeurIPS format, W16 demo, team size, and grading weights. Use those requirements to guide independent study and treat NeurIPS as a report format.

Use the RTX 4090 for forward-kernel benchmarks, inference measurements, and single-GPU training baselines. Time training with a custom kernel after its backward pass is implemented and integrated. Multi-GPU training and inference benchmarks, including NCCL tests, require additional hardware. Name the hardware used for each measurement.

### 2.3 What to Learn from Lyra

Read `model.py`, `data.py`, `train.py`, `sft_data.py`, `instruct.py`, `chat.py`, and `docs/architecture.md` for Lyra's tokenizer and decoder-only Transformer, streaming data processing, pretraining, SFT, terminal generation, and training optimizations.

The study project adds Triton attention, controlled scaling-law experiments, DPO and RLVR, an agent harness with tools, and systems benchmarks for KV caching, PagedAttention, continuous batching, and serving. Use `chat.py` as the first Track B baseline. It recomputes the full context during generation and lacks a production-grade KV cache.

## 3. Schedule, Time Commitment, and Risk Management

### 3.1 Calendar and Weekly Cadence

The 26 weeks run from Monday, December 7, 2026 through Sunday, June 6, 2027. Budget 12–16 hours per week, or about 312–416 hours total. A typical week has four weekday sessions of 1.5–2 hours each and 5–8 hours over the weekend. Set aside at least an hour for review. Long GPU runs can continue unattended once logging, monitoring, cooling, and checkpoint recovery are in place.

Spend 60% of your time on Track A and 40% on Track B in W1–W12. Split time evenly in W13–W19, then spend 45% on Track A and 55% on Track B in W20–W26. Each week, study the method, implement it, run it against a baseline, and write up the result.

### 3.2 Execution Priorities

| Priority | Work | Trade-off |
|---|---|---|
| P0 | Correctness, reproducible experiments, complete Track A coverage, KV caching, basic Triton kernels, and a serving demo | Required |
| P1 | FlashAttention forward pass, paged KV cache, continuous batching, and core ablations | Protect these after P0 |
| P2 | Advanced CUDA C++, FlashAttention backward pass, INT4 kernels, and CUDA Graphs | Choose one for deeper work if time is limited |
| P3 | Speculative decoding, prefix caching, online RL for agents, and production-grade observability | Optional exploration within the six months |

### 3.3 Two-Model Strategy

Use Model T to work through the math and implementation yourself. Train at 10M, then 30M, then around 100M parameters, and count the actual parameters in code. Start with a 256- or 512-token context and aim for 1,024 tokens in the formal experiments. Use fixed, high-quality data for pretraining and post-training.

If Model T shows little behavioral difference on DPO, RLVR, or agent tasks, try Model V, an optional pretrained model of around 0.5B parameters that fits in 24 GB of VRAM. Run LoRA or another small experiment that fits the model version, memory budget, and license. Record where Model V came from and keep its tokenizer and checkpoints separate if they are incompatible with Model T. Complete the full post-training experiments on Model T.

### 3.4 Recovery Plans for Missed Milestones

- **W4.** If the small model still fails to overfit, pause performance work and debug masking, target shifting, loss, and gradients.
- **W8.** If training runs out of GPU memory, shorten the context and shrink the microbatch, then enable activation checkpointing. Reduce the parameter count only if those steps are insufficient.
- **W12.** If the 100M-parameter checkpoint is still unstable, freeze the best available checkpoint and proceed with SFT, DPO, and RLVR. Revisit the pretraining budget later.
- **W18.** If RLVR fails to converge, record the negative result. Move to deterministic arithmetic tasks and a public small-base-model comparison to validate the training pipeline and reward logic.
- **W21.** If the paged KV cache is unstable, keep the runtime with a working contiguous KV cache and demonstrate PagedAttention as an isolated component.
- **Any slip over two weeks.** Defer P2 and P3 work and keep all P0 requirements.

## 4. Setting Up WSL Arch and the RTX 4090

### 4.1 GPU Drivers in WSL

Manage the NVIDIA driver on the Windows host. In Arch on WSL, keep the driver supplied by Windows and skip Linux driver packages such as `nvidia-open` and `cuda-drivers`. Before installing CUDA C++ tools, review the Arch package transaction for anything that would add or overwrite WSL driver components. [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/)

Run the following in Windows PowerShell.

```powershell
wsl --update
wsl -l -v
wsl --shutdown
```

In WSL Arch, prepare the project environment.

```bash
uname -a
/usr/lib/wsl/lib/nvidia-smi  # Run nvidia-smi directly if it is on PATH.
sudo pacman -Syu
sudo pacman -S --needed base-devel git cmake ninja python python-pip
mkdir -p ~/work/llm-from-zero
cd ~/work/llm-from-zero
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
```

Install PyTorch with the current Linux/CUDA command that matches your Windows driver. The `torch` package supplies the CUDA runtime, and Windows supplies the driver. Install the CUDA Toolkit and NVCC when you start writing `.cu` extensions. Once PyTorch works, install the project dependencies. [Official PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
python -m pip install numpy sentencepiece datasets safetensors tqdm pytest \
  matplotlib pandas pyyaml psutil fastapi uvicorn httpx
python -m pip install triton
```

If the `triton` wheel or its dependencies do not support your Python version, try a separate virtual environment with a supported version before changing the system Python. Once the environment works, pin the versions in `requirements-lock.txt` or `uv.lock` and use them throughout the experiments.

### 4.2 GPU Smoke-Test Script

```python
import torch

assert torch.cuda.is_available(), "CUDA unavailable inside WSL"
print("torch", torch.__version__, "cuda runtime", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0))
print("compute capability", torch.cuda.get_device_capability(0))
print("bf16", torch.cuda.is_bf16_supported())
a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
b = a @ a
print("result", b.shape, b.dtype)
```

The RTX 4090 has compute capability 8.9 (`sm_89`). Use an Ada-compatible compilation target when building with `nvcc`. WSL exposes only some GPU profiling features. Mark any metric you cannot collect as unavailable. Use zero only when you measure it.

### 4.3 System Setup and Engineering Practices

- Keep data and source code on the WSL ext4 filesystem under `~/work/...`. Avoid using `/mnt/c/...` for paths with frequent training I/O.
- Save checkpoints using atomic renames. Keep both `last` and `best` checkpoints.
- Record `nvidia-smi` and `torch.cuda.max_memory_allocated()` regularly. Monitor GPU cooling and stability.
- Support for pinned memory, GPU performance counters, and development tools in WSL depends on software versions. Validate each feature on a small job before scaling up.
- Use Git, `pytest`, configuration files, fixed random seeds, experiment tables, model hashes, and dataset versions.
- Use `tmux` to keep training sessions running. Rely on checkpoint recovery if a training process stops.

### 4.4 First Smoke-Test Checklist

- [ ] `torch.cuda.is_available()` returns True, and the GPU is identified as an RTX 4090.
- [ ] A BF16 matrix multiplication completes, and GPU memory usage changes as expected.
- [ ] The Triton `vector_add` example runs.
- [ ] Baseline throughput and numerical error are recorded for FP32, TF32, and BF16.
- [ ] Training resumes after a process interruption without recomputing completed steps.

## 5. Repository and Shared Infrastructure

### 5.1 Suggested Monorepo Layout

```text
llm-from-zero/
├── README.md
├── pyproject.toml
├── configs/
│   ├── tiny_10m.yaml
│   ├── small_30m.yaml
│   ├── base_100m.yaml
│   ├── engine.yaml
│   └── experiment_schema.yaml
├── src/llmlab/
│   ├── common/         # config / logging / seed / serialization / metrics
│   ├── tokenizer/      # char / BPE / SentencePiece compatibility
│   ├── data/           # raw cleaning / dedup / splitting / token pack
│   ├── model/          # embedding / norm / attention / RoPE / GQA / blocks
│   ├── train/          # optimizer / pretrain / checkpoint / schedule
│   ├── posttrain/      # SFT / DPO / RLVR / rewards
│   ├── eval/           # frozen tasks / generative metrics / verifier
│   ├── agent/          # environment / tool schemas / traces / judge
│   ├── kernels/        # Triton (+ optional CUDA) reference and optimized
│   ├── engine/         # model_runner / KV / paged KV / scheduler
│   └── serving/        # REST / streaming / cancel / request IDs
├── scripts/            # runnable commands, no business logic
├── tests/              # unit / numerical / regression / integration
├── benchmarks/         # GPU / attention / prefill / decode / serving
├── experiments/        # configs, reports, figures; small metadata committed
├── docs/               # notes / architectures / failure ledger / paper
├── models/             # untracked checkpoints and tokenizer assets
└── datasets/           # untracked originals, processed shards
```

### 5.2 Shared Interfaces to Define Early

- `Tokenizer.encode(text)->list[int]` and `decode(ids)->str`, with fixed special token IDs.
- `Model.forward(input_ids, positions, attention_mask, cache=None)->logits` can return logits for every token during training. During inference, make the last token's logits explicit. Pass the cache as an input to keep it out of global state.
- `Checkpoint` includes `model_state`, `model_config`, `tokenizer_hash`, `step`, `optimizer_state` (training only), `rng_state`, `dataset_version`, and `git_commit`. Publish model weights without optimizer state.
- `EvalCase` includes `prompt`, `reference/validator`, `task_id`, `seed`, and `max_new_tokens`. Keep training, validation, and final test data separate.
- `RuntimeRequest` includes `request_id`, `token_ids`, `sampling_params`, `max_new_tokens`, `stop`, `status`, and `arrival_time`.
- `BenchmarkRecord` includes `git_sha`, `GPU/driver/torch/triton`, `model_hash`, `dtype`, `batch`, `prompt_len`, `output_len`, `time`, `peak_vram`, and `error`.

### 5.3 Separate Model Configurations

- `lyra_compatible` uses learned positional embeddings, MHA, and Lyra's specific QK normalization and tokenizer. Use it to study and reproduce Lyra and to load its weights correctly.
- `rope_gqa` uses RoPE, GQA, and a KV cache interface suited to the new model and inference engine. Reuse normalized data and training code where applicable, and load weights only into architectures they were built for.

### 5.4 Research Practices

1. Link each experiment ID to one configuration, one Git commit, one data version, and one final evaluation file.
2. For training and inference measurements, report warmup, the number of repetitions, synchronization, prompt and output lengths, and percentiles.
3. Compare SFT, DPO, and RLVR using the same self-trained base model, tokenizer, comparable data budgets, and the same evaluation set wherever possible. Report results for public models in a separate table.
4. Fit scaling laws only within the range supported by the experiments. With a narrow spread of model sizes, describe the direction of the observed trend and limit claims about larger models.
5. Record failed experiments in `docs/failure-ledger.md` so the results remain available for analysis.

## 6. The 26-Week Plan

The file paths below are for the study project. Use the layout in Section 5 when creating them. Allow for experiments that run past the 12–16-hour weekly estimate. At the end of each week, fill out `experiments/weekXX/report.md` using the template in Section 12.

### Month 1 (Weeks 1–4). Infrastructure, tokenization, and Transformers

#### Week 1 | 2026-12-07–12-13 | Environment setup and GPU benchmarking

**Track A. Model fundamentals (about 7 hours)**

- Study tensor shapes, embeddings, gradients, probability distributions, cross-entropy, and next-token prediction. Understand how logits, shifting the targets, and training loss relate.
- Implement `softmax` and cross-entropy in NumPy. Write a PyTorch version and compare the outputs and backpropagated gradients.
- Read the README and `docs/architecture.md`. List each module in `model.py` and its data dimensions.

**Track B. GPU systems fundamentals (about 6 hours)**

- Study GPU SMs, warps, thread blocks, global and shared memory, Tensor Cores, peak compute throughput, and GPU memory bandwidth.
- Run a CUDA smoke test in Arch Linux on WSL. Measure GEMM runtime and maximum error for FP32, TF32, FP16, and BF16 at different matrix sizes, with warm-up and synchronization.
- Explain why small batches and matrices can underutilize the GPU.

**Joint check (about 2 hours)**

Set up the repository, pre-commit hooks, tests, and an experiment log template. Record the machine specs and benchmark results, and explain what FLOPS and bytes/s measure.

Deliver `tests/test_math.py`, `benchmarks/gpu_baseline.py`, and `experiments/week01/report.md`.

#### Week 2 | 2026-12-14–12-20 | A minimal tokenizer and GPU memory layout

**Track A (about 7 hours)**

- Compare character, word, and subword tokenizers. Check how each handles vocabulary, BOS/EOS, UNK, byte fallback, and out-of-vocabulary inputs, and whether it preserves text through an encode/decode round trip.
- Implement a character tokenizer and a simplified byte-level BPE tokenizer from scratch. For BPE, count pairs, merge the selected pair, and update the vocabulary. Test both tokenizers on a small corpus of Chinese and English text.
- Compare average tokens per character, handling of unknown characters, and encoding performance across vocabulary sizes. Pin the dataset version.

**Track B (about 6 hours)**

- Study contiguity, strides, `view`, `reshape`, `transpose`, coalesced access, and host-to-device (H2D) transfers from the CPU to the GPU.
- Write a tensor layout benchmark that compares contiguous and noncontiguous inputs at different batch sizes. Try pinned memory on a small scale and document WSL limitations.

**Joint check**

Encode and decode 100 strings to check round trips and verify that special token IDs stay fixed. Report stable statistics from multiple synchronized benchmark runs.

Deliver `src/llmlab/tokenizer/bpe.py`, `tests/test_tokenizer.py`, and `benchmarks/memory_layout.py`.

#### Week 3 | 2026-12-21–12-27 | SentencePiece comparison and first Triton kernel

**Track A (about 7 hours)**

- Compare BPE, Unigram, SentencePiece, and byte fallback. Learn how to choose the vocabulary size and special role markers.
- Train a SentencePiece tokenizer with an 8K or 16K vocabulary. Implement a common tokenizer API and test that role markers stay intact.
- Review the sample corpus, `SPECIAL_TOKENS`, streaming, and `.bin` file writing in `data.py`.

**Track B (about 6 hours)**

- Study Triton program IDs, `tl.arange`, block sizes, masks, loads and stores, the grid, and GPU kernel launch overhead.
- Implement vector addition, elementwise multiplication, and a simple reduction in Triton. Compare them with PyTorch.

**Joint check**

Match the reference tokenizer results and verify that the Triton kernels handle lengths that are not powers of two. Time a range of input sizes. A kernel that runs slowly on small inputs may behave differently on larger ones.

Deliver `tokenizer/tokenizer.model` (keep this experiment artifact out of Git), `kernels/vector_add.py`, tests, and a report.

#### Week 4 | 2026-12-28–2027-01-03 | A Transformer block and Triton softmax/RMSNorm

**Track A (about 8 hours)**

- Study scaled dot-product attention `QK^T / sqrt(d)`, causal masking, multi-head attention, residual connections, pre-norm, RMSNorm, and SwiGLU.
- Implement `Embedding→MHA→SwiGLU→RMSNorm→LM Head` using only basic PyTorch tensor operations. Document each layer’s shape.
- Test that changing future tokens leaves logits at earlier positions unchanged. Spot-check gradients numerically and overfit a few fixed sequences with a small 1M–10M-parameter network.

**Track B (about 6 hours)**

- Study softmax stabilization with `max`, row-wise reductions, data movement, and fusing the reduction and multiplication in RMSNorm.
- Implement `triton_softmax` and `triton_rmsnorm`. Test across lengths, dtypes, and strides, and measure error and speed.

**Joint check**

Run forward and backward passes through the Transformer. The loss should steadily decrease in the tiny overfit test. Check that the kernel outputs match the PyTorch reference within the specified tolerance.

Deliver `model/attention.py`, `model/block.py`, `tests/test_causality.py`, and `kernels/{softmax,rmsnorm}.py`.

**Month 1 milestone**

Before moving on to large-scale pretraining, be able to explain and step through a Transformer layer, and have a basic tokenizer and two correct Triton kernels.

### Month 2 (Weeks 5–8). Data engineering, base model pretraining, and FlashAttention

#### Week 5 | 2027-01-04–01-10 | Model trainer and Triton matrix multiplication

**Track A (about 8 hours)**

- Study autograd and AdamW, including first and second moments and weight decay. Work through warmup, cosine learning rate scheduling, and gradient clipping.
- Build a single-GPU training loop with training and validation, gradient accumulation, a fixed seed, logging, and checkpointing. Start with a model on the order of 10M parameters.
- Confirm that the same seed reproduces the initialization and data batches. Check that the step counter never goes backward after saving and resuming.

**Track B (about 6 hours)**

- Study tiling, registers and on-chip storage, Tensor Cores, matrix layouts, arithmetic intensity, and the roofline model.
- Start with the naive approach to Triton MatMul, build a tiled implementation, and vary the block size and number of warps. Benchmark small and large matrices separately.

**Joint check**

Demonstrate that a training run resumes safely. Report MatMul correctness and performance using fixed shapes and tolerances. Use cuBLAS as a reference point for performance.

Deliver `train/loop.py`, `train/checkpoint.py`, `kernels/matmul.py`, and `experiments/week05/`.

#### Week 6 | 2027-01-11–01-17 | Raw data cleaning and online softmax

**Track A (about 8 hours)**

- Study HTML and web page cleaning, quality filtering, deduplication, language filtering, contamination and leakage, isolation of train/validation/test splits, document boundaries, and EOS.
- Build an auditable processing pipeline using a small set of raw text or a subset of a public raw dump with a license that permits the work. Report filtering and deduplication rates and tokenizer statistics. Store token IDs in a memory-mapped file.
- Use Lyra's public, precleaned datasets as a benchmark. Run your own quality checks on the raw dump before using it in training.

**Track B (about 6 hours)**

- Study why standard attention needs an O(T²) intermediate matrix. Then work through tiling, the `m/l/o` accumulation formulas for online softmax, and their effect on I/O.
- Implement tiled attention and online softmax on the CPU with NumPy. Compare against naive attention and verify that softmax rescaling preserves the mathematical result.

**Joint check**

Sample documents before and after processing. Test odd sequence lengths, very large and very small logits, masks, and single-token attention.

Deliver `data/{clean,dedup,pack,stream}.py` and `kernels/online_softmax_reference.py`.

#### Week 7 | 2027-01-18–01-24 | 30M-model pretraining and fused Triton attention

**Track A (about 8 hours)**

- Study next-token loss and validation perplexity. Work through packing, batch size, and gradient accumulation, and learn when to use BF16 with FP32 master weights.
- Complete a full pretraining run for a model with about 30M parameters on the prepared, fixed corpus subset. Compare GPU memory use and throughput with compilation on and off and with checkpointing on and off.
- Use the same window for each evaluation. Check what the model learned with evidence beyond the training loss curve.

**Track B (about 6 hours)**

- Study the FlashAttention-style forward pass with Q blocks, KV blocks, online softmax, causal masking, and output normalization.
- Implement a minimal fused causal attention forward pass in Triton. Supporting only BF16, a head dimension of 64, and a batch size of 1 is acceptable if you document those limits.

**Joint check**

Provide numerical comparisons, edge-case tests, and benchmarks for at least three sequence lengths. Verify that pretraining logs resume from the checkpoint.

Deliver `models/30m/`, `kernels/flash_attention_forward.py`, and comparison charts and tables.

#### Week 8 | 2027-01-25–01-31 | Start the ~100M training run and profile FlashAttention

**Track A (about 8 hours)**

- Study parameter choices for model scaling, the depth/width tradeoff, activation checkpointing, fused optimizers, compilation, and operator fusion.
- Freeze the configuration for the roughly 100M-parameter model, measuring the actual parameter count with `sum(p.numel())`, and start the main pretraining run. Run a 10M-token smoke test first, then scale up to 100M–500M tokens within the budget.
- Record step time, tok/s, training and validation loss, peak VRAM, and checkpoint size. Save the short-run baseline before starting the long run.

**Track B (about 6 hours)**

- Compare naive attention, PyTorch SDPA, and your Triton attention implementation end to end. Profile different values of T, head dimensions, and batch sizes. Analyze kernel launches, memory reads and writes, and numerical error.
- The custom kernel covers the forward pass. Report inference forward-pass gains until you have implemented the backward pass.

**Joint check**

Complete at least one training run lasting over 1 hour that is reproducible with a fixed seed. Use the attention comparisons to establish correctness and document the conditions under which the kernel applies.

Deliver `configs/base_100m.yaml`, `experiments/week08/training_baseline.csv`, and `flash_attention_bench.csv`.

**Month 2 milestone**

The 30M model you trained loads successfully, and the 100M model is training stably. The FlashAttention-style forward pass is correct and has measured benchmark results against SDPA.

### Month 3 (Weeks 9–12). Scaling laws, main model convergence, and inference V0

#### Week 9 | 2027-02-01–02-07 | Scaling-law experiments and a naive runtime

**Track A (about 8 hours)**

- Study Chinchilla's approach to compute-optimal training. Work out how parameter count relates to token count and when the compute estimate `C≈6ND` applies.
- Design an experiment matrix with 10M, 30M, and about 100M parameters at two training budgets each. Freeze the tokenizer, data splits, and validation method. Start completing the runs with the smaller budget.
- Plot `validation loss vs tokens` and `loss vs model size`. Record the effects of randomness and data quality.

**Track B (about 6 hours)**

- Understand prefill and decode in inference, including why prefill tends to be compute-intensive and why single-request decode is often limited by bandwidth for weights and cached data.
- Write a model loader, a greedy sampler, and a basic token-by-token generation loop. Keep the uncached results as the reference.

**Joint check**

Standardize the interface for obtaining model logits. Reproduce the generated token sequence for a fixed prompt.

Deliver `experiments/scaling/configs/`, `engine/naive.py`, and `tests/test_generation.py`.

#### Week 10 | 2027-02-08–02-14 | Fit a scaling law and build a contiguous KV cache

**Track A (about 8 hours)**

- Learn how to fit a power law to loss and interpret residuals, identifiability, and extrapolation risk. Assess what the small runs tell you and what further evidence you would need to predict larger-model capabilities.
- Fit the simplified `L(N,D)=E+A/N^α+B/D^β` to the small-scale results. If data is limited, simplify to one variable or fit only the local trend. Show confidence or uncertainty intervals.
- Compare candidate models at different compute budgets and state the assumptions behind each comparison. Flag extrapolations as unvalidated on larger models.

**Track B (about 6 hours)**

- Study the KV cache layout `[layer, 2, batch, kv_heads, max_seq, head_dim]` and how positional encoding and update indices affect it.
- Implement a contiguous KV cache. Write all K/V values during prefill and write only the newest token’s K/V values during decode. Automate checks for the maximum context length and cache release logic.

**Joint check**

For the same prompt, per-token logits with and without the cache match within a reasonable BF16 numerical tolerance. Include the data and fitting code with the scaling plots.

Deliver `experiments/scaling/report.md`, `engine/cache/contiguous.py`, and `tests/test_kv_equivalence.py`.

#### Week 11 | 2027-02-15–02-21 | Refine 100M-model training and add RoPE/GQA

**Track A (about 8 hours)**

- Study misleading validation results, overfitting and undertraining, learning rate curves, gradient anomalies, data mixture proportions, and how to publish model checkpoints consistently.
- Continue training the main model. Run 1–2 small ablations by toggling QK-Norm or varying the FFN hidden dimension. Hold the other conditions constant.
- Evaluate the pretrained model on text continuation, PPL, and repetition rate. Treat a few fluent continuations as examples and require further evidence before drawing conclusions about understanding or reasoning.

**Track B (about 6 hours)**

- Compare learned positional embeddings with RoPE and MHA with GQA/MQA. Examine their effects on KV cache usage and position handling.
- Create a new `rope_gqa` model configuration. Implement `apply_rope` and GQA shape mapping. Verify that prefill and decode agree on a small, randomly initialized model.
- Load Lyra checkpoints directly only into a compatible architecture. If converting a checkpoint, identify which weights can be converted and which parts have no equivalent.

**Joint check**

Publish `model-card.md` with the model configuration, data sources, training limitations, and numerical checks.

Deliver `model/rope.py`, `model/gqa.py`, and `models/base100m/model-card.md`.

#### Week 12 | 2027-02-22–02-28 | Pretraining review and inference V0

**Track A (about 8 hours)**

- Freeze a usable checkpoint at about 100M parameters. Report validation loss and PPL alongside the 3×2 scaling results, mark any missing runs, and publish the commands needed to reproduce the training.
- Spot-check for overlap between train and test splits. Report deduplication, language distribution, and training budget limits.
- Write a 2–4-page technical report on the relationship between parameter count, data volume, and validation loss. Keep extrapolation claims within the evidence.

**Track B (about 6 hours)**

- Implement an end-to-end runtime for a single request with `model_loader + prefill + decode + sampling + contiguous KV cache`.
- Use fixed input lengths of 128/512/1024 tokens and output lengths of 32/128 tokens. Compare TTFT, TPOT, and peak VRAM with and without the cache.

**Joint check**

Use the model you trained to respond to a short prompt in the terminal. Verify reproducible output with a fixed seed and confirm that all test scripts run in a clean environment by following the documentation.

Deliver `checkpoints/base100m/`, `engine/runtime_v0.py`, and `reports/pretraining_and_scaling.md`.

**Month 3 milestone**

Finish the main model, pretraining and scaling experiments, and single-request inference V0 with a KV cache. If pretraining runs over budget, freeze the most stable model for post-training.

### Month 4 (Weeks 13–16). SFT, DPO, and paged KV cache

#### Week 13 | 2027-03-01–03-07 | SFT loss masking and KV cache layout

**Track A (about 8 hours)**

- Compare the training objectives of base and instruction-tuned models. Study chat templates, role tokens, EOS, teacher forcing, and assistant-only loss masking.
- Write `sft_data.py` to normalize messages, organize token IDs by conversation turn, shift the targets, and compute loss only on assistant tokens and EOS. Inspect the mask for each of 100 examples first.
- Compare training with loss on all tokens versus assistant-only loss. Keep a fixed set of validation examples.

**Track B (about 6 hours)**

- Study the logical shape and physical layout of the KV cache, how contiguous allocation and dynamic growth can waste GPU memory, and how GQA affects KV cache capacity.
- Visualize reserved capacity, growth, and peak memory across multiple requests for a contiguous KV cache. Design the resource interface for a paged KV cache before writing a kernel.

**Joint check**

SFT must use the same tokenizer as the base model. Verify that EOS contributes to the training loss. Document the cache memory model with formulas others can check.

Deliver `posttrain/sft_data.py`, `tests/test_sft_mask.py`, and `engine/cache/interface.py`.

#### Week 14 | 2027-03-08–03-14 | SFT training and inference benchmarks

**Track A (about 8 hours)**

- Run small-scale SFT on the roughly 100M-parameter base model. Use a fixed train/validation split, and compare the base and SFT models on question-answer format, stopping behavior, output length, and repetition rate.
- Cover averaging with gradient accumulation, padding masks, bucketing, AMP, and gradient clipping. Compare throughput with `torch.compile` enabled and disabled.
- If time allows, run a controlled LoRA SFT experiment on validation model V to try instruction tuning on a more capable base model. Report the results separately.

**Track B (about 6 hours)**

- Use a standardized benchmark to measure prefill throughput and decode TPOT. Compare where `torch.compile`, SDPA, and custom attention apply.
- Study warmup, host synchronization, roofline analysis, and how batch shape affects performance.

**Joint check**

Evaluate SFT output examples and quantitative results on the same test set. Measure TTFT and steady-state TPOT separately.

Deliver `posttrain/sft.py`, `reports/sft_vs_base.md`, and `benchmarks/prefill_decode.py`.

#### Week 15 | 2027-03-15–03-21 | Implementing DPO and the paged block allocator

**Track A (about 8 hours)**

- Study `prompt/chosen/rejected` preference data, the reference model, log probabilities, the DPO loss, and the coefficient β.

  \[
  \mathcal L_{DPO}=-\mathbb E\log\sigma\!\left(\beta[(\log\pi_\theta(y^+|x)-\log\pi_\theta(y^-|x))-(\log\pi_{ref}(y^+|x)-\log\pi_{ref}(y^-|x))]\right)
  \]

- Compute token log probabilities for chosen and rejected responses, implement the DPO loss from scratch, write numerical checks and gradient unit tests, and build a small preference dataset.
- Check that padding, prompt tokens, and incorrect target shifts do not affect the DPO log probabilities.

**Track B (about 6 hours)**

- Study PagedAttention's logical and physical blocks, block tables, free lists, reference counting, and internal fragmentation.
- First implement a CPU state machine for the KV `BlockAllocator` and `BlockTable`. Test allocation, appending, release, out-of-memory (OOM) handling, and reclamation after request cancellation.

**Joint check**

The DPO loss matches the reference implementation. Allocating and reclaiming blocks produces zero leaks or double frees.

Deliver `posttrain/dpo.py`, `tests/test_dpo_loss.py`, and `engine/cache/block_manager.py`.

#### Week 16 | 2027-03-22–03-28 | SFT vs. DPO and the paged KV cache demo

**Track A (about 8 hours)**

- Start DPO from the Week 14 SFT checkpoint. Compare the SFT model with DPO runs at two β settings. Track preference win rate, deviation from the reference policy, and response length.
- Study freezing the reference model, the trade-off between KL divergence and preference optimization, and overoptimization. Inspect the types of errors in at least one batch of chosen and rejected examples.
- DPO on a small model may pick up stylistic cues. Report the measured gains and check whether the evaluation supports a genuine improvement in human preferences.

**Track B (about 6 hours)**

- Build paged KV cache storage on the GPU and translate logical positions to physical positions. Verify with PyTorch gather first, then write a minimal paged attention read path and check that the logits match those from a contiguous KV cache.
- Record memory usage, wasted space, and access overhead for block sizes of 8, 16, and 32.

**Joint check and W16 demo**

At the mid-course demo, walk through `text → tokenizer → base/SFT/DPO models you trained → runtime → cache` and show the logs for paged KV cache allocation and reclamation.

Deliver `checkpoints/dpo/`, `reports/sft_dpo_ablation.md`, and `demo/week16/README.md`.

**Month 4 milestone**

Finish SFT and DPO experiments with controlled comparisons. Test the paged KV cache's block table and block lifecycle before moving to concurrent inference. These experiments cover part of the course's post-training requirements.

### Month 5 (Weeks 17–20). RLVR, agent foundations, and concurrent request scheduling

#### Week 17 | 2027-03-29–04-04 | Verifiable reward environments and a PagedAttention kernel

**Track A (about 8 hours)**

- Study policies, rollouts, rewards, advantages, on-policy learning, and KL regularization. In RLVR, a program checks answer correctness and supplies the reward.
- Design two deterministic task environments. Use integer or elementary arithmetic for one and a constrained format or parentheses matching for the other. Implement `reset/step/verify/reward` and distinguish valid response formatting from a correct task answer.
- Write unit tests for incorrect answers, empty answers, malformed responses, and outputs that time out. Verify that the reward is independent of model self-assessment.

**Track B (about 6 hours)**

- Compare the read patterns of paged attention and standard FlashAttention. Trace how a logical address maps to the physical K/V through the block table.
- Implement a minimal paged decode attention kernel or combine paged gather with a correct attention implementation to make a clear reference. Replace bottlenecks with Triton incrementally.

**Joint check**

Reward tests return the expected scores for every deliberately invalid input. Paged and contiguous KV caches produce matching outputs.

Deliver `agent/envs/math_env.py`, `posttrain/verifier.py`, and `kernels/paged_decode_attention.py`.

#### Week 18 | 2027-04-05–04-11 | RLVR training loop and request scheduler

**Track A (about 8 hours)**

- Study REINFORCE and baselines first, then implement a simplified GRPO-style update with group-relative advantages. Identify where the teaching implementation simplifies the full method.
- Start RLVR from the same frozen W14 SFT checkpoint used to start DPO. Train the two branches independently. Sample multiple rollouts for each prompt, verify the answers, compute within-group advantages, and optimize the policy while logging KL divergence and rewards. Run one short experiment on small model T.
- Measure the pass rate on deterministic tasks before training, then measure how it changes after training. If needed, cross-check using independent model V with TRL's `GRPOTrainer`.

**Track B (about 6 hours)**

- Study waiting, running, and finished queues, admission control, token budgets, OOM handling, and resource reclamation.
- Write a minimal scheduler that queues requests, admits them dynamically, removes them on completion, and supports cancellation. Verify the scheduler state machine with simulated requests before using a GPU.

**Joint check**

Report answer accuracy alongside any reward increase. Check that you can replay the scheduler's state transitions.

Deliver `posttrain/rlvr.py`, `tests/test_rewards.py`, and `engine/scheduler/scheduler.py`.

#### Week 19 | 2027-04-12–04-18 | Post-training ablations and continuous batching

**Track A (about 8 hours)**

- Compare SFT, DPO, and RLVR under model and evaluation conditions that are as consistent as possible. Track task success rate, valid-output rate, average output length, KL divergence, and reward trajectories.
- Look for reward hacking, overfitting to the verifier, length bias, and overly permissive answer extraction. Include failed cases in the results.
- Run a small ablation on RLVR reward weights, group size, or the KL penalty.

**Track B (about 6 hours)**

- Compare static and continuous batching. Study how new requests are added at each step, how batch and sequence state are tracked, and how prefill and decode are scheduled together.
- Implement continuous batching. Reclaim cache space when a request finishes and admit waiting requests. Compare throughput for single requests, static batching, and continuous batching with identical request content across runs.

**Joint check**

Concurrent requests finish at different times without mixing tokens or KV entries across requests. Completion rates and performance measurements are reproducible.

Deliver `reports/posttraining_comparison.md`, `engine/scheduler/continuous_batch.py`, and `benchmarks/concurrency.py`.

#### Week 20 | 2027-04-19–04-25 | Agent harness V0 and serving API V0

**Track A (about 8 hours)**

- An LLM agent combines a policy, tools, an environment, state, and feedback. Distinguish what an agent framework provides from what the model learns during training.
- Build an agent harness that supports multistep actions and offers a limited tool set. Include a calculator, read-only local document retrieval, and a controlled Python testing tool. Run any executed code in a restricted environment with a timeout.
- Use 10–20 small deterministic tasks. Record success rate, tool-call accuracy, failure categories, and execution traces.

**Track B (about 6 hours)**

- Use FastAPI to implement a compatible subset of `/v1/chat/completions`. Return synchronous responses first, then add a stub for streaming.
- Study asynchronous request queues, request IDs, cancellation, timeouts, stop tokens, and error responses. Separate the request lifecycle from GPU execution steps.

**Joint check**

An HTTP client can send a prompt and receive model output. Agent traces include tool inputs, tool results, model actions, and verification results.

Deliver `agent/harness.py`, `agent/tasks.jsonl`, `serving/api.py`, and API tests.

**Month 5 milestone**

Run hands-on DPO and RLVR experiments. The agent harness runs multistep, verifiable tasks, the continuous batching prototype serves multiple requests, and a minimal HTTP API is available.

### Month 6 (Weeks 21–26). Long-horizon agents, self-judging, serving performance, and research reporting

#### Week 21 | 2027-04-26–05-02 | Agent state, tool safety, and reliable streaming

**Track A (about 7 hours)**

- Study multistep planning, state for long-running tasks, tool-call formats, context compression, error recovery, and traces that people can audit.
- Build an agent state machine that supports Plan → Act → Observe → Verify → Retry/Stop. Add a step limit, token budget, tool allowlist, and file system boundaries. Create fault-injection cases.

**Track B (about 7 hours)**

- Stream tokens and handle stop sequences, client cancellation, timeouts, and KV reclamation after requests complete. Add a policy for rejecting or queueing requests when memory is low.
- Test mixed short and long requests, user cancellation, duplicate request IDs, simultaneous completion, and unexpected disconnects. Check for VRAM leaks.

**Joint check**

Stress test with at least 100 small requests. Ramp up gradually if needed and check output order, deadlocks, and cumulative GPU memory use.

Deliver `agent/state_machine.py`, `tests/test_agent_failure.py`, and `tests/test_serving.py`.

#### Week 22 | 2027-05-03–05-09 | Context management for long-horizon agents and CUDA Graphs for decode

**Track A (about 7 hours)**

- Long-horizon tasks require many actions. Long-context tasks need a large context window. Compare summarization, memory, retrieval, and external state storage.
- First collect or create 2–5-step examples with correct tool-use traces. Train the model's action policy with one round of tool-use SFT or a small RLVR run in a verifiable environment. Then design 10–30-step tool tasks and compare three approaches: `window history only`, `summarized history`, and `external state storage`. Check whether the agent repeats tool calls or loses track of the goal. Use the 10–30-step tasks primarily for evaluation. If the model lacks the necessary capability, use independent small base model V and report its results separately.
- If time allows, test 2K, 4K, and 8K context lengths only on models that already support them. Changing `max_position_embeddings` still leaves you with longer-context behavior to verify.

**Track B (about 7 hours)**

- Study CUDA Graph capture and replay, static addresses, fixed shapes, and when graph replay can reduce Python and kernel launch overhead during decoding.
- Try CUDA Graphs on a decode path with a fixed batch size and shape. If dynamic memory allocation causes failures, record them and their causes.

**Joint check**

Train the model's policy for multistep tool use in at least one experiment, then report long-horizon task success rates and step counts. Verify that outputs match with and without CUDA Graphs and record latency for both runs.

Deliver `reports/long_horizon_agent.md`, `engine/cuda_graph_runner.py` (optional), and a benchmark.

#### Week 23 | 2027-05-10–05-16 | Self-judging and quantization experiments

**Track A (about 7 hours)**

- Model self-assessment can favor the model's own outputs, contaminate the reward signal, or lead to circular validation. Keep an external verifier to check the self-judge's assessments.
- Have the agent propose an answer, the self-judge score it and suggest revisions, and an external test determine whether it is correct. Compare runs with and without self-judging, and compare limits of one and three revisions.
- For the same task, record actual success, judge score, number of calls, and token usage. Analyze whether self-judge scores correlate with answer correctness.

**Track B (about 7 hours)**

- Study PTQ, INT8 and INT4, weight-only and activation quantization, scales and zero points, per-channel quantization, quantization error, and dequantization overhead.
- On a model that runs reliably, compare BF16 with INT8 and 4-bit quantization on accuracy, GPU memory, and prefill and decode performance. Use a suitable library or build a quantized linear layer for learning purposes. Measure throughput independently of storage savings.

**Joint check**

Use the independent verifier to check the self-judge's scores. In the quantization report, name the method, say which kernels support it, and report accuracy changes.

Deliver `agent/self_judge.py`, `reports/self_judge_ablation.md`, and `reports/quantization.md`.

#### Week 24 | 2027-05-17–05-23 | Controlled ablations and an engine elective

**Track A (about 7 hours)**

- Design three required ablations. Measure how tokenizer choice and data quality affect pretraining, compare SFT, DPO, and RLVR under an identical data budget, and measure the effect of verification and self-judging on the agent.
- Retain at least one underperforming or failed experiment and analyze its causes and limitations. Organize figures, tables, configurations, and random seeds.

**Track B (about 7 hours)**

- Profile the engine end to end and prioritize optimizations across weight transfers, KV reads, kernel launches, and scheduling fragmentation.
- Choose one elective to implement. The options are prefix caching, chunked prefill, speculative decoding, or a deeper Triton paged decode implementation. Focus on how you test it.

**Joint check**

Back each conclusion with measurements or a clear counterexample. Replay the same request workload before and after optimization.

Deliver `reports/ablations.md`, `reports/engine_profile.md`, and the elective module.

#### Week 25 | 2027-05-24–05-30 | System integration, stress testing, and paper draft

**Track A (about 7 hours)**

- Pin the final model versions and use one evaluation harness for the base, SFT, DPO, and RLVR models. Integrate the agent tool tasks and compile failure statistics for each task.
- Write the first draft of an English-language paper with sections for the Abstract, Introduction, Related Work, Method, Experimental Setup, Results, Discussion, and Limitations.

**Track B (about 7 hours)**

- Unify the interfaces along the tokenizer → checkpoint → runner → scheduler → KV manager → serving path. Run single-user and multi-user benchmarks.
- Test mixed short and long requests, cancellation, OOM fallback, server restarts, and GPU memory leaks. Compare with `PyTorch Naive`. Run a fair comparison with vLLM if the architecture and weights can be matched. Otherwise, explicitly explain why a direct comparison is unavailable.

**Joint check**

Follow the README on a new machine or in a fresh virtual environment. Start the system, run the tests, and use the scripts to regenerate the experimental data.

Deliver `release/`, `tests/integration/`, `reports/paper_draft.md`, and `benchmarks/final.csv`.

#### Week 26 | 2027-05-31–06-06 | Final demo, reproduction runs, and technical report

**Track A (about 7 hours)**

- Finish a paper-style report with a recommended 6–10 pages of main text plus appendices. Cover every course module: tokenizer, Transformer, pretraining, scaling, SFT, DPO, RLVR, agents, and self-judging.
- Use the same fixed batch of prompts to show the differences from base to SFT and then to DPO and RLVR. Run the agent harness and show the verifier and execution traces.
- List the five most important mistakes or failed experiments, their root causes, fixes, and open issues.

**Track B (about 7 hours)**

- Show the same model using naive inference, a contiguous KV cache, a paged KV cache, and continuous batching. Report TTFT, TPOT, GPU memory usage, and concurrent throughput live.
- Start the local serving API and make HTTP requests with streaming responses. Show the scheduler enqueueing, completing, and canceling requests, and demonstrate KV block reclamation.
- Include the README, a pinned environment, configuration files, benchmark CSVs, research figures and tables, model documentation, licenses, and known limitations.

**Joint check**

Follow the final checklist during the live demo. For each module, explain what it does, why you need it, how you built it, what you measured, and where it falls short.

Deliver `README.md`, `docs/final_report.md`, `docs/slides_outline.md` (optional), `release/demo.md`, and the version tag `v1.0-study`.

**Month 6 milestone**

Deliver a working, reproducible LLM system for teaching and research, along with its experiments and report. Document the path from the prototype to a production-grade system.

## 7. Milestones and Acceptance Criteria

### 7.1 Monthly Overview

| Month | Track A · Models and Algorithms | Track B · GPU and Systems | Required Monthly Deliverables |
|---|---|---|---|
| M1 · W1–W4 | Tokenizer, Transformer, tiny-model overfitting | GPU performance baselines, Triton softmax and RMSNorm | Source code and correctness tests |
| M2 · W5–W8 | Data cleaning, 30M pretraining, start the 100M run | Tiled GEMM, FlashAttention forward pass | Versioned data, training and kernel benchmarks |
| M3 · W9–W12 | Scaling laws, 100M checkpoint | Prefill and decode, contiguous KV cache | Model weights and inference V0 |
| M4 · W13–W16 | SFT, DPO, and comparisons with the base model | Paged KV cache, paged decode prototype | W16 milestone demo |
| M5 · W17–W20 | RLVR, verifier, agent harness V0 | Scheduler, continuous batching, API V0 | RLVR curves, concurrency demo |
| M6 · W21–W26 | Long-horizon agent, self-judging, overall ablation studies | Streaming, optional CUDA Graphs or quantization, final benchmarks | Report, system demo, reproducible repository |

### 7.2 Milestone Checklists

**Gate 1 (W4)**

- [ ] All tokenizer and model tests pass.
- [ ] Explain the full data flow and tensor shapes of a decoder block aloud.
- [ ] The tiny model clearly overfits a fixed set of examples.
- [ ] At least two Triton kernels written from scratch match the PyTorch reference implementations.

**Gate 2 (W8)**

- [ ] The streaming data pipeline is reproducible and supports resuming from a checkpoint.
- [ ] The 30M pretraining run finishes, and the full 100M run begins.
- [ ] The FlashAttention forward pass has numerical tests and performance comparisons.
- [ ] WSL resource usage and out-of-memory recovery steps are documented.

**Gate 3 (W12)**

- [ ] A checkpoint is available for the roughly 100M model, or for a stable alternative model size with a public explanation.
- [ ] Plot controlled scaling-law observations using only measured data points.
- [ ] Inference V0 can compare generation with and without a KV cache.
- [ ] Show how the tokenizer, model architecture, training data, and weights are versioned together.

**Gate 4 (W16)**

- [ ] Implement both SFT and DPO yourself and complete experiments with each.
- [ ] The DPO loss passes unit tests, and you can explain the roles of β and the reference policy.
- [ ] Tests pass for the lifecycle of paged blocks and the cache mapping.
- [ ] The W16 live demo runs a pretrained model through inference and shows comparisons for post-training.

**Gate 5 (W20)**

- [ ] RLVR has a verifiable reward, rollouts, policy updates, and controlled evaluation.
- [ ] The agent harness can execute and record multistep tool-use traces.
- [ ] Continuous batching handles multiple asynchronous requests.
- [ ] The HTTP API can run model inference.

**Gate 6 (W26)**

- [ ] The technical report, figures and tables, run scripts, and model and data documentation are complete.
- [ ] Experimental results include correctness and performance metrics.
- [ ] Complete at least 3 key ablation studies and analyze 1 concrete failure case.
- [ ] A reviewer can follow the documentation to rerun the core tests on comparable hardware.

### 7.3 Oral Exam on Core Concepts (Derive the Answers in Your Own Words)

| Topic | Questions You Must Answer Independently |
|---|---|
| BPE | How do you choose which pair to merge? Why do special tokens need stable IDs? |
| Transformer | Why is the mask upper triangular? Why divide QK by `sqrt(d)`? |
| Pretraining | How does an off-by-one error in the label shift affect training? How do you average gradients correctly during gradient accumulation? |
| Scaling Laws | Why is a single loss curve insufficient to determine the optimal model size? |
| SFT | Why compute loss only on assistant tokens? Why is EOS important? |
| DPO | Why must the reference policy stay fixed? What does β represent? |
| RLVR | How does a programmatic verifier differ from model self-evaluation? How can you detect reward hacking? |
| FlashAttention | Why can online softmax process blocks and still produce exact results? Does it reduce I/O or computational complexity? |
| KV Cache | Which computations does the cache save? Why does decoding still read all previous keys and values? |
| Paged KV Cache | How does the block table map logical tokens to physical blocks? |
| Scheduler | How do you keep GPU and cache state consistent after a request is canceled? |
| Serving | Why do you need TTFT, TPOT, and aggregate throughput to characterize serving performance? |
| Agents | How do long-horizon tasks differ from long-context tasks? Can self-judging replace an external verifier? |

## 8. Experiment Matrix, Test Standards, and Performance Evaluation

### 8.1 Track A · A Unified Experiment Plan from Pretraining through Post-Training

| Experiment | Variables | Controls | Primary Metrics | Limits on Interpretation |
|---|---|---|---|---|
| Tokenizer | BPE 8K/16K | Sample documents and encoding evaluation | Tokens per character, special-token accuracy | Fewer tokens alone say little about model quality |
| Pretraining | 10M, 30M, roughly 100M parameters | Tokenizer, data, and validation set | Loss, perplexity (PPL), training FLOPs | These metrics do not directly assess general intelligence |
| Scaling | 3 model sizes × 2 token budgets | Data distribution and core optimizer settings | Validation loss, fit residuals | Extrapolating from small runs is unreliable |
| SFT | Base model vs. base model with SFT | Test set and context budget | Format accuracy, completion rate, PPL | Fluent output can still contain factual errors |
| DPO | 2 values of β vs. the SFT baseline | Same SFT checkpoint and preference data | Pairwise preference, length, KL divergence | Preference gains can occur without knowledge gains |
| RLVR | SFT vs. RLVR | Task generator and test seed | Actual problem-solving accuracy, reward, KL divergence | The policy may learn to game the reward |
| Agents | No tools / tools / self-judging | Same task set and budget | Task success, steps, tool calls, cost | Evaluate with more than the model's own scores |

**Example Training Budget for Scaling-Law Experiments**

- Use models with 10M, 30M, and roughly 100M parameters, and count the actual parameters in each.
- For the teaching runs, start with two budgets per model, such as 20M and 100M tokens. If GPU time allows, extend them to 100M and 300M tokens. A claim about compute-optimal training needs separate evidence.
- To spread out compute use, start with 6 short runs and allocate more tokens to the most informative configurations. Report any gaps in the 3×2 results.
- Repeat at least one short configuration with a different seed to estimate training noise. Document any compute limitations in the report.
- Record `Parameter Count`, `Tokens Seen`, `Validation Loss`, `Compute Estimate`, `Training Time`, and `Peak Memory`.

### 8.2 Track B · Kernel and Inference Benchmark Matrix

| Variable | Suggested Test Values | What It Measures |
|---|---|---|
| Batch size | 1 / 2 / 4 / 8 | Benefits of scheduling and concurrency |
| Prompt length | 128 / 512 / 1024 | Prefill workload size |
| Output length | 32 / 128 / 256 | Steady-state decode performance |
| Attention context | 128 / 512 / 1024 / 2048 / 4096 (kernel unit tests) | I/O and complexity. Support for 4096 tokens in the model trained from scratch requires separate validation. |
| Head dimension | 64 / 128 | Kernel resource usage |
| Number of KV heads | 1 / a small number / same as the number of query heads | Comparison across MQA, GQA, and MHA |
| Cache block size | 8 / 16 / 32 | Trade-offs between fragmentation and memory access |
| Precision | FP32 reference / FP16 / BF16 | Error, bandwidth, and kernel support |
| Scheduler | One request at a time / static batching / continuous batching | Throughput and fairness |

### 8.3 Numerical Correctness Standards

Set tolerances per kernel and test case. A blanket `1e-3` misses differences in dtype, sequence length, the softmax accumulation path, and TF32 settings.

- FP32 reference output, test output, `max_abs_error`, `max_rel_error`, and `allclose` parameters.
- Appropriate tolerances for BF16 and FP16. Start with the corresponding PyTorch implementation, then choose values based on your own analysis.
- Coverage across lengths, masks, extreme logits, noncontiguous tensors, and edge cases.
- For the KV cache comparison, match logits at every prefill and decode step, aim for consistent results with greedy decoding, and keep the sampling procedure and random seed fixed for stochastic sampling.
- For the paged KV cache, verify that requests cannot access one another's context before or after a physical block is reused.
- For pretraining and post-training, check at least once that gradients are finite and the number of microsteps does not incorrectly inflate reported loss.

### 8.4 Performance Measurement Methods

1. Define three measurement levels for timing GPU kernels alone, the full model forward pass, and end-to-end API requests.
2. Warm up before measuring. Time kernels with GPU events or synchronize appropriately so measurements include GPU completion.
3. For PagedAttention comparisons, hold the model, inputs, precision, and output length fixed. Vary only the cache implementation.
4. Report **TTFT, TPOT, end-to-end latency, aggregate tokens/s, P50/P95, and peak VRAM** together.
5. Document hardware, power draw and temperature when measurable, the driver, and PyTorch and Triton versions. Measure speedups under the same conditions.
6. Benchmark cacheable and uncacheable prefixes separately so prefix cache hits are accounted for independently of attention kernel speed.

**Benchmark Results Template**

```csv
experiment_id,commit,model_hash,method,batch,prompt_len,output_len,dtype,ttft_ms,tpot_ms,total_ms,tokens_per_s,peak_vram_gb,p50_ms,p95_ms,max_abs_error
```

### 8.5 Final Benchmark Comparisons

- **Baseline 0** uses naive generation without a KV cache.
- **Baseline 1** uses a contiguous KV cache and PyTorch SDPA.
- **Candidate 2** uses a paged KV cache with a custom or adapted attention path.
- **Candidate 3** uses a paged KV cache, continuous batching, and a streaming API.
- **External reference.** Use vLLM as a benchmark reference when the architecture and weights are compatible. Otherwise, limit the comparison to engineering approaches and module behavior and leave out quantitative claims about relative speed.

## 9. Single-GPU Resource Budget

### 9.1 What a 24 GB RTX 4090 Can Handle

| Task | Practical Approach | Constraints |
|---|---|---|
| Pretrain a 10M–30M model from scratch | Train all parameters with mixed BF16 and FP32 precision | Suited to quick debugging and comparisons |
| Pretrain a roughly 100M model from scratch | Train all parameters with BF16 autocast, AdamW, and checkpointing as needed | The full method is feasible. Quality depends on the data and the number of training tokens. |
| Reproduce Lyra 326M | Treat this as an optional challenge outside the six-month P0 scope | Budget for data downloads, disk space, time, and experiments |
| SFT on a 100M model | Fine-tune all parameters or optimize as needed | Focus on masking, data quality, and evaluation |
| DPO on a 100M model | Fine-tune all parameters or use memory-saving techniques | The reference model increases VRAM usage. Start small. |
| RLVR on a 100M model | Use short contexts and small rollout batches, and cap sequence length | A higher reward alone gives limited evidence of strong reasoning ability |
| Comparison with an external 0.5B-class model | Small LoRA runs or lightweight experiments (optional) | Memory use depends on the model version, quantization, optimizer, and sampling method |
| Triton FlashAttention | Start with the forward pass | Use the same dtype and shapes in performance comparisons |
| Single-GPU inference serving | Simplified concurrent requests with a paged KV cache | Suitable for studying scheduling, with no production SLA guarantee |

### 9.2 Estimating VRAM for Weights, Training State, and the KV Cache

**Approximate storage for model weights alone**

\[
M_{weights}=N\times bytes\_per\_parameter
\]

For example, BF16 weights for a model with roughly 100M parameters take about 200 MB in decimal units. Training requires substantially more VRAM for the FP32 weight copy, gradients, Adam first and second moments, activations, intermediate logits, and framework caches.

**Approximate KV cache size**

\[
M_{KV}=2\times L\times B\times T\times H_{KV}\times d_h\times s
\]

Here, `L` is the number of layers, `B` the number of concurrent sequences, `T` the number of cached tokens, `H_KV` the number of KV heads, `d_h` the dimension per head, and `s` the bytes per element. This formula estimates the base storage for cached data. A paged KV cache also needs block tables and free blocks, and may have internal fragmentation.

### 9.3 Running Training on a Single GPU

- Start with a context length of 512 for the main model's stability tests. Increase it to 1024 for the full training run if measured VRAM usage permits.
- Start with a microbatch size of 1–4, then use gradient accumulation to reach the target effective tokens per step.
- **Keep complex optimizations turned off at first** to simplify debugging. Once you have a baseline, add BF16, torch.compile, activation checkpointing, and a fused optimizer in that order.
- For long training runs, save `last.pt`, `best.pt`, and a fixed set of validation examples. After each resume, check the step, optimizer, scaler if used, seed, and progress through the data.
- Judge model quality with evaluations. Parameter count is a poor proxy, and a large token budget by itself cannot establish capabilities comparable to those of mature models.

### 9.4 Additional Disk Space and Time Budget

- Saving 10M token IDs as int32 takes about 40 MB, excluding other files.
- For token IDs alone, 100M tokens take about 400 MB, 500M about 2 GB, and 6.4B about 25.6 GB.
- Saving an int32 mask alongside the token IDs roughly doubles disk usage. An SFT mask can use a more compact format depending on the task.
- Raw text generally takes up more space than binary token IDs before you clean and deduplicate it. Reserve enough SSD space for downloads, multiple data versions, checkpoints, and benchmarks.
- Use the W5–W8 smoke benchmarks to estimate 100M-model training time and throughput on the 4090 before committing to a run. Account for context length, data loading, the attention implementation, GPU throttling, and system load.

## 10. Reading Lyra and Mapping the Gaps

### 10.1 Files to Read First

| Order | File | Key Code Topics | Weeks |
|---|---|---|---|
| 1 | [README.md](https://github.com/luka0x12/Lyra/blob/main/README.md) | What stages make up the pipeline? | W1 |
| 2 | [docs/architecture.md](https://github.com/luka0x12/Lyra/blob/main/docs/architecture.md) | 326M model architecture, training setup, documented failures | W1–W2 |
| 3 | [model.py](https://github.com/luka0x12/Lyra/blob/main/model.py) | RMSNorm, SwiGLU, QK-Norm, SDPA | W3–W5 |
| 4 | [data.py](https://github.com/luka0x12/Lyra/blob/main/data.py) | Streaming, SentencePiece, memory mapping, EOS | W2–W6 |
| 5 | [train.py](https://github.com/luka0x12/Lyra/blob/main/train.py) | AdamW, gradient accumulation, torch.compile, checkpointing | W5–W12 |
| 6 | [sft_data.py](https://github.com/luka0x12/Lyra/blob/main/sft_data.py) | Assistant-token masks, bucketing, filtering | W13 |
| 7 | [instruct.py](https://github.com/luka0x12/Lyra/blob/main/instruct.py) | SFT training, validation, and gradients | W14–W16 |
| 8 | [chat.py](https://github.com/luka0x12/Lyra/blob/main/chat.py) | Sampling loop, context, and why there is no KV cache | W9–W14 |

### 10.2 What Lyra Implements

- Lyra's `model.py` defines its own decoder-only Transformer and delegates attention to `torch.nn.functional.scaled_dot_product_attention`. The attention path contains no custom Triton FlashAttention kernel.
- The README describes a 326M-parameter model, 6.4B training tokens, one RTX 3060 Ti, and SFT. The current default `--tokens` budget in `data.py` differs from 6.4B, so explicitly confirm the settings and commit before trying to reproduce the run.
- Use Lyra's training code to study streaming, memory mapping, gradient accumulation, checkpointing, mixed FP32/BF16 precision, `torch.compile`, and length bucketing.
- Lyra lacks the full implementations this plan calls for in DPO, RLVR, controlled scaling-law experiments, the agent harness, the KV cache, PagedAttention, and continuous batching.
- Lyra uses learned absolute positional embeddings and reports a context limit of 1024. Supporting longer contexts requires changes beyond a single configuration value.

### 10.3 How to Study the Source

1. Describe the module's inputs, outputs, tensor shapes, and purpose in your own words.
2. Start with a reference or minimal implementation before adopting any optimizations.
3. Run a set of unit tests to check the math.
4. Adapt one design choice from Lyra, such as length bucketing, and measure the difference.
5. Document the benefit, limitations, failure cases, and commands needed to reproduce the result.

The Lyra README lists Apache-2.0 for the code and CC-BY-NC-4.0 for the model weights. Training data and external base models may have separate licenses. Review the license for each dataset, model weight release, and dependency before any commercial use.

## 11. Readings and References

Pair each week's reading with a source code example and a test you can run.

### 11.1 Models and Training

1. Transformer attention and architecture (W3–W4). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. An end-to-end example covering tokenization, the Transformer, and training (W2–W8). [Sebastian Raschka: LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch)
3. A minimal GPT trainer to use as a reference (W4–W8). [nanoGPT](https://github.com/karpathy/nanoGPT)
4. Chinchilla and scaling laws (W9–W10). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
5. Autograd, torch.compile, CUDA AMP, and the Profiler (throughout the plan). [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
6. Single-GPU pretraining from scratch, SFT, and documented engineering failures (throughout the plan). [Lyra](https://github.com/luka0x12/Lyra)

### 11.2 SFT, DPO, RLVR, and Agents

7. The original DPO paper (W15–W16). [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
8. Group Relative Policy Optimization (W17–W19). [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)
9. Reference implementations of SFT, DPO, and GRPO (W13–W19). [Hugging Face TRL](https://huggingface.co/docs/trl/index)
10. The reference DPO API. Check for changes between versions (W15). [TRL DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer)
11. A reference for checking RLVR and GRPO feasibility (W18). [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)
12. Evaluation design, fixed tasks, and reproducible experiments (W11–W26). [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
13. Alternating reasoning, action, and observation (W20–W24). [ReAct: Synergizing Reasoning and Acting](https://arxiv.org/abs/2210.03629)

### 11.3 GPUs, Kernels, and Inference Systems

14. WSL drivers and toolchain (W1). [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)
15. Threads, memory, synchronization, and CUDA Graphs (W1, W5, W22). [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
16. Vector addition, softmax, matrix multiplication, LayerNorm, and fused attention (W3–W8). [Triton Tutorials](https://triton-lang.org/main/getting-started/tutorials/)
17. FlashAttention-2-style code (W6–W8). [Triton Fused Attention Tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
18. I/O-aware attention (W6–W8). [FlashAttention](https://arxiv.org/abs/2205.14135) and [FlashAttention-2](https://arxiv.org/abs/2307.08691)
19. A mature kernel implementation for structural comparison (W7–W8). [FlashAttention source code](https://github.com/Dao-AILab/flash-attention)
20. Paged KV cache and efficient serving (W15–W19). [PagedAttention paper](https://arxiv.org/abs/2309.06180)
21. The scheduler, paged KV cache, serving, and chunked prefill (W15–W26). [vLLM documentation](https://docs.vllm.ai/)
22. Read the implementation for comparison after building your own version (W18–W26). [vLLM source code](https://github.com/vllm-project/vllm)

## 12. Weekly Reviews, Final Deliverables, and Next Steps

### 12.1 Weekly Log Template

```markdown
# Week XX · YYYY-MM-DD—YYYY-MM-DD

## This Week's Goals
- Track A:
- Track B:
- Joint acceptance criteria:

## Concepts
- What problem does this module solve?
- What is the mathematical expression or data structure?
- Where does the reference approach fall short?
- What are the common failures or edge cases?

## Implementation and Testing
- Git commit:
- Environment and dependency versions:
- Test count and pass rate:
- Unresolved bugs:

## Experiments and Results
- Hypothesis:
- Baseline:
- Candidate:
- Invariants and control variables:
- Metrics and data files:
- Do the results support the hypothesis?

## Next Week's Actions
- Continue:
- Fix:
- Nonessential tasks to drop or defer:
```

### 12.2 Research Report Outline (NeurIPS Style)

Working title

> *From-Scratch Small Language Model Training and GPU-Efficient Serving on a Single RTX 4090: An End-to-End Experimental Study*

1. **Abstract.** Summarize the research question, methods, experiments, and main observations.
2. **Introduction.** Explain why you are studying training and inference systems on the same machine, and define the scope.
3. **Related Work.** Cover Transformers, scaling, DPO/GRPO, FlashAttention, and PagedAttention.
4. **Method (model and training).** Describe the tokenizer, model architecture, optimizer, data, and SFT/DPO/RLVR.
5. **Method (systems).** Describe the GPU kernels, KV cache, paged KV cache, scheduler, and serving.
6. **Experimental Setup.** Specify the 4090 and Arch on WSL, dependency versions, data, and workloads.
7. **Results.** Show training and validation curves, comparisons for post-training, agent success, and kernel and serving performance.
8. **Ablations & Failure Analysis.** Describe controls, failure cases, and speed–accuracy trade-offs.
9. **Limitations & Reproducibility.** Discuss compute limits, model sizes, data licenses, and benchmarks that cannot be directly compared.
10. **Conclusion.** State which methods worked and what to test next.

Write up the work as an experimental study. Explain how you ran each experiment and give readers enough evidence to verify your analysis. Claim novelty only where the evidence supports it.

### 12.3 Required Contents of the Final Repository

- [ ] Complete tokenizer training code and documentation for training data processing.
- [ ] A decoder-only Transformer, a 100M model configuration, and checkpoints distributed in accordance with their licenses.
- [ ] Scripts for pretraining, scaling experiments, SFT, DPO, and RLVR, plus a unified evaluation.
- [ ] A verifiable agent environment, tool permissions, execution traces, and comparisons with self-judging.
- [ ] Triton softmax, RMSNorm, matrix multiplication, and fused attention implementations with unit tests.
- [ ] A runtime supporting generation without a cache, a contiguous KV cache, a paged KV cache, and continuous batching.
- [ ] Integration tests for the API, streaming, cancellation, timeouts, resource cleanup, and related behavior.
- [ ] Core benchmark results, CSV files and charts, experimental configurations, and code versions.
- [ ] The W16 prototype demo, the W26 final demo, and a paper-style technical report.
- [ ] An explicit list of teaching prototypes and features that are incomplete or unsuitable for production.

### 12.4 If You Have 8 Hours a Week

Keep both tracks and cover the full curriculum at a smaller experimental scale.

- You can reduce the main training model from 100M to 30M–60M. Explain why you fell short of the 0.1B goal, and at minimum show that you can instantiate the 100M model and report the result of a single training step.
- Use smaller token budgets and simpler fits for scaling experiments. State the level of statistical confidence accurately.
- For DPO and RLVR, implement the loss and reward verifier from scratch and complete at least one real training round. Reduce the hyperparameter grid.
- Limit FlashAttention to the forward pass and make in-depth CUDA C++ work optional.
- Keep the paged KV cache and scheduler to a minimal concurrency demo. Production-level robustness is outside this scope.
- Keep weekly tests and reporting a priority so correctness is still verified.

### 12.5 If You Have 20 or More Hours a Week

- Increase the token budget for the main 100M model you train from scratch, and add scaling data points and random seeds.
- Implement FlashAttention's forward and backward passes, then integrate your kernel into the training experiments for comparison.
- Go deeper into CUDA C++ kernels, Nsight Compute, shared memory, and Tensor Core optimization.
- Advance from the gather reference implementation to a full paged decode kernel.
- Add at least one of prefix caching, chunked prefill, and speculative decoding.
- Run larger agent RLVR experiments with genuine multistep feedback, and analyze credit assignment and reward shaping.

### 12.6 Directions for the Next 3–6 Months

After completing the six-month plan, choose one area to focus on.

For systems work, extend CUDA Graph support or paged KV cache kernels. Other options include speculative decoding, scheduling prefill and decode together, and observability for serving agent workloads. Compare how vLLM and SGLang handle the work you choose.

For model work, train larger models from scratch and study data quality and scaling laws more rigorously. Try reinforcement learning for tool use or long-horizon tasks with environment verifiers, and look for reward hacking.

For a research study, turn a question into a testable hypothesis and design controlled experiments. For example, how can a short-context model manage state during long-horizon tasks? How does paged KV cache block size affect throughput and fragmentation on one GPU? Pick a question you could develop into a paper.

## Final execution advice

In the first 12 weeks, keep the model small enough to debug. Check the FlashAttention implementation and make the training experiments reproducible so you have a baseline for post-training.

In weeks 13–20, write the SFT and DPO losses and the RLVR reward logic before cross-checking them against TRL. Run inference with your own cache and scheduler, then compare with vLLM where the setup allows it.

In the final 6 weeks, settle on a feature list and integrate the components. Measure performance, document failures, and finish the English technical report with enough detail to rerun the experiments.

At the W26 demo, use the code and measurements to explain how data becomes model weights, how training optimizes those weights, and how post-training changes the policy. Show how you verify tool use, run attention on the GPU, manage the KV cache, and schedule and serve requests.
