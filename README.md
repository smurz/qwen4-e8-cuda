# qwen4-e8-cuda

**Run `Qwen/Qwen4-35B-A3B` (`111 GB` BF16 → `13.5 – 23.0 GB`) at `50 – 77 tok/s` on a single 12 GB consumer GPU (Windows & Linux, zero `nvcc` required).**

`qwen4-e8-cuda` is a custom **FWHT + 8D $E_8$ lattice quantization codec** and **zero-dependency NVRTC CUDA inference engine** built specifically for the hybrid `Qwen4-35B-A3B` architecture (30 GatedDeltaNet + 10 Full Attention + 256-expert MoE + 160M-row N-gram PLE + native 1-layer MTP speculative head).

---

## Highlights

- **Four unified, progressive E8 compression tiers** from a single directory (`4.8×` to `8.2×` smaller than `111 GB` BF16):
  - **`3bit` (`22.95 GB`, zero calibration):** Near-lossless — **`97.5%` GSM8K**, **`92.7%` HumanEval `pass@1`** (`0` assertion failures), **`93.36%` ARC-Challenge**, **`82.42%` MMLU**, **`51 – 57 tok/s`**.
  - **`17gb` (`17.51 GB`, zero calibration):** Progressive 3-bit MoE + **1.125-bit zero-LUT spherical $E_8$ N-gram** (`40.96 GB → 2.88 GB`, `14.2×`!) — **`0.0%` drop on ARC-Challenge (`93.36%`) and GSM8K (`97.5%`)**, full N-gram RAM prewarm in **2.0s**, **`51 – 59 tok/s`**.
  - **`16gb` (`16.36 GB`, Block-8 Hessian-LDLQ 2-bit MoE + 2-bit N-gram):** **`71.9 – 76.6 tok/s`** sustained average decode speed (`7,620`-slot GPU MoE slab = `74.4%` of all 10,240 experts resident in 12 GB VRAM!), **`95.0%` GSM8K**, **`92.97%` ARC-Challenge**, **`85.4%` HumanEval `pass@1`**.
  - **`13gb` (`13.48 GB`, Block-8 Hessian-LDLQ 2-bit MoE + 1.125-bit $E_8$ N-gram):** Ultra-compact **`8.23×`** compression (fits even 16 GB system RAM laptops), loads in **15s**, **`95.0%` GSM8K**, **`92.19%` ARC-Challenge**, **`70.8 – 74.0 tok/s`**.
- **31 custom runtime-compiled CUDA kernels** (`nvrtc64_120_0.dll` / `libnvrtc.so.12`, **no `nvcc` or Visual Studio required**):
  - Persistent 44 KB shared-memory factorized `E8S`/`E8R` MoE kernels with **zero-copy PCIe fallback** and lock-free async `copy_stream` LRU promotion.
  - **Group-128 W8A16 fused backbone** (`QKVZBA`, `QKV`, `SharedExpert`, `HyperConnections`) saving `+2.3 GB` VRAM for extra MoE slab slots.
  - **Native Qwen4 1-layer MTP speculative decoding** captured in 4 static `torch.cuda.CUDAGraph`s (`mtp_graph`, `verify_graph`, `fill_mtp_kv_graphs`, `rollback_graphs`) with exact DeltaNet/Conv1d/PLE rollback and a `1.17 ms` INT4 draft `lm_head`.
  - **PhaseAttn Biphasic KV cache (128K default, up to 1M tokens!)** — `phase_q2` Keys `2.25 bpe` + analytical Conway–Sloane `phase_e8` Values `1.125 bpe` + exact 512-token BF16 working-memory frontier across only the 10 FullAttn + 1 MTP layers (`2.57 KB/tok` total, while the 30 GatedDeltaNet layers stay O(1) constant `63 MB`!): **`32K` in `~97 MB`**, **`128K` in `~356 MB`**, **`256K` in `~0.70 GB`**, **`512K` in `~1.38 GB`**, and full native **`1M` context in `~2.76 GB` VRAM** (vs `22.5 GB` BF16!) + zero-re-prefill `.phasepkt` binary context snapshots.
  - **1-launch zero-LUT analytical 1.125-bit $E_8$ + H128 FWHT** CUDA kernel for 160M-row PLE N-gram decoding (`288 B/token` upload).

---

## Benchmarks (RTX 4080 Laptop 12 GB, Windows 11, Greedy `temp=0`, Thinking OFF)

All downstream scores were measured locally with [run_benchmarks.py](run_benchmarks.py) (raw outputs in [`results/`](results/)), and perplexity on official held-out `wikitext-2-raw-v1` (12,264 tokens) with [eval_ppl_quality.py](eval_ppl_quality.py). (ARC-Challenge `256`; MMLU `256` / 12 subj.; HumanEval `41`; GSM8K `40`.)

### Quality vs. Original BF16

| Mode | Size | PPL | ARC | MMLU | HumanEval | GSM8K |
|---|---:|---:|---:|---:|---:|---:|
| *BF16 (ref)* | *111 GB* | *~9.1–9.3* | *~93–95%* | *~83–85%* | *~90–95%* | *~94–96%* |
| **`3bit`** | 22.95 GB | **9.53** | **93.4%** | **82.4%** | **92.7%**\* | **97.5%** |
| **`17gb`** | 17.51 GB | **9.99** | **93.4%** | **80.9%** | **85.4%** | **97.5%** |
| **`16gb`** | 16.36 GB | **10.27** | **93.0%** | **77.0%** | **85.4%** | **95.0%** |
| **`13gb`** | 13.48 GB | **10.82** | **92.2%** | **74.2%** | **78.0%** | **95.0%** |

*\*On `3bit`, all 38 completed HumanEval tasks passed with **0 `AssertionError`s**; the 3 failures (`HumanEval/32, 132, 148`) were `SyntaxError`s caused by `max_new_tokens=320` truncating copied long docstrings (affecting all four profiles identically).*

### Footprint & Speed (MTP K=2, PhaseAttn 128K default)

| Mode | Method | Disk (+MTP) | Ratio | Decode Speed | Peak VRAM |
|---|---|---:|---:|---:|---:|
| **`3bit`** | Data-free 3b MoE + 3b NG | 23.31 GB | 4.84× | 51–57 tok/s | 10.1 GB |
| **`17gb`** | Data-free 3b MoE + 1.125b NG | 17.87 GB | 6.34× | 51–59 tok/s | 10.1 GB |
| **`16gb`** | LDLQ 2b MoE + 2b NG | 16.72 GB | 6.78× | **72–77 tok/s** | 10.3 GB |
| **`13gb`** | LDLQ 2b MoE + 1.125b NG | 13.84 GB | **8.23×** | **71–74 tok/s** | 10.4 GB |

### Effect of Block-8 Hessian-LDLQ on 2-Bit MoE (`32.2B` Parameters)

| 2-Bit MoE Method | 16.36 GB (`+ 2b NG`) WikiText-2 PPL | 13.48 GB (`+ 1.125b NG`) WikiText-2 PPL | Avg Functional Hessian MSE Cut |
|---|---:|---:|---|
| Data-free RTN `E8S` 2-bit | `10.7911` | `11.2744` | baseline |
| **Block-8 Hessian-LDLQ `E8S` 2-bit** | **`10.2728`** (`-0.518`) | **`10.8239`** (`-0.451`) | **`-44.0%`** (`gate_up`), **`-51.5%`** (`down_proj`, up to `-96.4%` on `L22`) |

---

## Codec Architecture

Every weight tensor is rotated by an exact orthonormal **Fast Walsh-Hadamard Transform (FWHT)** (`fwht(fwht(x)) == x`) and quantized directly onto the 8-dimensional **$E_8$ lattice** with **fixed-width codes (zero entropy coding overhead)**:

1. **Backbone, Embeddings & `lm_head` (`4.25 bpp`, `1.54 GB`):** Single-stage algebraic Conway–Sloane **$E_8 / 16 E_8$ Voronoi 4-bit** (`int32` packed + `fp16` block-64 scale, **zero LUT**, `rel_err = 0.0853`).
2. **MoE Experts (`3.25 bpp` / `2.25 bpp`, `13.09 GB` / `9.06 GB`):**
   - **Stage 1 (`E8S` 2-bit):** Bennett power-companded spherical $E_8$ (`r^0.85`, 4,096 norm-sorted shapes × 16 `[8,4,4]` extended Hamming signs = 65,536 points). Inverse companding is pre-baked into the decode LUT (0 runtime overhead). Achieves `rel_err = 0.2949` (within 0.6% of Bennett's 8D lower bound).
   - **Stage 2 (`E8R` +1-bit progressive residual):** 256 symmetric $E_8$ points (`240` minimal roots + `16` axis-2 vectors, 2 KB LUT) reaching `rel_err = 0.1644`. Dropping `c2` yields the exact 2-bit model from the same files.
   - **Block-8 Hessian-LDLQ 2-bit (`moe_ldlq_2bit/`):** Exact block-$8\times 8$ Cholesky LDLQ ($H_d = L_{\text{blk}} D_{\text{blk}} L_{\text{blk}}^\top$) in FWHT coordinates using layer-shared $\tilde{H}_{\text{gu}}$ (`[40, 2048, 2048]`) and per-expert router-weighted $\tilde{H}_{\text{dn}}$ (`[40, 256, 512, 512]`). Emits the exact same `(c1, scales)` binary layout so the existing `70–77 tok/s` CUDA kernels run unchanged.
3. **160M-Row N-gram PLE Table (`40.96 GB → 8.32 GB / 5.76 GB / 2.88 GB`):**
   - **`1.125 bpp` (`2.880 GB`):** Analytical **256-point unit-sphere $E_8$** (`112` Type-A roots `±1/√2` + `128` Type-B even-parity roots `±1/√8` + `16` 8D orthoplex axes `±1` — all unit norm `1.0`, **zero decode LUT**) + `1× FP16` scale per 128-dim row. Compresses all 160,003,584 rows in **10.3s** (`17.3M rows/s` on RTX 4080).

---

## Quick Start

### 1. Environment

Requires Python 3.11+, NVIDIA GPU (Ada / Ampere / Hopper, CUDA 12), and PyTorch with CUDA 12 support (plus `transformers` with `qwen4_moe` support):

```bash
git clone https://github.com/smurz/qwen4-e8-cuda.git
cd qwen4-e8-cuda
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Pre-Compressed Weights from Hugging Face (Recommended)

Ready-to-run weights for all four profiles (+ native MTP block) are hosted at **[`mur3ai/Qwen4-35B-A3B-E8-CUDA`](https://huggingface.co/mur3ai/Qwen4-35B-A3B-E8-CUDA)** — download **only the tier you need**:

```bash
# 17.87 GB — Best zero-calibration quality (ARC 93.36%, GSM8K 97.5%, 51-59 tok/s)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_tensors/*" "ngram_e8_1bit_*"

# 16.72 GB — Fastest high-quality LDLQ 2-bit mode (72-77 tok/s, HumanEval 85.4%, GSM8K 95.0%)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_ldlq_2bit/*" "moe_tensors/mtp_*" "ngram_c1.bin" "ngram_scales.bin"

# 13.84 GB — Ultra-compact 8.23x mode (71-74 tok/s, fits 16 GB RAM laptops)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_ldlq_2bit/*" "moe_tensors/mtp_*" "ngram_e8_1bit_*"

# 23.31 GB — Maximum near-lossless 3-bit precision (HumanEval 92.7%, MMLU 82.42%, GSM8K 97.5%)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_tensors/*" "ngram_c1.bin" "ngram_c2.bin" "ngram_scales.bin"
```

### 2b. Or Compress `Qwen/Qwen4-35B-A3B` Yourself (Streaming Shard-by-Shard)

Streams each shard from Hugging Face, compresses on GPU, and deletes temporary shards automatically (~10 GB temporary disk):

```bash
# Step 1: Compress main 40-layer model + 160M N-gram into progressive 3-bit / 2-bit (22.95 GB)
python compress_qwen4.py --profile e8_3bit

# Step 2: Download & compress native 1-layer MTP speculative block (356 MB -> unlocks 50-77 tok/s!)
python compress_mtp.py

# Step 3 (10 seconds): Compress 160M N-gram -> 2.88 GB 1.125-bit E8 (unlocks --quality-mode 17gb!)
python compress_ngram_1bit.py --scale-mode fp16_128

# Step 4 (optional, ~25 min total): Collect Hessians & build Block-8 LDLQ 2-bit MoE (unlocks 16gb & 13gb!)
python collect_hessian_router.py --n-chunks 96 --seq-len 512 --batch-size 8
python compress_moe_ldlq_2bit.py --damp-gu 0.015 --damp-dn 0.03
```

### 3. Interactive Chat (MTP Speculative + PhaseAttn 32K + `.phasepkt`)

```bash
# 22.95 GB near-lossless 3-bit (51-57 tok/s)
python chat_qwen4_e8.py --quality-mode 3bit

# 17.51 GB zero-calibration sweet spot (51-59 tok/s, 2.88 GB N-gram in RAM in 2s!)
python chat_qwen4_e8.py --quality-mode 17gb

# 16.36 GB LDLQ 2-bit speed/quality balance (72-77 tok/s!)
python chat_qwen4_e8.py --quality-mode 16gb

# 13.48 GB ultra-compact 8.23x mode (71-74 tok/s, fits 16 GB RAM!)
python chat_qwen4_e8.py --quality-mode 13gb
```

Inside chat, use `/save session.phasepkt` and `/load session.phasepkt` to save/restore full compressed 32K context (PhaseAttn KV archive + Frontier + 30 DeltaNet states + PLE + MTP) with **zero re-prefill tokens**.

### 4. Reproducing Benchmarks

```bash
# Verify CUDA kernel unit tests
python test_e8_cuda_kernels.py

# WikiText-2 Perplexity sweep
python eval_ppl_quality.py --sweep --n-chunks 24 --seq-len 512 --batch-size 8
python eval_ppl_quality.py --eval-ldlq-suite --n-chunks 24 --seq-len 512 --batch-size 8

# Downstream benchmarks (ARC-Challenge, MMLU, HumanEval pass@1, GSM8K)
python run_benchmarks.py --suite mcq --modes "3bit,17gb,16gb,13gb"
python run_benchmarks.py --suite gen --modes "3bit,17gb,16gb,13gb" --n-he 41 --n-gsm 40
```

---

## Repository Structure

| File | Description |
|---|---|
| `e8_codec.py` | GPU FWHT + power-companded `E8S` 2-bit + `E8R` +1-bit + zero-LUT algebraic `E8-Voronoi` 4-bit codec |
| `nvrtc_loader.py` | Zero-dependency Windows & Linux NVRTC JIT compiler + CUDA Driver API + zero-copy host pointer mapper |
| `e8_cuda_kernels.py` | 13 core `sm_89` CUDA kernels (44 KB SMEM factorized E8 MoE, DeltaNet, Conv1d, RMSNorm, HyperConnections, Split-K GQA) |
| `phase_mtp_kernels.py` | 19 unified CUDA kernels (PhaseAttn `phase_q2`/`phase_e8` 32K KV, batched MTP MoE/DeltaNet/rollback, INT4 draft `lm_head`, W8A16 backbone, 1-launch 1.125-bit $E_8$ N-gram decoder) |
| `qwen4_e8_runtime.py` | Main loader, W8A16 backbone fusion, VRAM-safe auto-slab LRU cache, async `copy_stream` promotion, OS N-gram prewarm |
| `qwen4_cudagraph.py` | Full 40-layer single-token (`B=1`) static `CUDAGraph` decoder |
| `qwen4_mtp_phase.py` | 4-graph native Qwen4 MTP speculative decoder + PhaseAttn 32K biphasic KV cache + `.phasepkt` serialization |
| `chat_qwen4_e8.py` | Interactive streaming CLI chat with `/save` and `/load` `.phasepkt` support |
| `compress_qwen4.py` | Streaming shard-by-shard `Qwen4-35B-A3B` compressor (`e8_3bit` / `e8_hybrid` / `e8_2bit`) |
| `compress_mtp.py` | Parallel HTTP-Range native MTP block compressor (`1.72 GB → 356 MB`) |
| `compress_ngram_1bit.py` | Fused-CUDA 160M-row N-gram compressor (`8.32 GB → 2.88 GB` in 10.3s) |
| `collect_hessian_router.py` | FWHT-basis MoE Hessian ($\tilde{H}_{\text{gu}}, \tilde{H}_{\text{dn}}$) & Router-Zipf statistics collector |
| `compress_moe_ldlq_2bit.py` | Exact Block-8 Hessian-LDLQ `E8S` 2-bit MoE compressor (`32.2B` params → `9.06 GB`) |
| `eval_ppl_quality.py` | Batched WikiText-2 Perplexity & generation quality evaluator |
| `run_benchmarks.py` | Reproducible ARC-Challenge, MMLU, HumanEval (`pass@1`), and GSM8K harness |
| `results/` | Raw JSON benchmark outputs for `3bit`, `17gb`, `16gb`, and `13gb` |

---

## Related Work & Acknowledgments

- **Hadamard + $E_8$ & LDLQ quantization** builds directly on [QuIP#](https://arxiv.org/abs/2402.04396) (Cornell University, ICML 2024).
- **Concurrent $E_8$ Qwen4 projects:** [Formic V2 Flash](https://huggingface.co/Ulycorp/Formic-V2-Flash) (LUMEN E8 + Block-8 LDLQ + FE8 entropy coding, `24.5 GB`) and [Orinfer E8P Q4A8 HQ](https://huggingface.co/immiq/Qwen4-35B-A3B-Orinfer-E8P-Q4A8-HQ) (`31.3 GB`). Our project explores fixed-width companded `E8S+E8R`, zero-LUT `1.125-bit` spherical $E_8$ N-gram compression (`2.88 GB`), and a self-contained NVRTC Windows/Linux 12 GB VRAM runtime with native MTP + PhaseAttn 32K.
- **PhaseAttn KV compression & `.phasepkt`** adapts the biphasic `phase_q2` + Conway–Sloane `phase_e8` design from [phase-attn](https://github.com/jacksonjp0311-gif/phase-attn) into native fused CUDA split-K attention kernels.

## License

MIT License — see [LICENSE](LICENSE). Base `Qwen/Qwen4-35B-A3B` weights are released by Alibaba Qwen under Apache-2.0.
