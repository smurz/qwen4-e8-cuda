# qwen4-e8-cuda

**Run `Qwen/Qwen4-35B-A3B` (`111 GB` BF16 → `10.8 – 23.0 GB`) at `51 – 75 tok/s` on a single 12 GB consumer GPU — including 100% ALL-40-LAYER VRAM modes (`11gb_leech` / `14gb_leech`, ZERO PCIe offload, `72+ tok/s` from token #1, Windows & Linux, zero `nvcc` required).**

`qwen4-e8-cuda` is a custom **FWHT + 8D $E_8$ & 24D Leech ($\Lambda_{24}$) lattice quantization codec** and **zero-dependency NVRTC CUDA inference engine** built specifically for the hybrid `Qwen4-35B-A3B` architecture (30 GatedDeltaNet + 10 Full Attention + 256-expert MoE + 160M-row N-gram PLE + native 1-layer MTP speculative head).

---

## What's New in v2.2 — 100% All-VRAM 38-Bit Asymmetric Leech (`L24A-38`, `1.583 bpp`)

- **38-Bit Asymmetric Radial-Shell Odd-Leech MoE Codec (`L24A-38`, `1.5833 bpp`, `6.41 GB`):** Compresses all **40/40 MoE layers (`10,240` experts, `32.2B` params)** down to **`6.406 GB`** using 22 odd Leech multisets ($m \le 7$) across 4 asymmetric radial shells (`[15, 22, 22, 15]` = `65,050,080 < 2^{26}` shapes) $\times$ `4,096` Extended Binary Golay $\mathcal{G}_{24}$ codewords + per-expert 4-bin Lloyd-Max radial scales + Block-8 Hessian-LDLQ directly from true BF16 (`Avg gate_up H_rel = 0.2222`, `Avg down H_rel = 0.2435`).
- **100.0% All-40-Layer VRAM on a Single 12 GB GPU (`ZERO` PCIe Offload, `0 GB` Pinned MoE RAM!):** All `10,240/10,240` MoE experts fit permanently in `6.41 GB` VRAM (`9.10 GB` alloc / `9.89 GB` reserved incl. `W8A16` backbone + `MTP` + `PhaseAttn-Leech24 128K`!) — zero warmup, zero PCIe traffic, zero `copy_stream` stalls, `8.9s` cold load time, **`507 tok/s`** prefill, and **`66 – 73 tok/s`** sustained MTP `K=2` decode from token #1!
  - **`11gb_leech` (`10.83 GB`, `11.19 GB` w/ MTP, `10.25×` compression!):** **`85.4%` HumanEval `pass@1`** (`35/41`, ties `16gb_leech` and `17gb`!) at **`72.1 tok/s`**, **`87.9%` ARC-Challenge**, **`73.4%` MMLU**, **`70.0%` GSM8K** (`65.9 tok/s`), **`PPL = 11.58`**, loads in **`8.9s`**.
  - **`14gb_leech` (`13.71 GB`, `14.07 GB` w/ MTP, `8.10×` compression):** **`76.6%` MMLU** (beats `16gb` and `13gb_leech`!), **`80.5%` HumanEval `pass@1`** at **`72.6 tok/s`**, **`87.5%` ARC-Challenge**, **`70.0%` GSM8K** (`65.9 tok/s`), **`PPL = 11.06`**.
- **5 Fused `sm_89` Pure-32-Bit `L24A-38` CUDA Kernels** ([leech24_1p5_cuda_kernels.py](leech24_1p5_cuda_kernels.py)): Only **`3.2 KB`** static SMEM, zero 64-bit integer math (`__umulhi` only, 5-step binary search), ILP=2 single-token (`4.92 ms / 40L`), and zero-spill unrolled batched MTP `B=3` (**`7.17 ms / 40L`** — `2.28×` faster than naive batched indexing!), with seamless LRU fallback on 8 GB GPUs.

## Highlights from v2.0 – v2.1 — 48-Bit 24D Leech (`L24S`) & `PhaseAttn-Leech24`

- **24D Algebraic Odd-Leech MoE Codec (`L24S`, `2.250 bpp`, `9.07 GB`):** Replaces 8D $E_8$ in the 2-bit MoE layers with an exact **48-bit algebraic spherical Leech lattice ($\Lambda_{24}$)** codec (`173` odd multisets $m \le 14$ = `68.72B` shapes $\times$ `4,096` Extended Binary Golay $\mathcal{G}_{24}$ codewords + `6-bit` per-24D radial gain, `3×8`-tiled for Block-8 Hessian-LDLQ) — **only `+13 MB` larger than 2-bit $E_8$ (`9.07 GB` vs `9.06 GB`), yet `-30.1%` lower functional MoE MSE vs v1.0**!
  - **`19gb_leech` (`18.94 GB`):** **`PPL = 9.73`** (only `+0.21` above `23 GB` 3-bit!), **`87.8%` HumanEval `pass@1`**, **`95.0%` GSM8K**, **`51 – 54 tok/s`** (faster than 3-bit on HumanEval!).
  - **`16gb_leech` (`16.38 GB`):** **`PPL = 9.83`** — **beats the 3-bit MoE `17gb` tier (`9.99`) while being `1.14 GB` smaller** (`-0.44 PPL` vs v1.0 `16gb`!), **`78.9%` MMLU**, **`85.4%` HumanEval**, **`95.0%` GSM8K**, **`52 – 54 tok/s`**.
  - **`13gb_leech` (`13.50 GB`, `8.22×` compression):** **`PPL = 10.26`** — **beats v1.0 `16gb` (`10.27`) while saving `2.88 GB`**, **`97.5%` GSM8K** (ties `23 GB` 3-bit!), **`82.9%` HumanEval** (`+4.9%` vs v1.0 `13gb`), **`51 – 53 tok/s`**, fits 16 GB RAM laptops.
- **5 Fused `sm_89` Algebraic Leech CUDA Kernels** ([leech24_cuda_kernels.py](leech24_cuda_kernels.py)): Exploits $\mathcal{G}_{24}$ linearity (`s_glo[64] ^ s_ghi[64]` = **256-byte** Golay table instead of 16 KB!), fits all combinadic unranking + metadata + FP16 activations into **`14.5 – 18.5 KB` shared memory** (`100%` occupancy, zero register spills, zero divisions, ILP=2 interleaved decoding), with native batched MTP (`B=1..4`) and **`1.6×` faster GPU prefill** (`471 tok/s` vs `294 tok/s` for `E8S`).
- **True-BF16 Streaming Upgrade for Fast `E8S` Modes (`16gb` & `13gb`):** Re-compressed `moe_ldlq_2bit/` directly from unquantized BF16 (`--source bf16`, eliminating v1.0's 3-bit double-quantization floor) → **`16gb` PPL `10.27 → 10.12`**, **`13gb` PPL `10.82 → 10.60`** (`MMLU 74.2% → 77.0%`, `HumanEval 78.0% → 80.5%`), keeping full **`69 – 75 tok/s`** sustained decode speed!
- **PhaseAttn-Leech24 KV Cache (`--kv-mode leech24`, default!)** ([phase_leech24_kernels.py](phase_leech24_kernels.py)): Upgrades the biphasic long-context KV archive from 1D `phase_q2` + 8D `phase_e8` (`108 B/head`) to **full H256 FWHT + 24D Algebraic Leech `L24-Mix24`** (`13.96M` unit-sphere $\Lambda_{24}$ points: odd `m=2,3` $\cup$ even dodecads/octads/pairs + 4-bit per-chunk radial gains, `114 B/head` = `2.51 KB/tok` across 11 FullAttn+MTP layers → **`128K` in `~370 MB` VRAM**, **`1M` in `~2.89 GB`**):
  - **Quality (real 4K Qwen4 archive across all 10 FullAttn layers):** **`-31.1%` Key MSE**, **`-33.9%` attention logit MSE**, **`-28.4%` softmax KL**, **`-25.3%` biphasic output MSE**; passes **8.3K Needle-in-a-Haystack** deep inside the compressed archive!
  - **Speed (v3 templated zero-spill GQA-8×B kernel, `24×` decode reuse):** **`2.01×` faster attention at 32K** (`+32%` full-model `tok/s`: `21.6 → 28.6 tok/s`) and **`2.22×` faster attention at 128K** (`+66%` full-model `tok/s`: `9.4 → 15.6 tok/s`), with zero overhead on short context (`--kv-mode e8` preserved for legacy `.phasepkt` v1 compatibility).

---

## Highlights

- **Nine unified lattice compression tiers** from a single directory (`4.8×` to **`10.25×`** smaller than `111 GB` BF16):
  - **`3bit` (`22.95 GB`, zero calibration):** Near-lossless — **`97.5%` GSM8K**, **`92.7%` HumanEval `pass@1`** (`0` assertion failures), **`93.4%` ARC-Challenge**, **`82.4%` MMLU**, **`51 – 57 tok/s`**.
  - **`19gb_leech` (`18.94 GB`, 24D Leech `L24S` + 3b NG):** **`PPL = 9.73`**, **`87.8%` HumanEval**, **`95.0%` GSM8K**, **`51 – 54 tok/s`**.
  - **`17gb` (`17.51 GB`, zero calibration):** Progressive 3-bit MoE + **1.125-bit zero-LUT spherical $E_8$ N-gram** (`40.96 GB → 2.88 GB`, `14.2×`!) — **`93.4%` ARC-Challenge**, **`97.5%` GSM8K**, **`80.9%` MMLU**, **`51 – 59 tok/s`**.
  - **`16gb_leech` (`16.38 GB`, 24D Leech `L24S` + 2b NG):** Best quality-per-GB sweet spot — **`PPL = 9.83`**, **`78.9%` MMLU**, **`85.4%` HumanEval**, **`95.0%` GSM8K**, **`52 – 54 tok/s`** (`7,234`-slot GPU MoE slab!).
  - **`16gb` (`16.36 GB`, BF16 E8S-LDLQ + 2b NG):** Maximum 2-bit speed — **`70 – 75 tok/s`** (`7,331`-slot GPU MoE slab), **`PPL = 10.12`**, **`95.0%` GSM8K**.
  - **`14gb_leech` (`13.71 GB`, 100% ALL-VRAM `L24A-38` + 2b NG):** **100% all-40-layer VRAM on 12 GB GPU** (`0 GB` pinned MoE RAM, ZERO PCIe!) — **`76.6%` MMLU**, **`80.5%` HumanEval** at **`66 – 73 tok/s`** from token #1, **`PPL = 11.06`**.
  - **`13gb_leech` (`13.50 GB`, 24D Leech `L24S` + 1.125b NG):** Best ultra-compact quality (`8.22×`) — **`PPL = 10.26`**, **`97.5%` GSM8K**, **`82.9%` HumanEval**, **`51 – 53 tok/s`**, fits 16 GB RAM!
  - **`13gb` (`13.48 GB`, BF16 E8S-LDLQ + 1.125b NG):** Fast ultra-compact `8.23×` mode — **`69 – 73 tok/s`**, **`PPL = 10.60`**, loads in **9.3s**.
  - **`11gb_leech` (`10.83 GB`, 100% ALL-VRAM `L24A-38` + 1.125b NG):** **`10.25×` compression + 100% all-40-layer VRAM on 12 GB GPU** (`0 GB` pinned MoE RAM!) — **`85.4%` HumanEval `pass@1`** at **`66 – 72 tok/s`** from token #1, **`87.9%` ARC**, loads in **`8.9s`**!
- **48 custom runtime-compiled CUDA kernels** (`nvrtc64_120_0.dll` / `libnvrtc.so.12`, **no `nvcc` or Visual Studio required**):
  - **8D $E_8$** persistent 44 KB SMEM factorized MoE kernels + **24D Leech `L24S`** 14.5 KB SMEM (48-bit) + **24D Leech `L24A-38`** 3.2 KB SMEM pure-32-bit (38-bit, 100% all-VRAM!) MoE kernels, all with **zero-copy PCIe fallback** and lock-free async `copy_stream` LRU promotion.
  - **Group-128 W8A16 fused backbone** (`QKVZBA`, `QKV`, `SharedExpert`, `HyperConnections`) saving `+2.3 GB` VRAM for extra MoE slab slots.
  - **Native Qwen4 1-layer MTP speculative decoding** captured in 4 static `torch.cuda.CUDAGraph`s (`mtp_graph`, `verify_graph`, `fill_mtp_kv_graphs`, `rollback_graphs`) with exact DeltaNet/Conv1d/PLE rollback and a `1.17 ms` INT4 draft `lm_head`.
  - **PhaseAttn-Leech24 Biphasic KV cache (128K default, up to 1M tokens!)** — H256 FWHT + 2-stage 24D Leech `L24-Mix24` Keys (`2.31 bpe`) + 1-stage `L24-Mix24` Values (`1.25 bpe`) + exact 512-token BF16 working-memory frontier across only the 10 FullAttn + 1 MTP layers (`2.70 KB/tok` total incl. metadata, while the 30 GatedDeltaNet layers stay O(1) constant `63 MB`!): **`32K` in `~101 MB`**, **`128K` in `~370 MB`**, **`256K` in `~0.73 GB`**, **`512K` in `~1.45 GB`**, and full native **`1M` context in `~2.89 GB` VRAM** (vs `22.5 GB` BF16!) + zero-re-prefill `.phasepkt` v2 binary context snapshots. **`2.22×` faster attention & `-25.3%` MSE vs v1.0 `phase_e8` at 128K!**
  - **1-launch zero-LUT analytical 1.125-bit $E_8$ + H128 FWHT** CUDA kernel for 160M-row PLE N-gram decoding (`288 B/token` upload).

---

## Benchmarks (RTX 4080 Laptop 12 GB, Windows 11, Greedy `temp=0`, Thinking OFF)

All downstream scores were measured locally with [run_benchmarks.py](run_benchmarks.py) (raw outputs in [`results/`](results/)), and perplexity on official held-out `wikitext-2-raw-v1` (12,264 tokens) with [eval_ppl_quality.py](eval_ppl_quality.py). (ARC-Challenge `256`; MMLU `256` / 12 subj.; HumanEval `41`; GSM8K `40`.)

### Quality vs. Original BF16

| Mode | Size | PPL | ARC | MMLU | HumanEval | GSM8K |
|---|---:|---:|---:|---:|---:|---:|
| *BF16 (ref)* | *111 GB* | *~9.1–9.3* | *~93–95%* | *~83–85%* | *~90–95%* | *~94–96%* |
| **`3bit`** | 22.95 GB | **9.53** | **93.4%** | **82.4%** | **92.7%**\* | **97.5%** |
| **`19gb_leech`** | 18.94 GB | **9.73** | **91.0%** | **77.0%** | **87.8%** | **95.0%** |
| **`16gb_leech`** | 16.38 GB | **9.83** | **89.8%** | **78.9%** | **85.4%** | **95.0%** |
| **`17gb`** | 17.51 GB | **9.99** | **93.4%** | **80.9%** | **85.4%** | **97.5%** |
| **`16gb`** | 16.36 GB | **10.12** | **89.1%** | **74.6%** | **82.9%** | **95.0%** |
| **`13gb_leech`** | 13.50 GB | **10.26** | **90.6%** | **74.6%** | **82.9%** | **97.5%** |
| **`13gb`** | 13.48 GB | **10.60** | **90.2%** | **77.0%** | **80.5%** | **92.5%** |
| **`14gb_leech`** *(100% VRAM)* | 13.71 GB | **11.06** | **87.5%** | **76.6%** | **80.5%** | **70.0%** |
| **`11gb_leech`** *(100% VRAM)* | **10.83 GB** | **11.58** | **87.9%** | **73.4%** | **85.4%** | **70.0%** |

*\*On `3bit`, all 38 completed HumanEval tasks passed with **0 `AssertionError`s**; the 3 failures (`HumanEval/32, 132, 148`) were `SyntaxError`s caused by `max_new_tokens=320` truncating copied long docstrings (affecting all profiles identically — on `19gb_leech`, 36/38 non-truncated tasks passed; on `11gb_leech`, 35/38 passed!).*

### Footprint & Speed (MTP K=2, PhaseAttn-Leech24 128K default)

| Mode | Method | Disk (+MTP) | Ratio | MoE in 12 GB VRAM | Decode Speed | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| **`3bit`** | Data-free 3b $E_8$ MoE + 3b NG | 23.31 GB | 4.84× | 50% (5,000/10,240) | 51–57 tok/s | 10.1 GB |
| **`19gb_leech`** | BF16 **24D Leech `L24S`** + 3b NG | 19.29 GB | 5.86× | 71% (7,234/10,240) | **51–54 tok/s** | 10.0 GB |
| **`17gb`** | Data-free 3b $E_8$ MoE + 1.125b NG | 17.87 GB | 6.34× | 50% (5,000/10,240) | 51–59 tok/s | 10.1 GB |
| **`16gb_leech`** | BF16 **24D Leech `L24S`** + 2b NG | 16.73 GB | 6.78× | 71% (7,234/10,240) | **52–54 tok/s** | 10.0 GB |
| **`16gb`** | BF16 LDLQ 2b $E_8$ MoE + 2b NG | 16.72 GB | 6.78× | 72% (7,331/10,240) | **70–75 tok/s** | 10.1 GB |
| **`14gb_leech`** | BF16 **38-bit Leech `L24A-38`** + 2b NG | 14.07 GB | 8.10× | **100% (40/40L, 0 PCIe!)** | **66–73 tok/s** | **9.9 GB** |
| **`13gb_leech`** | BF16 **24D Leech `L24S`** + 1.125b NG | 13.85 GB | 8.22× | 71% (7,234/10,240) | **51–53 tok/s** | 10.0 GB |
| **`13gb`** | BF16 LDLQ 2b $E_8$ MoE + 1.125b NG | 13.84 GB | 8.23× | 72% (7,331/10,240) | **69–73 tok/s** | 10.1 GB |
| **`11gb_leech`** | BF16 **38-bit Leech `L24A-38`** + 1.125b NG | **11.19 GB** | **10.25×** | **100% (40/40L, 0 PCIe!)** | **66–72 tok/s** | **10.0 GB** |

### 2-Bit MoE Progression (`32.2B` Parameters → `9.06 – 9.07 GB`, `2.25 bpp`)

| 2-Bit MoE Method | 40-Layer Real BF16 MoE Rel Err | `+ 3b NG` PPL (`18.9 GB`) | `+ 2b NG` PPL (`16.4 GB`) | `+ 1.125b NG` PPL (`13.5 GB`) |
|---|---:|---:|---:|---:|
| Data-free RTN `E8S` 2-bit | — | — | `10.7911` | `11.2744` |
| v1.0 Block-8 LDLQ `E8S` (from 3b $E_8$) | `0.4103` | — | `10.2728` | `10.8239` |
| v2.0 Block-8 LDLQ `E8S` (from **true BF16**) | `0.3880` (`-10.6%` MSE) | `10.0555` | `10.1245` (`-0.148`) | `10.6005` (`-0.223`) |
| **v2.0 Block-8 LDLQ 24D Leech `L24S` (from true BF16)** | **`0.3431` (`-30.1%` MSE!)** | **`9.7348`** | **`9.8332` (`-0.440`!)** | **`10.2585` (`-0.565`!)** |

*40-layer functional MoE output error measured on real ARC-Challenge activations directly against original BF16 weights (`3bit` reference = `0.2184`; `L24S` beats both `E8S` variants on 40/40 layers and even beats `3bit` on Layer 11: `0.1428` vs `0.1577`).*

---

## Codec Architecture

Every weight tensor is rotated by an exact orthonormal **Fast Walsh-Hadamard Transform (FWHT)** (`fwht(fwht(x)) == x`) and quantized directly onto the 8D **$E_8$** or 24D **Leech ($\Lambda_{24}$)** lattice with **fixed-width codes (zero entropy coding overhead)**:

1. **Backbone, Embeddings & `lm_head` (`4.25 bpp`, `1.54 GB`):** Single-stage algebraic Conway–Sloane **$E_8 / 16 E_8$ Voronoi 4-bit** (`int32` packed + `fp16` block-64 scale, **zero LUT**, `rel_err = 0.0853`).
2. **MoE Experts (`3.25 bpp` / `2.25 bpp`, `13.09 GB` / `9.06–9.07 GB`):**
   - **8D $E_8$ Stage 1 (`E8S` 2-bit):** Bennett power-companded spherical $E_8$ (`r^0.85`, 4,096 norm-sorted shapes × 16 `[8,4,4]` extended Hamming signs = 65,536 points). Inverse companding is pre-baked into the decode LUT (`rel_err = 0.2949`).
   - **8D $E_8$ Stage 2 (`E8R` +1-bit progressive residual):** 256 symmetric $E_8$ points (`240` minimal roots + `16` axis-2 vectors, 2 KB LUT) reaching `rel_err = 0.1644`.
   - **Block-8 Hessian-LDLQ `E8S` (`moe_ldlq_2bit/`, `9.06 GB`):** Exact block-$8\times 8$ Cholesky LDLQ ($H_d = L_{\text{blk}} D_{\text{blk}} L_{\text{blk}}^\top$) directly from true BF16 weights using layer-shared $\tilde{H}_{\text{gu}}$ (`[40, 2048, 2048]`) and per-expert router-weighted $\tilde{H}_{\text{dn}}$ (`[40, 256, 512, 512]`). Keeps the exact `(c1, scales)` layout for `69–75 tok/s`.
   - **24D Algebraic Spherical Odd-Leech (`L24S`, `moe_leech24_2bit/`, `9.07 GB`, exact `2.250 bpp`):**
     - **48-bit shape (`2.000 bpp`):** All `157` odd Leech multisets of shells $m=2..13$ + top `16` of $m=14$ (`173` multisets = `68,719,442,440` shapes, `99.99995%` of $2^{36}$) $\times$ `4,096` Extended Binary Golay $\mathcal{G}_{24}$ codewords (`2^{12}`).
     - **6-bit per-24D radial gain (`0.250 bpp`):** 16×6-bit packed into 3×`int32` + per-expert `fp16` `[g_lo, g_step]`.
     - **3×8 tiling + Block-8 Hessian-LDLQ:** Packs `3 output rows × 8 input cols = 24D`, aligning natively with `K ∈ {512, 2048}` and Block-8 LDLQ (`<0.2%` row padding).
     - **Zero-division, zero-spill GPU decoding:** Precomputed `__umul64hi` / `__umulhi` magic multipliers, 6 nested `uint32` bitmasks (`m1..m6`), 256-byte linear Golay parity split (`s_glo[64] ^ s_ghi[64]`), and one-XOR sign extraction (`neg_mask = cw ^ m1 ^ m2 ^ m3 ^ m4 ^ m5 ^ m6`) fitting in `14.5 – 18.5 KB` SMEM with `0.00e+00` bit-exact roundtrip.
   - **38-Bit Asymmetric Radial-Shell Odd-Leech (`L24A-38`, `moe_leech24_1p5bit/`, `6.41 GB`, `1.5833 bpp`, 100% ALL-VRAM!):**
     - **Asymmetric shell packing:** Packs 4 radial shells (`15` multisets $m \le 6$ for inner/outer bins 0 & 3; `22` multisets $m \le 7$ for central bins 1 & 2 -> `65,050,080 < 2^{26}` shapes) $\times$ `4,096` $\mathcal{G}_{24}$ codewords (`2^{12}`) = exact **38 bits** (`32-bit` `codes_lo` + `6-bit` packed `codes_hi6`) + per-tile-row `fp16` RMS scale + per-expert 4-bin Lloyd-Max `g_lut`.
     - **Pure 32-bit `3.2 KB` SMEM GPU decoding:** Zero 64-bit integer arithmetic (`__umulhi` only, 5-step binary search), zero-spill unrolled batched MTP `B=3` (`7.17 ms / 40L` — `2.28×` faster than dynamic indexing!), and **100%-VRAM all-resident preload** (`0 GB` pinned MoE RAM, ZERO PCIe offload, `9.1 GB` alloc on 12 GB GPUs!).
3. **160M-Row N-gram PLE Table (`40.96 GB → 8.32 GB / 5.76 GB / 2.88 GB`):**
   - **`1.125 bpp` (`2.880 GB`):** Analytical **256-point unit-sphere $E_8$** (`112` Type-A roots + `128` Type-B even-parity roots + `16` 8D orthoplex axes — all unit norm `1.0`, **zero decode LUT**) + `1× FP16` scale per 128-dim row. Compresses all 160,003,584 rows in **10.3s**.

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

Ready-to-run weights for all nine profiles (+ native MTP block) are hosted at **[`mur3ai/Qwen4-35B-A3B-E8-CUDA`](https://huggingface.co/mur3ai/Qwen4-35B-A3B-E8-CUDA)** — download **only the tier you need**:

```bash
# 11.19 GB — 100% ALL-40L VRAM on 12 GB GPU (10.25x, 0 PCIe, HumanEval 85.4%, 66-72 tok/s from token #1!)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_leech24_1p5bit/*" "moe_tensors/mtp_*" "ngram_e8_1bit_*"

# 14.07 GB — 100% ALL-40L VRAM on 12 GB GPU + 2b NG (8.10x, 0 PCIe, MMLU 76.6%, 66-73 tok/s from token #1!)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_leech24_1p5bit/*" "moe_tensors/mtp_*" "ngram_c1.bin" "ngram_scales.bin"

# 16.73 GB — Best 2-bit quality/size sweet spot: 24D Leech L24S + 2b NG (PPL 9.83, MMLU 78.9%, 52-54 tok/s)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_leech24_2bit/*" "moe_tensors/mtp_*" "ngram_c1.bin" "ngram_scales.bin"

# 13.85 GB — Best ultra-compact 8.22x mode: 24D Leech L24S + 1.125b NG (PPL 10.26, GSM8K 97.5%, fits 16 GB RAM!)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_leech24_2bit/*" "moe_tensors/mtp_*" "ngram_e8_1bit_*"

# 19.29 GB — Highest-quality 2-bit MoE: 24D Leech L24S + 3b NG (PPL 9.73, HumanEval 87.8%, 51-54 tok/s)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_leech24_2bit/*" "moe_tensors/mtp_*" "ngram_c1.bin" "ngram_c2.bin" "ngram_scales.bin"

# 16.72 GB — Maximum decode speed: BF16 E8S-LDLQ + 2b NG (70-75 tok/s, PPL 10.12, GSM8K 95.0%)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_ldlq_2bit/*" "moe_tensors/mtp_*" "ngram_c1.bin" "ngram_scales.bin"

# 13.84 GB — Fastest ultra-compact 8.23x mode: BF16 E8S-LDLQ + 1.125b NG (69-73 tok/s, fits 16 GB RAM!)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_ldlq_2bit/*" "moe_tensors/mtp_*" "ngram_e8_1bit_*"

# 17.87 GB — Best zero-calibration quality: 3-bit E8 MoE + 1.125b NG (ARC 93.4%, GSM8K 97.5%, 51-59 tok/s)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_tensors/*" "ngram_e8_1bit_*"

# 23.31 GB — Maximum near-lossless 3-bit precision (HumanEval 92.7%, MMLU 82.4%, GSM8K 97.5%)
hf download mur3ai/Qwen4-35B-A3B-E8-CUDA --local-dir qwen4_35b_e8_3bit \
  --include "*.json" "*.py" "tiktoken.model" "backbone.safetensors" "mtp_backbone.safetensors" \
  "moe_tensors/*" "ngram_c1.bin" "ngram_c2.bin" "ngram_scales.bin"
```

### 2b. Or Compress `Qwen/Qwen4-35B-A3B` Yourself (Streaming Shard-by-Shard)

Streams directly from Hugging Face and compresses on GPU:

```bash
# Step 1: Compress main 40-layer model + 160M N-gram into progressive 3-bit / 2-bit (22.95 GB)
python compress_qwen4.py --profile e8_3bit

# Step 2: Download & compress native 1-layer MTP speculative block (356 MB -> unlocks 51-75 tok/s!)
python compress_mtp.py

# Step 3 (10 seconds): Compress 160M N-gram -> 2.88 GB 1.125-bit E8 (unlocks 17gb / 13gb / 13gb_leech!)
python compress_ngram_1bit.py --scale-mode fp16_128

# Step 4 (optional): Collect Hessians & build BF16-sourced 2-bit E8S and/or 24D Leech L24S MoE!
python collect_hessian_router.py --n-chunks 96 --seq-len 512 --batch-size 8
python compress_moe_ldlq_2bit.py --source bf16 --damp-gu 0.015 --damp-dn 0.03 --resume
python compress_moe_leech24.py --damp-gu 0.015 --damp-dn 0.03 --n-radii 6 --resume
python compress_moe_leech24_1p5bit.py --damp-gu 0.015 --damp-dn 0.03 --resume
```

### 3. Interactive Chat (MTP Speculative + PhaseAttn-Leech24 128K + `.phasepkt`)

```bash
# 100% ALL-40L VRAM on 12 GB GPU (ZERO PCIe, 0 GB pinned MoE RAM, 66-73 tok/s from token #1!)
python chat_qwen4_e8.py --quality-mode 11gb_leech   # 10.83 GB (10.25x), HumanEval 85.4%, loads in 8.9s!
python chat_qwen4_e8.py --quality-mode 14gb_leech   # 13.71 GB (8.10x), MMLU 76.6%, PPL 11.06

# 24D Leech L24S 2-bit modes (best quality-per-GB)
python chat_qwen4_e8.py --quality-mode 16gb_leech   # 16.38 GB, PPL 9.83, MMLU 78.9%, 52-54 tok/s
python chat_qwen4_e8.py --quality-mode 13gb_leech   # 13.50 GB, PPL 10.26, GSM8K 97.5%, fits 16 GB RAM!
python chat_qwen4_e8.py --quality-mode 19gb_leech   # 18.94 GB, PPL 9.73, HumanEval 87.8%

# Maximum 2-bit decode speed: BF16 E8S-LDLQ (16.36 GB, 70-75 tok/s) / compact (13.48 GB, 69-73 tok/s)
python chat_qwen4_e8.py --quality-mode 16gb
python chat_qwen4_e8.py --quality-mode 13gb

# Zero-calibration 3-bit modes (22.95 GB / 17.51 GB)
python chat_qwen4_e8.py --quality-mode 3bit
python chat_qwen4_e8.py --quality-mode 17gb
```

Inside chat, use `/save session.phasepkt` and `/load session.phasepkt` to save/restore full compressed context (PhaseAttn KV archive + Frontier + 30 DeltaNet states + PLE + MTP) with **zero re-prefill tokens**.

### 4. Reproducing Benchmarks

```bash
# Verify 8D E8 and 24D Leech (L24S & L24A-38) CUDA kernel unit tests
python test_e8_cuda_kernels.py
python leech24_codec.py
python leech24_cuda_kernels.py
python leech24_1p5_codec.py
python leech24_1p5_cuda_kernels.py

# WikiText-2 Perplexity sweep
python eval_ppl_quality.py --sweep --n-chunks 24 --seq-len 512 --batch-size 8

# Downstream benchmarks (ARC-Challenge, MMLU, HumanEval pass@1, GSM8K)
python run_benchmarks.py --suite mcq --modes "3bit,19gb_leech,17gb,16gb_leech,16gb,14gb_leech,13gb_leech,13gb,11gb_leech"
python run_benchmarks.py --suite gen --modes "3bit,19gb_leech,17gb,16gb_leech,16gb,14gb_leech,13gb_leech,13gb,11gb_leech" --n-he 41 --n-gsm 40
```

---

## Repository Structure

| File | Description |
|---|---|
| `e8_codec.py` | GPU FWHT + power-companded `E8S` 2-bit + `E8R` +1-bit + zero-LUT algebraic `E8-Voronoi` 4-bit codec |
| `leech24_codec.py` | Exact 48-bit Algebraic Spherical Odd-Leech (`L24S`) + $\mathcal{G}_{24}$ Golay + 6-bit gain codec (`2.250 bpp`, bit-exact roundtrip) |
| `leech24_1p5_codec.py` | Exact 38-bit Asymmetric Radial-Shell Odd-Leech (`L24A-38`, 22 multisets, 4 radial shells, `1.5833 bpp`, `6.41 GB` MoE = 100% VRAM!) |
| `nvrtc_loader.py` | Zero-dependency Windows & Linux NVRTC JIT compiler + CUDA Driver API + zero-copy host pointer mapper |
| `e8_cuda_kernels.py` | 13 core `sm_89` CUDA kernels (44 KB SMEM factorized E8 MoE, DeltaNet, Conv1d, RMSNorm, HyperConnections, Split-K GQA) |
| `leech24_cuda_kernels.py` | 5 fused `sm_89` 24D Leech `L24S` MoE CUDA kernels (256B linear Golay, 14.5–18.5 KB SMEM, ILP=2, single-token, batched MTP `B=1..4`, prefill matrix decode) |
| `leech24_1p5_cuda_kernels.py` | 5 fused `sm_89` pure-32-bit `L24A-38` MoE CUDA kernels (`3.2 KB` SMEM, ILP=2 `4.92 ms/40L` B=1, zero-spill `7.17 ms/40L` B=3 MTP, prefill decode) |
| `phase_leech24_kernels.py` | 6 fused `sm_89` **PhaseAttn-Leech24** KV-cache CUDA kernels (H256 + `L24-Mix24` online packer + templated zero-spill GQA-8×B 24×-reuse Split-K attention, `2.22×` faster & `-25.3%` MSE at 128K) |
| `phase_mtp_kernels.py` | 19 unified CUDA kernels (legacy PhaseAttn `phase_q2`/`phase_e8` KV, batched MTP MoE/DeltaNet/rollback, INT4 draft `lm_head`, W8A16 backbone, 1-launch 1.125-bit $E_8$ N-gram decoder) |
| `qwen4_e8_runtime.py` | Main loader (both $E_8$ and 24D Leech `L24S`), W8A16 backbone fusion, VRAM-safe auto-slab LRU cache, async `copy_stream` promotion, OS N-gram prewarm |
| `qwen4_cudagraph.py` | Full 40-layer single-token (`B=1`) static `CUDAGraph` decoder ($E_8$ & `L24S`) |
| `qwen4_mtp_phase.py` | 4-graph native Qwen4 MTP speculative decoder ($E_8$ & `L24S`) + PhaseAttn 128K–1M biphasic KV cache + `.phasepkt` serialization |
| `chat_qwen4_e8.py` | Interactive streaming CLI chat with `/save` and `/load` `.phasepkt` support |
| `compress_qwen4.py` | Streaming shard-by-shard `Qwen4-35B-A3B` compressor (`e8_3bit` / `e8_hybrid` / `e8_2bit`) |
| `compress_mtp.py` | Parallel HTTP-Range native MTP block compressor (`1.72 GB → 356 MB`) |
| `compress_ngram_1bit.py` | Fused-CUDA 160M-row N-gram compressor (`8.32 GB → 2.88 GB` in 10.3s) |
| `collect_hessian_router.py` | FWHT-basis MoE Hessian ($\tilde{H}_{\text{gu}}, \tilde{H}_{\text{dn}}$) & Router-Zipf statistics collector |
| `compress_moe_ldlq_2bit.py` | Direct BF16 HTTP-Range streaming + Block-8 Hessian-LDLQ `E8S` 2-bit MoE compressor (`32.2B` params → `9.06 GB`) |
| `compress_moe_leech24.py` | Direct BF16 + Block-8 Hessian-LDLQ 48-bit 24D Algebraic Leech (`L24S`) MoE compressor (`32.2B` params → `9.07 GB`) |
| `compress_moe_leech24_1p5bit.py` | Direct BF16 + Block-8 Hessian-LDLQ 38-bit Asymmetric Leech (`L24A-38`) MoE compressor (`32.2B` params → `6.41 GB`, 100% VRAM!) |
| `eval_ppl_quality.py` | Batched WikiText-2 Perplexity & generation quality evaluator |
| `run_benchmarks.py` | Reproducible ARC-Challenge, MMLU, HumanEval (`pass@1`), and GSM8K harness |
| `results/` | Raw JSON benchmark outputs for all nine profiles |

---

## Related Work & Acknowledgments

- **Hadamard + $E_8$ & LDLQ quantization** builds directly on [QuIP#](https://arxiv.org/abs/2402.04396) (Cornell University, ICML 2024) and **24D Leech ($\Lambda_{24}$) lattice quantization** draws on Conway & Sloane's Golay-code construction (*Sphere Packings, Lattices and Groups*).
- **Concurrent $E_8$ Qwen4 projects:** [Formic V2 Flash](https://huggingface.co/Ulycorp/Formic-V2-Flash) (LUMEN E8 + Block-8 LDLQ + FE8 entropy coding, `24.5 GB`) and [Orinfer E8P Q4A8 HQ](https://huggingface.co/immiq/Qwen4-35B-A3B-Orinfer-E8P-Q4A8-HQ) (`31.3 GB`). Our project explores fixed-width companded `E8S+E8R`, exact 48-bit algebraic 24D Leech (`L24S`) on-the-fly CUDA GEMV, zero-LUT `1.125-bit` spherical $E_8$ N-gram compression (`2.88 GB`), and a self-contained NVRTC Windows/Linux 12 GB VRAM runtime with native MTP + PhaseAttn 128K–1M.
- **PhaseAttn KV compression & `.phasepkt`** adapts the biphasic `phase_q2` + Conway–Sloane `phase_e8` design from [phase-attn](https://github.com/jacksonjp0311-gif/phase-attn) into native fused CUDA split-K attention kernels.

## License

MIT License — see [LICENSE](LICENSE). Base `Qwen/Qwen4-35B-A3B` weights are released by Alibaba Qwen under Apache-2.0.
