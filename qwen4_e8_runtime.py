"""
Ultra-Fast Fused-CUDA Inference Runtime (v2) for FWHT + E8 Compressed Qwen4-35B-A3B.

Optimizations:
  1. Un-rotated Native BF16 Backbone (dequant_backbone=True):
     Decompresses E8-Voronoi 4-bit backbone ONCE at load time and applies inverse FWHT ONCE,
     eliminating all 425 per-token FWHT rotations on backbone linears + lm_head!
  2. Fused Sibling Backbone Projections:
     - DeltaNet (30L): fused QKVZBA [12352, 2048] GEMV + 1-launch CUDA conv1d_update_silu + 1-launch CUDA deltanet_step_norm
     - FullAttn (10L): fused QKV [9216, 2048] GEMV + CUDA RMSNorm + fast GQA SDPA (when kv_len <= 2048)
     - SharedExpert (40L): fused Gate+Up [1024, 2048] GEMV
     - HyperConnections (81x): fused Down+Inject [260, 8192] GEMV + CUDA grouped RMSNorm + CUDA hc_mix + CUDA hc_inject
  3. Flat GPU Slab LRU Cache + Persistent 44KB-SMEM Factorized E8S MoE CUDA Kernels:
     - ZERO torch.stack, ZERO intermediate BF16 MoE weights in VRAM!
     - Only 4 CUDA launches per MoE layer (~8.7 ms total across ALL 40 layers on RTX 4080!).
  4. Zero-copy mmap 160M-row N-gram PLE embedding (16 rows decoded per token).
"""

import argparse
import collections
import ctypes
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from e8_codec import E8GPUContext, fwht_last_dim
from e8_cuda_kernels import E8CudaKernels
from nvrtc_loader import CudaModule


# ---------------------------------------------------------------------------
# 1. Core E8 Compressed Modules
# ---------------------------------------------------------------------------

class E8Linear(nn.Module):
    def __init__(
        self,
        c1: torch.Tensor,
        scales: torch.Tensor,
        ctx: E8GPUContext,
        mode: str,
        gamma: float = 0.0,
        c2: torch.Tensor | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        dequant_resident: bool = False,
        w8_resident: bool = False,
        pk=None,
    ):
        super().__init__()
        self.ctx = ctx
        self.pk = pk
        self.mode = mode
        self.gamma = float(gamma)
        self.compute_dtype = compute_dtype
        self.out_features = c1.shape[0]
        self.in_features = c1.shape[1] * 8
        self.dequant_resident = dequant_resident
        self.w8_resident = False
        if dequant_resident:
            # Dequantize AND un-rotate via FWHT ONCE at load time!
            if w8_resident and pk is not None and (self.in_features % 256 == 0):
                q_parts, s_parts = [], []
                for st in range(0, self.out_features, 16384):
                    en = min(st + 16384, self.out_features)
                    c2_sl = c2[st:en] if c2 is not None else None
                    w_rot = ctx.decode_rotated(c1[st:en], scales[st:en], c2_sl, self.gamma, mode, out_dtype=compute_dtype)
                    w = fwht_last_dim(w_rot)
                    qi, qs = pk.quantize_w8_g128(w)
                    q_parts.append(qi)
                    s_parts.append(qs)
                self.register_buffer("w_i8", torch.cat(q_parts, dim=0).contiguous(), persistent=False)
                self.register_buffer("w_sc", torch.cat(s_parts, dim=0).contiguous(), persistent=False)
                self.weight = None
                self.w8_resident = True
            else:
                self.w_i8 = None
                self.w_sc = None
                if self.out_features <= 32768:
                    w_rot = ctx.decode_rotated(c1, scales, c2, self.gamma, mode, out_dtype=compute_dtype)
                    w = fwht_last_dim(w_rot)
                else:
                    parts = []
                    for st in range(0, self.out_features, 32768):
                        en = min(st + 32768, self.out_features)
                        c2_sl = c2[st:en] if c2 is not None else None
                        w_rot = ctx.decode_rotated(c1[st:en], scales[st:en], c2_sl, self.gamma, mode, out_dtype=compute_dtype)
                        parts.append(fwht_last_dim(w_rot))
                    w = torch.cat(parts, dim=0)
                self.register_buffer("weight", w.contiguous(), persistent=False)
            self.c1 = None
            self.scales = None
            self.c2 = None
        else:
            self.w_i8 = None
            self.w_sc = None
            self.weight = None
            self.register_buffer("c1", c1, persistent=False)
            self.register_buffer("scales", scales, persistent=False)
            if c2 is not None:
                self.register_buffer("c2", c2, persistent=False)
            else:
                self.c2 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w_i8 is not None:
            return self.pk.w8a16_linear(x.to(self.compute_dtype), self.w_i8, self.w_sc).to(x.dtype)
        if self.weight is not None:
            return F.linear(x.to(self.compute_dtype), self.weight).to(x.dtype)
        orig_dtype = x.dtype
        x_rot = fwht_last_dim(x.to(self.compute_dtype))
        if self.out_features <= 32768:
            w_rot = self.ctx.decode_rotated(
                self.c1, self.scales, self.c2, self.gamma, self.mode, out_dtype=self.compute_dtype
            )
            out = F.linear(x_rot, w_rot)
        else:
            chunks = []
            for st in range(0, self.out_features, 32768):
                en = min(st + 32768, self.out_features)
                c2_sl = self.c2[st:en] if self.c2 is not None else None
                w_rot = self.ctx.decode_rotated(
                    self.c1[st:en], self.scales[st:en], c2_sl, self.gamma, self.mode, out_dtype=self.compute_dtype
                )
                chunks.append(F.linear(x_rot, w_rot))
            out = torch.cat(chunks, dim=-1)
        return out.to(orig_dtype)


class E8Embedding(nn.Module):
    def __init__(
        self,
        c1: torch.Tensor,
        scales: torch.Tensor,
        ctx: E8GPUContext,
        mode: str,
        gamma: float = 0.0,
        c2: torch.Tensor | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.ctx = ctx
        self.mode = mode
        self.gamma = float(gamma)
        self.compute_dtype = compute_dtype
        self.num_embeddings = c1.shape[0]
        self.embedding_dim = c1.shape[1] * 8
        self.register_buffer("c1", c1, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        if c2 is not None:
            self.register_buffer("c2", c2, persistent=False)
        else:
            self.c2 = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        c1_sel = self.c1[input_ids]
        sc_sel = self.scales[input_ids]
        c2_sel = self.c2[input_ids] if self.c2 is not None else None
        w_rot = self.ctx.decode_rotated(c1_sel, sc_sel, c2_sel, self.gamma, self.mode, out_dtype=self.compute_dtype)
        return fwht_last_dim(w_rot)


class E8NgramEmbedding(nn.Module):
    """Zero-copy memmap N-gram PLE embedding: decodes only 16 rows per token via E8 + FWHT-128.
    Supports e8_3bit (8.32 GB), e8_2bit (5.76 GB), and ultra-compact e8_1bit (2.88 GB, 1.125 bpp zero-LUT!)."""

    def __init__(
        self,
        model_dir: Path,
        total_rows: int,
        dim: int,
        block_size: int,
        mode: str,
        gamma: float,
        ctx: E8GPUContext,
        ker: E8CudaKernels | None = None,
        pk=None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.ctx = ctx
        self.ker = ker
        self.pk = pk
        self.mode = mode
        self.gamma = float(gamma)
        self.compute_dtype = compute_dtype
        self.model_dir = model_dir
        self.c1_mm = None
        self.sc_mm = None
        self.c2_mm = None
        self.q1b_mm = None
        self.d1b_mm = None
        if mode == "e8_1bit":
            self.q1b_mm = np.memmap(model_dir / "ngram_e8_1bit_q.bin", dtype=np.uint8, mode="r", shape=(total_rows, dim // 8))
            self.d1b_mm = np.memmap(model_dir / "ngram_e8_1bit_d.bin", dtype=np.float16, mode="r", shape=(total_rows, 1))
        else:
            self.c1_mm = np.memmap(model_dir / "ngram_c1.bin", dtype=np.int16, mode="r", shape=(total_rows, dim // 8))
            self.sc_mm = np.memmap(
                model_dir / "ngram_scales.bin", dtype=np.float16, mode="r", shape=(total_rows, dim // block_size)
            )
            if mode != "e8_2bit":
                c2_dt = np.uint8 if mode == "e8_3bit" else np.int16
                self.c2_mm = np.memmap(model_dir / "ngram_c2.bin", dtype=c2_dt, mode="r", shape=(total_rows, dim // 8))
        self.register_buffer("weight", torch.empty(0, dtype=compute_dtype), persistent=False)

    def prewarm_os_cache(self, min_headroom_gb: float = 0.25) -> bool:
        """Sequentially stream ngram_*.bin into OS RAM page cache (evictable Standby RAM, 0 Python heap!).
        Turns 18 ms/tok cold NVMe page faults into 0.03 ms/tok DDR5 reads!"""
        if self.mode == "e8_1bit":
            files = [self.model_dir / "ngram_e8_1bit_d.bin", self.model_dir / "ngram_e8_1bit_q.bin"]
        else:
            files = [self.model_dir / "ngram_scales.bin", self.model_dir / "ngram_c1.bin"]
            if self.c2_mm is not None:
                files.append(self.model_dir / "ngram_c2.bin")
        files = [f for f in files if f.exists()]
        total_bytes = sum(f.stat().st_size for f in files)

        avail_bytes = 0
        if sys.platform == "win32":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                avail_bytes = ms.ullAvailPhys
        else:
            avail_bytes = total_bytes + int((min_headroom_gb + 1.0) * 1e9)

        budget = max(0, avail_bytes - int(min_headroom_gb * 1e9))
        to_read = []
        acc = 0
        for fp in files:
            sz = fp.stat().st_size
            if acc + sz <= budget:
                to_read.append(fp)
                acc += sz

        if not to_read:
            print(
                f"  [PLE] Skipping OS cache pre-warm (need >{min_headroom_gb:.1f} GB headroom, avail {avail_bytes/1e9:.1f} GB)",
                flush=True,
            )
            return False

        t0 = time.perf_counter()
        buf = bytearray(64 * 1024 * 1024)
        mv = memoryview(buf)
        for fp in to_read:
            with open(fp, "rb") as f:
                while f.readinto(mv):
                    pass
        dt = time.perf_counter() - t0
        print(
            f"  [PLE] Pre-warmed {acc/1e9:.2f}/{total_bytes/1e9:.2f} GB N-gram table into OS RAM in {dt:.2f}s "
            f"({acc/1e9/max(dt,1e-3):.2f} GB/s)!",
            flush=True,
        )
        return True

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        ids_np = ngram_ids.detach().cpu().numpy()
        if self.mode == "e8_1bit":
            q_t = torch.from_numpy(np.array(self.q1b_mm[ids_np], copy=True)).to(self.ctx.device, non_blocking=True)
            d_t = torch.from_numpy(np.array(self.d1b_mm[ids_np], copy=True)).to(self.ctx.device, non_blocking=True)
            if self.pk is None:
                from phase_mtp_kernels import PhaseMtpKernels
                self.pk = PhaseMtpKernels.get()
            return self.pk.decode_ngram_1bit_fwht128(q_t, d_t).to(self.compute_dtype)
        c1_t = torch.from_numpy(np.array(self.c1_mm[ids_np], copy=True)).to(self.ctx.device, non_blocking=True)
        sc_t = torch.from_numpy(np.array(self.sc_mm[ids_np], copy=True)).to(self.ctx.device, non_blocking=True)
        c2_t = None
        if self.c2_mm is not None:
            c2_t = torch.from_numpy(np.array(self.c2_mm[ids_np], copy=True)).to(self.ctx.device, non_blocking=True)
        w_rot = self.ctx.decode_rotated(c1_t, sc_t, c2_t, self.gamma, self.mode, out_dtype=self.compute_dtype)
        if self.ker is not None:
            return self.ker.fwht_bf16(w_rot)
        return fwht_last_dim(w_rot)


# ---------------------------------------------------------------------------
# 2. Preallocated Flat GPU VRAM Slab LRU Cache for Fused CUDA E8 MoE
# ---------------------------------------------------------------------------

class GPUSlabLRUCache:
    """
    Zero-sync GPU VRAM Slab + GPU-resident slot_table[40, 256] + Zero-Copy PCIe fallback!
    During all 40 layers of single-token decode: ZERO GPU->CPU syncs!
    At the end of each token (1 single sync!), promotes missed experts into the VRAM slab.
    """

    def __init__(self, capacity: int, use_3bit: bool, num_layers: int = 40, num_experts: int = 256, device: str | torch.device = "cuda"):
        self.capacity = max(capacity, 8)
        self.use_3bit = use_3bit
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.device = torch.device(device)
        self.key_to_slot: collections.OrderedDict[tuple[int, int], int] = collections.OrderedDict()
        self.next_free = 0
        self.hits = 0
        self.misses = 0

        # GPU-resident slot lookup table: -1 = cold (stream over zero-copy PCIe!), >=0 = VRAM slab slot!
        self.slot_table_cpu = torch.full((num_layers, num_experts), -1, dtype=torch.int32)
        self.slot_table_gpu = torch.full((num_layers, num_experts), -1, dtype=torch.int32, device=self.device)
        # GPU trace buffer written by gate_up kernel: records [40, 8] (single) or [40, 32] (batched) expert IDs!
        self.trace_gpu = torch.zeros((num_layers, 8), dtype=torch.int32, device=self.device)
        self.trace_batched_gpu = torch.full((num_layers, 32), -1, dtype=torch.int32, device=self.device)
        self.layer_mods: list["E8MoEExperts | None"] = [None] * num_layers

        # Preallocate flat contiguous GPU VRAM slab once!
        self.gu_c1 = torch.empty((self.capacity, 1024, 256), dtype=torch.int16, device=self.device)
        self.gu_sc = torch.empty((self.capacity, 1024, 32), dtype=torch.float16, device=self.device)
        self.gu_c2 = torch.empty((self.capacity, 1024, 256), dtype=torch.uint8, device=self.device) if use_3bit else None
        self.dn_c1 = torch.empty((self.capacity, 2048, 64), dtype=torch.int16, device=self.device)
        self.dn_sc = torch.empty((self.capacity, 2048, 8), dtype=torch.float16, device=self.device)
        self.dn_c2 = torch.empty((self.capacity, 2048, 64), dtype=torch.uint8, device=self.device) if use_3bit else None

        # Lock-free double-buffered async promotion stream (overlaps H2D DMA with next graph.replay!)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.copy_done_evt = torch.cuda.Event()
        self.replay_start_evt = torch.cuda.Event()
        self.pending_promote: list[tuple[int, int, int]] = []  # (layer_idx, eidx, slot)
        self.pending_keys: set[tuple[int, int]] = set()
        self.in_flight_slots: set[int] = set()

    @property
    def cache(self):
        return self.key_to_slot

    def register_layer(self, layer_idx: int, exp_mod: "E8MoEExperts"):
        self.layer_mods[layer_idx] = exp_mod

    def _copy_expert_into_slot(self, slot: int, eidx: int, exp_mod: "E8MoEExperts"):
        self.gu_c1[slot].copy_(exp_mod.gu_c1[eidx], non_blocking=True)
        self.gu_sc[slot].copy_(exp_mod.gu_sc[eidx], non_blocking=True)
        if self.gu_c2 is not None and exp_mod.gu_c2 is not None:
            self.gu_c2[slot].copy_(exp_mod.gu_c2[eidx], non_blocking=True)
        self.dn_c1[slot].copy_(exp_mod.dn_c1[eidx], non_blocking=True)
        self.dn_sc[slot].copy_(exp_mod.dn_sc[eidx], non_blocking=True)
        if self.dn_c2 is not None and exp_mod.dn_c2 is not None:
            self.dn_c2[slot].copy_(exp_mod.dn_c2[eidx], non_blocking=True)

    def _promote_one(self, layer_idx: int, eidx: int, exp_mod: "E8MoEExperts") -> int:
        key = (layer_idx, eidx)
        slot = self.key_to_slot.get(key)
        if slot is not None:
            self.key_to_slot.move_to_end(key)
            return slot

        if self.next_free < self.capacity:
            slot = self.next_free
            self.next_free += 1
        else:
            old_key, slot = self.key_to_slot.popitem(last=False)
            self.slot_table_cpu[old_key[0], old_key[1]] = -1

        self._copy_expert_into_slot(slot, eidx, exp_mod)
        self.key_to_slot[key] = slot
        self.slot_table_cpu[layer_idx, eidx] = slot
        return slot

    def finish_pending_promotions(self):
        """Publish slots copied on copy_stream during the previous graph.replay() (0 ms GPU stall!)."""
        if not self.pending_promote:
            return
        torch.cuda.current_stream().wait_event(self.copy_done_evt)
        for L, eidx, slot in self.pending_promote:
            self.key_to_slot[(L, eidx)] = slot
            self.slot_table_cpu[L, eidx] = slot
        self.pending_promote.clear()
        self.pending_keys.clear()
        self.in_flight_slots.clear()
        self.slot_table_gpu.copy_(self.slot_table_cpu, non_blocking=True)

    def flush_async_promotions(self):
        """Hard-sync any in-flight async promotions before prefill or eager fallback."""
        if self.pending_promote:
            self.copy_stream.synchronize()
            self.finish_pending_promotions()

    def overlap_end_of_token_update(self, max_promote: int = 16, use_batched_trace: bool = False):
        """
        True 100%-overlapped, lock-free double-buffered LRU update called ONCE right after graph.replay():
          1. Publish experts copied on copy_stream during the replay that JUST finished (0 ms wait!).
          2. Read trace_gpu from the replay that just finished; evict LRU slots for up to max_promote misses.
          3. Sync slot_table_gpu ONCE (publishes t-1 AND invalidates evicted t slots before replay t+1!).
          4. Kick off H2D copies on copy_stream -> overlaps in parallel with replay t+1!!
        """
        dirty = False
        just_published: set[tuple[int, int]] = set()
        if self.pending_promote:
            torch.cuda.current_stream().wait_event(self.copy_done_evt)
            for L, eidx, slot in self.pending_promote:
                self.key_to_slot[(L, eidx)] = slot
                self.slot_table_cpu[L, eidx] = slot
                just_published.add((L, eidx))
            self.pending_promote.clear()
            self.pending_keys.clear()
            self.in_flight_slots.clear()
            dirty = True

        tr = (self.trace_batched_gpu if use_batched_trace else self.trace_gpu).cpu().tolist()
        to_copy: list[tuple[int, int, int, "E8MoEExperts"]] = []

        for L in range(self.num_layers):
            em = self.layer_mods[L]
            if em is None:
                continue
            for eidx in tr[L]:
                if eidx < 0:
                    break
                key = (L, eidx)
                if key in just_published:
                    # Was in flight during replay_t (so replay_t streamed it over PCIe), now resident!
                    self.misses += 1
                    self.key_to_slot.move_to_end(key)
                elif key in self.key_to_slot:
                    self.hits += 1
                    self.key_to_slot.move_to_end(key)
                else:
                    self.misses += 1
                    if len(to_copy) < max_promote and key not in self.pending_keys:
                        if self.next_free < self.capacity:
                            slot = self.next_free
                            self.next_free += 1
                        else:
                            old_key, slot = self.key_to_slot.popitem(last=False)
                            self.slot_table_cpu[old_key[0], old_key[1]] = -1
                            dirty = True
                        self.pending_keys.add(key)
                        self.in_flight_slots.add(slot)
                        self.pending_promote.append((L, eidx, slot))
                        to_copy.append((L, eidx, slot, em))

        if dirty:
            self.slot_table_gpu.copy_(self.slot_table_cpu, non_blocking=True)
        if to_copy:
            self.replay_start_evt.record()
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.replay_start_evt)
                for L, eidx, slot, em in to_copy:
                    self._copy_expert_into_slot(slot, eidx, em)
                self.copy_done_evt.record(self.copy_stream)

    def get_or_load(self, layer_idx: int, eidx: int, exp_mod: "E8MoEExperts") -> int:
        """Used during prefill (seq_len > 1)."""
        key = (layer_idx, eidx)
        slot = self.key_to_slot.get(key)
        if slot is not None:
            self.hits += 1
            self.key_to_slot.move_to_end(key)
            return slot
        self.misses += 1
        slot = self._promote_one(layer_idx, eidx, exp_mod)
        return slot

    def sync_slot_table_to_gpu(self):
        self.slot_table_gpu.copy_(self.slot_table_cpu, non_blocking=True)

    def end_of_token_update(self, max_promote: int = 32):
        """
        Called ONCE per generated token (1 single 1.2 KB D2H read after all 40 layers!).
        Updates hit/miss counters and promotes missed experts into the VRAM slab.
        """
        tr = self.trace_gpu.cpu().tolist()  # [40, 8]
        promoted = 0
        dirty = False
        for L in range(self.num_layers):
            em = self.layer_mods[L]
            if em is None:
                continue
            for eidx in tr[L]:
                key = (L, eidx)
                if key in self.key_to_slot:
                    self.hits += 1
                    self.key_to_slot.move_to_end(key)
                else:
                    self.misses += 1
                    if promoted < max_promote:
                        self._promote_one(L, eidx, em)
                        promoted += 1
                        dirty = True
        if dirty:
            self.slot_table_gpu.copy_(self.slot_table_cpu, non_blocking=True)


class E8MoEExperts(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        gu_dict: dict[str, torch.Tensor],
        dn_dict: dict[str, torch.Tensor],
        gu_meta: dict,
        dn_meta: dict,
        ctx: E8GPUContext,
        slab: GPUSlabLRUCache,
        ker: E8CudaKernels,
        pin_cpu: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = gu_dict["c1"].shape[0]
        self.ctx = ctx
        self.slab = slab
        self.ker = ker
        self.compute_dtype = compute_dtype
        self.gu_mode = gu_meta["mode"]
        self.dn_mode = dn_meta["mode"]
        self.use_3bit = (self.gu_mode == "e8_3bit") and (self.dn_mode == "e8_3bit")
        self.gu_gamma = float(gu_meta.get("gamma", 0.0))
        self.dn_gamma = float(dn_meta.get("gamma", 0.0))

        # Must be pinned so cuMemHostGetDevicePointer_v2 maps them for zero-copy PCIe kernel reads!
        self.gu_c1 = gu_dict["c1"].contiguous().pin_memory()
        self.gu_sc = gu_dict["scales"].contiguous().pin_memory()
        self.gu_c2 = gu_dict["c2"].contiguous().pin_memory() if "c2" in gu_dict else None
        self.dn_c1 = dn_dict["c1"].contiguous().pin_memory()
        self.dn_sc = dn_dict["scales"].contiguous().pin_memory()
        self.dn_c2 = dn_dict["c2"].contiguous().pin_memory() if "c2" in dn_dict else None

        # Precompute zero-copy GPU device pointers for cold experts!
        self.cpu_gu_c1_dptr = CudaModule.get_host_device_ptr(self.gu_c1)
        self.cpu_gu_sc_dptr = CudaModule.get_host_device_ptr(self.gu_sc)
        self.cpu_gu_c2_dptr = CudaModule.get_host_device_ptr(self.gu_c2) if self.gu_c2 is not None else 0
        self.cpu_dn_c1_dptr = CudaModule.get_host_device_ptr(self.dn_c1)
        self.cpu_dn_sc_dptr = CudaModule.get_host_device_ptr(self.dn_sc)
        self.cpu_dn_c2_dptr = CudaModule.get_host_device_ptr(self.dn_c2) if self.dn_c2 is not None else 0

        slab.register_layer(layer_idx, self)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype

        # ZERO-SYNC fused sm_89 CUDA path for single-token decode (seq_len == 1, top_k == 8)!
        # ZERO .tolist(), ZERO CPU sync, ZERO WDDM flush across all 40 layers!
        if hidden_states.shape[0] == 1 and top_k_index.shape[1] == 8:
            x_rot = self.ker.fwht_bf16(hidden_states.to(self.compute_dtype))
            out = self.ker.moe_forward_nosync(
                x_rot,
                self.ctx.cb256_f16,
                self.slab.gu_c1,
                self.slab.gu_sc,
                self.slab.gu_c2,
                self.slab.dn_c1,
                self.slab.dn_sc,
                self.slab.dn_c2,
                self.cpu_gu_c1_dptr,
                self.cpu_gu_sc_dptr,
                self.cpu_gu_c2_dptr,
                self.cpu_dn_c1_dptr,
                self.cpu_dn_sc_dptr,
                self.cpu_dn_c2_dptr,
                top_k_index[0],
                top_k_weights[0].to(self.compute_dtype),
                self.slab.slot_table_gpu[self.layer_idx],
                self.slab.trace_gpu[self.layer_idx],
                self.gu_gamma,
                self.dn_gamma,
                use_3bit=self.use_3bit,
            )
            return out.to(orig_dtype)

        # Prefill path (seq_len > 1)
        x_rot_all = self.ker.fwht_bf16(hidden_states.to(self.compute_dtype))
        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
        if isinstance(expert_hit, int):
            expert_hit = [expert_hit]

        for eidx in expert_hit:
            if eidx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[eidx])
            slot = self.slab.get_or_load(self.layer_idx, eidx, self)

            gu_c2 = self.slab.gu_c2[slot] if (self.use_3bit and self.slab.gu_c2 is not None) else None
            w_gu = self.ctx.decode_rotated(
                self.slab.gu_c1[slot], self.slab.gu_sc[slot], gu_c2, self.gu_gamma, self.gu_mode, out_dtype=self.compute_dtype
            )
            gate, up = F.linear(x_rot_all[token_idx], w_gu).chunk(2, dim=-1)
            h_rot = self.ker.fwht_bf16(F.silu(gate) * up)

            dn_c2 = self.slab.dn_c2[slot] if (self.use_3bit and self.slab.dn_c2 is not None) else None
            w_dn = self.ctx.decode_rotated(
                self.slab.dn_c1[slot], self.slab.dn_sc[slot], dn_c2, self.dn_gamma, self.dn_mode, out_dtype=self.compute_dtype
            )
            out = F.linear(h_rot, w_dn)
            out = out * top_k_weights[token_idx, top_k_pos, None].to(self.compute_dtype)
            final_hidden_states.index_add_(0, token_idx, out.to(orig_dtype))

        return final_hidden_states


class L24SGPUSlabLRUCache(GPUSlabLRUCache):
    """Exact same zero-sync double-buffered GPU VRAM LRU slab, storing 48-bit Algebraic Leech-24D (L24S) experts."""

    def __init__(self, capacity: int, num_layers: int = 40, num_experts: int = 256, device: str | torch.device = "cuda"):
        self.capacity = max(capacity, 8)
        self.use_3bit = False
        self.is_leech24 = True
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.device = torch.device(device)
        self.key_to_slot: collections.OrderedDict[tuple[int, int], int] = collections.OrderedDict()
        self.next_free = 0
        self.hits = 0
        self.misses = 0

        self.slot_table_cpu = torch.full((num_layers, num_experts), -1, dtype=torch.int32)
        self.slot_table_gpu = torch.full((num_layers, num_experts), -1, dtype=torch.int32, device=self.device)
        self.trace_gpu = torch.zeros((num_layers, 8), dtype=torch.int32, device=self.device)
        self.trace_batched_gpu = torch.full((num_layers, 32), -1, dtype=torch.int32, device=self.device)
        self.layer_mods: list["L24SMoEExperts | None"] = [None] * num_layers

        # Preallocate flat contiguous L24S GPU VRAM slab (~908 KB/slot -> ~7,500 slots in 12 GB VRAM!)
        self.gu_lo = torch.empty((self.capacity, 342, 256), dtype=torch.int32, device=self.device)
        self.gu_hi = torch.empty((self.capacity, 342, 256), dtype=torch.int16, device=self.device)
        self.gu_g6 = torch.empty((self.capacity, 342, 48), dtype=torch.int32, device=self.device)
        self.gu_gb = torch.empty((self.capacity, 2), dtype=torch.float16, device=self.device)
        self.dn_lo = torch.empty((self.capacity, 683, 64), dtype=torch.int32, device=self.device)
        self.dn_hi = torch.empty((self.capacity, 683, 64), dtype=torch.int16, device=self.device)
        self.dn_g6 = torch.empty((self.capacity, 683, 12), dtype=torch.int32, device=self.device)
        self.dn_gb = torch.empty((self.capacity, 2), dtype=torch.float16, device=self.device)

        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.copy_done_evt = torch.cuda.Event()
        self.replay_start_evt = torch.cuda.Event()
        self.pending_promote: list[tuple[int, int, int]] = []
        self.pending_keys: set[tuple[int, int]] = set()
        self.in_flight_slots: set[int] = set()

    def _copy_expert_into_slot(self, slot: int, eidx: int, exp_mod: "L24SMoEExperts"):
        self.gu_lo[slot].copy_(exp_mod.gu_lo[eidx], non_blocking=True)
        self.gu_hi[slot].copy_(exp_mod.gu_hi[eidx], non_blocking=True)
        self.gu_g6[slot].copy_(exp_mod.gu_g6[eidx], non_blocking=True)
        self.gu_gb[slot].copy_(exp_mod.gu_gb[eidx], non_blocking=True)
        self.dn_lo[slot].copy_(exp_mod.dn_lo[eidx], non_blocking=True)
        self.dn_hi[slot].copy_(exp_mod.dn_hi[eidx], non_blocking=True)
        self.dn_g6[slot].copy_(exp_mod.dn_g6[eidx], non_blocking=True)
        self.dn_gb[slot].copy_(exp_mod.dn_gb[eidx], non_blocking=True)


class L24SMoEExperts(nn.Module):
    """Zero-sync 48-Bit Algebraic Leech-24D (L24S) MoE experts module (2.250 bpp, 9.07 GB total)."""

    def __init__(
        self,
        layer_idx: int,
        gu_dict: dict[str, torch.Tensor],
        dn_dict: dict[str, torch.Tensor],
        ctx: E8GPUContext,
        slab: L24SGPUSlabLRUCache,
        ker: E8CudaKernels,
        lker,
        pin_cpu: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = gu_dict["codes_lo"].shape[0]
        self.is_leech24 = True
        self.use_3bit = False
        self.ctx = ctx
        self.slab = slab
        self.ker = ker
        self.lker = lker
        self.compute_dtype = compute_dtype

        pin = (lambda t: t.contiguous().pin_memory()) if pin_cpu else (lambda t: t.contiguous())
        self.gu_lo = pin(gu_dict["codes_lo"])
        self.gu_hi = pin(gu_dict["codes_hi"])
        self.gu_g6 = pin(gu_dict["gains_6b"])
        self.gu_gb = pin(gu_dict["g_bounds"])
        self.dn_lo = pin(dn_dict["codes_lo"])
        self.dn_hi = pin(dn_dict["codes_hi"])
        self.dn_g6 = pin(dn_dict["gains_6b"])
        self.dn_gb = pin(dn_dict["g_bounds"])

        self.cpu_gu_lo_dptr = CudaModule.get_host_device_ptr(self.gu_lo) if pin_cpu else 0
        self.cpu_gu_hi_dptr = CudaModule.get_host_device_ptr(self.gu_hi) if pin_cpu else 0
        self.cpu_gu_g6_dptr = CudaModule.get_host_device_ptr(self.gu_g6) if pin_cpu else 0
        self.cpu_gu_gb_dptr = CudaModule.get_host_device_ptr(self.gu_gb) if pin_cpu else 0
        self.cpu_dn_lo_dptr = CudaModule.get_host_device_ptr(self.dn_lo) if pin_cpu else 0
        self.cpu_dn_hi_dptr = CudaModule.get_host_device_ptr(self.dn_hi) if pin_cpu else 0
        self.cpu_dn_g6_dptr = CudaModule.get_host_device_ptr(self.dn_g6) if pin_cpu else 0
        self.cpu_dn_gb_dptr = CudaModule.get_host_device_ptr(self.dn_gb) if pin_cpu else 0

        slab.register_layer(layer_idx, self)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype

        if hidden_states.shape[0] == 1 and top_k_index.shape[1] == 8:
            x_rot = self.ker.fwht_bf16(hidden_states.to(self.compute_dtype))
            out = self.lker.moe_forward_nosync(
                x_rot, self.ker,
                self.slab.gu_lo, self.slab.gu_hi, self.slab.gu_g6, self.slab.gu_gb,
                self.slab.dn_lo, self.slab.dn_hi, self.slab.dn_g6, self.slab.dn_gb,
                self.cpu_gu_lo_dptr, self.cpu_gu_hi_dptr, self.cpu_gu_g6_dptr, self.cpu_gu_gb_dptr,
                self.cpu_dn_lo_dptr, self.cpu_dn_hi_dptr, self.cpu_dn_g6_dptr, self.cpu_dn_gb_dptr,
                top_k_index[0], top_k_weights[0].to(self.compute_dtype),
                self.slab.slot_table_gpu[self.layer_idx], self.slab.trace_gpu[self.layer_idx],
            )
            return out.to(orig_dtype)

        # Prefill / batched eval path (seq_len > 1): fast algebraic CUDA matrix decode -> BF16 F.linear!
        x_rot_all = self.ker.fwht_bf16(hidden_states.to(self.compute_dtype))
        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().view(-1).tolist()

        for eidx in expert_hit:
            if eidx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[eidx])
            slot = self.slab.get_or_load(self.layer_idx, eidx, self)

            w_gu = self.lker.decode_matrix_bf16(
                self.slab.gu_lo[slot], self.slab.gu_hi[slot], self.slab.gu_g6[slot], self.slab.gu_gb[slot], M=1024
            )
            gate, up = F.linear(x_rot_all[token_idx], w_gu).chunk(2, dim=-1)
            h_rot = self.ker.fwht_bf16(F.silu(gate) * up)

            w_dn = self.lker.decode_matrix_bf16(
                self.slab.dn_lo[slot], self.slab.dn_hi[slot], self.slab.dn_g6[slot], self.slab.dn_gb[slot], M=2048
            )
            out = F.linear(h_rot, w_dn)
            out = out * top_k_weights[token_idx, top_k_pos, None].to(self.compute_dtype)
            final_hidden_states.index_add_(0, token_idx, out.to(orig_dtype))

        return final_hidden_states


class L24A38GPUSlabLRUCache(GPUSlabLRUCache):
    """
    Zero-sync GPU VRAM slab for 38-Bit Asymmetric Radial-Shell Leech-24D (L24A-38, 1.5833 bpp, 625.6 KB/expert).
    When capacity >= 10,240 (e.g. any 12 GB+ GPU!), enters 100%-VRAM ALL-RESIDENT mode:
      - Preloads ALL 40/40 layers (10,240/10,240 experts = 6.406 GB) directly into VRAM at load time!
      - 0.00 GB pinned CPU RAM for MoE, ZERO PCIe offload, ZERO async copy_stream, ZERO trace D2H syncs!
    When capacity < 10,240 (e.g. 8 GB GPUs or low-slab batched eval), seamlessly falls back to pinned zero-copy LRU!
    """

    def __init__(self, capacity: int, num_layers: int = 40, num_experts: int = 256, device: str | torch.device = "cuda"):
        self.capacity = max(capacity, 8)
        self.use_3bit = False
        self.is_leech24 = False
        self.is_leech24_1p5 = True
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.all_resident = (self.capacity >= num_layers * num_experts)
        if self.all_resident:
            self.capacity = num_layers * num_experts
        self.device = torch.device(device)
        self.key_to_slot: collections.OrderedDict[tuple[int, int], int] = collections.OrderedDict()
        self.next_free = 0
        self.hits = 0
        self.misses = 0

        self.slot_table_cpu = torch.full((num_layers, num_experts), -1, dtype=torch.int32)
        self.slot_table_gpu = torch.full((num_layers, num_experts), -1, dtype=torch.int32, device=self.device)
        self.trace_gpu = torch.zeros((num_layers, 8), dtype=torch.int32, device=self.device)
        self.trace_batched_gpu = torch.full((num_layers, 32), -1, dtype=torch.int32, device=self.device)
        self.layer_mods: list["L24A38MoEExperts | None"] = [None] * num_layers

        # Preallocate flat contiguous L24A-38 GPU VRAM slab (625.6 KB/slot -> ALL 10,240 = 6.406 GB!)
        self.gu_lo = torch.empty((self.capacity, 342, 256), dtype=torch.int32, device=self.device)
        self.gu_hi6 = torch.empty((self.capacity, 342, 48), dtype=torch.int32, device=self.device)
        self.gu_rsc = torch.empty((self.capacity, 342), dtype=torch.float16, device=self.device)
        self.gu_gl = torch.empty((self.capacity, 4), dtype=torch.float16, device=self.device)
        self.dn_lo = torch.empty((self.capacity, 683, 64), dtype=torch.int32, device=self.device)
        self.dn_hi6 = torch.empty((self.capacity, 683, 12), dtype=torch.int32, device=self.device)
        self.dn_rsc = torch.empty((self.capacity, 683), dtype=torch.float16, device=self.device)
        self.dn_gl = torch.empty((self.capacity, 4), dtype=torch.float16, device=self.device)

        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.copy_done_evt = torch.cuda.Event()
        self.replay_start_evt = torch.cuda.Event()
        self.pending_promote: list[tuple[int, int, int]] = []
        self.pending_keys: set[tuple[int, int]] = set()
        self.in_flight_slots: set[int] = set()

    def preload_layer(self, layer_idx: int, gu_dict: dict[str, torch.Tensor], dn_dict: dict[str, torch.Tensor]):
        s0 = layer_idx * self.num_experts
        s1 = s0 + self.num_experts
        self.gu_lo[s0:s1].copy_(gu_dict["codes_lo"], non_blocking=False)
        self.gu_hi6[s0:s1].copy_(gu_dict["codes_hi6"], non_blocking=False)
        self.gu_rsc[s0:s1].copy_(gu_dict["row_sc"], non_blocking=False)
        self.gu_gl[s0:s1].copy_(gu_dict["g_lut"], non_blocking=False)
        self.dn_lo[s0:s1].copy_(dn_dict["codes_lo"], non_blocking=False)
        self.dn_hi6[s0:s1].copy_(dn_dict["codes_hi6"], non_blocking=False)
        self.dn_rsc[s0:s1].copy_(dn_dict["row_sc"], non_blocking=False)
        self.dn_gl[s0:s1].copy_(dn_dict["g_lut"], non_blocking=False)
        self.slot_table_cpu[layer_idx] = torch.arange(s0, s1, dtype=torch.int32)
        for e in range(self.num_experts):
            self.key_to_slot[(layer_idx, e)] = s0 + e
        self.next_free = max(self.next_free, s1)

    def _copy_expert_into_slot(self, slot: int, eidx: int, exp_mod: "L24A38MoEExperts"):
        self.gu_lo[slot].copy_(exp_mod.gu_lo[eidx], non_blocking=True)
        self.gu_hi6[slot].copy_(exp_mod.gu_hi6[eidx], non_blocking=True)
        self.gu_rsc[slot].copy_(exp_mod.gu_rsc[eidx], non_blocking=True)
        self.gu_gl[slot].copy_(exp_mod.gu_gl[eidx], non_blocking=True)
        self.dn_lo[slot].copy_(exp_mod.dn_lo[eidx], non_blocking=True)
        self.dn_hi6[slot].copy_(exp_mod.dn_hi6[eidx], non_blocking=True)
        self.dn_rsc[slot].copy_(exp_mod.dn_rsc[eidx], non_blocking=True)
        self.dn_gl[slot].copy_(exp_mod.dn_gl[eidx], non_blocking=True)

    def get_or_load(self, layer_idx: int, eidx: int, exp_mod: "L24A38MoEExperts") -> int:
        if self.all_resident:
            self.hits += 1
            return layer_idx * self.num_experts + eidx
        return super().get_or_load(layer_idx, eidx, exp_mod)

    def overlap_end_of_token_update(self, max_promote: int = 16, use_batched_trace: bool = False):
        if self.all_resident:
            self.hits += self.num_layers * 8
            return
        super().overlap_end_of_token_update(max_promote=max_promote, use_batched_trace=use_batched_trace)

    def end_of_token_update(self, max_promote: int = 32):
        if self.all_resident:
            self.hits += self.num_layers * 8
            return
        super().end_of_token_update(max_promote=max_promote)


class L24A38MoEExperts(nn.Module):
    """Zero-sync 38-Bit Asymmetric Radial-Shell Leech-24D (L24A-38) MoE experts module (1.5833 bpp, 6.41 GB total)."""

    def __init__(
        self,
        layer_idx: int,
        gu_dict: dict[str, torch.Tensor],
        dn_dict: dict[str, torch.Tensor],
        ctx: E8GPUContext,
        slab: L24A38GPUSlabLRUCache,
        ker: E8CudaKernels,
        aker,
        pin_cpu: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = gu_dict["codes_lo"].shape[0]
        self.is_leech24 = False
        self.is_leech24_1p5 = True
        self.use_3bit = False
        self.ctx = ctx
        self.slab = slab
        self.ker = ker
        self.aker = aker
        self.compute_dtype = compute_dtype

        if slab.all_resident:
            slab.preload_layer(layer_idx, gu_dict, dn_dict)
            self.gu_lo = self.gu_hi6 = self.gu_rsc = self.gu_gl = None
            self.dn_lo = self.dn_hi6 = self.dn_rsc = self.dn_gl = None
            self.cpu_gu_lo_dptr = self.cpu_gu_hi6_dptr = self.cpu_gu_rsc_dptr = self.cpu_gu_gl_dptr = 0
            self.cpu_dn_lo_dptr = self.cpu_dn_hi6_dptr = self.cpu_dn_rsc_dptr = self.cpu_dn_gl_dptr = 0
        else:
            pin = (lambda t: t.contiguous().pin_memory()) if pin_cpu else (lambda t: t.contiguous())
            self.gu_lo = pin(gu_dict["codes_lo"])
            self.gu_hi6 = pin(gu_dict["codes_hi6"])
            self.gu_rsc = pin(gu_dict["row_sc"])
            self.gu_gl = pin(gu_dict["g_lut"])
            self.dn_lo = pin(dn_dict["codes_lo"])
            self.dn_hi6 = pin(dn_dict["codes_hi6"])
            self.dn_rsc = pin(dn_dict["row_sc"])
            self.dn_gl = pin(dn_dict["g_lut"])

            self.cpu_gu_lo_dptr = CudaModule.get_host_device_ptr(self.gu_lo) if pin_cpu else 0
            self.cpu_gu_hi6_dptr = CudaModule.get_host_device_ptr(self.gu_hi6) if pin_cpu else 0
            self.cpu_gu_rsc_dptr = CudaModule.get_host_device_ptr(self.gu_rsc) if pin_cpu else 0
            self.cpu_gu_gl_dptr = CudaModule.get_host_device_ptr(self.gu_gl) if pin_cpu else 0
            self.cpu_dn_lo_dptr = CudaModule.get_host_device_ptr(self.dn_lo) if pin_cpu else 0
            self.cpu_dn_hi6_dptr = CudaModule.get_host_device_ptr(self.dn_hi6) if pin_cpu else 0
            self.cpu_dn_rsc_dptr = CudaModule.get_host_device_ptr(self.dn_rsc) if pin_cpu else 0
            self.cpu_dn_gl_dptr = CudaModule.get_host_device_ptr(self.dn_gl) if pin_cpu else 0

        slab.register_layer(layer_idx, self)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype

        if hidden_states.shape[0] == 1 and top_k_index.shape[1] == 8:
            x_rot = self.ker.fwht_bf16(hidden_states.to(self.compute_dtype))
            out = self.aker.moe_forward_nosync(
                x_rot, self.ker,
                self.slab.gu_lo, self.slab.gu_hi6, self.slab.gu_rsc, self.slab.gu_gl,
                self.slab.dn_lo, self.slab.dn_hi6, self.slab.dn_rsc, self.slab.dn_gl,
                self.cpu_gu_lo_dptr, self.cpu_gu_hi6_dptr, self.cpu_gu_rsc_dptr, self.cpu_gu_gl_dptr,
                self.cpu_dn_lo_dptr, self.cpu_dn_hi6_dptr, self.cpu_dn_rsc_dptr, self.cpu_dn_gl_dptr,
                top_k_index[0], top_k_weights[0].to(self.compute_dtype),
                self.slab.slot_table_gpu[self.layer_idx], self.slab.trace_gpu[self.layer_idx],
            )
            return out.to(orig_dtype)

        # Prefill / batched eval path (seq_len > 1): fast algebraic CUDA matrix decode -> BF16 F.linear!
        x_rot_all = self.ker.fwht_bf16(hidden_states.to(self.compute_dtype))
        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().view(-1).tolist()

        for eidx in expert_hit:
            if eidx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[eidx])
            slot = self.slab.get_or_load(self.layer_idx, eidx, self)

            w_gu = self.aker.decode_matrix_bf16(
                self.slab.gu_lo[slot], self.slab.gu_hi6[slot], self.slab.gu_rsc[slot], self.slab.gu_gl[slot], M=1024
            )
            gate, up = F.linear(x_rot_all[token_idx], w_gu).chunk(2, dim=-1)
            h_rot = self.ker.fwht_bf16(F.silu(gate) * up)

            w_dn = self.aker.decode_matrix_bf16(
                self.slab.dn_lo[slot], self.slab.dn_hi6[slot], self.slab.dn_rsc[slot], self.slab.dn_gl[slot], M=2048
            )
            out = F.linear(h_rot, w_dn)
            out = out * top_k_weights[token_idx, top_k_pos, None].to(self.compute_dtype)
            final_hidden_states.index_add_(0, token_idx, out.to(orig_dtype))

        return final_hidden_states


# ---------------------------------------------------------------------------
# 3. Fused Backbone Fast-Paths (DeltaNet, FullAttn, SharedExpert, HyperConnections)
# ---------------------------------------------------------------------------

def optimize_qwen4_backbone(model: nn.Module, ker: E8CudaKernels, pk=None, backbone_w8: bool = False):
    """
    Fuse sibling projections and wire sm_89 CUDA kernels into DeltaNet, FullAttn,
    SharedExpert, HyperConnections, and RMSNorm for single-token / batched decode speed!
    Supports both BF16 resident and Group-128 W8A16 INT8 resident backbones (saves ~2.3 GB VRAM!).
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextAttention,
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedDeltaNet,
        Qwen4MoeTextMLP,
        Qwen4MoeTextRMSNorm,
        apply_rotary_pos_emb,
    )

    def _to_w8(mod) -> tuple[torch.Tensor, torch.Tensor]:
        if getattr(mod, "w_i8", None) is not None:
            return mod.w_i8, mod.w_sc
        return pk.quantize_w8_g128(mod.weight)

    # 3a. Patch every Qwen4MoeTextRMSNorm to use 1-launch CUDA kernel on BF16 CUDA inputs!
    for mod in model.modules():
        if isinstance(mod, Qwen4MoeTextRMSNorm):
            def make_rn_fwd(m):
                def rn_fwd(x: torch.Tensor) -> torch.Tensor:
                    if x.dtype == torch.bfloat16 and x.is_cuda:
                        return ker.qwen4_rmsnorm(x, m.weight, m.group_size, m.eps)
                    return Qwen4MoeTextRMSNorm.forward(m, x)
                return rn_fwd
            mod.forward = make_rn_fwd(mod)

    # 3b. Fuse SharedExpert gate_proj + up_proj -> single [1024, 2048] GEMV!
    for layer in model.model.layers:
        se: Qwen4MoeTextMLP = layer.mlp.shared_expert
        if backbone_w8 and getattr(se.gate_proj, "w_i8", None) is not None:
            g_i8, g_sc = _to_w8(se.gate_proj)
            u_i8, u_sc = _to_w8(se.up_proj)
            d_i8, d_sc = _to_w8(se.down_proj)
            se.register_buffer("w_gu_i8", torch.cat([g_i8, u_i8], dim=0).contiguous(), persistent=False)
            se.register_buffer("w_gu_sc", torch.cat([g_sc, u_sc], dim=0).contiguous(), persistent=False)
            se.register_buffer("w_dn_i8", d_i8.contiguous(), persistent=False)
            se.register_buffer("w_dn_sc", d_sc.contiguous(), persistent=False)
            del se.gate_proj, se.up_proj, se.down_proj
            def make_se_fwd_w8(m):
                def se_fwd(x: torch.Tensor) -> torch.Tensor:
                    g, u = pk.w8a16_linear(x, m.w_gu_i8, m.w_gu_sc).chunk(2, dim=-1)
                    return pk.w8a16_linear(F.silu(g) * u, m.w_dn_i8, m.w_dn_sc)
                return se_fwd
            se.forward = make_se_fwd_w8(se)
        elif hasattr(se.gate_proj, "weight") and se.gate_proj.weight is not None and hasattr(se.up_proj, "weight") and se.up_proj.weight is not None:
            w_gu = torch.cat([se.gate_proj.weight, se.up_proj.weight], dim=0).contiguous()
            w_dn = se.down_proj.weight.contiguous()
            se.register_buffer("w_gu", w_gu, persistent=False)
            se.register_buffer("w_dn", w_dn, persistent=False)
            del se.gate_proj, se.up_proj, se.down_proj
            def make_se_fwd(m):
                def se_fwd(x: torch.Tensor) -> torch.Tensor:
                    g, u = F.linear(x, m.w_gu).chunk(2, dim=-1)
                    return F.linear(F.silu(g) * u, m.w_dn)
                return se_fwd
            se.forward = make_se_fwd(se)

    # 3c. Fuse Hyper-Connections (attn_hc, mlp_hc, mixer):
    all_hcs = [model.model.hyper_connection_mixer]
    for layer in model.model.layers:
        all_hcs.append(layer.attn_hyper_connection)
        all_hcs.append(layer.mlp_hyper_connection)

    for hc in all_hcs:
        is_w8 = backbone_w8 and getattr(hc.input_mix_weight_down, "w_i8", None) is not None
        if not is_w8 and (getattr(hc.input_mix_weight_down, "weight", None) is None or getattr(hc.input_mix_weight_up, "weight", None) is None):
            continue
        if hc.block_inject_weight is not None:
            if is_w8:
                d_i8, d_sc = _to_w8(hc.input_mix_weight_down)
                i_i8, i_sc = _to_w8(hc.block_inject_weight)
                u_i8, u_sc = _to_w8(hc.input_mix_weight_up)
                hc.register_buffer("w_down_inj_i8", torch.cat([d_i8, i_i8], dim=0).contiguous(), persistent=False)
                hc.register_buffer("w_down_inj_sc", torch.cat([d_sc, i_sc], dim=0).contiguous(), persistent=False)
                hc.register_buffer("w_up_i8", u_i8.contiguous(), persistent=False)
                hc.register_buffer("w_up_sc", u_sc.contiguous(), persistent=False)
            else:
                w_di = torch.cat([hc.input_mix_weight_down.weight, hc.block_inject_weight.weight], dim=0).contiguous()
                hc.register_buffer("w_down_inj", w_di, persistent=False)
                hc.register_buffer("w_up", hc.input_mix_weight_up.weight.contiguous(), persistent=False)
            del hc.input_mix_weight_down, hc.input_mix_weight_up, hc.block_inject_weight
            hc._fused_has_inj = True
            def make_hc_fwd(m, w8_flag):
                def hc_fwd(hyper_input: torch.Tensor):
                    normed = ker.qwen4_rmsnorm(hyper_input, m.hc_norm.weight, m.hidden_size, m.hc_norm.eps)
                    di = pk.w8a16_linear(normed, m.w_down_inj_i8, m.w_down_inj_sc) if w8_flag else F.linear(normed, m.w_down_inj)
                    down = di[..., :256]
                    inj_raw = di[..., 256:]
                    up = pk.w8a16_linear(F.silu(down * 0.25), m.w_up_i8, m.w_up_sc) if w8_flag else F.linear(F.silu(down * 0.25), m.w_up)
                    if hyper_input.shape[0] == 1 and hyper_input.shape[1] == 1:
                        mixed = ker.hc_mix(up, normed)
                        return mixed, hyper_input, inj_raw
                    mixed = (torch.sigmoid(up).unflatten(-1, (4, 2048)) * normed.unflatten(-1, (4, 2048))).mean(dim=-2)
                    inj = 2.0 * torch.sigmoid(inj_raw * 0.25)
                    return mixed, hyper_input, inj
                return hc_fwd
            hc.forward = make_hc_fwd(hc, is_w8)
        else:
            if is_w8:
                d_i8, d_sc = _to_w8(hc.input_mix_weight_down)
                u_i8, u_sc = _to_w8(hc.input_mix_weight_up)
                hc.register_buffer("w_down_i8", d_i8.contiguous(), persistent=False)
                hc.register_buffer("w_down_sc", d_sc.contiguous(), persistent=False)
                hc.register_buffer("w_up_i8", u_i8.contiguous(), persistent=False)
                hc.register_buffer("w_up_sc", u_sc.contiguous(), persistent=False)
            else:
                hc.register_buffer("w_down", hc.input_mix_weight_down.weight.contiguous(), persistent=False)
                hc.register_buffer("w_up", hc.input_mix_weight_up.weight.contiguous(), persistent=False)
            del hc.input_mix_weight_down, hc.input_mix_weight_up
            def make_mixer_fwd(m, w8_flag):
                def mixer_fwd(hyper_input: torch.Tensor):
                    normed = ker.qwen4_rmsnorm(hyper_input, m.hc_norm.weight, m.hidden_size, m.hc_norm.eps)
                    d = pk.w8a16_linear(normed, m.w_down_i8, m.w_down_sc) if w8_flag else F.linear(normed, m.w_down)
                    up = pk.w8a16_linear(F.silu(d * 0.25), m.w_up_i8, m.w_up_sc) if w8_flag else F.linear(F.silu(d * 0.25), m.w_up)
                    if hyper_input.shape[0] == 1 and hyper_input.shape[1] == 1:
                        return ker.hc_mix(up, normed)
                    return (torch.sigmoid(up).unflatten(-1, (4, 2048)) * normed.unflatten(-1, (4, 2048))).mean(dim=-2)
                return mixer_fwd
            hc.forward = make_mixer_fwd(hc, is_w8)

    # Patch DecoderLayer.forward to use 1-launch ker.hc_inject when seq_len == 1!
    for layer in model.model.layers:
        if getattr(layer.attn_hyper_connection, "_fused_has_inj", False):
            def make_layer_fwd(dl: Qwen4MoeTextDecoderLayer):
                def dl_fwd(
                    hidden_states,
                    position_embeddings,
                    attention_mask=None,
                    conv_mask=None,
                    cache=None,
                    ple_input_ids=None,
                    **kwargs,
                ):
                    if dl.ple is not None:
                        hidden_states = hidden_states + dl.ple(
                            hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs
                        )
                    is_tok1 = (hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1)

                    h_in, hyper_input, inj = dl.attn_hyper_connection(hidden_states)
                    if dl.layer_type == "linear_attention":
                        h_out = dl.linear_attn(h_in, cache=cache, attention_mask=conv_mask, **kwargs)
                    else:
                        h_out, _ = dl.self_attn(
                            h_in, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs
                        )
                    if is_tok1:
                        hidden_states = ker.hc_inject(hyper_input, h_out, inj)
                    else:
                        hidden_states = hyper_input + (h_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

                    h_in, hyper_input, inj = dl.mlp_hyper_connection(hidden_states)
                    h_out = dl.mlp(h_in)
                    if is_tok1:
                        hidden_states = ker.hc_inject(hyper_input, h_out, inj)
                    else:
                        hidden_states = hyper_input + (h_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
                    return hidden_states
                return dl_fwd
            layer.forward = make_layer_fwd(layer)

    # 3d. Fuse 30 GatedDeltaNet layers (ZERO extra VRAM via views!):
    for layer in model.model.layers:
        if not hasattr(layer, "linear_attn"):
            continue
        dn: Qwen4MoeTextGatedDeltaNet = layer.linear_attn
        is_w8 = backbone_w8 and getattr(dn.in_proj_qkv, "w_i8", None) is not None
        if not is_w8 and getattr(dn.in_proj_qkv, "weight", None) is None:
            continue
        if is_w8:
            q_i8, q_sc = _to_w8(dn.in_proj_qkv)
            z_i8, z_sc = _to_w8(dn.in_proj_z)
            b_i8, b_sc = _to_w8(dn.in_proj_b)
            a_i8, a_sc = _to_w8(dn.in_proj_a)
            w_i8 = torch.cat([q_i8, z_i8, b_i8, a_i8], dim=0).contiguous()
            w_sc = torch.cat([q_sc, z_sc, b_sc, a_sc], dim=0).contiguous()
            dn.in_proj_qkv.w_i8, dn.in_proj_qkv.w_sc = w_i8[:8192], w_sc[:8192]
            dn.in_proj_z.w_i8, dn.in_proj_z.w_sc = w_i8[8192:12288], w_sc[8192:12288]
            dn.register_buffer("w_qkvzba_i8", w_i8, persistent=False)
            dn.register_buffer("w_qkvzba_sc", w_sc, persistent=False)
        else:
            w_qkvzba = torch.cat([
                dn.in_proj_qkv.weight, dn.in_proj_z.weight, dn.in_proj_b.weight, dn.in_proj_a.weight
            ], dim=0).contiguous()
            dn.in_proj_qkv.weight = w_qkvzba[:8192]
            dn.in_proj_z.weight = w_qkvzba[8192:12288]
            dn.in_proj_b.weight = nn.Parameter(w_qkvzba[12288:12320], requires_grad=False)
            dn.in_proj_a.weight = nn.Parameter(w_qkvzba[12320:12352], requires_grad=False)
            dn.register_buffer("w_qkvzba", w_qkvzba, persistent=False)
        dn.register_buffer("conv_w_2d", dn.conv1d.weight.squeeze(1).contiguous(), persistent=False)
        use_sig_gate = (dn.norm.activation == "sigmoid")
        orig_dn_fwd = Qwen4MoeTextGatedDeltaNet.forward

        def make_dn_fwd(m: Qwen4MoeTextGatedDeltaNet, use_sig: bool, w8_flag: bool):
            def dn_fwd(hidden_states, cache=None, attention_mask=None, **kwargs):
                batch_size, seq_len, _ = hidden_states.shape
                if (
                    batch_size == 1
                    and seq_len == 1
                    and cache is not None
                    and not cache.is_recording_past(m.layer_idx)
                ):
                    rec_state = cache.get_recurrent_state(m.layer_idx, state_idx=0)
                    conv_state = cache.get_conv_state(m.layer_idx, state_idx=0)
                    if rec_state is not None and conv_state is not None:
                        proj = pk.w8a16_linear(hidden_states, m.w_qkvzba_i8, m.w_qkvzba_sc) if w8_flag else F.linear(hidden_states, m.w_qkvzba)
                        qkv = proj[..., :8192].contiguous()
                        z   = proj[..., 8192:12288].contiguous()
                        b   = proj[..., 12288:12320].contiguous()
                        a   = proj[..., 12320:12352].contiguous()
                        cache.increase_count(m.layer_idx, 0)
                        qkv_conv = ker.causal_conv1d_update_k4_silu(qkv, conv_state, m.conv_w_2d)
                        core = ker.deltanet_step_norm(
                            qkv_conv, z, a, b, m.A_log, m.dt_bias, m.norm.weight, rec_state,
                            eps=m.norm.variance_epsilon, use_sigmoid_gate=use_sig,
                        )
                        return pk.w8a16_linear(core, m.out_proj.w_i8, m.out_proj.w_sc) if w8_flag else F.linear(core, m.out_proj.weight)
                return orig_dn_fwd(m, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
            return dn_fwd
        dn.forward = make_dn_fwd(dn, use_sig_gate, is_w8)

    # 3e. Fuse 10 Full Self-Attention layers (ZERO extra VRAM via views!):
    for layer in model.model.layers:
        if not hasattr(layer, "self_attn"):
            continue
        attn: Qwen4MoeTextAttention = layer.self_attn
        is_w8 = backbone_w8 and getattr(attn.q_proj, "w_i8", None) is not None
        if not is_w8 and getattr(attn.q_proj, "weight", None) is None:
            continue
        if is_w8:
            q_i8, q_sc = _to_w8(attn.q_proj)
            k_i8, k_sc = _to_w8(attn.k_proj)
            v_i8, v_sc = _to_w8(attn.v_proj)
            w_i8 = torch.cat([q_i8, k_i8, v_i8], dim=0).contiguous()
            w_sc = torch.cat([q_sc, k_sc, v_sc], dim=0).contiguous()
            attn.q_proj.w_i8, attn.q_proj.w_sc = w_i8[:8192], w_sc[:8192]
            attn.k_proj.w_i8, attn.k_proj.w_sc = w_i8[8192:8704], w_sc[8192:8704]
            attn.v_proj.w_i8, attn.v_proj.w_sc = w_i8[8704:9216], w_sc[8704:9216]
            attn.register_buffer("w_qkv_i8", w_i8, persistent=False)
            attn.register_buffer("w_qkv_sc", w_sc, persistent=False)
        else:
            w_qkv = torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0).contiguous()
            attn.q_proj.weight = w_qkv[:8192]
            attn.k_proj.weight = w_qkv[8192:8704]
            attn.v_proj.weight = w_qkv[8704:9216]
            attn.register_buffer("w_qkv", w_qkv, persistent=False)
        orig_attn_fwd = Qwen4MoeTextAttention.forward

        def make_attn_fwd(m: Qwen4MoeTextAttention, w8_flag: bool):
            def attn_fwd(hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                bsz, seq_len, _ = hidden_states.shape
                if bsz == 1 and seq_len == 1 and cache is not None:
                    kv_seen = cache.get_seq_length(m.layer_idx)
                    if kv_seen + 1 <= m.config.indexer_budget:
                        qkv = pk.w8a16_linear(hidden_states, m.w_qkv_i8, m.w_qkv_sc) if w8_flag else F.linear(hidden_states, m.w_qkv)
                        q_gate = qkv[..., :8192].view(1, 1, 16, 512)
                        query_states, gate = torch.chunk(q_gate, 2, dim=-1)
                        key_states = qkv[..., 8192:8704].view(1, 1, 2, 256)
                        value_states = qkv[..., 8704:9216].view(1, 1, 2, 256)

                        query_states = ker.qwen4_rmsnorm(query_states, m.q_norm.weight, None, m.q_norm.eps).transpose(1, 2)
                        key_states = ker.qwen4_rmsnorm(key_states, m.k_norm.weight, None, m.k_norm.eps).transpose(1, 2)
                        value_states = value_states.transpose(1, 2)

                        cos, sin = position_embeddings
                        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                        key_states, value_states = cache.update(key_states, value_states, m.layer_idx, kwargs=kwargs)

                        attn_out = F.scaled_dot_product_attention(
                            query_states, key_states, value_states, is_causal=False, scale=m.scaling, enable_gqa=True
                        )
                        attn_out = attn_out.transpose(1, 2).reshape(1, 1, 4096) * torch.sigmoid(gate.reshape(1, 1, 4096))
                        return (pk.w8a16_linear(attn_out, m.o_proj.w_i8, m.o_proj.w_sc) if w8_flag else F.linear(attn_out, m.o_proj.weight)), None
                return orig_attn_fwd(m, hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
            return attn_fwd
        attn.forward = make_attn_fwd(attn, is_w8)
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 4. Model Loader & Fast Generation
# ---------------------------------------------------------------------------

def _set_module_by_name(root: nn.Module, dotted: str, new_mod: nn.Module):
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _set_param_by_name(root: nn.Module, dotted: str, tensor: torch.Tensor):
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    attr = parts[-1]
    if isinstance(getattr(parent, attr, None), nn.Parameter):
        setattr(parent, attr, nn.Parameter(tensor, requires_grad=False))
    else:
        parent.register_buffer(attr, tensor)


def load_qwen4_tokenizer(model_dir: str | Path):
    """Load Qwen4Tokenizer directly from local tokenization_qwen4.py (avoids optional xgrammar check)."""
    model_dir = Path(model_dir)
    pkg_name = "_qwen4_local_tok"
    if pkg_name not in sys.modules:
        import types
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(model_dir)]
        sys.modules[pkg_name] = pkg
        for mod_stem in ("encoding_qwen4", "tokenization_qwen4"):
            spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod_stem}", str(model_dir / f"{mod_stem}.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"{pkg_name}.{mod_stem}"] = mod
            spec.loader.exec_module(mod)
    Qwen4Tokenizer = sys.modules[f"{pkg_name}.tokenization_qwen4"].Qwen4Tokenizer
    return Qwen4Tokenizer.from_pretrained(str(model_dir))


def load_qwen4_e8(
    model_dir: str | Path,
    device: str = "cuda",
    lru_experts: int = 0,
    pin_moe_cpu: bool = True,
    dequant_backbone: bool = True,
    quality_mode: str = "auto",
    prewarm_ngram: bool = True,
    backbone_w8: bool = True,
    reserve_mtp: bool = True,
    max_ctx: int = 131072,
    moe_subdir: str = "",
):
    from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForCausalLM
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextNGramEmbedding,
        Qwen4MoeTextRotaryEmbedding,
        _build_layer_multipliers,
    )
    from phase_mtp_kernels import PhaseMtpKernels

    t0 = time.time()
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    full_cfg = Qwen4MoeConfig(**cfg_raw)
    text_cfg = full_cfg.text_config
    text_cfg._attn_implementation = "sdpa"

    use_leech_1p5 = quality_mode in ("14gb_leech", "11gb_leech") or ("1p5" in moe_subdir)
    use_leech_moe = (not use_leech_1p5) and (quality_mode in ("19gb_leech", "16gb_leech", "13gb_leech") or ("leech" in moe_subdir))
    use_bf16_ldlq = quality_mode in ("16gb_bf16", "13gb_bf16")
    use_moe_c2 = (not use_leech_moe) and (not use_leech_1p5) and quality_mode in ("auto", "3bit", "hybrid", "17gb") and (manifest["profile_cfg"]["moe"] == "e8_3bit")
    use_ng_1bit = quality_mode in ("17gb", "13gb", "13gb_rtn", "13gb_bf16", "13gb_leech", "11gb_leech") and (model_dir / "ngram_e8_1bit_q.bin").exists()
    use_ng_c2 = (not use_ng_1bit) and quality_mode in ("auto", "3bit", "19gb_leech") and (manifest["profile_cfg"]["ngram"] == "e8_3bit")
    if moe_subdir:
        ldlq_dir_name = moe_subdir
    elif use_leech_1p5:
        ldlq_dir_name = "moe_leech24_1p5bit"
    elif use_leech_moe:
        ldlq_dir_name = "moe_leech24_2bit"
    elif use_bf16_ldlq and (model_dir / "moe_ldlq_2bit_bf16" / "layer_00_gate_up.safetensors").exists():
        ldlq_dir_name = "moe_ldlq_2bit_bf16"
    else:
        ldlq_dir_name = "moe_ldlq_2bit"
    use_ldlq_moe = (not use_leech_moe) and (not use_leech_1p5) and (quality_mode in ("13gb", "16gb", "13gb_bf16", "16gb_bf16") or bool(moe_subdir)) and (model_dir / ldlq_dir_name / "layer_00_gate_up.safetensors").exists()
    has_mtp = reserve_mtp and (model_dir / "mtp_manifest.json").exists()
    use_w8 = dequant_backbone and backbone_w8

    # Auto-size GPU slab safely strictly inside physical VRAM (avoids Windows WDDM shared-mem spill!)
    if lru_experts <= 0:
        total_vram_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
        backbone_est_gb = (2.65 if use_w8 else 4.75) if dequant_backbone else 1.75
        kv_extra_gb = (max(max_ctx - 32768, 0) * 2772.0) / 1e9 if has_mtp else 0.0
        mtp_est_gb = ((0.85 if use_moe_c2 else 0.75) + kv_extra_gb) if has_mtp else 0.10
        headroom_gb = 2.65  # Keeps PyTorch reserved <= 10.9 GB on 12 GB Windows WDDM (ZERO spill!)
        avail_gb = max(total_vram_gb - backbone_est_gb - mtp_est_gb - headroom_gb, 0.5)
        bytes_per_exp = 1_310_720 if use_moe_c2 else (626_000 if use_leech_1p5 else (908_000 if use_leech_moe else 896_000))
        lru_experts = min(int(avail_gb * 1e9 // bytes_per_exp), 10240)

    print(
        f"Loading Qwen4-35B-A3B E8-CUDA (profile={manifest['profile']}, mode={quality_mode}, "
        f"w8_bb={use_w8}, mtp={has_mtp}, slab={lru_experts}) ...",
        flush=True,
    )
    ctx = E8GPUContext(device)
    ker = E8CudaKernels.get()
    pk = PhaseMtpKernels.get() if use_w8 else None

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)

    bb_path = model_dir / "backbone.safetensors"
    if bb_path.exists():
        bb = load_file(str(bb_path))
    else:
        bb = {}
        for pf in sorted((model_dir / "backbone_parts").glob("*.safetensors")):
            bb.update(load_file(str(pf)))

    t_meta: dict[str, dict] = manifest["tensors"]
    n_e8_lin = 0
    n_exact = 0

    for name, info in t_meta.items():
        cat = info["cat"]
        if cat == "BACKBONE_MAT" or cat == "EMBED_LMHEAD":
            c1 = bb[f"{name}.__c1"].to(device)
            sc = bb[f"{name}.__scales"].to(device)
            c2 = bb[f"{name}.__c2"].to(device) if f"{name}.__c2" in bb else None
            mod_name = name[:-len(".weight")] if name.endswith(".weight") else name
            if "embed_tokens" in name:
                mod = E8Embedding(c1, sc, ctx, info["mode"], info.get("gamma", 0.0), c2)
            else:
                mod = E8Linear(
                    c1, sc, ctx, info["mode"], info.get("gamma", 0.0), c2,
                    dequant_resident=dequant_backbone, w8_resident=use_w8, pk=pk,
                )
            _set_module_by_name(model, mod_name, mod)
            n_e8_lin += 1
        elif cat in ("EXACT_ROUTER", "EXACT_SMALL"):
            t = bb[name].to(device=device)
            _set_param_by_name(model, name, t)
            n_exact += 1

    del bb
    ng_mode_run = "e8_1bit" if use_ng_1bit else ("e8_3bit" if use_ng_c2 else "e8_2bit")
    ng_mod = E8NgramEmbedding(
        model_dir=model_dir,
        total_rows=manifest["ngram_total_rows"],
        dim=manifest["ngram_dim"],
        block_size=manifest["block_size"],
        mode=ng_mode_run,
        gamma=manifest.get("ngram_gamma", 0.0) if ng_mode_run == "e8_3bit" else 0.0,
        ctx=ctx,
        ker=ker,
        pk=pk,
    )
    model.model.layers[1].ple.ple_embedding.ngram_embedding = ng_mod

    rot = model.model.rotary_emb
    inv_freq, attn_scale = Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(text_cfg)
    rot.inv_freq = inv_freq.to(device)
    rot.original_inv_freq = inv_freq.clone().to(device)
    rot.attention_scaling = attn_scale

    ple_emb: Qwen4MoeTextNGramEmbedding = model.model.layers[1].ple.ple_embedding
    ple_emb.layer_multipliers = _build_layer_multipliers(
        ple_emb.unigram_vocab_size, ple_emb.ngram_size, ple_emb.ple_layer_index, ple_emb.seed
    ).to(device)
    ple_emb.ngram_heads_vocab_sizes = torch.tensor(ple_emb.head_vocab_sizes, dtype=torch.long, device=device)
    ple_emb.ngram_heads_offsets = torch.tensor(ple_emb.head_offsets, dtype=torch.long, device=device)

    # Fuse backbone & release temporary dequant/concat buffers BEFORE allocating the big MoE VRAM slab!
    if dequant_backbone:
        optimize_qwen4_backbone(model, ker, pk=pk, backbone_w8=use_w8)
    gc.collect()
    torch.cuda.empty_cache()

    model._model_dir = model_dir
    model._backbone_w8 = use_w8

    if use_leech_1p5:
        from leech24_1p5_cuda_kernels import L24A38CudaKernels
        aker = L24A38CudaKernels.get()
        slab = L24A38GPUSlabLRUCache(capacity=lru_experts, device=device)
        res_note = "100% ALL-40L VRAM (0 GB pinned MoE RAM, ZERO PCIe offload!)" if slab.all_resident else f"LRU slab={slab.capacity} + pinned PCIe"
        print(f"  [MoE] Loading 38-Bit Asymmetric Leech-24D (L24A-38 1.583 bpp) from {ldlq_dir_name}/ -> {res_note}", flush=True)
        for L in range(text_cfg.num_hidden_layers):
            gu_dict = load_file(str(model_dir / ldlq_dir_name / f"layer_{L:02d}_gate_up.safetensors"))
            dn_dict = load_file(str(model_dir / ldlq_dir_name / f"layer_{L:02d}_down.safetensors"))
            model.model.layers[L].mlp.experts = L24A38MoEExperts(
                layer_idx=L, gu_dict=gu_dict, dn_dict=dn_dict, ctx=ctx, slab=slab, ker=ker, aker=aker, pin_cpu=pin_moe_cpu,
            )
            del gu_dict, dn_dict
        if slab.all_resident:
            slab.sync_slot_table_to_gpu()
    elif use_leech_moe:
        from leech24_cuda_kernels import L24SCudaKernels
        lker = L24SCudaKernels.get()
        slab = L24SGPUSlabLRUCache(capacity=lru_experts, device=device)
        print(f"  [MoE] Loading 24D Algebraic Leech (L24S 2.25 bpp) MoE experts from {ldlq_dir_name}/!", flush=True)
        for L in range(text_cfg.num_hidden_layers):
            gu_dict = load_file(str(model_dir / ldlq_dir_name / f"layer_{L:02d}_gate_up.safetensors"))
            dn_dict = load_file(str(model_dir / ldlq_dir_name / f"layer_{L:02d}_down.safetensors"))
            model.model.layers[L].mlp.experts = L24SMoEExperts(
                layer_idx=L, gu_dict=gu_dict, dn_dict=dn_dict, ctx=ctx, slab=slab, ker=ker, lker=lker, pin_cpu=pin_moe_cpu,
            )
    else:
        slab = GPUSlabLRUCache(capacity=lru_experts, use_3bit=use_moe_c2, device=device)
        if use_ldlq_moe:
            print(f"  [MoE] Loading Hessian-LDLQ 2-bit MoE experts from {ldlq_dir_name}/!", flush=True)
        for L in range(text_cfg.num_hidden_layers):
            gu_key = f"model.layers.{L}.mlp.experts.gate_up_proj"
            dn_key = f"model.layers.{L}.mlp.experts.down_proj"
            if use_ldlq_moe:
                gu_dict = load_file(str(model_dir / ldlq_dir_name / f"layer_{L:02d}_gate_up.safetensors"))
                dn_dict = load_file(str(model_dir / ldlq_dir_name / f"layer_{L:02d}_down.safetensors"))
            else:
                gu_dict = load_file(str(model_dir / t_meta[gu_key]["file"]))
                dn_dict = load_file(str(model_dir / t_meta[dn_key]["file"]))
            gu_m = dict(t_meta[gu_key])
            dn_m = dict(t_meta[dn_key])
            if not use_moe_c2:
                gu_dict.pop("c2", None)
                dn_dict.pop("c2", None)
                gu_m["mode"] = "e8_2bit"
                dn_m["mode"] = "e8_2bit"
                gu_m["gamma"] = 0.0
                dn_m["gamma"] = 0.0
            model.model.layers[L].mlp.experts = E8MoEExperts(
                layer_idx=L,
                gu_dict=gu_dict,
                dn_dict=dn_dict,
                gu_meta=gu_m,
                dn_meta=dn_m,
                ctx=ctx,
                slab=slab,
                ker=ker,
                pin_cpu=pin_moe_cpu,
            )

    if prewarm_ngram:
        ng_mod.prewarm_os_cache()

    meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    assert not meta_left, f"Unmaterialized meta tensors left: {meta_left[:10]}"

    model.eval()
    tokenizer = load_qwen4_tokenizer(model_dir)
    vram_gb = torch.cuda.memory_allocated() / 1e9
    vram_res = torch.cuda.memory_reserved() / 1e9
    print(
        f"Loaded in {time.time()-t0:.1f}s | {n_e8_lin} E8 + {n_exact} exact + 40 Fused-CUDA MoE + 160M N-gram | "
        f"VRAM alloc={vram_gb:.2f} GB, res={vram_res:.2f} GB (slab={lru_experts} slots!)",
        flush=True,
    )
    return model, tokenizer, slab


@torch.no_grad()
def fast_decode_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 180,
    eos_token_ids: tuple[int, ...] = (248046, 248044),
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    streamer=None,
    use_cudagraph: bool = True,
    use_mtp: bool = True,
    draft_steps: int = 2,
    max_seq_len: int = 131072,
    max_promote_per_tok: int = 12,
    kv_mode: str = "leech24",
) -> tuple[list[int], float, float]:
    """
    Ultra-fast cached decode loop:
      1. Native Qwen4 MTP Speculative + PhaseAttn-Leech24 (128K-1M Biphasic KV) CUDAGraph when mtp_manifest.json exists.
      2. Full 40-layer B=1 CUDAGraph (30-45 tok/s) when --no-mtp and seq_len <= 2048.
      3. Seamless eager zero-sync fallback for --low-vram or --no-cudagraph.
    Returns (generated_token_ids, prefill_sec, decode_sec).
    """
    hc0 = model.model.layers[0].attn_hyper_connection
    has_fused_bb = hasattr(hc0, "w_down_inj") or hasattr(hc0, "w_down_inj_i8")
    model_dir = getattr(model, "_model_dir", None)
    has_mtp = use_mtp and model_dir is not None and (Path(model_dir) / "mtp_manifest.json").exists()

    if use_cudagraph and has_mtp and has_fused_bb and input_ids.is_cuda and input_ids.shape[0] == 1 and (input_ids.shape[1] + max_new_tokens < max_seq_len):
        from qwen4_mtp_phase import Qwen4MTPPhaseDecoder
        dec = getattr(model, "_mtp_decoder", None)
        if dec is None or dec.K != draft_steps or dec.max_ctx < max_seq_len or dec.kv_mode != kv_mode:
            dec = Qwen4MTPPhaseDecoder(model, model_dir, draft_steps=draft_steps, max_ctx=max_seq_len, kv_mode=kv_mode)
            model._mtp_decoder = dec
        gen_ids, t_pre, t_dec, stats = dec.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids,
            temperature=temperature,
            top_k=top_k,
            max_promote_per_tok=max_promote_per_tok,
            streamer=streamer,
        )
        model._last_decode_stats = stats
        return gen_ids, t_pre, t_dec

    cg_max = min(max_seq_len, int(model.config.indexer_budget))
    can_cg = (
        use_cudagraph
        and input_ids.is_cuda
        and input_ids.shape[0] == 1
        and (input_ids.shape[1] + max_new_tokens <= cg_max)
        and has_fused_bb
    )
    if can_cg:
        from qwen4_cudagraph import Qwen4CUDAGraphDecoder
        dec = getattr(model, "_cg_decoder", None)
        if dec is None or dec.max_seq_len < cg_max:
            dec = Qwen4CUDAGraphDecoder(model, max_seq_len=cg_max)
            model._cg_decoder = dec
        return dec.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids,
            temperature=temperature,
            top_k=top_k,
            max_promote_per_tok=max_promote_per_tok,
            streamer=streamer,
        )

    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config)
    device = input_ids.device
    seq_len = input_ids.shape[1]

    # 1. Prefill
    slab = model.model.layers[0].mlp.experts.slab
    slab.flush_async_promotions()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=device)
    out = model(input_ids=input_ids, attention_mask=attn_mask, cache=cache, use_cache=True, logits_to_keep=1)
    slab.sync_slot_table_to_gpu()
    logits = out.logits[:, -1, :]
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0

    def sample_next(lg: torch.Tensor) -> int:
        if temperature <= 0.0:
            return int(torch.argmax(lg, dim=-1).item())
        probs = F.softmax(lg.float() / temperature, dim=-1)
        if top_k > 0:
            vals, idxs = torch.topk(probs, top_k, dim=-1)
            probs = torch.zeros_like(probs).scatter_(-1, idxs, vals)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        return int(torch.multinomial(probs, num_samples=1).item())

    gen_ids: list[int] = []
    nxt = sample_next(logits)
    gen_ids.append(nxt)
    if streamer is not None:
        streamer.put(torch.tensor([[nxt]]))

    # 2. Fast single-token decode (bypass per-step compression_mask rebuilds when kv_len <= 2048!)
    pos_buf = torch.empty((3, 1, 1), dtype=torch.long, device=device)
    tok_buf = torch.empty((1, 1), dtype=torch.long, device=device)
    empty_masks = {"indexed_attention": None, "linear_attention": None}

    torch.cuda.synchronize()
    t_dec_start = time.perf_counter()
    cur_pos = seq_len

    for _ in range(max_new_tokens - 1):
        if nxt in eos_token_ids:
            break
        tok_buf.fill_(nxt)
        pos_buf.fill_(cur_pos)
        cur_pos += 1

        # Pass prebuilt empty_masks dict when within 2048 budget -> skips mask factory overhead completely!
        am = empty_masks if cur_pos <= model.config.indexer_budget else None
        out = model(
            input_ids=tok_buf,
            attention_mask=am,
            position_ids=pos_buf,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        nxt = sample_next(out.logits[:, -1, :])
        slab.end_of_token_update(max_promote=32)
        gen_ids.append(nxt)
        if streamer is not None:
            streamer.put(torch.tensor([[nxt]]))

    if streamer is not None:
        streamer.end()
    torch.cuda.synchronize()
    t_decode = time.perf_counter() - t_dec_start
    return gen_ids, t_prefill, t_decode


@torch.no_grad()
def run_chat_prompts(
    model_dir: str,
    prompts: list[str],
    max_new_tokens: int = 180,
    lru_experts: int = 0,
    enable_thinking: bool = False,
    quality_mode: str = "auto",
    dequant_backbone: bool = True,
    use_cudagraph: bool = True,
    prewarm_ngram: bool = True,
    use_mtp: bool = True,
    draft_steps: int = 2,
    backbone_w8: bool = True,
    max_ctx: int = 131072,
):
    model, tokenizer, slab = load_qwen4_e8(
        model_dir,
        lru_experts=lru_experts,
        dequant_backbone=dequant_backbone,
        quality_mode=quality_mode,
        prewarm_ngram=prewarm_ngram,
        backbone_w8=backbone_w8,
        reserve_mtp=use_mtp,
        max_ctx=max_ctx,
    )

    for idx, prompt in enumerate(prompts, 1):
        print(f"\n{'='*72}\n[Prompt {idx}] {prompt}\n{'='*72}", flush=True)
        batch = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=enable_thinking,
            reasoning_effort="low" if enable_thinking else "off",
        )
        input_ids = batch["input_ids"].to("cuda")
        h0, m0 = slab.hits, slab.misses
        gen_ids, t_pre, t_dec = fast_decode_generate(
            model,
            input_ids,
            max_new_tokens=max_new_tokens,
            use_cudagraph=use_cudagraph,
            use_mtp=use_mtp,
            draft_steps=draft_steps,
            max_seq_len=max_ctx,
        )
        ans = tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_gen = len(gen_ids)
        dh, dm = slab.hits - h0, slab.misses - m0
        hit_rate = 100.0 * dh / max(dh + dm, 1)
        vram_peak = torch.cuda.max_memory_allocated() / 1e9
        dec_tps = max(n_gen - 1, 1) / max(t_dec, 1e-6)
        tot_tps = n_gen / max(t_pre + t_dec, 1e-6)
        st = getattr(model, "_last_decode_stats", None)
        mtp_str = f" | MTP avg={st['avg_tok_per_cycle']:.2f} tok/cyc" if st else ""
        print(ans, flush=True)
        print(
            f"\n--> {n_gen} tokens | decode={dec_tps:.2f} tok/s ({t_dec:.2f}s) | total={tot_tps:.2f} tok/s (prefill={t_pre:.2f}s)"
            f"{mtp_str} | Slab hit={hit_rate:.1f}% ({len(slab.cache)}/{slab.capacity}) | Peak VRAM={vram_peak:.2f} GB",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--max-tokens", type=int, default=180)
    p.add_argument("--lru-experts", type=int, default=0, help="0 = auto-size safely for GPU VRAM")
    p.add_argument("--think", action="store_true")
    p.add_argument(
        "--quality-mode",
        choices=["auto", "3bit", "19gb_leech", "17gb", "16gb_leech", "16gb", "14gb_leech", "13gb_leech", "13gb", "11gb_leech", "hybrid", "2bit", "13gb_rtn"],
        default="auto",
    )
    p.add_argument("--low-vram", action="store_true")
    p.add_argument("--no-cudagraph", action="store_true")
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--draft-steps", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--bf16-backbone", action="store_true")
    p.add_argument("--no-prewarm", action="store_true")
    p.add_argument("--prompt", type=str, action="append", default=[])
    args = p.parse_args()

    default_prompts = [
        "Explain in 3 concise sentences why the E8 lattice achieves the densest sphere packing in 8 dimensions.",
        "Объясни простыми словами, что такое преобразование Адамара и зачем оно нужно при сжатии весов нейросетей.",
        "Реши задачу пошагово: в комнате 3 лампочки и 3 выключателя снаружи. Как за один заход определить, какой выключатель к какой лампочке?",
        "Write a clean Python function `is_prime(n)` and briefly explain its time complexity.",
    ]
    run_chat_prompts(
        args.model_dir,
        args.prompt or default_prompts,
        args.max_tokens,
        args.lru_experts,
        args.think,
        args.quality_mode,
        not args.low_vram,
        not args.no_cudagraph,
        not args.no_prewarm,
        not args.no_mtp,
        args.draft_steps,
        not args.bf16_backbone,
        args.max_ctx,
    )
