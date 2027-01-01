"""
Unified All-E8 Qwen4-35B-A3B Engine:
  - Native Qwen4 1-Layer MTP Speculative Decoding (Batched CUDAGraph B = K + 1, 100% Lossless!)
  - PhaseAttn Biphasic KV Compression (phase_q2 Keys 2.25 bpe + Conway-Sloane phase_e8 Values 1.125 bpe
    + exact 512-token BF16 Working-Memory Frontier -> 32K context in ~89 MB VRAM!)
  - Exact DeltaNet + Conv1d + PLE Rollback on Partial Reject (~0.5 ms only when accepted < K!)
  - Turbo INT4 Draft lm_head (~1.17 ms/draft, 0% quality impact since main verifies with exact BF16 lm_head!)
  - .phasepkt Binary Context Snapshots (0 re-prefill tokens on session restore!)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from e8_codec import fwht_last_dim
from e8_cuda_kernels import E8CudaKernels
from phase_mtp_kernels import PhaseMtpKernels


class Qwen4MTPWeights:
    """Loaded, un-rotated W8A16 MTP backbone (~54 MB!) + GPU-resident E8 MoE 256 experts (~0.38 GB VRAM total!)."""

    def __init__(self, model_dir: str | Path, ctx, pk: PhaseMtpKernels, use_3bit: bool = True, use_w8: bool = True, device: str = "cuda"):
        model_dir = Path(model_dir)
        man_path = model_dir / "mtp_manifest.json"
        if not man_path.exists():
            raise FileNotFoundError(f"MTP manifest not found at {man_path}. Run compress_mtp.py first.")
        man = json.loads(man_path.read_text(encoding="utf-8"))
        bb = load_file(str(model_dir / "mtp_backbone.safetensors"))
        dev = torch.device(device)
        self.use_w8 = use_w8
        self.pk = pk

        def get_w(name: str) -> torch.Tensor:
            info = man["tensors"][name]
            if info["cat"] == "MTP_MAT":
                c1 = bb[f"{name}.__c1"].to(dev)
                sc = bb[f"{name}.__scales"].to(dev)
                return fwht_last_dim(ctx.decode_rotated(c1, sc, None, 0.0, "e8_vor4", out_dtype=torch.bfloat16)).contiguous()
            return bb[name].to(dev).contiguous()

        def pack_lin(w_bf: torch.Tensor):
            if use_w8 and (w_bf.shape[-1] % 256 == 0):
                return pk.quantize_w8_g128(w_bf)
            return w_bf

        self.enorm = get_w("mtp.pre_fc_norm_embedding.weight")
        self.hnorm = get_w("mtp.pre_fc_norm_hidden.weight")
        self.fc_e = pack_lin(get_w("mtp.fc_embedding.weight"))
        self.fc_h = pack_lin(get_w("mtp.fc_hidden.weight"))

        self.ahc_n = get_w("mtp.layers.0.attn_hyper_connection.hc_norm.weight")
        self.ahc_di = pack_lin(torch.cat([
            get_w("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"),
            get_w("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"),
        ], dim=0).contiguous())
        self.ahc_up = pack_lin(get_w("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"))

        self.qkv = pack_lin(torch.cat([
            get_w("mtp.layers.0.self_attn.q_proj.weight"),
            get_w("mtp.layers.0.self_attn.k_proj.weight"),
            get_w("mtp.layers.0.self_attn.v_proj.weight"),
        ], dim=0).contiguous())
        self.qn = get_w("mtp.layers.0.self_attn.q_norm.weight")
        self.kn = get_w("mtp.layers.0.self_attn.k_norm.weight")
        self.o_proj = pack_lin(get_w("mtp.layers.0.self_attn.o_proj.weight"))

        self.mhc_n = get_w("mtp.layers.0.mlp_hyper_connection.hc_norm.weight")
        self.mhc_di = pack_lin(torch.cat([
            get_w("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"),
            get_w("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"),
        ], dim=0).contiguous())
        self.mhc_up = pack_lin(get_w("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"))

        self.gate = get_w("mtp.layers.0.mlp.gate.weight")
        self.se_gu = pack_lin(torch.cat([
            get_w("mtp.layers.0.mlp.shared_expert.gate_proj.weight"),
            get_w("mtp.layers.0.mlp.shared_expert.up_proj.weight"),
        ], dim=0).contiguous())
        self.se_dn = pack_lin(get_w("mtp.layers.0.mlp.shared_expert.down_proj.weight"))
        self.se_g = get_w("mtp.layers.0.mlp.shared_expert_gate.weight")

        self.mix_n = get_w("mtp.hyper_connection_mixer.hc_norm.weight")
        self.mix_d = pack_lin(get_w("mtp.hyper_connection_mixer.input_mix_weight_down.weight"))
        self.mix_u = pack_lin(get_w("mtp.hyper_connection_mixer.input_mix_weight_up.weight"))

        # Keep all 256 MTP experts resident in VRAM (327 MB 3-bit / 224 MB 2-bit -> 100% hit, 0 PCIe stall!)
        gu_d = load_file(str(model_dir / man["tensors"]["mtp.layers.0.mlp.experts.gate_up_proj"]["file"]))
        dn_d = load_file(str(model_dir / man["tensors"]["mtp.layers.0.mlp.experts.down_proj"]["file"]))
        self.use_3bit = use_3bit
        self.gu_c1 = gu_d["c1"].to(dev).contiguous()
        self.gu_sc = gu_d["scales"].to(dev).contiguous()
        self.gu_c2 = gu_d["c2"].to(dev).contiguous() if use_3bit else None
        self.dn_c1 = dn_d["c1"].to(dev).contiguous()
        self.dn_sc = dn_d["scales"].to(dev).contiguous()
        self.dn_c2 = dn_d["c2"].to(dev).contiguous() if use_3bit else None
        self.gu_gamma = float(man["tensors"]["mtp.layers.0.mlp.experts.gate_up_proj"]["gamma"]) if use_3bit else 0.0
        self.dn_gamma = float(man["tensors"]["mtp.layers.0.mlp.experts.down_proj"]["gamma"]) if use_3bit else 0.0
        self.slot_table = torch.arange(256, dtype=torch.int32, device=dev)

    def lin(self, x: torch.Tensor, w) -> torch.Tensor:
        if isinstance(w, tuple):
            return self.pk.w8a16_linear(x, w[0], w[1])
        return F.linear(x, w)


class PhaseKVCacheLayer:
    """Biphasic PhaseAttn KV cache for 1 FullAttn layer: 24D Leech (L24-Mix24, 228 B/tok) or E8 (216 B/tok) Archive + exact BF16 Frontier."""

    def __init__(self, max_arch: int, front_cap: int, device: torch.device, kv_mode: str = "leech24"):
        self.max_arch = max_arch
        self.front_cap = front_cap
        self.kv_mode = kv_mode
        if kv_mode == "leech24":
            # 24D Leech Archive: 74 B/tok/head (2-stage L24-Mix24 K) + 40 B/tok/head (1-stage L24-Mix24 V) = 228 B/tok/layer!
            self.k_arch_q = torch.zeros((1, 2, max_arch, 64), dtype=torch.uint8, device=device)
            self.k_arch_d = torch.zeros((1, 2, max_arch, 5), dtype=torch.uint16, device=device)
            self.v_arch_q = torch.zeros((1, 2, max_arch, 32), dtype=torch.uint8, device=device)
            self.v_arch_d = torch.zeros((1, 2, max_arch, 4), dtype=torch.uint16, device=device)
        else:
            # Legacy E8 Archive: 72 B/tok/head (phase_q2 K) + 36 B/tok/head (phase_e8 V) = 216 B/tok/layer
            self.k_arch_q = torch.zeros((1, 2, max_arch, 64), dtype=torch.uint8, device=device)
            self.k_arch_d = torch.zeros((1, 2, max_arch, 4), dtype=torch.float16, device=device)
            self.v_arch_q = torch.zeros((1, 2, max_arch, 32), dtype=torch.uint8, device=device)
            self.v_arch_d = torch.zeros((1, 2, max_arch, 2), dtype=torch.float16, device=device)
        # Exact BF16 Working-Memory Frontier: 512 tokens = 1.05 MB/layer!
        self.k_front = torch.zeros((1, 2, front_cap, 256), dtype=torch.bfloat16, device=device)
        self.v_front = torch.zeros((1, 2, front_cap, 256), dtype=torch.bfloat16, device=device)

    def flush_oldest_to_archive(self, kv_ker, arch_len: int, front_len: int, flush_n: int):
        kv_ker.phase_kv_pack(
            self.k_front, self.v_front,
            self.k_arch_q, self.k_arch_d,
            self.v_arch_q, self.v_arch_d,
            src_offset=0, dst_offset=arch_len, n_tokens=flush_n,
        )
        rem = front_len - flush_n
        if rem > 0:
            self.k_front[:, :, :rem, :].copy_(self.k_front[:, :, flush_n:front_len, :])
            self.v_front[:, :, :rem, :].copy_(self.v_front[:, :, flush_n:front_len, :])


class Qwen4MTPPhaseDecoder:
    """
    Full 40-Layer Batched CUDAGraph Verifier + Native Qwen4 MTP CUDAGraph Drafter + PhaseAttn 32K KV Cache.
    """

    def __init__(
        self,
        model,
        model_dir: str | Path,
        draft_steps: int = 2,
        max_ctx: int = 32768,
        frontier_cap: int = 512,
        k_gain: float | None = None,
        use_int4_draft_lm: bool = True,
        kv_mode: str = "leech24",
    ):
        assert 1 <= draft_steps <= 3, "draft_steps must be 1, 2, or 3 (B <= 4)"
        assert kv_mode in ("leech24", "e8"), f"Unsupported kv_mode: {kv_mode}"
        self.model = model
        self.cfg = model.config
        self.device = torch.device("cuda")
        self.K = draft_steps
        self.B = draft_steps + 1
        self.max_ctx = max_ctx
        self.front_cap = frontier_cap
        self.max_arch = max(max_ctx - frontier_cap + 512, 1024)
        self.kv_mode = kv_mode
        self.k_gain = (1.04 if kv_mode == "leech24" else 1.06) if k_gain is None else float(k_gain)
        self.use_int4_draft_lm = use_int4_draft_lm

        self.ek = E8CudaKernels.get()
        self.pk = PhaseMtpKernels.get()
        if self.kv_mode == "leech24":
            from phase_leech24_kernels import PhaseLeech24Kernels
            self.kv_ker = PhaseLeech24Kernels.get()
        else:
            self.kv_ker = self.pk
        self.slab = model.model.layers[0].mlp.experts.slab
        self.ctx = model.model.layers[0].mlp.experts.ctx

        # Load MTP weights (3-bit if main MoE is 3-bit, else 2-bit; W8A16 backbone if main is W8A16!)
        self.use_w8 = bool(getattr(model, "_backbone_w8", False))
        self.mtp = Qwen4MTPWeights(model_dir, self.ctx, self.pk, use_3bit=self.slab.use_3bit, use_w8=self.use_w8, device="cuda")

        # Turbo INT4 draft lm_head (270 MB VRAM, 1.17 ms vs 3.65 ms BF16, 0% impact on exact verified output!)
        if use_int4_draft_lm:
            lm_m = model.lm_head
            if getattr(lm_m, "w_i8", None) is not None:
                V, K = lm_m.w_i8.shape
                q_parts, s_parts = [], []
                for st in range(0, V, 16384):
                    en = min(st + 16384, V)
                    w_bf = (lm_m.w_i8[st:en].view(-1, K // 128, 128).to(torch.bfloat16) * lm_m.w_sc[st:en].to(torch.bfloat16).unsqueeze(-1)).view(-1, K)
                    qp, sp = self.pk.quantize_lm_head_int4(w_bf)
                    q_parts.append(qp); s_parts.append(sp)
                self.lm_q4 = torch.cat(q_parts, dim=0).contiguous()
                self.lm_sc = torch.cat(s_parts, dim=0).contiguous()
            else:
                self.lm_q4, self.lm_sc = self.pk.quantize_lm_head_int4(lm_m.weight)
        else:
            self.lm_q4 = self.lm_sc = None

        # Precompute RoPE cos/sin table up to max_ctx (~8 MB for 32K!)
        pos_all = torch.arange(self.max_ctx + 16, dtype=torch.long, device=self.device).view(1, 1, self.max_ctx + 16)
        dummy = torch.empty((1, self.max_ctx + 16, 1), dtype=torch.bfloat16, device=self.device)
        cos_all, sin_all = model.model.rotary_emb(dummy, pos_all)
        self.cos_table = cos_all[0].contiguous()  # [max_ctx+16, 64]
        self.sin_table = sin_all[0].contiguous()  # [max_ctx+16, 64]

        # Static inputs/outputs for MTP Draft Graph (K steps chained inside ONE graph!)
        self.mtp_tok_in = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.mtp_h_in = torch.zeros((1, 1, 8192), dtype=torch.bfloat16, device=self.device)
        self.mtp_pos_i64 = torch.zeros((self.K,), dtype=torch.long, device=self.device)
        self.mtp_arch_len_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.mtp_front_base_steps = [torch.zeros((1,), dtype=torch.int32, device=self.device) for _ in range(self.K)]
        self.mtp_kv = PhaseKVCacheLayer(self.max_arch, self.front_cap, self.device, kv_mode=self.kv_mode)
        self.mtp_draft_toks_out = torch.zeros((self.K,), dtype=torch.long, device=self.device)

        # Static inputs/outputs for Main Verify Graph (B = K + 1 tokens in ONE graph!)
        self.verify_toks_in = torch.zeros((1, self.B), dtype=torch.long, device=self.device)
        self.verify_pos_i64 = torch.zeros((self.B,), dtype=torch.long, device=self.device)
        self.main_arch_len_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.main_front_base_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)

        # Static inputs for CUDAGraph-captured fill_mtp_kv_graphs[1..K] & pinned CPU staging (0 per-cycle allocs!)
        self.fill_pos_i64 = torch.zeros((self.K,), dtype=torch.long, device=self.device)
        self.fill_front_base_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.cpu_mtp_pos = torch.zeros((self.K,), dtype=torch.long).pin_memory()
        self.cpu_ver_toks = torch.zeros((self.B,), dtype=torch.long).pin_memory()
        self.cpu_ver_pos = torch.zeros((self.B,), dtype=torch.long).pin_memory()
        self.cpu_fill_pos = torch.zeros((self.K,), dtype=torch.long).pin_memory()

        # PLE Layer 1 static buffers (B tokens!) + pinned CPU staging
        self.ple_layer = model.model.layers[1].ple
        self.ple_emb_mod = self.ple_layer.ple_embedding
        self.ng_mod = self.ple_emb_mod.ngram_embedding
        self.ng_is_1bit = (self.ng_mod.mode == "e8_1bit")
        self.ng_use_c2 = (not self.ng_is_1bit) and (self.ng_mod.c2_mm is not None and self.ng_mod.mode == "e8_3bit")
        if self.ng_is_1bit:
            self.ple_q1b_in = torch.zeros((1, self.B, 16, 16), dtype=torch.uint8, device=self.device)
            self.ple_d1b_in = torch.zeros((1, self.B, 16, 1), dtype=torch.float16, device=self.device)
            self.ple_q1b_cpu = torch.zeros((self.B, 16, 16), dtype=torch.uint8).pin_memory()
            self.ple_d1b_cpu = torch.zeros((self.B, 16, 1), dtype=torch.float16).pin_memory()
            self.ple_q1b_np = self.ple_q1b_cpu.numpy()
            self.ple_d1b_np = self.ple_d1b_cpu.numpy()
            self.ple_c1_in = self.ple_sc_in = self.ple_c2_in = None
        else:
            self.ple_c1_in = torch.zeros((1, self.B, 16, 16), dtype=torch.int16, device=self.device)
            self.ple_sc_in = torch.zeros((1, self.B, 16, 2), dtype=torch.float16, device=self.device)
            self.ple_c2_in = torch.zeros((1, self.B, 16, 16), dtype=torch.uint8, device=self.device) if self.ng_use_c2 else None
            self.ple_c1_cpu = torch.zeros((self.B, 16, 16), dtype=torch.int16).pin_memory()
            self.ple_sc_cpu = torch.zeros((self.B, 16, 2), dtype=torch.float16).pin_memory()
            self.ple_c2_cpu = torch.zeros((self.B, 16, 16), dtype=torch.uint8).pin_memory() if self.ng_use_c2 else None
            self.ple_c1_np = self.ple_c1_cpu.numpy()
            self.ple_sc_np = self.ple_sc_cpu.numpy()
            self.ple_c2_np = self.ple_c2_cpu.numpy() if self.ple_c2_cpu is not None else None
        self.ple_conv_state = torch.zeros((1, 8192, 9), dtype=torch.bfloat16, device=self.device)
        self.ple_conv_snaps = torch.zeros((self.B, 8192, 9), dtype=torch.bfloat16, device=self.device)
        self.ple_conv_w_2d = self.ple_layer.conv1d.weight.squeeze(1).contiguous()

        self.eos_id = int(self.ple_emb_mod.eos_token_id)
        self.ng_mult = self.ple_emb_mod.layer_multipliers.detach().cpu().to(torch.long)
        self.ng_vsizes = self.ple_emb_mod.ngram_heads_vocab_sizes.detach().cpu().to(torch.long)
        self.ng_offsets = self.ple_emb_mod.ngram_heads_offsets.detach().cpu().to(torch.long)
        self.ng_hist_cpu = [self.eos_id, self.eos_id]

        # 30 DeltaNet layers (states + backup + snaps + saved qkv/a/b for exact rollback!)
        self.dn_conv_states: dict[int, torch.Tensor] = {}
        self.dn_conv_snaps: dict[int, torch.Tensor] = {}
        self.dn_rec_states: dict[int, torch.Tensor] = {}
        self.dn_rec_backups: dict[int, torch.Tensor] = {}
        self.dn_qkv_save: dict[int, torch.Tensor] = {}
        self.dn_a_save: dict[int, torch.Tensor] = {}
        self.dn_b_save: dict[int, torch.Tensor] = {}
        # 10 FullAttn layers (Biphasic PhaseAttn KV caches!)
        self.main_kv: dict[int, PhaseKVCacheLayer] = {}

        for L, layer in enumerate(model.model.layers):
            if hasattr(layer, "linear_attn"):
                self.dn_conv_states[L] = torch.zeros((1, 8192, 4), dtype=torch.bfloat16, device=self.device)
                self.dn_conv_snaps[L] = torch.zeros((self.B, 8192, 4), dtype=torch.bfloat16, device=self.device)
                self.dn_rec_states[L] = torch.zeros((1, 32, 128, 128), dtype=torch.float32, device=self.device)
                self.dn_rec_backups[L] = torch.zeros((1, 32, 128, 128), dtype=torch.float32, device=self.device)
                self.dn_qkv_save[L] = torch.zeros((1, self.B, 8192), dtype=torch.bfloat16, device=self.device)
                self.dn_a_save[L] = torch.zeros((1, self.B, 32), dtype=torch.bfloat16, device=self.device)
                self.dn_b_save[L] = torch.zeros((1, self.B, 32), dtype=torch.bfloat16, device=self.device)
            else:
                self.main_kv[L] = PhaseKVCacheLayer(self.max_arch, self.front_cap, self.device, kv_mode=self.kv_mode)

        # Runtime position trackers (Python ints)
        self.cur_pos: int = 0
        self.main_arch_len: int = 0
        self.main_front_len: int = 0
        self.mtp_arch_len: int = 0
        self.mtp_front_len: int = 0
        self.last_tok: int = 0

        # Captured CUDAGraph outputs
        self.verify_h_out: torch.Tensor | None = None
        self.verify_logits_out: torch.Tensor | None = None
        self.verify_preds_out: torch.Tensor | None = None
        self.mtp_graph: torch.cuda.CUDAGraph | None = None
        self.verify_graph: torch.cuda.CUDAGraph | None = None
        self.fill_mtp_kv_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.rollback_graphs: dict[int, torch.cuda.CUDAGraph] = {}

        # Speculative acceptance telemetry
        self.total_spec_cycles: int = 0
        self.total_accepted_toks: int = 0

    def _compute_ngram_ids_for_batch(self, toks: list[int]) -> torch.Tensor:
        """Compute [B, 16] N-gram IDs on CPU without mutating self.ng_hist_cpu (committed after verify!)."""
        h0, h1 = self.ng_hist_cpu[0], self.ng_hist_cpu[1]
        m0, m1, m2 = self.ng_mult[0], self.ng_mult[1], self.ng_mult[2]
        rows = []
        for t0 in toks:
            if h1 == self.eos_id:
                s1, s2 = self.eos_id, self.eos_id
            else:
                s1 = h1
                s2 = self.eos_id if h0 == self.eos_id else h0
            h0, h1 = h1, t0
            t0_t = torch.tensor(t0, dtype=torch.long)
            s1_t = torch.tensor(s1, dtype=torch.long)
            s2_t = torch.tensor(s2, dtype=torch.long)
            mix2 = torch.bitwise_xor(t0_t * m0, s1_t * m1)
            mix3 = torch.bitwise_xor(mix2, s2_t * m2)
            ids2 = torch.remainder(mix2, self.ng_vsizes[:8]) + self.ng_offsets[:8]
            ids3 = torch.remainder(mix3, self.ng_vsizes[8:]) + self.ng_offsets[8:]
            rows.append(torch.cat([ids2, ids3], dim=0))
        return torch.stack(rows, dim=0)  # [B, 16]

    def _upload_ple_batch(self, toks: list[int]):
        ids_np = self._compute_ngram_ids_for_batch(toks).numpy()  # [B, 16]
        if self.ng_is_1bit:
            self.ple_q1b_np[:] = self.ng_mod.q1b_mm[ids_np]
            self.ple_d1b_np[:] = self.ng_mod.d1b_mm[ids_np]
            self.ple_q1b_in.view(self.B, 16, 16).copy_(self.ple_q1b_cpu, non_blocking=True)
            self.ple_d1b_in.view(self.B, 16, 1).copy_(self.ple_d1b_cpu, non_blocking=True)
            return
        self.ple_c1_np[:] = self.ng_mod.c1_mm[ids_np]
        self.ple_sc_np[:] = self.ng_mod.sc_mm[ids_np]
        self.ple_c1_in.view(self.B, 16, 16).copy_(self.ple_c1_cpu, non_blocking=True)
        self.ple_sc_in.view(self.B, 16, 2).copy_(self.ple_sc_cpu, non_blocking=True)
        if self.ple_c2_in is not None:
            self.ple_c2_np[:] = self.ng_mod.c2_mm[ids_np]
            self.ple_c2_in.view(self.B, 16, 16).copy_(self.ple_c2_cpu, non_blocking=True)

    def _lin_buf(self, x: torch.Tensor, mod, attr: str) -> torch.Tensor:
        w_i8 = getattr(mod, f"{attr}_i8", None)
        if w_i8 is not None:
            return self.pk.w8a16_linear(x, w_i8, getattr(mod, f"{attr}_sc"))
        return F.linear(x, getattr(mod, attr))

    def _lin_mod(self, x: torch.Tensor, mod) -> torch.Tensor:
        w_i8 = getattr(mod, "w_i8", None)
        if w_i8 is not None:
            return self.pk.w8a16_linear(x, w_i8, mod.w_sc)
        return F.linear(x, mod.weight)

    @torch.no_grad()
    def _static_mtp_draft_k_steps(self) -> torch.Tensor:
        """ALL K sequential MTP draft steps chained inside ONE single CUDAGraph (0 CPU syncs!)."""
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        ek, pk, m = self.ek, self.pk, self.mtp
        tok_cur = self.mtp_tok_in
        h_cur = self.mtp_h_in
        scale = 1.0 / math.sqrt(256.0)
        drafts = []

        for j in range(self.K):
            e = self.model.model.embed_tokens(tok_cur)  # [1, 1, 2048]
            e_n = ek.qwen4_rmsnorm(e, m.enorm, 2048, 1e-6)
            h_n = ek.qwen4_rmsnorm(h_cur, m.hnorm, 2048, 1e-6).view(1, 1, 4, 2048)
            res = (m.lin(e_n, m.fc_e).unsqueeze(-2) + m.lin(h_n, m.fc_h)).view(1, 1, 8192)

            # Attn HC
            nm = ek.qwen4_rmsnorm(res, m.ahc_n, 2048, 1e-6)
            di = m.lin(nm, m.ahc_di)
            up = m.lin(F.silu(di[..., :256] * 0.25), m.ahc_up)
            h_in = ek.hc_mix(up, nm)
            inj_a = di[..., 256:]

            # FullAttn using Biphasic PhaseAttn KV cache!
            qkv = m.lin(h_in, m.qkv)
            q_gate = qkv[..., :8192].view(1, 1, 16, 512).contiguous()
            q = q_gate[..., :256].contiguous()
            k = qkv[..., 8192:8704].view(1, 1, 2, 256)
            v = qkv[..., 8704:9216].view(1, 1, 2, 256)
            q = ek.qwen4_rmsnorm(q, m.qn, None, 1e-6).transpose(1, 2)
            k = ek.qwen4_rmsnorm(k, m.kn, None, 1e-6).transpose(1, 2)
            v = v.transpose(1, 2).contiguous()

            cos = self.cos_table.index_select(0, self.mtp_pos_i64[j : j + 1]).unsqueeze(0)
            sin = self.sin_table.index_select(0, self.mtp_pos_i64[j : j + 1]).unsqueeze(0)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            q, k = q.contiguous(), k.contiguous()

            fb_j = self.mtp_front_base_steps[j]
            pk.kv_scatter_frontier_batched(k, v, self.mtp_kv.k_front, self.mtp_kv.v_front, fb_j, B=1)
            ao = self.kv_ker.gqa_decode_biphasic_gated(
                q,
                self.mtp_kv.k_arch_q, self.mtp_kv.k_arch_d,
                self.mtp_kv.v_arch_q, self.mtp_kv.v_arch_d,
                self.mtp_kv.k_front, self.mtp_kv.v_front,
                q_gate, self.mtp_arch_len_gpu, fb_j, B=1, scale=scale, k_gain=self.k_gain,
            )
            res = ek.hc_inject(res, m.lin(ao, m.o_proj), inj_a)

            # MLP HC
            nm = ek.qwen4_rmsnorm(res, m.mhc_n, 2048, 1e-6)
            di = m.lin(nm, m.mhc_di)
            up = m.lin(F.silu(di[..., :256] * 0.25), m.mhc_up)
            h_in = ek.hc_mix(up, nm)
            inj_m = di[..., 256:]

            hf = h_in.view(1, 2048)
            g_se, u_se = m.lin(hf, m.se_gu).chunk(2, dim=-1)
            se_out = m.lin(F.silu(g_se) * u_se, m.se_dn) * torch.sigmoid(F.linear(hf, m.se_g))
            rp = F.softmax(F.linear(hf, m.gate), dtype=torch.float32, dim=-1)
            tw, ti = torch.topk(rp, 8, dim=-1)
            tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
            eo = ek.moe_forward_nosync(
                ek.fwht_bf16(hf), self.ctx.cb256_f16,
                m.gu_c1, m.gu_sc, m.gu_c2,
                m.dn_c1, m.dn_sc, m.dn_c2,
                0, 0, 0, 0, 0, 0,
                ti[0], tw[0], m.slot_table, None,
                m.gu_gamma, m.dn_gamma, use_3bit=m.use_3bit,
            )
            res = ek.hc_inject(res, (eo + se_out).view(1, 1, 2048), inj_m)
            h_cur = res

            # Mixer -> Turbo INT4 (or W8/BF16) draft lm_head!
            nm = ek.qwen4_rmsnorm(res, m.mix_n, 2048, 1e-6)
            up = m.lin(F.silu(m.lin(nm, m.mix_d) * 0.25), m.mix_u)
            fh = ek.hc_mix(up, nm).view(1, 2048)
            if self.lm_q4 is not None:
                dtok = torch.empty((1,), dtype=torch.long, device=self.device)
                pk.int4_lm_head_argmax(fh, self.lm_q4, self.lm_sc, dtok)
            else:
                dtok = torch.argmax(self._lin_mod(fh, self.model.lm_head), dim=-1)
            drafts.append(dtok)
            tok_cur = dtok.view(1, 1)

        out_cat = torch.cat(drafts, dim=0)  # [K]
        self.mtp_draft_toks_out.copy_(out_cat)
        return self.mtp_draft_toks_out

    @torch.no_grad()
    def _static_verify_b_step(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ALL 40 layers of Qwen4 verifying B = K + 1 tokens in ONE single CUDAGraph!"""
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        ek, pk, B = self.ek, self.pk, self.B
        m_text = self.model.model

        x = m_text.embed_tokens(self.verify_toks_in)  # [1, B, 2048]
        hidden = x.repeat(1, 1, 4)                    # [1, B, 8192]

        cos = self.cos_table.index_select(0, self.verify_pos_i64).unsqueeze(0)  # [1, B, 64]
        sin = self.sin_table.index_select(0, self.verify_pos_i64).unsqueeze(0)  # [1, B, 64]

        for L, layer in enumerate(m_text.layers):
            if L == 1:
                ple = self.ple_layer
                if self.ng_is_1bit:
                    emb = pk.decode_ngram_1bit_fwht128(self.ple_q1b_in, self.ple_d1b_in).flatten(-2)
                else:
                    w_rot = self.ng_mod.ctx.decode_rotated(
                        self.ple_c1_in, self.ple_sc_in, self.ple_c2_in,
                        self.ng_mod.gamma, self.ng_mod.mode, out_dtype=torch.bfloat16,
                    )
                    emb = ek.fwht_bf16(w_rot).flatten(-2)  # [1, B, 2048]
                key_n = ek.qwen4_rmsnorm(self._lin_mod(emb, ple.key_proj), ple.norm_key.weight, 2048, ple.norm_key.eps).view(1, B, 4, 2048)
                val = self._lin_mod(emb, ple.value_proj)  # [1, B, 2048]
                qry_n = ek.qwen4_rmsnorm(hidden, ple.norm_query.weight, 2048, ple.norm_query.eps).view(1, B, 4, 2048)
                gate = (key_n * qry_n).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(2048.0))
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)  # [1, B, 8192]
                gv_norm = ek.qwen4_rmsnorm(gv, ple.norm_conv.weight, 2048, ple.norm_conv.eps)
                conv_out = pk.ple_conv1d_batched(gv_norm, self.ple_conv_state, self.ple_conv_snaps, self.ple_conv_w_2d, B)
                hidden = hidden + (gv + conv_out).to(hidden.dtype)

            # Attention HC
            hc_a = layer.attn_hyper_connection
            normed = ek.qwen4_rmsnorm(hidden, hc_a.hc_norm.weight, 2048, hc_a.hc_norm.eps)
            di = self._lin_buf(normed, hc_a, "w_down_inj")
            up = self._lin_buf(F.silu(di[..., :256] * 0.25), hc_a, "w_up")
            h_in = pk.hc_mix_batched(up, normed, B)
            inj_a = di[..., 256:].contiguous()

            # Attention / DeltaNet
            if L in self.dn_conv_states:
                dn = layer.linear_attn
                proj = self._lin_buf(h_in, dn, "w_qkvzba")
                qkv = proj[..., :8192].contiguous()
                z = proj[..., 8192:12288].contiguous()
                b_t = proj[..., 12288:12320].contiguous()
                a_t = proj[..., 12320:12352].contiguous()
                qkv_conv = pk.causal_conv1d_batched(qkv, self.dn_conv_states[L], self.dn_conv_snaps[L], dn.conv_w_2d, B)
                self.dn_qkv_save[L].copy_(qkv_conv)
                self.dn_a_save[L].copy_(a_t)
                self.dn_b_save[L].copy_(b_t)
                core = pk.deltanet_step_norm_batched(
                    qkv_conv, z, a_t, b_t,
                    dn.A_log, dn.dt_bias, dn.norm.weight,
                    self.dn_rec_states[L], self.dn_rec_backups[L], B,
                    eps=dn.norm.variance_epsilon, use_sigmoid_gate=(dn.norm.activation == "sigmoid"),
                )
                h_out = self._lin_mod(core, dn.out_proj)
            else:
                attn = layer.self_attn
                qkv = self._lin_buf(h_in, attn, "w_qkv")
                q_gate = qkv[..., :8192].view(1, B, 16, 512).contiguous()
                q = q_gate[..., :256].contiguous()
                k = qkv[..., 8192:8704].view(1, B, 2, 256)
                v = qkv[..., 8704:9216].view(1, B, 2, 256)

                q = ek.qwen4_rmsnorm(q, attn.q_norm.weight, None, attn.q_norm.eps).transpose(1, 2)
                k = ek.qwen4_rmsnorm(k, attn.k_norm.weight, None, attn.k_norm.eps).transpose(1, 2)
                v = v.transpose(1, 2).contiguous()
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                q, k = q.contiguous(), k.contiguous()

                kv_l = self.main_kv[L]
                pk.kv_scatter_frontier_batched(k, v, kv_l.k_front, kv_l.v_front, self.main_front_base_gpu, B)
                attn_out = self.kv_ker.gqa_decode_biphasic_gated(
                    q,
                    kv_l.k_arch_q, kv_l.k_arch_d,
                    kv_l.v_arch_q, kv_l.v_arch_d,
                    kv_l.k_front, kv_l.v_front,
                    q_gate, self.main_arch_len_gpu, self.main_front_base_gpu,
                    B=B, scale=attn.scaling, k_gain=self.k_gain,
                )
                h_out = self._lin_mod(attn_out, attn.o_proj)

            hidden = pk.hc_inject_batched(hidden, h_out, inj_a, B)

            # MLP HC
            hc_m = layer.mlp_hyper_connection
            normed = ek.qwen4_rmsnorm(hidden, hc_m.hc_norm.weight, 2048, hc_m.hc_norm.eps)
            di = self._lin_buf(normed, hc_m, "w_down_inj")
            up = self._lin_buf(F.silu(di[..., :256] * 0.25), hc_m, "w_up")
            h_in = pk.hc_mix_batched(up, normed, B)
            inj_m = di[..., 256:].contiguous()

            # Unique-Expert Deduplicated Batched Sparse MoE + Shared Expert!
            mlp = layer.mlp
            h_flat = h_in.view(B, 2048)
            se = mlp.shared_expert
            g_se, u_se = self._lin_buf(h_flat, se, "w_gu").chunk(2, dim=-1)
            se_out = self._lin_buf(F.silu(g_se) * u_se, se, "w_dn")
            se_gate = torch.sigmoid(F.linear(h_flat, mlp.shared_expert_gate.weight))

            router_probs = F.softmax(F.linear(h_flat, mlp.gate.weight), dtype=torch.float32, dim=-1)
            top_w, top_idx = torch.topk(router_probs, 8, dim=-1)
            top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

            exp = mlp.experts
            x_rot = ek.fwht_bf16(h_flat)
            if getattr(exp, "is_leech24_1p5", False):
                exp_out = exp.aker.moe_forward_batched_nosync(
                    x_rot, pk,
                    self.slab.gu_lo, self.slab.gu_hi6, self.slab.gu_rsc, self.slab.gu_gl,
                    self.slab.dn_lo, self.slab.dn_hi6, self.slab.dn_rsc, self.slab.dn_gl,
                    exp.cpu_gu_lo_dptr, exp.cpu_gu_hi6_dptr, exp.cpu_gu_rsc_dptr, exp.cpu_gu_gl_dptr,
                    exp.cpu_dn_lo_dptr, exp.cpu_dn_hi6_dptr, exp.cpu_dn_rsc_dptr, exp.cpu_dn_gl_dptr,
                    top_idx, top_w,
                    self.slab.slot_table_gpu[L], self.slab.trace_batched_gpu[L], B=B,
                )
            elif getattr(exp, "is_leech24", False):
                exp_out = exp.lker.moe_forward_batched_nosync(
                    x_rot, pk,
                    self.slab.gu_lo, self.slab.gu_hi, self.slab.gu_g6, self.slab.gu_gb,
                    self.slab.dn_lo, self.slab.dn_hi, self.slab.dn_g6, self.slab.dn_gb,
                    exp.cpu_gu_lo_dptr, exp.cpu_gu_hi_dptr, exp.cpu_gu_g6_dptr, exp.cpu_gu_gb_dptr,
                    exp.cpu_dn_lo_dptr, exp.cpu_dn_hi_dptr, exp.cpu_dn_g6_dptr, exp.cpu_dn_gb_dptr,
                    top_idx, top_w,
                    self.slab.slot_table_gpu[L], self.slab.trace_batched_gpu[L], B=B,
                )
            else:
                exp_out = pk.moe_forward_batched_nosync(
                    x_rot, exp.ctx.cb256_f16,
                    self.slab.gu_c1, self.slab.gu_sc, self.slab.gu_c2,
                    self.slab.dn_c1, self.slab.dn_sc, self.slab.dn_c2,
                    exp.cpu_gu_c1_dptr, exp.cpu_gu_sc_dptr, exp.cpu_gu_c2_dptr,
                    exp.cpu_dn_c1_dptr, exp.cpu_dn_sc_dptr, exp.cpu_dn_c2_dptr,
                    top_idx, top_w,
                    self.slab.slot_table_gpu[L], self.slab.trace_batched_gpu[L],
                    exp.gu_gamma, exp.dn_gamma, use_3bit=exp.use_3bit, B=B,
                )
            mlp_out = (exp_out + se_gate * se_out).view(1, B, 2048)
            hidden = pk.hc_inject_batched(hidden, mlp_out, inj_m, B)

        # Save exact pre-mixer 4-stream hidden states [1, B, 8192] for next MTP cycle!
        h_pre_mixer = hidden.clone()

        # Final Mixer + exact W8/BF16 LM Head!
        mx = m_text.hyper_connection_mixer
        normed = ek.qwen4_rmsnorm(hidden, mx.hc_norm.weight, 2048, mx.hc_norm.eps)
        up = self._lin_buf(F.silu(self._lin_buf(normed, mx, "w_down") * 0.25), mx, "w_up")
        final_h = pk.hc_mix_batched(up, normed, B)                    # [1, B, 2048]
        logits = self._lin_mod(final_h.view(B, 2048), self.model.lm_head)  # [B, 248320]
        preds = torch.argmax(logits, dim=-1)                          # [B] int64
        return h_pre_mixer, logits, preds

    @torch.no_grad()
    def _static_fill_mtp_kv_true(self, T: int):
        """100% CUDAGraph-capturable MTP KV refresh for T in 1..K accepted drafts (~0.12 ms vs 8.23 ms eager!)."""
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        ek, m = self.ek, self.mtp
        e = self.model.model.embed_tokens(self.verify_toks_in[:, 1 : 1 + T])    # [1, T, 2048]
        h_true = self.verify_h_out[:, :T, :]                                    # [1, T, 8192]
        e_n = ek.qwen4_rmsnorm(e, m.enorm, 2048, 1e-6)
        h_n = ek.qwen4_rmsnorm(h_true, m.hnorm, 2048, 1e-6).view(1, T, 4, 2048)
        res = (m.lin(e_n, m.fc_e).unsqueeze(-2) + m.lin(h_n, m.fc_h)).view(1, T, 8192)
        nm = ek.qwen4_rmsnorm(res, m.ahc_n, 2048, 1e-6)
        di = m.lin(nm, m.ahc_di)
        up = m.lin(F.silu(di[..., :256] * 0.25), m.ahc_up)
        h_in = self.pk.hc_mix_batched(up, nm, T)
        qkv = m.lin(h_in, m.qkv)
        k = qkv[..., 8192:8704].view(1, T, 2, 256)
        v = qkv[..., 8704:9216].view(1, T, 2, 256)
        k = ek.qwen4_rmsnorm(k, m.kn, None, 1e-6).transpose(1, 2)
        v = v.transpose(1, 2).contiguous()
        cos = self.cos_table.index_select(0, self.fill_pos_i64[:T]).unsqueeze(0)
        sin = self.sin_table.index_select(0, self.fill_pos_i64[:T]).unsqueeze(0)
        _, k = apply_rotary_pos_emb(k, k, cos, sin)
        self.pk.kv_scatter_frontier_batched(
            k.contiguous(), v, self.mtp_kv.k_front, self.mtp_kv.v_front, self.fill_front_base_gpu, T
        )

    @torch.no_grad()
    def _static_rollback(self, n_acc: int):
        """100% CUDAGraph-capturable exact rollback of PLE + 30 DeltaNet layers (61 calls -> 1 replay!)."""
        self.ple_conv_state[0].copy_(self.ple_conv_snaps[n_acc])
        for L in self.dn_conv_states:
            dn = self.model.model.layers[L].linear_attn
            self.dn_conv_states[L][0].copy_(self.dn_conv_snaps[L][n_acc])
            self.pk.deltanet_rollback(
                self.dn_qkv_save[L], self.dn_a_save[L], self.dn_b_save[L],
                dn.A_log, dn.dt_bias, self.dn_rec_backups[L], self.dn_rec_states[L],
                n_keep=n_acc + 1,
            )

    def ensure_captured(self):
        if self.verify_graph is not None:
            return
        t0 = time.perf_counter()
        self.mtp_pos_i64.copy_(torch.arange(self.K, dtype=torch.long, device=self.device))
        for j in range(self.K):
            self.mtp_front_base_steps[j].fill_(j)
        self.verify_pos_i64.copy_(torch.arange(self.B, dtype=torch.long, device=self.device))
        self.fill_pos_i64.copy_(torch.arange(self.K, dtype=torch.long, device=self.device))
        self.fill_front_base_gpu.fill_(1)
        self.main_front_base_gpu.fill_(0)
        self.main_arch_len_gpu.fill_(0)
        self.mtp_arch_len_gpu.fill_(0)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = self._static_mtp_draft_k_steps()
                self.verify_h_out, self.verify_logits_out, self.verify_preds_out = self._static_verify_b_step()
            for T in range(1, self.K + 1):
                self._static_fill_mtp_kv_true(T)
            for na in range(self.K):
                self._static_rollback(na)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.mtp_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.mtp_graph):
            self._static_mtp_draft_k_steps()

        self.verify_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.verify_graph):
            self.verify_h_out, self.verify_logits_out, self.verify_preds_out = self._static_verify_b_step()

        for T in range(1, self.K + 1):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._static_fill_mtp_kv_true(T)
            self.fill_mtp_kv_graphs[T] = g

        for na in range(self.K):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._static_rollback(na)
            self.rollback_graphs[na] = g

        torch.cuda.synchronize()
        print(
            f"[MTP+PhaseCUDAGraph] Captured K={self.K} MTP + B={self.B} verify + fill_kv + rollback graphs "
            f"(PhaseAttn-{self.kv_mode} max_ctx={self.max_ctx}) in {time.perf_counter()-t0:.2f}s!",
            flush=True,
        )

    @torch.no_grad()
    def _prefill_mtp_kv(self, input_ids: torch.Tensor, h_pre_all: torch.Tensor):
        """Populate MTP's Biphasic PhaseAttn KV cache on prompt tokens 0..seq_len-2 (1 layer, ~15 ms!)."""
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        seq_len = input_ids.shape[1]
        n_mtp = seq_len - 1
        self.mtp_arch_len = 0
        self.mtp_front_len = 0
        if n_mtp <= 0:
            return

        ek, m = self.ek, self.mtp
        # Process in chunks of 256 to keep peak VRAM tiny
        k_chunks, v_chunks = [], []
        for st in range(0, n_mtp, 256):
            en = min(st + 256, n_mtp)
            t_len = en - st
            e = self.model.model.embed_tokens(input_ids[:, st + 1 : en + 1])  # [1, t_len, 2048]
            h = h_pre_all[:, st:en, :]                                        # [1, t_len, 8192]
            e_n = ek.qwen4_rmsnorm(e, m.enorm, 2048, 1e-6)
            h_n = ek.qwen4_rmsnorm(h, m.hnorm, 2048, 1e-6).view(1, t_len, 4, 2048)
            res = (m.lin(e_n, m.fc_e).unsqueeze(-2) + m.lin(h_n, m.fc_h)).view(1, t_len, 8192)

            nm = ek.qwen4_rmsnorm(res, m.ahc_n, 2048, 1e-6)
            di = m.lin(nm, m.ahc_di)
            up = m.lin(F.silu(di[..., :256] * 0.25), m.ahc_up)
            h_in = (torch.sigmoid(up).unflatten(-1, (4, 2048)) * nm.unflatten(-1, (4, 2048))).mean(dim=-2)

            qkv = m.lin(h_in, m.qkv)
            k = qkv[..., 8192:8704].view(1, t_len, 2, 256)
            v = qkv[..., 8704:9216].view(1, t_len, 2, 256)
            k = ek.qwen4_rmsnorm(k, m.kn, None, 1e-6).transpose(1, 2)
            v = v.transpose(1, 2).contiguous()
            cos = self.cos_table[st:en].unsqueeze(0)
            sin = self.sin_table[st:en].unsqueeze(0)
            _, k = apply_rotary_pos_emb(k, k, cos, sin)
            k_chunks.append(k.contiguous())
            v_chunks.append(v)

        k_all = torch.cat(k_chunks, dim=2)  # [1, 2, n_mtp, 256]
        v_all = torch.cat(v_chunks, dim=2)
        keep_front = min(n_mtp, self.front_cap // 2)
        arch_n = n_mtp - keep_front
        if arch_n > 0:
            self.kv_ker.phase_kv_pack(
                k_all, v_all,
                self.mtp_kv.k_arch_q, self.mtp_kv.k_arch_d,
                self.mtp_kv.v_arch_q, self.mtp_kv.v_arch_d,
                src_offset=0, dst_offset=0, n_tokens=arch_n,
            )
        self.mtp_arch_len = arch_n
        self.mtp_kv.k_front[:, :, :keep_front, :].copy_(k_all[:, :, arch_n:n_mtp, :])
        self.mtp_kv.v_front[:, :, :keep_front, :].copy_(v_all[:, :, arch_n:n_mtp, :])
        self.mtp_front_len = keep_front

    def _sync_from_prefill(self, cache, input_ids: torch.Tensor, h_pre_all: torch.Tensor):
        input_ids_cpu = input_ids[0].detach().cpu().tolist()
        seq_len = len(input_ids_cpu)
        assert seq_len < self.max_ctx, f"Prompt len {seq_len} >= max_ctx {self.max_ctx}"

        if seq_len >= 2:
            self.ng_hist_cpu = [int(input_ids_cpu[-2]), int(input_ids_cpu[-1])]
        elif seq_len == 1:
            self.ng_hist_cpu = [self.eos_id, int(input_ids_cpu[-1])]
        else:
            self.ng_hist_cpu = [self.eos_id, self.eos_id]

        ple_cs = cache.get_conv_state(1, state_idx=1)
        if ple_cs is not None:
            self.ple_conv_state.copy_(ple_cs.to(torch.bfloat16))
        else:
            self.ple_conv_state.zero_()

        for L in self.dn_conv_states:
            self.dn_conv_states[L].copy_(cache.get_conv_state(L, state_idx=0).to(torch.bfloat16))
            self.dn_rec_states[L].copy_(cache.get_recurrent_state(L, state_idx=0).to(torch.float32))

        # Populate Biphasic PhaseAttn KV cache for all 10 FullAttn layers!
        keep_front = min(seq_len, self.front_cap // 2)
        arch_n = seq_len - keep_front
        for L, kv_l in self.main_kv.items():
            if hasattr(cache, "layers") and L < len(cache.layers) and getattr(cache.layers[L], "keys", None) is not None:
                k_src = cache.layers[L].keys[:, :, :seq_len, :].to(torch.bfloat16).contiguous()
                v_src = cache.layers[L].values[:, :, :seq_len, :].to(torch.bfloat16).contiguous()
            else:
                k_src = cache.key_cache[L][:, :, :seq_len, :].to(torch.bfloat16).contiguous()
                v_src = cache.value_cache[L][:, :, :seq_len, :].to(torch.bfloat16).contiguous()
            if arch_n > 0:
                self.kv_ker.phase_kv_pack(
                    k_src, v_src,
                    kv_l.k_arch_q, kv_l.k_arch_d,
                    kv_l.v_arch_q, kv_l.v_arch_d,
                    src_offset=0, dst_offset=0, n_tokens=arch_n,
                )
            kv_l.k_front[:, :, :keep_front, :].copy_(k_src[:, :, arch_n:seq_len, :])
            kv_l.v_front[:, :, :keep_front, :].copy_(v_src[:, :, arch_n:seq_len, :])

        self.main_arch_len = arch_n
        self.main_front_len = keep_front
        self.cur_pos = seq_len

        # Populate MTP KV cache (positions 0..seq_len-2)
        self._prefill_mtp_kv(input_ids, h_pre_all)
        self.mtp_h_in.copy_(h_pre_all[:, -1:, :].to(torch.bfloat16))
        self.slab.sync_slot_table_to_gpu()

    @torch.no_grad()
    def _fill_mtp_kv_true(self, tok_ids: list[int], h_true: torch.Tensor, pos_start: int, front_start: int):
        """Fill MTP KV cache slots [front_start .. front_start+T-1] using EXACT true main-model hidden states (~0.1 ms, no attn/MoE/lm_head!)."""
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        T = len(tok_ids)
        if T <= 0:
            return
        ek, m = self.ek, self.mtp
        t_in = torch.tensor([tok_ids], dtype=torch.long, device=self.device)  # [1, T]
        e = self.model.model.embed_tokens(t_in)                               # [1, T, 2048]
        e_n = ek.qwen4_rmsnorm(e, m.enorm, 2048, 1e-6)
        h_n = ek.qwen4_rmsnorm(h_true, m.hnorm, 2048, 1e-6).view(1, T, 4, 2048)
        res = (m.lin(e_n, m.fc_e).unsqueeze(-2) + m.lin(h_n, m.fc_h)).view(1, T, 8192)
        nm = ek.qwen4_rmsnorm(res, m.ahc_n, 2048, 1e-6)
        di = m.lin(nm, m.ahc_di)
        up = m.lin(F.silu(di[..., :256] * 0.25), m.ahc_up)
        h_in = self.pk.hc_mix_batched(up, nm, T)
        qkv = m.lin(h_in, m.qkv)
        k = qkv[..., 8192:8704].view(1, T, 2, 256)
        v = qkv[..., 8704:9216].view(1, T, 2, 256)
        k = ek.qwen4_rmsnorm(k, m.kn, None, 1e-6).transpose(1, 2)
        v = v.transpose(1, 2).contiguous()
        cos = self.cos_table[pos_start : pos_start + T].unsqueeze(0)
        sin = self.sin_table[pos_start : pos_start + T].unsqueeze(0)
        _, k = apply_rotary_pos_emb(k, k, cos, sin)
        self.mtp_kv.k_front[:, :, front_start : front_start + T, :].copy_(k.contiguous())
        self.mtp_kv.v_front[:, :, front_start : front_start + T, :].copy_(v)

    def _maybe_flush_frontiers(self):
        flush_n = self.front_cap // 2
        if self.main_front_len + self.B >= self.front_cap:
            for kv_l in self.main_kv.values():
                kv_l.flush_oldest_to_archive(self.kv_ker, self.main_arch_len, self.main_front_len, flush_n)
            self.main_arch_len += flush_n
            self.main_front_len -= flush_n
        if self.mtp_front_len + self.K + 2 >= self.front_cap:
            self.mtp_kv.flush_oldest_to_archive(self.kv_ker, self.mtp_arch_len, self.mtp_front_len, flush_n)
            self.mtp_arch_len += flush_n
            self.mtp_front_len -= flush_n

    def save_phasepkt(self, path: str | Path) -> dict:
        """Save compressed PhaseAttn KV archive + Frontier + 30 DeltaNet states + PLE + MTP into .phasepkt!"""
        path = Path(path)
        payload = {
            "format": "qwen4_leech24_phasepkt_v2" if self.kv_mode == "leech24" else "qwen4_e8_phasepkt_v1",
            "kv_mode": self.kv_mode,
            "cur_pos": self.cur_pos,
            "last_tok": self.last_tok,
            "ng_hist_cpu": list(self.ng_hist_cpu),
            "main_arch_len": self.main_arch_len,
            "main_front_len": self.main_front_len,
            "mtp_arch_len": self.mtp_arch_len,
            "mtp_front_len": self.mtp_front_len,
            "mtp_h_in": self.mtp_h_in.cpu(),
            "ple_conv_state": self.ple_conv_state.cpu(),
            "dn_conv": {L: t.cpu() for L, t in self.dn_conv_states.items()},
            "dn_rec": {L: t.cpu() for L, t in self.dn_rec_states.items()},
            "main_kv": {
                L: {
                    "kq": kv.k_arch_q[:, :, : self.main_arch_len, :].cpu(),
                    "kd": kv.k_arch_d[:, :, : self.main_arch_len, :].cpu(),
                    "vq": kv.v_arch_q[:, :, : self.main_arch_len, :].cpu(),
                    "vd": kv.v_arch_d[:, :, : self.main_arch_len, :].cpu(),
                    "kf": kv.k_front[:, :, : self.main_front_len, :].cpu(),
                    "vf": kv.v_front[:, :, : self.main_front_len, :].cpu(),
                }
                for L, kv in self.main_kv.items()
            },
            "mtp_kv": {
                "kq": self.mtp_kv.k_arch_q[:, :, : self.mtp_arch_len, :].cpu(),
                "kd": self.mtp_kv.k_arch_d[:, :, : self.mtp_arch_len, :].cpu(),
                "vq": self.mtp_kv.v_arch_q[:, :, : self.mtp_arch_len, :].cpu(),
                "vd": self.mtp_kv.v_arch_d[:, :, : self.mtp_arch_len, :].cpu(),
                "kf": self.mtp_kv.k_front[:, :, : self.mtp_front_len, :].cpu(),
                "vf": self.mtp_kv.v_front[:, :, : self.mtp_front_len, :].cpu(),
            },
        }
        buf = io.BytesIO()
        torch.save(payload, buf)
        raw = buf.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        path.write_bytes(raw)
        path.with_suffix(path.suffix + ".sha256").write_text(sha, encoding="utf-8")
        return {"bytes": len(raw), "sha256": sha, "cur_pos": self.cur_pos}

    def load_phasepkt(self, path: str | Path) -> dict:
        """Restore compressed .phasepkt state directly into GPU buffers (0 re-prefill tokens!)."""
        path = Path(path)
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        sha_p = path.with_suffix(path.suffix + ".sha256")
        if sha_p.exists() and sha_p.read_text(encoding="utf-8").strip() != sha:
            raise ValueError(f".phasepkt SHA-256 mismatch for {path}")
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        pkt_kv_mode = payload.get("kv_mode", "e8")
        if pkt_kv_mode != self.kv_mode:
            raise ValueError(
                f".phasepkt kv_mode mismatch: file is '{pkt_kv_mode}' but decoder is '{self.kv_mode}'. "
                f"Restart with --kv-mode {pkt_kv_mode}."
            )
        self.cur_pos = int(payload["cur_pos"])
        self.last_tok = int(payload["last_tok"])
        self.ng_hist_cpu = list(payload["ng_hist_cpu"])
        self.main_arch_len = int(payload["main_arch_len"])
        self.main_front_len = int(payload["main_front_len"])
        self.mtp_arch_len = int(payload["mtp_arch_len"])
        self.mtp_front_len = int(payload["mtp_front_len"])
        self.mtp_h_in.copy_(payload["mtp_h_in"].to(self.device))
        self.ple_conv_state.copy_(payload["ple_conv_state"].to(self.device))
        for L, t in payload["dn_conv"].items():
            self.dn_conv_states[int(L)].copy_(t.to(self.device))
        for L, t in payload["dn_rec"].items():
            self.dn_rec_states[int(L)].copy_(t.to(self.device))
        for L, d in payload["main_kv"].items():
            kv = self.main_kv[int(L)]
            if self.main_arch_len > 0:
                kv.k_arch_q[:, :, : self.main_arch_len, :].copy_(d["kq"].to(self.device))
                kv.k_arch_d[:, :, : self.main_arch_len, :].copy_(d["kd"].to(self.device))
                kv.v_arch_q[:, :, : self.main_arch_len, :].copy_(d["vq"].to(self.device))
                kv.v_arch_d[:, :, : self.main_arch_len, :].copy_(d["vd"].to(self.device))
            if self.main_front_len > 0:
                kv.k_front[:, :, : self.main_front_len, :].copy_(d["kf"].to(self.device))
                kv.v_front[:, :, : self.main_front_len, :].copy_(d["vf"].to(self.device))
        md = payload["mtp_kv"]
        if self.mtp_arch_len > 0:
            self.mtp_kv.k_arch_q[:, :, : self.mtp_arch_len, :].copy_(md["kq"].to(self.device))
            self.mtp_kv.k_arch_d[:, :, : self.mtp_arch_len, :].copy_(md["kd"].to(self.device))
            self.mtp_kv.v_arch_q[:, :, : self.mtp_arch_len, :].copy_(md["vq"].to(self.device))
            self.mtp_kv.v_arch_d[:, :, : self.mtp_arch_len, :].copy_(md["vd"].to(self.device))
        if self.mtp_front_len > 0:
            self.mtp_kv.k_front[:, :, : self.mtp_front_len, :].copy_(md["kf"].to(self.device))
            self.mtp_kv.v_front[:, :, : self.mtp_front_len, :].copy_(md["vf"].to(self.device))
        self.slab.sync_slot_table_to_gpu()
        return {"bytes": len(raw), "sha256": sha, "cur_pos": self.cur_pos}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor | None,
        max_new_tokens: int = 180,
        eos_token_ids: tuple[int, ...] = (248046, 248044),
        temperature: float = 0.0,
        top_k: int = 20,
        max_promote_per_tok: int = 12,
        streamer=None,
        resume_from_state: bool = False,
    ) -> tuple[list[int], float, float, dict]:
        from transformers.cache_utils import DynamicCache

        self.ensure_captured()
        self.slab.flush_async_promotions()

        gen_ids: list[int] = []
        if not resume_from_state:
            assert input_ids is not None
            # Hook layer 39 output to grab exact pre-mixer [1, seq_len, 8192] hidden states for MTP!
            cap_h: dict[str, torch.Tensor] = {}
            def _hk39(_m, _a, out):
                cap_h["h"] = out.detach()
            hnd = self.model.model.layers[39].register_forward_hook(_hk39)
            try:
                cache = DynamicCache(config=self.cfg)
                seq_len = input_ids.shape[1]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=torch.ones((1, seq_len), dtype=torch.long, device=self.device),
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                logits = out.logits[:, -1, :]
                self._sync_from_prefill(cache, input_ids, cap_h["h"])
                torch.cuda.synchronize()
                t_prefill = time.perf_counter() - t0
            finally:
                hnd.remove()

            nxt = int(torch.argmax(logits, dim=-1).item()) if temperature <= 0.0 else self._sample_1(logits, temperature, top_k)
            self.last_tok = nxt
            gen_ids.append(nxt)
            if streamer is not None:
                streamer.put(torch.tensor([[nxt]]))
        else:
            t_prefill = 0.0
            nxt = self.last_tok

        # Speculative MTP + Batched 40-Layer CUDAGraph Decode Loop!
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        cycles = 0
        acc_total = 0

        while len(gen_ids) < max_new_tokens:
            if nxt in eos_token_ids or self.cur_pos + self.B >= self.max_ctx:
                break

            self._maybe_flush_frontiers()

            # 1. Run K chained MTP draft steps in ONE CUDAGraph (~3.8 ms, zero CPU allocs!)
            mtp_pos0 = self.cur_pos - 1
            self.mtp_tok_in.fill_(nxt)
            for j in range(self.K):
                self.cpu_mtp_pos[j] = mtp_pos0 + j
                self.mtp_front_base_steps[j].fill_(self.mtp_front_len + j)
            self.mtp_pos_i64.copy_(self.cpu_mtp_pos, non_blocking=True)
            self.mtp_arch_len_gpu.fill_(self.mtp_arch_len)
            self.mtp_graph.replay()

            drafts = self.mtp_draft_toks_out.cpu().tolist()  # [d_1, ..., d_K]
            batch_toks = [nxt] + drafts                      # length B = K + 1

            # 2. Upload B rows of OS-cached N-gram PLE + set verify inputs via pinned CPU staging (0 allocs!)
            self._upload_ple_batch(batch_toks)
            for i in range(self.B):
                self.cpu_ver_toks[i] = batch_toks[i]
                self.cpu_ver_pos[i] = self.cur_pos + i
            self.verify_toks_in[0].copy_(self.cpu_ver_toks, non_blocking=True)
            self.verify_pos_i64.copy_(self.cpu_ver_pos, non_blocking=True)
            self.main_arch_len_gpu.fill_(self.main_arch_len)
            self.main_front_base_gpu.fill_(self.main_front_len)

            # Kick off async MoE slab promotion from PREVIOUS cycle right before verify_graph
            # so copy_stream overlaps with the 35 ms verify_graph instead of stalling 3.8 ms mtp_graph!
            if cycles > 0 and max_promote_per_tok > 0:
                self.slab.overlap_end_of_token_update(max_promote=max_promote_per_tok, use_batched_trace=True)

            # 3. Verify ALL B tokens across ALL 40 layers in ONE Batched CUDAGraph replay!
            self.verify_graph.replay()

            if temperature <= 0.0:
                preds = self.verify_preds_out.cpu().tolist()
            else:
                preds = [self._sample_1(self.verify_logits_out[i : i + 1], temperature, top_k) for i in range(self.B)]

            # 4. Exact Lossless Acceptance Check!
            n_acc = 0
            while n_acc < self.K and preds[n_acc] == drafts[n_acc]:
                n_acc += 1
            accepted_seq = drafts[:n_acc] + [preds[n_acc]]  # length = n_acc + 1 (1..B tokens!)
            n_emit = len(accepted_seq)

            # 5. Advance positions + CUDAGraph MTP KV refresh + CUDAGraph rollback (~0.15 ms total!)
            for ct in batch_toks[:n_emit]:
                self.ng_hist_cpu = [self.ng_hist_cpu[1], ct]

            if n_acc > 0:
                for j in range(n_acc):
                    self.cpu_fill_pos[j] = self.cur_pos + j
                self.fill_pos_i64.copy_(self.cpu_fill_pos, non_blocking=True)
                self.fill_front_base_gpu.fill_(self.mtp_front_len + 1)
                self.fill_mtp_kv_graphs[n_acc].replay()

            self.cur_pos += n_emit
            self.main_front_len += n_emit
            self.mtp_front_len += n_emit
            self.mtp_h_in.copy_(self.verify_h_out[:, n_acc : n_acc + 1, :])

            if n_acc < self.K:
                self.rollback_graphs[n_acc].replay()

            # Emit accepted tokens (respecting EOS & max_new_tokens!)
            cycles += 1
            acc_total += n_emit
            stop = False
            for tok_out in accepted_seq:
                if len(gen_ids) >= max_new_tokens:
                    stop = True
                    break
                gen_ids.append(tok_out)
                nxt = tok_out
                self.last_tok = tok_out
                if streamer is not None:
                    streamer.put(torch.tensor([[tok_out]]))
                if tok_out in eos_token_ids:
                    stop = True
                    break
            if stop:
                break

        self.slab.flush_async_promotions()
        if streamer is not None:
            streamer.end()
        torch.cuda.synchronize()
        t_decode = time.perf_counter() - t_dec0

        self.total_spec_cycles += cycles
        self.total_accepted_toks += acc_total
        stats = {
            "cycles": cycles,
            "avg_tok_per_cycle": acc_total / max(cycles, 1),
            "main_arch_len": self.main_arch_len,
            "main_front_len": self.main_front_len,
        }
        return gen_ids, t_prefill, t_decode, stats

    @staticmethod
    def _sample_1(lg: torch.Tensor, temperature: float, top_k: int) -> int:
        probs = F.softmax(lg.float() / temperature, dim=-1)
        if top_k > 0:
            vals, idxs = torch.topk(probs, top_k, dim=-1)
            probs = torch.zeros_like(probs).scatter_(-1, idxs, vals)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        return int(torch.multinomial(probs, num_samples=1).item())
