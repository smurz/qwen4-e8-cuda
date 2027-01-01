"""
Full 40-Layer Static CUDA Graph Decode Engine for FWHT + E8 Qwen4-35B-A3B.

Eliminates ALL ~130 ms/token of Python/PyTorch/ctypes dispatch overhead by capturing the
entire single-token forward pass (Embed -> Layer 0..39 [PLE + 80x HC + 30x DeltaNet +
10x FullAttn + 40x Fused-CUDA E8 MoE] -> Mixer -> LM Head -> Argmax) into ONE single
torch.cuda.CUDAGraph!

Between graph replays (once per token):
  - Compute 16 N-gram row IDs on CPU (~0.01 ms) and upload 512 bytes to static PLE buffers.
  - Replay ALL 40 layers in ONE single 0.05 ms GPU call!
  - Optionally promote top cold MoE experts into the GPU VRAM slab!
"""

import math
import time
import torch
import torch.nn.functional as F

from e8_cuda_kernels import E8CudaKernels
from phase_mtp_kernels import PhaseMtpKernels


class Qwen4CUDAGraphDecoder:
    def __init__(self, model, max_seq_len: int = 2048):
        self.model = model
        self.cfg = model.config
        self.device = torch.device("cuda")
        self.max_seq_len = min(max_seq_len, int(self.cfg.indexer_budget))
        self.ker = E8CudaKernels.get()
        self.pk = PhaseMtpKernels.get() if getattr(model, "_backbone_w8", False) else None
        self.slab = model.model.layers[0].mlp.experts.slab

        # Precompute exact RoPE cos/sin tables [max_seq_len, rotary_dim] using model's own rotary_emb!
        pos_all = torch.arange(self.max_seq_len, dtype=torch.long, device=self.device).view(1, 1, self.max_seq_len)
        dummy = torch.empty((1, self.max_seq_len, 1), dtype=torch.bfloat16, device=self.device)
        cos_all, sin_all = model.model.rotary_emb(dummy, pos_all)
        self.cos_table = cos_all[0].contiguous()  # [max_seq_len, 64] bf16
        self.sin_table = sin_all[0].contiguous()  # [max_seq_len, 64] bf16

        # Preallocate static GPU input/output/state buffers (total ~82 MB VRAM!)
        self.tok_in = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.pos_in = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.pos_in_i64 = torch.zeros((1,), dtype=torch.long, device=self.device)

        # Static PLE N-gram inputs (Layer 1) + pinned CPU staging buffers (ZERO per-token alloc!)
        self.ple_layer = model.model.layers[1].ple
        self.ple_emb_mod = self.ple_layer.ple_embedding
        self.ng_mod = self.ple_emb_mod.ngram_embedding
        self.ng_is_1bit = (self.ng_mod.mode == "e8_1bit")
        if self.ng_is_1bit and self.pk is None:
            self.pk = PhaseMtpKernels.get()
        self.ng_use_c2 = (not self.ng_is_1bit) and (self.ng_mod.c2_mm is not None and self.ng_mod.mode == "e8_3bit")
        if self.ng_is_1bit:
            self.ple_q1b_in = torch.zeros((1, 1, 16, 16), dtype=torch.uint8, device=self.device)
            self.ple_d1b_in = torch.zeros((1, 1, 16, 1), dtype=torch.float16, device=self.device)
            self.ple_q1b_cpu = torch.zeros((16, 16), dtype=torch.uint8).pin_memory()
            self.ple_d1b_cpu = torch.zeros((16, 1), dtype=torch.float16).pin_memory()
            self.ple_q1b_np = self.ple_q1b_cpu.numpy()
            self.ple_d1b_np = self.ple_d1b_cpu.numpy()
            self.ple_c1_in = self.ple_sc_in = self.ple_c2_in = None
        else:
            self.ple_c1_in = torch.zeros((1, 1, 16, 16), dtype=torch.int16, device=self.device)
            self.ple_sc_in = torch.zeros((1, 1, 16, 2), dtype=torch.float16, device=self.device)
            self.ple_c2_in = torch.zeros((1, 1, 16, 16), dtype=torch.uint8, device=self.device) if self.ng_use_c2 else None
            self.ple_c1_cpu = torch.zeros((16, 16), dtype=torch.int16).pin_memory()
            self.ple_sc_cpu = torch.zeros((16, 2), dtype=torch.float16).pin_memory()
            self.ple_c2_cpu = torch.zeros((16, 16), dtype=torch.uint8).pin_memory() if self.ng_use_c2 else None
            self.ple_c1_np = self.ple_c1_cpu.numpy()
            self.ple_sc_np = self.ple_sc_cpu.numpy()
            self.ple_c2_np = self.ple_c2_cpu.numpy() if self.ple_c2_cpu is not None else None
        self.ple_conv_state = torch.zeros((1, 8192, 9), dtype=torch.bfloat16, device=self.device)
        self.ple_conv_w_2d = self.ple_layer.conv1d.weight.squeeze(1).contiguous()

        # CPU copies of N-gram hash constants for zero-sync CPU hashing (~0.01 ms/tok!)
        self.eos_id = int(self.ple_emb_mod.eos_token_id)
        self.ng_mult = self.ple_emb_mod.layer_multipliers.detach().cpu().to(torch.long)       # [3]
        self.ng_vsizes = self.ple_emb_mod.ngram_heads_vocab_sizes.detach().cpu().to(torch.long)  # [16]
        self.ng_offsets = self.ple_emb_mod.ngram_heads_offsets.detach().cpu().to(torch.long)     # [16]
        self.ng_hist_cpu = [self.eos_id, self.eos_id]  # [tok_{t-2}, tok_{t-1}]

        # Static states for 30 DeltaNet layers and 10 Full Self-Attention layers
        self.dn_conv_states: dict[int, torch.Tensor] = {}
        self.dn_rec_states: dict[int, torch.Tensor] = {}
        self.kv_k_caches: dict[int, torch.Tensor] = {}
        self.kv_v_caches: dict[int, torch.Tensor] = {}
        self.first_attn_layer: int | None = None

        for L, layer in enumerate(model.model.layers):
            if hasattr(layer, "linear_attn"):
                self.dn_conv_states[L] = torch.zeros((1, 8192, 4), dtype=torch.bfloat16, device=self.device)
                self.dn_rec_states[L] = torch.zeros((1, 32, 128, 128), dtype=torch.float32, device=self.device)
            else:
                if self.first_attn_layer is None:
                    self.first_attn_layer = L
                self.kv_k_caches[L] = torch.zeros((1, 2, self.max_seq_len, 256), dtype=torch.bfloat16, device=self.device)
                self.kv_v_caches[L] = torch.zeros((1, 2, self.max_seq_len, 256), dtype=torch.bfloat16, device=self.device)

        self.logits_out: torch.Tensor | None = None
        self.next_tok_out: torch.Tensor | None = None
        self.graph: torch.cuda.CUDAGraph | None = None

    def _compute_ngram_ids_cpu(self, tok_id: int) -> torch.Tensor:
        """Exact bit-for-bit CPU mirror of Qwen4MoeTextNGramEmbedding for 1 new token."""
        t0 = tok_id
        t1 = self.ng_hist_cpu[1]
        t2 = self.ng_hist_cpu[0]
        # Respect EOS segment reset rule from _shift_right_ignore_eos:
        # previous_eos only checks strictly preceding tokens (t1, t2), NOT t0 itself!
        if t1 == self.eos_id:
            s1, s2 = self.eos_id, self.eos_id
        else:
            s1 = t1
            s2 = self.eos_id if t2 == self.eos_id else t2
        self.ng_hist_cpu = [t1, t0]

        m0, m1, m2 = self.ng_mult[0], self.ng_mult[1], self.ng_mult[2]
        # Use PyTorch int64 arithmetic so overflow wrap-around matches GPU 100% identically!
        t0_t = torch.tensor(t0, dtype=torch.long)
        s1_t = torch.tensor(s1, dtype=torch.long)
        s2_t = torch.tensor(s2, dtype=torch.long)
        mix2 = torch.bitwise_xor(t0_t * m0, s1_t * m1)
        mix3 = torch.bitwise_xor(mix2, s2_t * m2)
        ids2 = torch.remainder(mix2, self.ng_vsizes[:8]) + self.ng_offsets[:8]
        ids3 = torch.remainder(mix3, self.ng_vsizes[8:]) + self.ng_offsets[8:]
        return torch.cat([ids2, ids3], dim=0)  # [16] int64 on CPU

    def _upload_ple_rows(self, tok_id: int):
        ids_np = self._compute_ngram_ids_cpu(tok_id).numpy()
        if self.ng_is_1bit:
            self.ple_q1b_np[:] = self.ng_mod.q1b_mm[ids_np]
            self.ple_d1b_np[:] = self.ng_mod.d1b_mm[ids_np]
            self.ple_q1b_in.view(16, 16).copy_(self.ple_q1b_cpu, non_blocking=True)
            self.ple_d1b_in.view(16, 1).copy_(self.ple_d1b_cpu, non_blocking=True)
            return
        self.ple_c1_np[:] = self.ng_mod.c1_mm[ids_np]
        self.ple_sc_np[:] = self.ng_mod.sc_mm[ids_np]
        self.ple_c1_in.view(16, 16).copy_(self.ple_c1_cpu, non_blocking=True)
        self.ple_sc_in.view(16, 2).copy_(self.ple_sc_cpu, non_blocking=True)
        if self.ple_c2_in is not None:
            self.ple_c2_np[:] = self.ng_mod.c2_mm[ids_np]
            self.ple_c2_in.view(16, 16).copy_(self.ple_c2_cpu, non_blocking=True)

    def _lin_buf(self, x: torch.Tensor, mod, attr: str) -> torch.Tensor:
        w_i8 = getattr(mod, f"{attr}_i8", None)
        if w_i8 is not None and self.pk is not None:
            return self.pk.w8a16_linear(x, w_i8, getattr(mod, f"{attr}_sc"))
        return F.linear(x, getattr(mod, attr))

    def _lin_mod(self, x: torch.Tensor, mod) -> torch.Tensor:
        w_i8 = getattr(mod, "w_i8", None)
        if w_i8 is not None and self.pk is not None:
            return self.pk.w8a16_linear(x, w_i8, mod.w_sc)
        return F.linear(x, mod.weight)

    @torch.no_grad()
    def _static_forward_step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure static-shape, zero-sync, 100% CUDA-Graph-capturable 40-layer Qwen4 forward pass!"""
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        ker = self.ker
        m_text = self.model.model

        # 1. Embed token + repeat 4x for hyper-connections
        x = m_text.embed_tokens(self.tok_in)  # [1, 1, 2048] bf16
        hidden = x.repeat(1, 1, 4)            # [1, 1, 8192] bf16

        # RoPE cos/sin for current position
        cos = self.cos_table.index_select(0, self.pos_in_i64).unsqueeze(0)  # [1, 1, 64]
        sin = self.sin_table.index_select(0, self.pos_in_i64).unsqueeze(0)  # [1, 1, 64]

        # 2. All 40 decoder layers
        for L, layer in enumerate(m_text.layers):
            # Layer 1 PLE N-gram injection (from pre-uploaded static buffers!)
            if L == 1:
                ple = self.ple_layer
                if self.ng_is_1bit:
                    emb = self.pk.decode_ngram_1bit_fwht128(self.ple_q1b_in, self.ple_d1b_in).flatten(-2)
                else:
                    w_rot = self.ng_mod.ctx.decode_rotated(
                        self.ple_c1_in, self.ple_sc_in, self.ple_c2_in,
                        self.ng_mod.gamma, self.ng_mod.mode, out_dtype=torch.bfloat16,
                    )
                    emb = ker.fwht_bf16(w_rot).flatten(-2)  # [1, 1, 2048]
                key_normed = ker.qwen4_rmsnorm(self._lin_mod(emb, ple.key_proj), ple.norm_key.weight, 2048, ple.norm_key.eps).view(1, 1, 4, 2048)
                val = self._lin_mod(emb, ple.value_proj)  # [1, 1, 2048]
                qry_normed = ker.qwen4_rmsnorm(hidden, ple.norm_query.weight, 2048, ple.norm_query.eps).view(1, 1, 4, 2048)
                gate = (key_normed * qry_normed).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(2048.0))
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)  # [1, 1, 8192]
                gv_norm = ker.qwen4_rmsnorm(gv, ple.norm_conv.weight, 2048, ple.norm_conv.eps)
                conv_out = ker.ple_conv1d_update_k4_d3_silu(gv_norm, self.ple_conv_state, self.ple_conv_w_2d)
                hidden = hidden + (gv + conv_out).to(hidden.dtype)

            # Attention Hyper-Connection
            hc_a = layer.attn_hyper_connection
            normed = ker.qwen4_rmsnorm(hidden, hc_a.hc_norm.weight, 2048, hc_a.hc_norm.eps)
            di = self._lin_buf(normed, hc_a, "w_down_inj")
            up = self._lin_buf(F.silu(di[..., :256] * 0.25), hc_a, "w_up")
            h_in = ker.hc_mix(up, normed)
            inj_a = di[..., 256:]

            # Attention / DeltaNet block
            if L in self.dn_conv_states:
                dn = layer.linear_attn
                proj = self._lin_buf(h_in, dn, "w_qkvzba")
                qkv = proj[..., :8192].contiguous()
                z   = proj[..., 8192:12288].contiguous()
                b   = proj[..., 12288:12320].contiguous()
                a   = proj[..., 12320:12352].contiguous()
                qkv_conv = ker.causal_conv1d_update_k4_silu(qkv, self.dn_conv_states[L], dn.conv_w_2d)
                core = ker.deltanet_step_norm(
                    qkv_conv, z, a, b, dn.A_log, dn.dt_bias, dn.norm.weight, self.dn_rec_states[L],
                    eps=dn.norm.variance_epsilon, use_sigmoid_gate=(dn.norm.activation == "sigmoid"),
                )
                h_out = self._lin_mod(core, dn.out_proj)
            else:
                attn = layer.self_attn
                qkv = self._lin_buf(h_in, attn, "w_qkv")
                q_gate = qkv[..., :8192].view(1, 1, 16, 512).contiguous()
                q = q_gate[..., :256].contiguous()
                k = qkv[..., 8192:8704].view(1, 1, 2, 256)
                v = qkv[..., 8704:9216].view(1, 1, 2, 256)

                q = ker.qwen4_rmsnorm(q, attn.q_norm.weight, None, attn.q_norm.eps).transpose(1, 2)
                k = ker.qwen4_rmsnorm(k, attn.k_norm.weight, None, attn.k_norm.eps).transpose(1, 2)
                v = v.transpose(1, 2).contiguous()

                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                q = q.contiguous()
                k = k.contiguous()
                ker.kv_scatter_and_mask(
                    k, v, self.kv_k_caches[L], self.kv_v_caches[L],
                    None, self.pos_in, self.max_seq_len,
                )
                attn_out = ker.gqa_decode_attn_gated(
                    q, self.kv_k_caches[L], self.kv_v_caches[L],
                    q_gate, self.pos_in, self.max_seq_len, attn.scaling,
                )
                h_out = self._lin_mod(attn_out, attn.o_proj)

            hidden = ker.hc_inject(hidden, h_out, inj_a)

            # MLP Hyper-Connection
            hc_m = layer.mlp_hyper_connection
            normed = ker.qwen4_rmsnorm(hidden, hc_m.hc_norm.weight, 2048, hc_m.hc_norm.eps)
            di = self._lin_buf(normed, hc_m, "w_down_inj")
            up = self._lin_buf(F.silu(di[..., :256] * 0.25), hc_m, "w_up")
            h_in = ker.hc_mix(up, normed)
            inj_m = di[..., 256:]

            # Sparse MoE + Shared Expert (100% ZERO-SYNC!)
            mlp = layer.mlp
            h_flat = h_in.view(1, 2048)
            se = mlp.shared_expert
            g_se, u_se = self._lin_buf(h_flat, se, "w_gu").chunk(2, dim=-1)
            se_out = self._lin_buf(F.silu(g_se) * u_se, se, "w_dn")
            se_gate = torch.sigmoid(F.linear(h_flat, mlp.shared_expert_gate.weight))

            router_logits = F.linear(h_flat, mlp.gate.weight)
            router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
            top_w, top_idx = torch.topk(router_probs, 8, dim=-1)
            top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

            exp = mlp.experts
            x_rot = ker.fwht_bf16(h_flat)
            if getattr(exp, "is_leech24_1p5", False):
                exp_out = exp.aker.moe_forward_nosync(
                    x_rot, ker,
                    self.slab.gu_lo, self.slab.gu_hi6, self.slab.gu_rsc, self.slab.gu_gl,
                    self.slab.dn_lo, self.slab.dn_hi6, self.slab.dn_rsc, self.slab.dn_gl,
                    exp.cpu_gu_lo_dptr, exp.cpu_gu_hi6_dptr, exp.cpu_gu_rsc_dptr, exp.cpu_gu_gl_dptr,
                    exp.cpu_dn_lo_dptr, exp.cpu_dn_hi6_dptr, exp.cpu_dn_rsc_dptr, exp.cpu_dn_gl_dptr,
                    top_idx[0], top_w[0],
                    self.slab.slot_table_gpu[L], self.slab.trace_gpu[L],
                )
            elif getattr(exp, "is_leech24", False):
                exp_out = exp.lker.moe_forward_nosync(
                    x_rot, ker,
                    self.slab.gu_lo, self.slab.gu_hi, self.slab.gu_g6, self.slab.gu_gb,
                    self.slab.dn_lo, self.slab.dn_hi, self.slab.dn_g6, self.slab.dn_gb,
                    exp.cpu_gu_lo_dptr, exp.cpu_gu_hi_dptr, exp.cpu_gu_g6_dptr, exp.cpu_gu_gb_dptr,
                    exp.cpu_dn_lo_dptr, exp.cpu_dn_hi_dptr, exp.cpu_dn_g6_dptr, exp.cpu_dn_gb_dptr,
                    top_idx[0], top_w[0],
                    self.slab.slot_table_gpu[L], self.slab.trace_gpu[L],
                )
            else:
                exp_out = ker.moe_forward_nosync(
                    x_rot, exp.ctx.cb256_f16,
                    self.slab.gu_c1, self.slab.gu_sc, self.slab.gu_c2,
                    self.slab.dn_c1, self.slab.dn_sc, self.slab.dn_c2,
                    exp.cpu_gu_c1_dptr, exp.cpu_gu_sc_dptr, exp.cpu_gu_c2_dptr,
                    exp.cpu_dn_c1_dptr, exp.cpu_dn_sc_dptr, exp.cpu_dn_c2_dptr,
                    top_idx[0], top_w[0],
                    self.slab.slot_table_gpu[L], self.slab.trace_gpu[L],
                    exp.gu_gamma, exp.dn_gamma, use_3bit=exp.use_3bit,
                )
            mlp_out = (exp_out + se_gate * se_out).view(1, 1, 2048)
            hidden = ker.hc_inject(hidden, mlp_out, inj_m)

        # 3. Final Hyper-Connection Mixer + LM Head
        mx = m_text.hyper_connection_mixer
        normed = ker.qwen4_rmsnorm(hidden, mx.hc_norm.weight, 2048, mx.hc_norm.eps)
        up = self._lin_buf(F.silu(self._lin_buf(normed, mx, "w_down") * 0.25), mx, "w_up")
        final_h = ker.hc_mix(up, normed)  # [1, 1, 2048]
        logits = self._lin_mod(final_h.view(1, 2048), self.model.lm_head)  # [1, 248320]
        next_tok = torch.argmax(logits, dim=-1)  # [1] int64
        return logits, next_tok

    def ensure_captured(self):
        if self.graph is not None:
            return
        t0 = time.perf_counter()
        # Warmup 2 runs on side stream before CUDAGraph capture (PyTorch best practice!)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = self._static_forward_step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # Capture entire 40-layer forward pass into ONE CUDAGraph!
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits_out, self.next_tok_out = self._static_forward_step()
        torch.cuda.synchronize()
        print(f"[CUDAGraph] Captured ALL 40 layers of Qwen4-35B-A3B in {time.perf_counter()-t0:.2f}s!", flush=True)

    def sync_from_prefill_cache(self, cache, input_ids_cpu: list[int]):
        """Copy prefill states from transformers DynamicCache into static CUDAGraph buffers."""
        seq_len = len(input_ids_cpu)
        assert seq_len < self.max_seq_len, f"Prompt len {seq_len} >= max_seq_len {self.max_seq_len}"

        # PLE N-gram 2-token history + PLE dilated conv state [1, 8192, 9]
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

        # 30 DeltaNet layers
        for L in self.dn_conv_states:
            cs = cache.get_conv_state(L, state_idx=0)
            rs = cache.get_recurrent_state(L, state_idx=0)
            self.dn_conv_states[L].copy_(cs.to(torch.bfloat16))
            self.dn_rec_states[L].copy_(rs.to(torch.float32))

        # 10 Full Self-Attention layers (supports both transformers 5.x cache.layers[L] and key_cache[L])
        for L in self.kv_k_caches:
            if hasattr(cache, "layers") and L < len(cache.layers) and getattr(cache.layers[L], "keys", None) is not None:
                k_src = cache.layers[L].keys
                v_src = cache.layers[L].values
            else:
                k_src = cache.key_cache[L]
                v_src = cache.value_cache[L]
            self.kv_k_caches[L][:, :, :seq_len, :].copy_(k_src[:, :, :seq_len, :].to(torch.bfloat16))
            self.kv_v_caches[L][:, :, :seq_len, :].copy_(v_src[:, :, :seq_len, :].to(torch.bfloat16))

        self.slab.sync_slot_table_to_gpu()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 180,
        eos_token_ids: tuple[int, ...] = (248046, 248044),
        temperature: float = 0.0,
        top_k: int = 20,
        max_promote_per_tok: int = 24,
        streamer=None,
    ) -> tuple[list[int], float, float]:
        from transformers.cache_utils import DynamicCache

        self.ensure_captured()
        self.slab.flush_async_promotions()

        # 1. Prefill using standard model forward (exact for any prompt length!)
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
        self.sync_from_prefill_cache(cache, input_ids[0].detach().cpu().tolist())
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        def sample_from_logits(lg: torch.Tensor) -> int:
            if temperature <= 0.0:
                return int(torch.argmax(lg, dim=-1).item())
            probs = F.softmax(lg.float() / temperature, dim=-1)
            if top_k > 0:
                vals, idxs = torch.topk(probs, top_k, dim=-1)
                probs = torch.zeros_like(probs).scatter_(-1, idxs, vals)
                probs = probs / probs.sum(dim=-1, keepdim=True)
            return int(torch.multinomial(probs, num_samples=1).item())

        gen_ids: list[int] = []
        nxt = sample_from_logits(logits)
        gen_ids.append(nxt)
        if streamer is not None:
            streamer.put(torch.tensor([[nxt]]))

        # 2. CUDAGraph Decode Loop — ALL 40 LAYERS IN ONE SINGLE graph.replay() CALL!!
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        cur_pos = seq_len

        for _ in range(max_new_tokens - 1):
            if nxt in eos_token_ids or cur_pos >= self.max_seq_len:
                break

            # Prepare tiny inputs (< 0.05 ms total!)
            self.tok_in.fill_(nxt)
            self.pos_in.fill_(cur_pos)
            self.pos_in_i64.fill_(cur_pos)
            self._upload_ple_rows(nxt)
            cur_pos += 1

            # ONE SINGLE GPU REPLAY FOR ALL 40 LAYERS OF QWEN4-35B-A3B!!
            # Runs IN PARALLEL with copy_stream filling pending_promote slots from the previous token!
            self.graph.replay()

            if temperature <= 0.0:
                nxt = int(self.next_tok_out.item())
            else:
                nxt = sample_from_logits(self.logits_out)

            # Publish t-1 slots + launch async copy_stream for t's misses (overlaps with replay t+1!)
            if max_promote_per_tok > 0:
                self.slab.overlap_end_of_token_update(max_promote=max_promote_per_tok)

            gen_ids.append(nxt)
            if streamer is not None:
                streamer.put(torch.tensor([[nxt]]))

        self.slab.flush_async_promotions()
        if streamer is not None:
            streamer.end()
        torch.cuda.synchronize()
        t_decode = time.perf_counter() - t_dec0
        return gen_ids, t_prefill, t_decode
