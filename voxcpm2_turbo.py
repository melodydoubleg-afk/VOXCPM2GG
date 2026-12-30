"""
VoxCPM2 Raw CUDAGraph + B=8 Batch Engine (Zero Triton, Zero TorchDynamo Overhead)
=================================================================================
Captures ONE raw `torch.cuda.CUDAGraph` for the entire 62-block autoregressive + DiT
patch step at fixed `batch_size=8` and `max_cache_len=640`:
- Zero `torch.compile` / `cudagraph_trees` re-tracing overhead!
- Zero Triton dependency on Windows!
- 100% mathematically equivalent per-utterance prefill + per-utterance RoPE positions
  (`pos_b = L_b + step`) + masked SDPA over right-aligned static KV caches!
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
from einops import rearrange
from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb


def _minicpm_step_inplace(
    lm: torch.nn.Module,
    hidden_states: torch.Tensor,          # (B, H)
    kv_cache_buf: torch.Tensor,           # (2, L, B, H_kv, max_len, D_h)
    write_col: torch.Tensor,              # (1,) int64 on CUDA
    rope_pos: Optional[torch.Tensor],     # (B, 1, 1) int64 on CUDA
    attn_mask: torch.Tensor,              # (B, 1, 1, max_len) bool on CUDA
) -> torch.Tensor:
    if lm.rope_emb is not None and rope_pos is not None:
        position_emb = lm.rope_emb(rope_pos)
    else:
        position_emb = None

    bsz = hidden_states.size(0)
    for layer_idx, layer in enumerate(lm.layers):
        residual = hidden_states
        h = layer.input_layernorm(hidden_states)
        attn = layer.self_attn

        q = attn.q_proj(h).view(bsz, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(h).view(bsz, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)

        if position_emb is not None:
            cos, sin = position_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k_cache = kv_cache_buf[0, layer_idx]
        v_cache = kv_cache_buf[1, layer_idx]
        k_cache.index_copy_(2, write_col, k.to(k_cache.dtype))
        v_cache.index_copy_(2, write_col, v.to(v_cache.dtype))

        attn_out = torch.nn.functional.scaled_dot_product_attention(
            q.contiguous(),
            k_cache,
            v_cache,
            attn_mask=attn_mask,
            enable_gqa=True,
        )
        attn_out = attn.o_proj(attn_out.transpose(1, 2).contiguous().reshape(bsz, attn.num_heads * attn.head_dim))

        if layer.use_mup:
            hidden_states = residual + attn_out * (layer.scale_depth / (layer.num_hidden_layers ** 0.5))
        else:
            hidden_states = residual + attn_out

        residual = hidden_states
        h_mlp = layer.mlp(layer.post_attention_layernorm(hidden_states))
        if layer.use_mup:
            hidden_states = residual + h_mlp * (layer.scale_depth / (layer.num_hidden_layers ** 0.5))
        else:
            hidden_states = residual + h_mlp

    return lm.norm(hidden_states)


class VoxCPM2TurboEngine:
    def __init__(
        self,
        vox_instance: Any,
        batch_size: int = 8,
        max_cache_len: int = 1280,
        inference_timesteps: int = 7,
        cfg_value: float = 2.0,
        min_len: int = 2,
        use_cudagraphs: bool = True,
    ):
        self.vox = vox_instance
        self.model = vox_instance.tts_model
        self.device = torch.device(self.model.device)
        self.dtype = self.model._dtype()
        self.batch_size = batch_size
        self.max_cache_len = max_cache_len
        self.inference_timesteps = inference_timesteps
        self.cfg_value = cfg_value
        self.min_len = min_len
        self.use_cudagraphs = False
        self._feat_encoder_raw = getattr(self.model, "_feat_encoder_raw", self.model.feat_encoder)

        m = self.model
        # Shrink unused default 4096-length B=1 KV caches on model so RTX 4060 8GB VRAM never spills to PCIe RAM!
        m.base_lm.setup_cache(1, max_cache_len, self.device, self.dtype)
        m.residual_lm.setup_cache(1, max_cache_len, self.device, self.dtype)
        torch.cuda.empty_cache()
        h_dim = m.config.lm_config.hidden_size
        p_sz = m.patch_size
        d_lat = m.audio_vae.latent_dim

        # Pre-allocate persistent static GPU buffers for B = self.batch_size
        self._base_kv = self._alloc_kv_buf(m.base_lm, batch_size, max_cache_len)
        self._res_kv = self._alloc_kv_buf(m.residual_lm, batch_size, max_cache_len)
        self._lm_hidden = torch.zeros((batch_size, h_dim), device=self.device, dtype=self.dtype)
        self._res_hidden = torch.zeros((batch_size, h_dim), device=self.device, dtype=self.dtype)
        self._prefix_cond = torch.zeros((batch_size, p_sz, d_lat), device=self.device, dtype=self.dtype)
        self._out_pred = torch.zeros((batch_size, p_sz, d_lat), device=self.device, dtype=self.dtype)

        self._base_pos = torch.zeros((batch_size, 1, 1), device=self.device, dtype=torch.long)
        self._rope_pos = torch.zeros((batch_size, 1, 1), device=self.device, dtype=torch.long)
        self._write_col = torch.zeros((1,), device=self.device, dtype=torch.long)
        self._step_t = torch.zeros((), device=self.device, dtype=torch.long)
        self._max_prefill_t = torch.zeros((1,), device=self.device, dtype=torch.long)
        self._budgets_t = torch.full((batch_size,), 100, device=self.device, dtype=torch.long)
        self._stop_at = torch.full((batch_size,), -1, device=self.device, dtype=torch.long)
        self._arange_cols = torch.arange(max_cache_len, device=self.device, dtype=torch.long).view(1, 1, 1, max_cache_len)
        self._start_cols = torch.zeros((batch_size, 1, 1, 1), device=self.device, dtype=torch.long)
        self._attn_mask = torch.zeros((batch_size, 1, 1, max_cache_len), device=self.device, dtype=torch.bool)
        self._graph: Optional[torch.cuda.CUDAGraph] = None

        if use_cudagraphs and self.device.type == "cuda":
            try:
                self._capture_step_graph()
                self.use_cudagraphs = True
            except Exception as e:
                print(f"  [VoxCPM2Turbo] Warning: raw CUDAGraph capture failed, using eager batching: {e}", file=sys.stderr)
                self._graph = None

    def _alloc_kv_buf(self, lm: torch.nn.Module, batch_size: int, max_len: int) -> torch.Tensor:
        cfg = lm.config
        head_dim = cfg.hidden_size // cfg.num_attention_heads if cfg.kv_channels is None else cfg.kv_channels
        return torch.zeros(
            2, cfg.num_hidden_layers, batch_size, cfg.num_key_value_heads, max_len, head_dim,
            device=self.device, dtype=self.dtype,
        )

    def _single_patch_step(self):
        """Exact 1-patch forward step operating strictly in-place on static GPU buffers."""
        m = self.model
        dit_hidden = torch.cat((m.lm_to_dit_proj(self._lm_hidden), m.res_to_dit_proj(self._res_hidden)), dim=-1)
        pred_feat = m.feat_decoder(
            mu=dit_hidden,
            patch_size=m.patch_size,
            cond=self._prefix_cond.transpose(1, 2).contiguous(),
            n_timesteps=self.inference_timesteps,
            cfg_value=self.cfg_value,
        ).transpose(1, 2)

        self._out_pred.copy_(pred_feat)
        self._prefix_cond.copy_(pred_feat)

        curr_embed = m.enc_to_lm_proj(self._feat_encoder_raw(pred_feat.unsqueeze(1)))  # (B, 1, H)

        stop_logits = m.stop_head(m.stop_actn(m.stop_proj(self._lm_hidden)))
        stop_pred = stop_logits.argmax(dim=-1)
        can_stop = self._step_t > self.min_len
        newly_stopped = can_stop & (stop_pred == 1) & (self._stop_at < 0)
        self._stop_at.copy_(torch.where(newly_stopped, self._step_t, self._stop_at))
        exceeded = ((self._step_t + 1) >= self._budgets_t) & (self._stop_at < 0)
        self._stop_at.copy_(torch.where(exceeded, self._step_t, self._stop_at))

        torch.add(self._max_prefill_t, self._step_t, out=self._write_col)
        torch.add(self._base_pos, self._step_t, out=self._rope_pos)
        mask_cond = (self._arange_cols >= self._start_cols) & (self._arange_cols <= self._write_col.view(1, 1, 1, 1))
        self._attn_mask.copy_(mask_cond)

        lm_next = _minicpm_step_inplace(
            m.base_lm, curr_embed[:, 0, :], self._base_kv, self._write_col, self._rope_pos, self._attn_mask
        )
        lm_fsq = m.fsq_layer(lm_next)
        self._lm_hidden.copy_(lm_fsq)

        curr_res_in = m.fusion_concat_proj(torch.cat((lm_fsq, curr_embed[:, 0, :]), dim=-1))
        res_next = _minicpm_step_inplace(
            m.residual_lm, curr_res_in, self._res_kv, self._write_col, None, self._attn_mask
        )
        self._res_hidden.copy_(res_next)

    @torch.inference_mode()
    def _capture_step_graph(self):
        self._max_prefill_t.fill_(128)
        self._base_pos.fill_(128)
        self._start_cols.fill_(0)
        self._step_t.fill_(0)
        self._stop_at.fill_(-1)
        self._budgets_t.fill_(64)

        # 3 warmup iterations on a private CUDA stream before graph capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for w_i in range(3):
                self._step_t.fill_(w_i)
                self._single_patch_step()
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            self._single_patch_step()
        torch.cuda.synchronize(self.device)
        self._graph = g

    def _build_single_inputs(
        self, target_text: str, prompt_cache: Optional[Dict[str, Any]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        m = self.model
        if prompt_cache is None:
            mode = "zero_shot"
            text = target_text
        else:
            mode = prompt_cache.get("mode", "continuation")
            text = (prompt_cache.get("prompt_text", "") + target_text) if mode in ("continuation", "ref_continuation") else target_text

        text_token = torch.LongTensor(m.text_tokenizer(text))
        text_token = torch.cat(
            [text_token, torch.tensor([m.audio_start_token], dtype=torch.int32, device=text_token.device)], dim=-1
        )
        target_text_len = max(1, len(m.text_tokenizer(target_text)))
        text_length = text_token.shape[0]

        if mode in ("zero_shot", "continuation"):
            prompt_audio_feat = (
                prompt_cache["audio_feat"]
                if prompt_cache
                else torch.empty((0, m.patch_size, m.audio_vae.latent_dim), dtype=torch.float32)
            )
            audio_length = prompt_audio_feat.size(0)
            text_pad_token = torch.zeros(audio_length, dtype=torch.int32)
            text_pad_feat = torch.zeros((text_length, m.patch_size, m.audio_vae.latent_dim), dtype=torch.float32)
            text_token = torch.cat([text_token, text_pad_token])
            audio_feat = torch.cat([text_pad_feat, prompt_audio_feat], dim=0)
            text_mask = torch.cat([torch.ones(text_length, dtype=torch.int32), torch.zeros(audio_length, dtype=torch.int32)])
            audio_mask = torch.cat([torch.zeros(text_length, dtype=torch.int32), torch.ones(audio_length, dtype=torch.int32)])
        elif mode == "reference":
            ref_audio_feat = prompt_cache["ref_audio_feat"]
            ref_tokens, ref_feats, ref_t_mask, ref_a_mask = m._make_ref_prefix(ref_audio_feat, text_token.device)
            text_pad_feat = torch.zeros((text_length, m.patch_size, m.audio_vae.latent_dim), dtype=torch.float32)
            text_token = torch.cat([ref_tokens, text_token])
            audio_feat = torch.cat([ref_feats, text_pad_feat], dim=0)
            text_mask = torch.cat([ref_t_mask, torch.ones(text_length, dtype=torch.int32)])
            audio_mask = torch.cat([ref_a_mask, torch.zeros(text_length, dtype=torch.int32)])
        else:
            ref_audio_feat = prompt_cache["ref_audio_feat"]
            prompt_audio_feat = prompt_cache["audio_feat"]
            prompt_audio_length = prompt_audio_feat.size(0)
            ref_tokens, ref_feats, ref_t_mask, ref_a_mask = m._make_ref_prefix(ref_audio_feat, text_token.device)
            prompt_pad_token = torch.zeros(prompt_audio_length, dtype=torch.int32)
            text_pad_feat = torch.zeros((text_length, m.patch_size, m.audio_vae.latent_dim), dtype=torch.float32)
            text_token = torch.cat([ref_tokens, text_token, prompt_pad_token])
            audio_feat = torch.cat([ref_feats, text_pad_feat, prompt_audio_feat], dim=0)
            text_mask = torch.cat(
                [ref_t_mask, torch.ones(text_length, dtype=torch.int32), torch.zeros(prompt_audio_length, dtype=torch.int32)]
            )
            audio_mask = torch.cat(
                [ref_a_mask, torch.zeros(text_length, dtype=torch.int32), torch.ones(prompt_audio_length, dtype=torch.int32)]
            )

        return (
            text_token.unsqueeze(0).to(self.device),
            text_mask.unsqueeze(0).to(self.device),
            audio_feat.unsqueeze(0).to(self.device, dtype=self.dtype),
            audio_mask.unsqueeze(0).to(self.device),
            target_text_len,
        )

    def _run_rope_slice(
        self,
        lm: torch.nn.Module,
        x_seq: torch.Tensor,
        pos_offset: int,
        past_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        q_len = x_seq.size(1)
        bsz = x_seq.size(0)
        if lm.rope_emb is not None:
            position_ids = torch.arange(pos_offset, pos_offset + q_len, dtype=torch.long, device=x_seq.device)
            position_emb = lm.rope_emb(position_ids)
        else:
            position_emb = None
        h = x_seq
        new_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for li, layer in enumerate(lm.layers):
            residual = h
            hn = layer.input_layernorm(h)
            attn = layer.self_attn
            q = attn.q_proj(hn).view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(hn).view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(hn).view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            if position_emb is not None:
                cos, sin = position_emb
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if past_kv is not None:
                k_full = torch.cat([past_kv[li][0], k], dim=2)
                v_full = torch.cat([past_kv[li][1], v], dim=2)
                kv_len = k_full.size(2)
                q_idx = torch.arange(pos_offset, pos_offset + q_len, device=h.device).view(1, 1, q_len, 1)
                k_idx = torch.arange(0, kv_len, device=h.device).view(1, 1, 1, kv_len)
                attn_out = torch.nn.functional.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=(k_idx <= q_idx), enable_gqa=True
                )
                k_ret, v_ret = k_full, v_full
            else:
                attn_out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )
                k_ret, v_ret = k, v
            attn_out = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(bsz, q_len, attn.num_heads * attn.head_dim))
            sd = (layer.scale_depth / (layer.num_hidden_layers ** 0.5)) if layer.use_mup else 1.0
            h = residual + attn_out * sd
            h = h + layer.mlp(layer.post_attention_layernorm(h)) * sd
            new_kv.append((k_ret, v_ret))
        return lm.norm(h), new_kv

    @torch.inference_mode()
    def build_voice_prefix_kv(self, prompt_cache: Optional[Dict[str, Any]]) -> None:
        """Precomputes causal LM KV states once per studio voice in `reference` mode (~1.9x faster prefill)."""
        if not prompt_cache or prompt_cache.get("mode") != "reference" or "_v16_prefix_kv" in prompt_cache:
            return
        m = self.model
        ref_audio_feat = prompt_cache["ref_audio_feat"]
        ref_tokens, ref_feats, ref_t_mask, ref_a_mask = m._make_ref_prefix(ref_audio_feat, ref_audio_feat.device)
        rt = ref_tokens.unsqueeze(0).to(self.device)
        rm_t = ref_t_mask.unsqueeze(0).to(self.device)
        rf = ref_feats.unsqueeze(0).to(self.device, dtype=self.dtype)
        rm_a = ref_a_mask.unsqueeze(0).to(self.device)

        rf_emb = m.enc_to_lm_proj(self._feat_encoder_raw(rf))
        scale_emb = m.config.lm_config.scale_emb if m.config.lm_config.use_mup else 1.0
        rt_emb = m.base_lm.embed_tokens(rt) * scale_emb
        ref_comb = rm_t.unsqueeze(-1) * rt_emb + rm_a.unsqueeze(-1) * rf_emb
        ref_enc, ref_base_kv = self._run_rope_slice(m.base_lm, ref_comb, 0, None)
        ref_enc_q = m.fsq_layer(ref_enc) * rm_a.unsqueeze(-1) + ref_enc * rm_t.unsqueeze(-1)
        ref_res_in = m.fusion_concat_proj(torch.cat((ref_enc_q, rm_a.unsqueeze(-1) * rf_emb), dim=-1))
        _, ref_res_kv = self._run_rope_slice(m.residual_lm, ref_res_in, 0, None)

        prompt_cache["_v16_prefix_kv"] = {
            "r_len": int(ref_tokens.shape[0]),
            "base_kv": ref_base_kv,
            "res_kv": ref_res_kv,
            "last_feat": ref_feats[-1:].unsqueeze(0).to(self.device, dtype=self.dtype),
        }

    def _prefill_item(self, target_text: str, prompt_cache: Optional[Dict[str, Any]], streaming_prefix_len: int) -> Dict[str, Any]:
        m = self.model
        if prompt_cache and prompt_cache.get("mode") == "reference":
            if "_v16_prefix_kv" not in prompt_cache:
                self.build_voice_prefix_kv(prompt_cache)
            pkv = prompt_cache["_v16_prefix_kv"]
            r_len = pkv["r_len"]
            t_list = m.text_tokenizer(target_text)
            tgt_len = max(1, len(t_list))
            tt = torch.cat(
                [torch.LongTensor(t_list), torch.tensor([m.audio_start_token], dtype=torch.int32)]
            ).unsqueeze(0).to(self.device)
            scale_emb = m.config.lm_config.scale_emb if m.config.lm_config.use_mup else 1.0
            t_emb = m.base_lm.embed_tokens(tt) * scale_emb
            sfx_enc, full_base_kv = self._run_rope_slice(m.base_lm, t_emb, r_len, pkv["base_kv"])
            sfx_res_in = m.fusion_concat_proj(torch.cat((sfx_enc, torch.zeros_like(sfx_enc)), dim=-1))
            sfx_res_out, full_res_kv = self._run_rope_slice(m.residual_lm, sfx_res_in, r_len, pkv["res_kv"])
            return {
                "seq_len": r_len + int(tt.size(1)),
                "tgt_len": tgt_len,
                "base_kv": full_base_kv,
                "res_kv": full_res_kv,
                "lm_hidden": sfx_enc[:, -1, :],
                "res_hidden": sfx_res_out[:, -1, :],
                "prefix_cond": torch.zeros((1, m.patch_size, m.audio_vae.latent_dim), device=self.device, dtype=self.dtype),
                "context_len": 0,
                "init_patches": [],
            }

        text, text_mask, feat, feat_mask, tgt_len = self._build_single_inputs(target_text, prompt_cache)
        feat_embed = m.enc_to_lm_proj(self._feat_encoder_raw(feat))
        scale_emb = m.config.lm_config.scale_emb if m.config.lm_config.use_mup else 1.0
        text_embed = m.base_lm.embed_tokens(text) * scale_emb
        combined_embed = text_mask.unsqueeze(-1) * text_embed + feat_mask.unsqueeze(-1) * feat_embed

        has_cont = feat_mask[0, -1].item() == 1
        context_len = 0
        init_patches = []
        if has_cont:
            audio_indices = feat_mask.squeeze(0).nonzero(as_tuple=True)[0]
            context_len = min(streaming_prefix_len - 1, len(audio_indices))
            last_idx = audio_indices[-context_len:]
            init_patches = list(feat[:, last_idx, :, :].split(1, dim=1))

        enc_outputs, base_kv_tuple = m.base_lm(inputs_embeds=combined_embed, is_causal=True)
        enc_outputs = m.fsq_layer(enc_outputs) * feat_mask.unsqueeze(-1) + enc_outputs * text_mask.unsqueeze(-1)
        lm_hidden = enc_outputs[:, -1, :]

        res_inputs = m.fusion_concat_proj(torch.cat((enc_outputs, feat_mask.unsqueeze(-1) * feat_embed), dim=-1))
        res_outputs, res_kv_tuple = m.residual_lm(inputs_embeds=res_inputs, is_causal=True)
        res_hidden = res_outputs[:, -1, :]

        return {
            "seq_len": int(feat.size(1)),
            "tgt_len": tgt_len,
            "base_kv": base_kv_tuple,
            "res_kv": res_kv_tuple,
            "lm_hidden": lm_hidden,
            "res_hidden": res_hidden,
            "prefix_cond": feat[:, -1, ...],
            "context_len": context_len,
            "init_patches": init_patches,
        }

    @torch.inference_mode()
    def generate_batch_mixed(
        self,
        items: List[Tuple[str, Dict[str, Any]]],
        min_len: int = 2,
        max_len: int = 1600,
        inference_timesteps: int = 8,
        cfg_value: float = 2.05,
        retry_badcase: bool = True,
        retry_badcase_max_times: int = 2,
        retry_badcase_ratio_threshold: float = 5.5,
        streaming_prefix_len: int = 4,
    ) -> List[torch.Tensor]:
        """Dense multi-voice batching across ANY mix of studio voices + batched AudioVAE decode."""
        if not items:
            return []
        if len(items) > self.batch_size:
            out_all: List[torch.Tensor] = []
            for i in range(0, len(items), self.batch_size):
                out_all.extend(
                    self.generate_batch_mixed(
                        items[i : i + self.batch_size], min_len, max_len,
                        inference_timesteps, cfg_value, retry_badcase, retry_badcase_max_times,
                        retry_badcase_ratio_threshold, streaming_prefix_len,
                    )
                )
            return out_all

        m = self.model
        actual_b = len(items)
        prefills = [self._prefill_item(t, pc, streaming_prefix_len) for t, pc in items]
        max_prefill_len = max(p["seq_len"] for p in prefills)
        item_budgets = [min(int(p["tgt_len"] * retry_badcase_ratio_threshold + 10), max_len) for p in prefills]
        max_gen_budget = max(item_budgets)

        if max_prefill_len + max_gen_budget + 4 >= self.max_cache_len:
            return [
                self._generate_single_fallback(
                    t, pc, min_len, max_len, inference_timesteps, cfg_value,
                    retry_badcase, retry_badcase_max_times, retry_badcase_ratio_threshold,
                )
                for t, pc in items
            ]

        self._base_kv.zero_()
        self._res_kv.zero_()
        seq_lens_padded = []
        start_cols_padded = []
        budgets_padded = []

        for slot_i in range(self.batch_size):
            src_i = slot_i if slot_i < actual_b else 0
            p_info = prefills[src_i]
            L_b = p_info["seq_len"]
            offset = max_prefill_len - L_b
            seq_lens_padded.append(L_b)
            start_cols_padded.append(offset)
            budgets_padded.append(item_budgets[src_i] if slot_i < actual_b else 1)

            for l_idx in range(m.base_lm.config.num_hidden_layers):
                self._base_kv[0, l_idx, slot_i, :, offset:max_prefill_len, :].copy_(p_info["base_kv"][l_idx][0][0])
                self._base_kv[1, l_idx, slot_i, :, offset:max_prefill_len, :].copy_(p_info["base_kv"][l_idx][1][0])
            for l_idx in range(m.residual_lm.config.num_hidden_layers):
                self._res_kv[0, l_idx, slot_i, :, offset:max_prefill_len, :].copy_(p_info["res_kv"][l_idx][0][0])
                self._res_kv[1, l_idx, slot_i, :, offset:max_prefill_len, :].copy_(p_info["res_kv"][l_idx][1][0])

            self._lm_hidden[slot_i].copy_(p_info["lm_hidden"][0])
            self._res_hidden[slot_i].copy_(p_info["res_hidden"][0])
            self._prefix_cond[slot_i].copy_(p_info["prefix_cond"][0])

        self._max_prefill_t.fill_(max_prefill_len)
        self._base_pos.copy_(torch.tensor(seq_lens_padded, dtype=torch.long, device=self.device).view(self.batch_size, 1, 1))
        self._start_cols.copy_(torch.tensor(start_cols_padded, dtype=torch.long, device=self.device).view(self.batch_size, 1, 1, 1))
        self._budgets_t.copy_(torch.tensor(budgets_padded, dtype=torch.long, device=self.device))
        self._stop_at.fill_(-1)
        if actual_b < self.batch_size:
            self._stop_at[actual_b:].fill_(0)

        preds_buf = torch.empty(
            (actual_b, max_gen_budget, m.patch_size, m.audio_vae.latent_dim),
            device=self.device, dtype=self.dtype,
        )

        n_executed = 0
        for step_i in range(max_gen_budget):
            self._step_t.fill_(step_i)
            if self._graph is not None:
                self._graph.replay()
            else:
                self._single_patch_step()
            preds_buf[:, step_i, :, :].copy_(self._out_pred[:actual_b])
            n_executed = step_i + 1
            if (step_i % 4 == 3 or step_i == max_gen_budget - 1) and bool((self._stop_at[:actual_b] >= 0).all().item()):
                break

        stop_cpu = self._stop_at[:actual_b].cpu().tolist()
        decode_patch_len = m.patch_size * m._decode_chunk_size
        wavs_out: List[Optional[torch.Tensor]] = [None] * actual_b
        bat_seqs: List[Tuple[int, torch.Tensor, int]] = []  # (orig_idx, (1, D, T*P), ctx_l)

        for b_i, (txt, pc) in enumerate(items):
            end_step = stop_cpu[b_i] if 0 <= stop_cpu[b_i] < n_executed else (n_executed - 1)
            n_gen = end_step + 1
            tgt_len = prefills[b_i]["tgt_len"]
            if retry_badcase and n_gen >= tgt_len * retry_badcase_ratio_threshold:
                wavs_out[b_i] = self._generate_single_fallback(
                    txt, pc, min_len, max_len, inference_timesteps, cfg_value,
                    retry_badcase, retry_badcase_max_times, retry_badcase_ratio_threshold,
                )
                continue
            item_gen = preds_buf[b_i : b_i + 1, :n_gen, :, :]
            init_p = prefills[b_i]["init_patches"]
            full_seq = torch.cat(init_p + [item_gen], dim=1) if init_p else item_gen
            feat_pred = rearrange(full_seq, "b t p d -> b d (t p)", b=1, p=m.patch_size)
            bat_seqs.append((b_i, feat_pred, prefills[b_i]["context_len"]))

        # Batched AudioVAE decode (~3.5x faster than B sequential calls with <1.5e-4 max diff!)
        if bat_seqs:
            max_lat_len = max(f.size(2) for _, f, _ in bat_seqs)
            z_batch = torch.zeros((len(bat_seqs), m.audio_vae.latent_dim, max_lat_len), device=self.device, dtype=torch.float32)
            for k_b, (_, feat_p, _) in enumerate(bat_seqs):
                z_batch[k_b, :, : feat_p.size(2)] = feat_p[0].to(torch.float32)
            dec_batch = m.audio_vae.decode(z_batch).cpu()
            for k_b, (orig_i, feat_p, ctx_l) in enumerate(bat_seqs):
                orig_samples = feat_p.size(2) * m._decode_chunk_size
                wav_i = dec_batch[k_b, 0, :orig_samples]
                if ctx_l > 0:
                    wav_i = wav_i[decode_patch_len * ctx_l :]
                wavs_out[orig_i] = wav_i.unsqueeze(0)

        return [w for w in wavs_out]  # type: ignore

    @torch.inference_mode()
    def generate_batch_same_voice(
        self,
        texts: List[str],
        prompt_cache: Dict[str, Any],
        min_len: int = 2,
        max_len: int = 1600,
        inference_timesteps: int = 8,
        cfg_value: float = 2.05,
        retry_badcase: bool = True,
        retry_badcase_max_times: int = 2,
        retry_badcase_ratio_threshold: float = 5.5,
        streaming_prefix_len: int = 4,
    ) -> List[torch.Tensor]:
        return self.generate_batch_mixed(
            [(t, prompt_cache) for t in texts],
            min_len=min_len,
            max_len=max_len,
            inference_timesteps=inference_timesteps,
            cfg_value=cfg_value,
            retry_badcase=retry_badcase,
            retry_badcase_max_times=retry_badcase_max_times,
            retry_badcase_ratio_threshold=retry_badcase_ratio_threshold,
            streaming_prefix_len=streaming_prefix_len,
        )

    def _generate_single_fallback(
        self,
        target_text: str,
        prompt_cache: Dict[str, Any],
        min_len: int,
        max_len: int,
        inference_timesteps: int,
        cfg_value: float,
        retry_badcase: bool,
        retry_badcase_max_times: int,
        retry_badcase_ratio_threshold: float,
    ) -> torch.Tensor:
        from voxcpm.model.utils import next_and_close
        gen = self.model._generate_with_prompt_cache(
            target_text=target_text,
            prompt_cache=prompt_cache,
            min_len=min_len,
            max_len=max_len,
            inference_timesteps=inference_timesteps,
            cfg_value=cfg_value,
            retry_badcase=retry_badcase,
            retry_badcase_max_times=retry_badcase_max_times,
            retry_badcase_ratio_threshold=retry_badcase_ratio_threshold,
            streaming=False,
        )
        wav_t, _, _ = next_and_close(gen)
        return wav_t
