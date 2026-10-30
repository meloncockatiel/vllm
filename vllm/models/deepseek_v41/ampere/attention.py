# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ampere (sm_80/sm_86) sparse-MLA attention for DeepSeek V4.1."""

from typing import TYPE_CHECKING

import torch

from vllm.config import get_current_vllm_config
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

from vllm.models.deepseek_v41.ampere.o_proj import ampere_bf16_o_proj
from vllm.models.deepseek_v41.ampere.sparse_attn import ampere_sparse_attn
from vllm.models.deepseek_v41.ampere.sparse_decode import ampere_sparse_decode
from vllm.models.deepseek_v41.common.ops import (
    compute_global_topk_indices_and_lens,
)
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadata


class DeepseekV4AmpereAttention(DeepseekV4FlashMLAAttention):
    """Sparse MLA attention for DeepSeek V4.1 on Ampere.

    Ampere has no FP8/FP4 MMA and no FlashMLA kernels, so the narrow-precision
    output projection is replaced with a BF16 one.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The FP8 einsum recipe the CUDA base computes is unused on this path.
        self._einsum_recipe = None
        self._tma_aligned_scales = False

        vllm_config = get_current_vllm_config()
        if vllm_config.kernel_config.enable_jit_warmup:
            from vllm.v1.attention.ops.xpu_mla_sparse import _bf16_mla_sparse

            top_k = (
                0
                if self.topk_indices_buffer is None
                else self.topk_indices_buffer.shape[-1]
            )
            _bf16_mla_sparse.register_warmup(
                num_heads=self._prefill_num_heads,
                index_topk=round_up(top_k + self.window_size, 128),
                dim_qk=self.head_dim,
                d_v=512,
                block_dpe=self.head_dim - 512,
            )

    def _o_proj(
        self, attn_out: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        # `_alloc_attn_out` hands over the whole padded buffer; drop the
        # padding heads before the inverse RoPE expects n_local_heads.
        o = attn_out[:, : self.n_local_heads]
        return ampere_bf16_o_proj(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.wo_a,
            self._wo_b_proj,
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            o_lora_rank=self.o_lora_rank,
        )

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        # No FlashMLA FP8 decode constraint here: keep the natural head count
        # so a TP8 rank does not run the sparse kernels at 64 padded heads.
        return num_heads

    def _sparse_attn_fwd(
        self,
        *,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        topk_length: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        ampere_sparse_attn(
            q,
            kv,
            indices,
            self.scale,
            None if self.attn_sink is None else self.attn_sink[: self._prefill_num_heads],
            out=out,
        )

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,  # None for SWA-only layers
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        """Decode without FlashMLA's dual-cache kernel or its tile scheduler."""
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        topk_indices = None
        if not swa_only:
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            assert self.topk_indices_buffer is not None
            block_size = attn_metadata.block_size // self.compress_ratio
            topk_indices, _ = compute_global_topk_indices_and_lens(
                self.topk_indices_buffer[:num_decode_tokens],
                swa_metadata.token_to_req_indices,
                attn_metadata.block_table[:num_decodes],
                block_size,
                swa_metadata.is_valid_token[:num_decode_tokens],
            )

        ampere_sparse_decode(
            q,
            self.swa_cache_layer.kv_cache,
            swa_metadata.decode_swa_indices,
            None if swa_only else kv_cache,
            topk_indices,
            self.scale,
            self.attn_sink,
            output,
        )
