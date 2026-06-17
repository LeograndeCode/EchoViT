import torch
import torch.nn as nn
import torch.nn.functional as func
from math import sqrt, prod

from evit.base import ExtendedModule, numeric_tuple
from evit.counting import CountedAdd, CountedLinear, CountedMatmul
from evit.blocks import Block

from evit.utils import (
    DropPath,
    RelativePositionEmbedding,
    expand_row_index,
)
from utils.image import pad_to_size

from .cache import PrototypeCache

from evit.modules import matching, caching 

LN_EPS = 1e-6


class EVITBlock(Block):

    def __init__(self, merge_ratio: float = 0.5, caching: bool = False,reuse_threshold: float = 0.75,reduce_threshold: float = 0.5, **super_kwargs):

        super_kwargs.pop("has_class_token", None)

        super().__init__(**super_kwargs)

        # Caching mode
        self.caching = caching

        # Hyperparameters 
        self.merge_ratio = merge_ratio
        self.reuse_threshold = reuse_threshold
        self.reduce_threshold = reduce_threshold

        # Cache
        self.cache = PrototypeCache()

        # Split QKV so that Block has attributes q, k and v

        qkv: nn.Linear = self.qkv
        dim = qkv.in_features
        all_head_dim = qkv.out_features // 3
        device = qkv.weight.device
        dtype = qkv.weight.dtype
        

        # Split weights into q, k, v chunks
        w_q, w_k, w_v = qkv.weight.data.chunk(3, dim=0)
        
        
        def build_linear(w, b=None):
            lin = CountedLinear(dim, all_head_dim, device=device, dtype=dtype)
            lin.weight.data.copy_(w)
            if b is not None:
                lin.bias.data.copy_(b)
            return lin

        self.q = build_linear(w_q, None)
        self.k = build_linear(w_k, None)  
        self.v = build_linear(w_v, None)
        # dim saved for FLOPs accounting
        self._dim = dim
        self._head_dim = all_head_dim

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        qkv_w = prefix + "qkv.weight"
        qkv_b = prefix + "qkv.bias"
        q_w   = prefix + "q.weight"
        q_b   = prefix + "q.bias"

        # Case 1: checkpoint has combined qkv → split into q/k/v for our block
        if qkv_w in state_dict and q_w not in state_dict:
            w_q, w_k, w_v = state_dict[qkv_w].chunk(3, dim=0)
            state_dict[prefix + "q.weight"] = w_q
            state_dict[prefix + "k.weight"] = w_k
            state_dict[prefix + "v.weight"] = w_v
        if qkv_b in state_dict and q_b not in state_dict:
            b_q, b_k, b_v = state_dict[qkv_b].chunk(3, dim=0)
            state_dict[prefix + "q.bias"] = b_q
            state_dict[prefix + "k.bias"] = b_k
            state_dict[prefix + "v.bias"] = b_v

        # Case 2: checkpoint has split q/k/v but no qkv → reconstruct qkv
        # (self.qkv is still used in the standard/caching forward path)
        if q_w in state_dict and qkv_w not in state_dict:
            state_dict[qkv_w] = torch.cat(
                [state_dict[prefix + "q.weight"],
                 state_dict[prefix + "k.weight"],
                 state_dict[prefix + "v.weight"]], dim=0)
        if q_b in state_dict and qkv_b not in state_dict:
            state_dict[qkv_b] = torch.cat(
                [state_dict[prefix + "q.bias"],
                 state_dict[prefix + "k.bias"],
                 state_dict[prefix + "v.bias"]], dim=0)

        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):

        skip_1 = x
        x = self.input_layer_norm(x)
        B, N, C = x.shape
        if not self.caching:

            x_unm, x_reuse, x_proto, k_reuse, v_reuse, k_proto, v_proto = matching(

                x,

                self.k,

                self.v,

                self.cache,

                self.merge_ratio,

                self.reuse_threshold,

                self.reduce_threshold

            )

            # tokens after merging

            new_tokens = torch.cat(

                [x_proto, x_reuse, x_unm],

                dim=1

            )

            # Query comes from final token set

            q = self.q(new_tokens)

            # KV memory

            x_forward = torch.cat(

                [x_unm, x_reuse],

                dim=1

            )

            k_forward = self.k(x_forward)

            v_forward = self.v(x_forward)

            k = torch.cat(

                [k_proto, k_reuse, k_forward],

                dim=1

            )

            v = torch.cat(

                [v_proto, v_reuse, v_forward],

                dim=1

            )

            # heads

            q = self._partition_heads(q)

            k = self._partition_heads(k)

            v = self._partition_heads(v)

            x, ats_indices = self._forward_attention(

                q,

                k,

                v

            )



        else:

            x = self.qkv(x)

            x, ats_indices = self._forward_attention(

                *self._partition_heads(

                    self._partition_windows(x, in_qkv_domain=True)

                )

            )
        
        if self.caching:
            head_dim = x.shape[-1] // self.heads
            k = self.k(skip_1).reshape(B, N, self.heads, head_dim).permute(0, 2, 1, 3)
            v = self.v(skip_1).reshape(B, N, self.heads, head_dim).permute(0, 2, 1, 3)
            self.cache = caching(
                x,
                k,
                v,
                self.cache,
                self.merge_ratio
            )


        skip_1 = self._gather_ats_skip(skip_1, ats_indices)
        

        # Apply the post-attention linear transform and add the skip.
        x = self.projection(x)
        x = self.add(self.drop_path(x), skip_1)

        # Apply the token-wise MLP.
        skip_2 = x
        x = self.mlp_layer_norm(x)
        x = self._forward_mlp(x)
        x = self.add(self.drop_path(x), skip_2)
        return x

    def reset_self(self):
        self.last_ats_indices = None

    def _forward_attention(self, q, k, v):

        attn = self.matmul(
            q / self.scale,
            k.transpose(-2,-1)
        )

        if self.relative_position is not None:
            attn = self.relative_position(attn, q)

        attn = attn.softmax(dim=-1)

        attn, ats_indices = self._adaptive_token_sampling(attn, v)

        attn, v, old_dtype = self._cast_matmul_2(attn, v)

        x = self.matmul(attn, v)

        x = self._recombine_heads(x)
        x = self._recombine_windows(x)

        x = self._uncast_matmul_2(x, old_dtype)

        return x, ats_indices
    

    