import torch
import torch.nn as nn
import torch.nn.functional as func
from math import sqrt, prod

from evit.base import ExtendedModule, numeric_tuple
from evit.counting import CountedAdd, CountedLinear, CountedMatmul

from evit.utils import (
    DropPath,
    RelativePositionEmbedding,
    expand_row_index,
)
from utils.image import pad_to_size

from .cache import PrototypeCache

from evit.modules import matching, caching

LN_EPS = 1e-6


class TBKVBlock(Block):

    def __init__(self, merge_ratio: float = 0.5, caching: bool = False,reuse_threshold: float = 0.75,reduce_threshold: float = 0.5, **super_kwargs):

        super().__init__(**super_kwargs)

        self.caching = caching
        self.merge_ratio = merge_ratio
        self.reuse_threshold = reuse_threshold
        self.reduce_threshold = reduce_threshold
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

        if not caching:
            x_unm, x_reuse, x_proto, k_reuse, v_reuse, k_proto, v_proto = matching(
                x,
                self.k,
                self.v,
                self.cache,
                self.merge_ratio,
                self.reuse_threshold,
                self.reduce_threshold
            )

            q = self.q(x)
            tokens_forward = torch.cat([x_unm, x_reuse], dim=1)

            k_forward = self.k(tokens_forward)
            v_forward = self.v(tokens_forward)

            k = torch.cat([k_forward, k_proto], dim=1)
            v = torch.cat([v_forward, v_proto], dim=1)
                    
        
        
        # Linearly project x into qkv space.
        x = self.qkv(x)


        # Compute attention on the qkv representation.
        x, ats_indices = self._forward_attention(x)

        if caching:
            self.cache = caching(
                x,
                self.k(skip_1),
                self.v(skip_1),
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

    

    