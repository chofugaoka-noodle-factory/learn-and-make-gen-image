from warnings import warn

import torch.nn.functional as F
from jaxtyping import Float
from torch import nn, Tensor

try:
    from xformers.ops import memory_efficient_attention

    _HAS_XFORMERS = True
except (ImportError, OSError):
    _HAS_XFORMERS = False


class ScaledDotProductAttention(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.scale = head_dim ** -0.5

    def forward(
        self,
        q: Float[Tensor, "B H T_q D"],
        k: Float[Tensor, "B H T_k D"],
        v: Float[Tensor, "B H T_k D"],
    ) -> Float[Tensor, "B H T_q D"]:
        if q.is_cuda and _HAS_XFORMERS:
            # xFormers に渡すときは [B, T, H, D] に並べ替える。
            try:
                attention = memory_efficient_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=self.scale,
                )
                return attention.transpose(1, 2)
            except Exception:
                warn("xFormers attention failed. Falling back to PyTorch SDPA.", stacklevel=2)

        return F.scaled_dot_product_attention(q, k, v, scale=self.scale)


class MultiHeadAttention(nn.Module):
    def __init__(self, width: int, num_heads: int):
        super().__init__()
        if num_heads < 1 or width % num_heads != 0:
            raise ValueError("width must be divisible by a positive num_heads")
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.linear_q = nn.Linear(width, width)
        self.linear_k = nn.Linear(width, width)
        self.linear_v = nn.Linear(width, width)
        self.linear_out = nn.Linear(width, width)
        self.attention = ScaledDotProductAttention(self.head_dim)

    def forward(self, x: Float[Tensor, "B T D"]) -> Float[Tensor, "B T D"]:
        head_shape = (self.num_heads, self.head_dim)
        q = self.linear_q(x).unflatten(-1, head_shape).transpose(1, 2)
        k = self.linear_k(x).unflatten(-1, head_shape).transpose(1, 2)
        v = self.linear_v(x).unflatten(-1, head_shape).transpose(1, 2)

        attention = self.attention(q, k, v).transpose(1, 2)
        return self.linear_out(attention.flatten(2))
