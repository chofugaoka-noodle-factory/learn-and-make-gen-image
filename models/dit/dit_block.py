from jaxtyping import Float
from torch import nn, Tensor

from models.dit.adaln import AdaLN
from models.dit.attention import MultiHeadAttention


class DiTBlock(nn.Module):
    def __init__(self, width: int, num_heads: int):
        super().__init__()
        self.adaln = AdaLN(width)
        self.attention = MultiHeadAttention(width, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

        # Attention と Feed Forward に、それぞれ shift・scale・gate を渡す。
        self.modulation = nn.Linear(width, 6 * width)
        # AdaLN-Zero の初期状態では gate が 0 になり、残差だけが通る。
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(
        self,
        x: Float[Tensor, "B T D"],
        condition: Float[Tensor, "B D"],
    ) -> Float[Tensor, "B T D"]:
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = self.modulation(condition).chunk(6, dim=-1)

        tokens = self.adaln(x, shift_attn, scale_attn)
        x = x + gate_attn[:, None, :] * self.attention(tokens)

        tokens = self.adaln(x, shift_ffn, scale_ffn)
        return x + gate_ffn[:, None, :] * self.feed_forward(tokens)
