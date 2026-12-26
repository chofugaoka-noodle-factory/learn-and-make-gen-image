from jaxtyping import Float
from torch import nn, Tensor


class AdaLN(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        # LayerNormの持つパラメータを無効化
        self.norm = nn.LayerNorm(width, elementwise_affine=False)

    def forward(
        self,
        x: Float[Tensor, "B T D"],
        shift: Float[Tensor, "B D"],
        scale: Float[Tensor, "B D"],
    ) -> Float[Tensor, "B T D"]:
        # 同じ shift と scale を、各サンプルの全トークンに適用する。
        return self.norm(x) * (1 + scale[:, None, :]) + shift[:, None, :]
