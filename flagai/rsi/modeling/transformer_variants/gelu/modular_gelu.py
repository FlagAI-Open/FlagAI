from torch.nn import functional as F

from flagai.rsi.modeling.transformer import MLP, TransformerModel


class GELUMLP(MLP):
    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))


class GELUModel(TransformerModel):
    mlp_cls = GELUMLP
