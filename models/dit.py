import math
import torch
from torch import nn
from einops import rearrange
from models.base import ConditionalVectorField

#============================
# time embedding
#============================
class FourierEncoder(nn.Module):
    """
    Based on https://github.com/lucidrains/denoising-diffusion-pytorch/blob/main/denoising_diffusion_pytorch/karras_unet.py#L183
    """
    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.half_dim = dim // 2
        self.register_buffer("weights", torch.randn(1, self.half_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - t: b
        Returns:
        - embeddings: b d
        """
        # Step 1: compute frequencies f_i = 2 * pi * w_i * t
        t = t.unsqueeze(1)
        f_i = 2 * torch.pi * self.weights * t  # b, self.half_dim

        # Step 2: compute sin(f_i) and cos(f_i)
        cos = torch.cos(f_i)
        sin = torch.sin(f_i)

        # Step 3: Concatenate and return
        return torch.cat([cos, sin], axis=-1) * math.sqrt(2)  # b d，按照ulr中归一化


#============================
# patchfier for image
#============================
class Patchifier(nn.Module):
    def __init__(self, img_size: int, patch_size: int, c_in: int, dim: int):
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.conv = nn.Conv2d(in_channels=c_in, out_channels=dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: (bs, 1, img_size, img_size)
        Returns:
        - x: (bs, hp*wp, d)
        """
        x = self.conv(x)
        x = rearrange(x, 'b d hp wp -> b (hp wp) d')
        return x


class PatchifierLinear(nn.Module):
    def __init__(self, img_size: int, patch_size: int, c_in: int, dim: int):
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.patch_size = patch_size

        self.proj = nn.Linear(c_in * self.patch_size * self.patch_size, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: (bs, 1, img_size, img_size)
        Returns:
        - x: (bs, hp*wp, d)
        """
        x = rearrange(x, "b c (hp p1) (wp p2) -> b (hp wp) (c p1 p2)", p1=self.patch_size, p2=self.patch_size)
        x = self.proj(x)
        return x


#============================
# diffusion transformer
#============================
class MHA(nn.Module):
    """
    Multi-headed self-attention
    """
    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = self.dim // self.heads
        self.Q_w = nn.Linear(dim, dim, bias=False)
        self.K_w = nn.Linear(dim, dim, bias=False)
        self.V_w = nn.Linear(dim, dim, bias=False)
        self.O_w = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b n d
        Returns:
        - x: b n d
        """
        # Compute queries, keys, and values
        q = self.Q_w(x)
        k = self.K_w(x)
        v = self.V_w(x)

        # Fold head into batch dimension
        b = x.shape[0]
        l = x.shape[1]
        q = q.view([b, l, self.heads, self.head_dim]).transpose(-2, -3)
        k = k.view([b, l, self.heads, self.head_dim]).transpose(-2, -3)
        v = v.view([b, l, self.heads, self.head_dim]).transpose(-2, -3)

        # Compute attention
        # 没有加mask
        att = torch.softmax(q @ k.transpose(-1, -2) / (self.head_dim ** 0.5), dim=-1)

        # Combine with values
        o = att @ v

        # Unfold heads
        o = o.transpose(-2, -3).contiguous().view([b, l, self.dim])

        # Pass throuh FF and return
        return self.O_w(o)


class DiffusionTransformerLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
    ):
        """
        Args:
        - n_tokens: sequence length (for sake of positional embeddings)
        - dim: dimension of hidden layers
        - heads: number of attention heads
        """
        super().__init__()

        # Init normalization
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(in_features=dim, out_features=6 * dim, bias=True)
        )

        # Initialize conditioning to zero - stabilizes residual connection!
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

        # Init attention
        self.ln1 = nn.LayerNorm(dim)
        self.attn = MHA(dim, heads)

        # Init feedforward
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b n d
        - c: b d
        Returns:
        - x: b n d
        """
        # Compute conditioning gating, scaling, and bias
        ada = self.adaLN(c)  # b 6*d
        shift_msa, scale_msa, gate_msa, shift_ffn, scale_ffn, gate_ffn = ada.unsqueeze(1).chunk(6, dim=-1)

        # Attention + residual connection
        x_adanorm = self.ln1(x) * (1 + scale_msa) + shift_msa
        x = x + self.attn(x_adanorm) * gate_msa

        # Feedforward + residual connection
        x_adanorm = self.ln2(x) * (1 + scale_ffn) + shift_ffn
        x = x + self.ffn(x_adanorm) * gate_ffn
        return x


class DiffusionTransformer(nn.Module):
    def __init__(
        self,
        depth: int,
        n_tokens: int,
        dim: int,
        **layer_kwargs,
    ):
        """
        Args:
        - n_tokens: sequence length (for sake of positional embeddings)
        - dim: dimension of hidden layers
        - heads: number of attention heads
        - depth: number of layers
        """
        super().__init__()

        self.position = nn.Parameter(torch.randn(n_tokens, dim))  # n, d
        self.layers = nn.ModuleList([DiffusionTransformerLayer(dim, **layer_kwargs) for _ in range(depth)])

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b n d
        - c: b d
        Returns:
        - x: b n d
        """
        x = x + self.position
        for block in self.layers:
            x = block(x, c)  # b n d
        return x


#============================
# Depatchifier
#============================
class Depatchifier(nn.Module):
    def __init__(self, img_size: int, patch_size: int, dim: int, final_dim: int, c_out: int):
        super().__init__()
        self.patch_size = patch_size
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.hp = img_size // self.patch_size
        self.c_out = c_out

        self.ln = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, final_dim * self.patch_size * self.patch_size)
        self.conv = nn.Conv2d(in_channels=final_dim, out_channels=c_out, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b n d
        Returns:
        - x: b 1 32 32
        """
        out = self.proj(self.ln(x))  # b n (f p p)
        out = rearrange(out, "b (hp wp) (f p1 p2) -> b f (hp p1) (wp p2)", hp=self.hp, wp=self.hp, p1=self.patch_size, p2=self.patch_size)
        out = self.conv(out)
        return out


#============================
# DiffusionTransformerFlowModel
#============================
class DiffusionTransformerFlowModel(ConditionalVectorField):
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 8,
        num_layers: int = 12,
        c: int = 1,
        dim: int = 256,
        heads: int = 4,
        final_dim: int = 10,
        n_classes: int = 11,
    ):
        super().__init__()
        # 0. Construct time_embedder and y_embedder
        self.time_embedder = FourierEncoder(dim)  # b d
        self.y_embedder = nn.Embedding(n_classes, dim)  # b d

        # 1. Construct patchifier
        self.patchifier = Patchifier(img_size, patch_size, c, dim)

        # 2. Construct DiT
        n_tokens = (img_size // patch_size) ** 2
        self.dit = DiffusionTransformer(num_layers, n_tokens, dim, heads=heads)

        # 3. Construct de-patchifier
        self.depatchifier = Depatchifier(img_size, patch_size, dim, final_dim, c)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Args:
        - x: b 1 32 32
        - t: b
        - c: b
        Returns:
        - u_t^theta(x|y): b 1 32 32
        """
        # 1. Embed time and y
        t_emb = self.time_embedder(t)  # b d
        y_emb = self.y_embedder(y)  # b d
        c = t_emb + y_emb  # b d

        # 2. Patchify
        x = self.patchifier(x)

        # 3. Pass through DiT
        x = self.dit(x, c)

        # 4. Depatchify
        ut = self.depatchifier(x)

        return ut


if __name__ == "__main__":
    ## test
    from distributions.mnist import MNISTSampler
    device = "cuda"
    y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int64).repeat_interleave(2).to(device)
    p_data = MNISTSampler().to(device)
    num_samples = y.shape[0]
    x0 = p_data.sample(num_samples)  # (num_samples, 1, 32, 32)
    model = DiffusionTransformerFlowModel().to(device)
    out = model(x0[0].to(device), torch.rand(num_samples).to(device), x0[1].to(device))
