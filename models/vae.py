import torch
from torch import nn
from typing import Optional
from einops import rearrange
from einops.layers.torch import Rearrange
from models.dit import MHA


class ResidualBlock(nn.Module):
    """ Two applications of LN + convolution + non-linearity + residual connection """

    def __init__(self, channels: int, act: nn.Module = nn.SiLU):
        super().__init__()

        # Init norm, convolutions, and activations
        self.norm = nn.GroupNorm(num_groups=1, num_channels=channels)
        self.act = act()
        self.conv = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)

        # Initialize the second convolution to zero - stabilizes training early on!
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor):
        # Res init
        x_skip = x

        # Norm
        x = self.norm(x)

        # First convolution
        x = self.conv(x)

        # Activation
        x = self.act(x)

        # Second convolution
        x = self.conv2(x)

        # Return residual connection
        return x_skip + x


class AttnBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        # Reshape
        self.reshape1 = Rearrange('b c h w -> b (h w) c')

        # Norm + attention
        self.ln1 = nn.LayerNorm(channels)
        self.attn = MHA(dim=channels, heads=1)

        # Norm + ff
        self.ln2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, 4 * channels),
            nn.SiLU(),
            nn.Linear(4 * channels, channels),
        )

    def forward(self, x: torch.Tensor):
        b, c, h, w = x.shape
        x = self.reshape1(x)  # b (h*w) c

        # Attention + residual connection
        x = x + self.attn(self.ln1(x))

        # Feedforward + residual connection
        x = x + self.ffn(self.ln2(x))

        return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, downsample_channels: Optional[int] = None):
        super().__init__()
        self.res1 = ResidualBlock(in_channels)
        self.res2 = ResidualBlock(in_channels)
        self.attn = AttnBlock(in_channels)
        self.down_conv = None
        if downsample_channels is not None:
            self.down_conv = nn.Conv2d(in_channels, downsample_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor):
        x = self.res1(x)
        x = self.res2(x)
        x = self.attn(x)
        if self.down_conv is not None:
            x = self.down_conv(x)
        return x


class Encoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: list[int]):
        super().__init__()

        # Initial conv2d
        self.init_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=hidden_channels[0],
            kernel_size=3,
            padding=1,
            stride=1,
        )

        # Initialize channels
        ch_in = hidden_channels
        ch_out = hidden_channels[1:] + [None]
        blocks = []
        for in_c, out_c in zip(ch_in, ch_out):
            blocks.append(EncoderBlock(in_c, out_c))
        self.blocks = nn.ModuleList(blocks)

        # Predict z_mean
        z_dim = hidden_channels[-1]
        self.z_mean = nn.Sequential(
            nn.GroupNorm(1, z_dim),
            nn.Conv2d(in_channels=z_dim, out_channels=z_dim, kernel_size=1, stride=1, padding=0),
        )

        # Scalar log-variance
        # self.logvar = nn.Parameter(torch.zeros(()))
        self.logvar = nn.Sequential(
            nn.GroupNorm(1, z_dim),
            nn.Conv2d(in_channels=z_dim, out_channels=z_dim, kernel_size=1, stride=1, padding=0),
        )
        nn.init.zeros_(self.logvar[-1].weight)
        nn.init.zeros_(self.logvar[-1].bias)

    def forward(self, x: torch.Tensor):
        x = self.init_conv(x)
        for block in self.blocks:
            x = block(x)
        z_mean = self.z_mean(x)
        z_logvar = self.logvar(x)
        z_logvar = torch.clamp(z_logvar, min=-10.0, max=10.0)
        return z_mean, z_logvar


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, upsample_channels: Optional[int] = None):
        super().__init__()
        self.res1 = ResidualBlock(in_channels)
        self.res2 = ResidualBlock(in_channels)
        self.attn = AttnBlock(in_channels)
        if upsample_channels is not None:
            self.upsample = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=upsample_channels,
                    kernel_size=3,
                    padding=1,
                    stride=1,
                ),
            )
        else:
            self.upsample = None

    def forward(self, x: torch.Tensor):
        x = self.res1(x)
        x = self.res2(x)
        x = self.attn(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class Decoder(nn.Module):
    def __init__(self, out_channels: int, hidden_channels: list[int]):
        super().__init__()

        # Initialize channels
        ch_in = hidden_channels
        ch_out = hidden_channels[1:] + [None]
        blocks = []
        for in_c, out_c in zip(ch_in, ch_out):
            blocks.append(DecoderBlock(in_c, out_c))
        self.blocks = nn.ModuleList(blocks)

        # Predict mean
        x_dim = hidden_channels[-1]
        self.x_mean = nn.Sequential(
            nn.GroupNorm(1, x_dim),
            nn.Conv2d(in_channels=x_dim, out_channels=out_channels, kernel_size=1, stride=1, padding=0),
        )

        # Scalar log-variance
        # self.logvar = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.register_buffer("logvar", torch.zeros(()))  # Register logvar as a buffer instead of a parameter

    def forward(self, x: torch.Tensor):
        for block in self.blocks:
            x = block(x)
        x_mean = self.x_mean(x)
        return x_mean, self.logvar


class VAE(nn.Module):
    def __init__(self, data_channels: int, hidden_channels: list[int], beta: float = 0.1):
        super().__init__()
        self.beta = beta
        self._encoder = Encoder(data_channels, hidden_channels)
        self._decoder = Decoder(data_channels, list(reversed(hidden_channels)))

    def encode(self, x: torch.Tensor):
        return self._encoder(x)

    def decode(self, z: torch.Tensor):
        return self._decoder(z)

    def forward(self, x: torch.Tensor):
        z_mean, z_logvar = self.encode(x)
        z = z_mean + torch.exp(0.5 * z_logvar) * torch.randn_like(z_mean)
        x_mean, x_logvar = self.decode(z)
        return z_mean, z_logvar, x_mean, x_logvar

    def compute_loss(
        self,
        z_mean: torch.Tensor,
        z_logvar: torch.Tensor,
        x_mean: torch.Tensor,
        x_logvar: torch.Tensor,
        x_true: torch.Tensor,
    ):
        # KL loss
        b = z_mean.shape[0]
        # kl_loss = torch.sum(z_mean ** 2 + (torch.exp(z_logvar)) - z_logvar - 1) / (2 * b)
        kl_loss = torch.mean(z_mean ** 2 + (torch.exp(z_logvar)) - z_logvar - 1) / (2 * b)

        # Reconstruction loss - x_logvar为可学习参数
        # recon_loss = torch.sum(
        #     (x_mean - x_true) ** 2 / (2 * (torch.exp(x_logvar))) + 0.5 * x_logvar
        # ) / b
        # Reconstruction loss - x_logvar为不可学习参数项优化
        # recon_loss = torch.sum(
        #     (x_mean - x_true) ** 2 / (2 * (torch.exp(x_logvar)))
        # ) / b
        recon_loss = torch.mean(
            (x_mean - x_true) ** 2 / (2 * (torch.exp(x_logvar)))
        ) / b

        return recon_loss + self.beta * kl_loss


if __name__ == "__main__":
    # test
    from distributions.mnist import MNISTSampler

    mnist = MNISTSampler()
    vae = VAE(
        data_channels=1,
        hidden_channels=[16, 32, 64, 128],
        beta=10.0,
    )
    x, y = mnist.sample(2)
    z_mean, z_logvar, x_mean, x_logvar = vae(x)
    loss = vae.compute_loss(z_mean, z_logvar, x_mean, x_logvar, x)