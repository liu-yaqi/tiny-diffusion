import os
import argparse
from typing import Optional

import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from einops import rearrange

from distributions.base import LabeledSampleable
from distributions.mnist import MNISTSampler
from models.vae import VAE
from trainer.base import Trainer
from trainer.utils import get_log_and_output_dir


class MNISTVAETrainer(Trainer):
    def __init__(
        self,
        mnist_sampleable: LabeledSampleable,
        batch_size: int = 64,
        model_config: Optional[dict] = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.mnist = mnist_sampleable
        self.batch_size = batch_size
        self.model_config = model_config or {}

    def get_train_loss(self):
        """ See display 85 from the text """
        x, y = self.mnist.sample(self.batch_size)
        z_mean, z_logvar, x_mean, x_logvar = self.model(x)
        return self.model.compute_loss(z_mean, z_logvar, x_mean, x_logvar, x)

    @torch.no_grad()
    def checkpoint(self, step: int):
        # Save model: state_dict + config in one file
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "config": self.model_config,
            },
            os.path.join(self.output_dir, f'step_{step:06d}_model.pt'),
        )
        torch.save(self.opt.state_dict(), os.path.join(self.output_dir, f'step_{step:06d}_opt.pt'))

        # Save output visualization, using x_mean as reconstruction
        b = 10
        x, _ = self.mnist.sample(b)
        _, _, x_mean, _ = self.model(x)
        x_all = torch.cat([x, x_mean], dim=0)
        grid = make_grid(x_all, nrow=b, normalize=True, value_range=(0, 1))
        plt.imshow(grid.permute(1, 2, 0).cpu(), cmap="gray")
        plt.axis("off")
        plt.title("VAE Reconstruction")
        plt.savefig(os.path.join(self.output_dir, f'step_{step:06d}_output.png'))
        plt.close()


@torch.no_grad()
def visualize_latent_interpolation(x1: torch.Tensor, x2: torch.Tensor, vae: VAE, n_steps: int, save_path: Optional[str] = None):
    z1_mean, z1_logvar = vae.encode(x1)
    z1 = z1_mean + torch.exp(0.5 * z1_logvar) * torch.randn_like(z1_mean)  # 1 c h w

    z2_mean, z2_logvar = vae.encode(x2)
    z2 = z2_mean + torch.exp(0.5 * z2_logvar) * torch.randn_like(z2_mean)  # 1 c h w

    lambdas = torch.linspace(0, 1, n_steps).to(z1.device)
    zs = (1 - lambdas) * z1.unsqueeze(-1) + lambdas * z2.unsqueeze(-1)  # 1 c h w n_steps
    zs = rearrange(zs, '1 c h w n -> n c h w')
    samples, _ = vae.decode(zs)  # n_steps 1 h w

    grid = make_grid(samples, nrow=n_steps, normalize=True, value_range=(0, 1))
    plt.figure(figsize=(n_steps * 2, 2))
    plt.imshow(grid.permute(1, 2, 0).cpu(), cmap="gray")
    plt.axis("off")
    plt.title("Latent Interpolation")
    if save_path is not None:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
    return samples


def train(args):
    # Initialize output directory
    log, output_dir = get_log_and_output_dir(args.output_base_dir, args.run_name)

    # Create dataset + VAE
    device = torch.device(args.device)
    mnist = MNISTSampler().to(device)

    hidden_channels = [int(c) for c in args.hidden_channels.split(',')]
    vae_config = {
        "data_channels": 1,
        "hidden_channels": hidden_channels,
        "beta": args.beta
    }
    vae = VAE(
        data_channels=vae_config["data_channels"],
        hidden_channels=vae_config["hidden_channels"],
        beta=vae_config["beta"],
    ).to(device)

    # Probe the VAE to record latent shape in the config,
    # so downstream trainers can fully reconstruct the VAE and its latent space from this checkpoint alone.
    vae.eval()
    with torch.no_grad():
        x_probe, _ = mnist.sample(1)
        z_probe, _ = vae.encode(x_probe)
    vae_config["latent_channels"] = int(z_probe.shape[1])
    vae_config["latent_img_size"] = int(z_probe.shape[-1])
    vae.train()

    # Create Trainer + train
    trainer = MNISTVAETrainer(
        mnist_sampleable=mnist,
        batch_size=args.batch_size,
        model_config=vae_config,
    )

    losses, steps = trainer.train(
        model=vae,
        num_steps=args.num_steps,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        ckpt_every=args.ckpt_every,
        random_seed=args.random_seed,
        output_dir=output_dir,
        log=log,
    )

    plt.plot(steps, losses)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.savefig(os.path.join(output_dir, "loss_curve.png"))
    plt.close()

    # Perform interpolation in the latent space
    vae.eval()
    samples, _ = mnist.sample(2)
    interpolated_samples = visualize_latent_interpolation(
        x1=samples[:1],
        x2=samples[1:2],
        vae=vae,
        n_steps=10,
        save_path=os.path.join(output_dir, "interpolation.png")
    )

    # test the mean and variance of the latent space
    with torch.no_grad():
        z_batch, y_batch = mnist.sample(2048)
        z_mu, z_var = vae.encode(z_batch)
    print("z_var mean:", z_var.mean().item())
    print("z_var var:", z_var.var().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VAE on MNIST")

    # 基础配置
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to train on")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--num_steps", type=int, default=5000, help="Number of training steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--warmup_steps", type=int, default=500, help="Learning rate warmup steps")
    parser.add_argument("--ckpt_every", type=int, default=250, help="Checkpoint saving frequency")
    parser.add_argument("--random_seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--run_name", type=str, default="mnist_vae", help="Experiment name")
    parser.add_argument("--output_base_dir", type=str, default="logs", help="Base directory for outputs")

    
    # VAE 架构与超参数
    parser.add_argument("--hidden_channels", type=str, default="16,32,64,128", help="Comma-separated list of hidden channels")
    parser.add_argument("--beta", type=float, default=10.0, help="KL divergence weight")
    parser.add_argument("--latent_img_size", type=int, default=4, help="Size of the input images")

    args = parser.parse_args()

    train(args)