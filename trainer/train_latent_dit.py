from typing import List, Optional
import os
import argparse

import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from distributions.mnist import MNISTSampler
from diffusion.path_gaussian import GaussianConditionalProbabilityPath, LinearAlpha, LinearBeta
from models.dit import DiffusionTransformerFlowModel
from models.vae import VAE
from diffusion.simulator import CFGVectorFieldODE, EulerSimulator
from trainer.base import Trainer
from trainer.utils import get_log_and_output_dir


class LatentCFGTrainer(Trainer):
    def __init__(
        self,
        mnist: MNISTSampler,
        vae: VAE,
        path: GaussianConditionalProbabilityPath,
        eta: float,
        null_label: int,
        eps: float = 0.001,
        **kwargs
    ):
        assert eta > 0 and eta < 1
        super().__init__(**kwargs)
        self.mnist = mnist
        self.vae = vae
        self.path = path
        self.eta = eta
        self.eps = eps
        self.null_label = null_label

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        # Step 1: Sample x, y from MNIST and encode into latent z (reparameterized)
        with torch.no_grad():
            x, y = self.mnist.sample(batch_size)
            z_mean, z_logvar = self.vae.encode(x)
            z = z_mean + torch.exp(0.5 * z_logvar) * torch.randn_like(z_mean)

        # Step 2: Set each label to 10 (i.e., null) with probability eta
        mask = torch.rand(batch_size).to(y.device) < self.eta
        y_input = torch.where(mask, torch.full_like(y, self.null_label), y)

        # Step 3: Sample t and latent path point
        t = torch.rand(batch_size).to(y.device)  # (b,)
        z_t = self.path.sample_conditional_path(z, t)

        # Step 4: Regress and output loss
        pred_u = self.model(z_t, t, y_input)
        target_u = self.path.conditional_vector_field(z_t, z, t)
        loss = ((pred_u - target_u) ** 2).mean()
        return loss

    @torch.no_grad()
    def visualize_output(self,
                         model,
                         path,
                         vae,
                         samples_per_class: int = 10,
                         num_timesteps: int = 100,
                         guidance_scales: List[float] = [1.0, 3.0, 5.0],
                         save_path: Optional[str] = None,
                         use_tqdm: bool = True,
                         device: str = "cpu"
                         ):
        vae.eval()

        # Graph (handle single-element guidance_scales)
        fig, axes = plt.subplots(1, len(guidance_scales), figsize=(10 * len(guidance_scales), 10))
        axes = [axes] if len(guidance_scales) == 1 else axes

        for idx, w in enumerate(guidance_scales):
            # Setup ode and simulator
            ode = CFGVectorFieldODE(model, guidance_scale=w, null_label=self.null_label)
            simulator = EulerSimulator(ode)

            # Sample initial conditions (in latent space)
            y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int64).repeat_interleave(samples_per_class).to(device)
            num_samples = y.shape[0]
            z0 = path.p_simple.sample(num_samples).to(device)  # (num_samples, c, 4, 4)

            # Simulate
            ts = torch.linspace(0, 0.999, num_timesteps).expand(num_samples, -1).to(device)
            z1 = simulator.simulate(z0, ts, y=y, use_tqdm=use_tqdm)

            # Decode latents to pixels
            x1, _ = vae.decode(z1)

            # Plot
            v_min, v_max = x1.min(), x1.max()
            x1 = (x1 - v_min) / (v_max - v_min).clamp_min(1e-8)
            grid = make_grid(x1, nrow=samples_per_class, normalize=True, value_range=(0, 1))
            axes[idx].imshow(grid.permute(1, 2, 0).cpu(), cmap="gray")
            axes[idx].axis("off")
            axes[idx].set_title(f"Guidance: $w={w:.1f}$", fontsize=25)

        # Save
        if save_path is not None:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()

    def checkpoint(self, step: int):
        # Save model
        torch.save(self.model.state_dict(), os.path.join(self.output_dir, f'step_{step:06d}_model.pt'))
        torch.save(self.opt.state_dict(), os.path.join(self.output_dir, f'step_{step:06d}_opt.pt'))

        # Save output visualization
        self.visualize_output(model=self.model,
                              path=self.path,
                              vae=self.vae,
                              save_path=os.path.join(self.output_dir, f'step_{step:06d}_output.png'),
                              use_tqdm=False,
                              device=next(self.model.parameters()).device)


def load_vae(ckpt_path: str, device) -> tuple:
    """
    Load a pretrained VAE from a checkpoint that stores {'state_dict', 'config'}.
    Returns (vae, config).
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    if not (isinstance(ckpt, dict) and "state_dict" in ckpt and "config" in ckpt):
        raise ValueError(
            f"VAE checkpoint '{ckpt_path}' does not contain {{'state_dict', 'config'}}. "
            "Please re-save it using the updated MNISTVAETrainer."
        )
    cfg = ckpt["config"]
    vae = VAE(
        data_channels=cfg["data_channels"],
        hidden_channels=cfg["hidden_channels"],
        beta=cfg.get("beta", 1.0),
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    return vae, cfg


def train(args):
    device = args.device

    # Initialize output directory
    log, output_dir = get_log_and_output_dir(args.output_base_dir, args.run_name)

    # Load pretrained VAE; architecture and latent shape come from the checkpoint's config
    vae, vae_cfg = load_vae(args.vae_path, device)
    log(vae_cfg, "Loaded VAE config from checkpoint.")
    if "latent_channels" not in vae_cfg or "latent_img_size" not in vae_cfg:
        raise ValueError(
            "VAE checkpoint config is missing 'latent_channels' / 'latent_img_size'. "
            "Re-save the VAE with the updated MNISTVAETrainer that probes the latent shape."
        )
    c = args.latent_channels if args.latent_channels is not None else vae_cfg["latent_channels"]
    latent_img_size = args.latent_img_size if args.latent_img_size is not None else vae_cfg["latent_img_size"]
    if c != vae_cfg["latent_channels"] or latent_img_size != vae_cfg["latent_img_size"]:
        log(f"[warn] Overriding VAE latent shape {vae_cfg['latent_channels']}x"
              f"{vae_cfg['latent_img_size']}x{vae_cfg['latent_img_size']} "
              f"with {c}x{latent_img_size}x{latent_img_size}; "
              f"this will likely break at decode time.")

    # Initialize latent probability path
    path = GaussianConditionalProbabilityPath(
        p_data=None,
        p_simple_shape=[c, latent_img_size, latent_img_size],
        alpha=LinearAlpha(),
        beta=LinearBeta()
    ).to(device)

    # Initialize model
    dit = DiffusionTransformerFlowModel(
        img_size=latent_img_size,
        patch_size=1,
        num_layers=args.num_layers,
        c=c,
        dim=args.dim,
        heads=args.heads,
        final_dim=args.final_dim,
        n_classes=args.num_classes,
    ).to(device)

    # Dataset
    mnist = MNISTSampler().to(device)

    # Initialize trainer
    trainer = LatentCFGTrainer(
        mnist=mnist,
        vae=vae,
        path=path,
        eta=args.eta,
        null_label=args.null_label
    )

    # Train
    losses, steps = trainer.train(
        model=dit,
        num_steps=args.num_steps,
        lr=args.lr,
        batch_size=args.batch_size,
        ckpt_every=args.ckpt_every,
        log=log,
        output_dir=output_dir,
        random_seed=args.random_seed
    )

    plt.plot(steps, losses)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Loss vs. Step")
    plt.savefig(os.path.join(output_dir, "loss_curve.png"))
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=0.5e-3)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--ckpt_every", type=int, default=100)
    parser.add_argument("--random_seed", type=int, default=2026)
    parser.add_argument("--output_base_dir", type=str, default="logs")
    parser.add_argument("--run_name", type=str, default="latent_dit")

    # VAE: architecture / latent shape are read from the checkpoint's config
    parser.add_argument("--vae_path", type=str, default="vae.pt",
                        help="Path to pretrained VAE checkpoint (must contain {'state_dict', 'config'}).")

    # Latent DiT 参数
    parser.add_argument("--latent_channels", type=int, default=None,
                        help="Override latent channel dim (default: from VAE checkpoint config).")
    parser.add_argument("--latent_img_size", type=int, default=None,
                        help="Override latent spatial size (default: from VAE checkpoint config).")
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--final_dim", type=int, default=8, help="Final output dimension of the model.")
    parser.add_argument("--num_classes", type=int, default=11, help="Number of classes for CFG.")

    # CFG 参数
    parser.add_argument("--eta", type=float, default=0.35, help="CFG dropout probability for null label.")
    parser.add_argument("--null_label", type=int, default=10, help="Null class index for CFG.")

    args = parser.parse_args()
    train(args)