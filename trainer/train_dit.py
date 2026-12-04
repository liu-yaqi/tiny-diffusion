from typing import List, Optional
import os
import argparse

import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from distributions.mnist import MNISTSampler
from diffusion.path_gaussian import GaussianConditionalProbabilityPath, LinearAlpha, LinearBeta
from models.dit import DiffusionTransformerFlowModel
from trainer.base_cfg import CFGTrainer
from diffusion.simulator import CFGVectorFieldODE, EulerSimulator
from trainer.utils import get_log_and_output_dir


class MNISTCFGTrainer(CFGTrainer):
    '''
    CFG Trainer with MNIST-specific callback
    '''
    @torch.no_grad()
    def visualize_output(self,
                         model,
                         path,
                         samples_per_class: int = 10,
                         num_timesteps: int = 100,
                         guidance_scales: List[float] = [1.0, 3.0, 5.0],
                         save_path: Optional[str] = None,
                         use_tqdm: bool = True,
                         device: str = "cpu"
                         ):
        # Graph (handle single-element guidance_scales)
        fig, axes = plt.subplots(1, len(guidance_scales), figsize=(10 * len(guidance_scales), 10))
        axes = [axes] if len(guidance_scales) == 1 else axes

        for idx, w in enumerate(guidance_scales):
            # Setup ode and simulator
            ode = CFGVectorFieldODE(model, guidance_scale=w, null_label=self.null_label)
            simulator = EulerSimulator(ode)

            # Sample initial conditions
            y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int64).repeat_interleave(samples_per_class).to(device)
            num_samples = y.shape[0]
            x0 = path.p_simple.sample(num_samples).to(device)  # (num_samples, 1, 32, 32)

            # Simulate
            # ts = torch.linspace(0,0.999,num_timesteps).view(1, -1, 1, 1, 1).expand(num_samples, -1, 1, 1, 1).to(device)
            ts = torch.linspace(0, 0.999, num_timesteps).expand(num_samples, -1).to(device)
            x1 = simulator.simulate(x0, ts, y=y, use_tqdm=use_tqdm)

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
                              save_path=os.path.join(self.output_dir, f'step_{step:06d}_output.png'),
                              use_tqdm=False,
                              device=next(self.model.parameters()).device)


def train(args):
    device = args.device

    # Initialize output directory
    log, output_dir = get_log_and_output_dir(args.output_base_dir, args.run_name)

    # Initialize conditional path (pixel space)
    path = GaussianConditionalProbabilityPath(
        p_data=MNISTSampler(),
        p_simple_shape=[1, args.img_size, args.img_size],
        alpha=LinearAlpha(),
        beta=LinearBeta()
    ).to(device)

    # Initialize model
    dit = DiffusionTransformerFlowModel(
        img_size=args.img_size,
        patch_size=args.patch_size,
        num_layers=args.num_layers,
        c=1,
        dim=args.dim,
        heads=args.heads,
        final_dim=args.final_dim,
        n_classes=args.n_classes,
    ).to(device)

    # Initialize trainer
    trainer = MNISTCFGTrainer(
        path=path,
        eta=args.eta,
        null_label=args.null_label,
    )

    # Train! You should have reasonable results in ~15 A100 minutes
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
    parser.add_argument("--lr", type=float, default=0.4e-3)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--ckpt_every", type=int, default=100)
    parser.add_argument("--random_seed", type=int, default=2026)
    parser.add_argument("--output_base_dir", type=str, default="logs")
    parser.add_argument("--run_name", type=str, default="dit")

    # DiT 架构参数
    parser.add_argument("--img_size", type=int, default=32)
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=8)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--final_dim", type=int, default=8, help="Final output dimension of the model.")
    parser.add_argument("--n_classes", type=int, default=11, help="10 MNIST classes + 1 null label.")

    # CFG 参数
    parser.add_argument("--eta", type=float, default=0.35, help="CFG dropout probability for null label.")
    parser.add_argument("--null_label", type=int, default=10, help="Null class index for CFG.")

    args = parser.parse_args()
    train(args)