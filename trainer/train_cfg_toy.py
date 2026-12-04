#######################################################################
# Train MLP-based Conditional Vector Field to target Gaussian mixture #
# p_data: GMM; train from Gaussian to GMM
# ConditionalVectorField: MLP
# CFG
#######################################################################

from typing import List, Type

import math
import torch
from torch import nn
import matplotlib.pyplot as plt

from distributions import GMM
from diffusion.path_gaussian import GaussianConditionalProbabilityPath, LinearAlpha, LinearBeta
from models import ConditionalVectorField
from trainer.base_cfg import CFGTrainer
from diffusion.simulator import CFGVectorFieldODE, EulerSimulator

# models
class MLP(nn.Module):
  def __init__(self, dims: List[int], activation: Type[torch.nn.Module] = torch.nn.SiLU, final_init: bool = False):
    super().__init__()
    mlp = []
    for idx in range(len(dims) - 1):
        mlp.append(torch.nn.Linear(dims[idx], dims[idx + 1]))
        if idx < len(dims) - 2:
            mlp.append(activation())
    self.net = torch.nn.Sequential(*mlp)

    if final_init:
      nn.init.zeros_(self.net[-1].weight)
      nn.init.zeros_(self.net[-1].bias)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Args:
    - x: b n d
    Returns:
    - x: b n d
    """
    return self.net(x)


class MLPConditionalVectorField(ConditionalVectorField):
  def __init__(
      self,
      dim: int,
      hidden_dim: int,
      class_dim: int,
      num_classes: int
    ):
    super().__init__()
    self.mlp = MLP([dim + class_dim + 1, hidden_dim, hidden_dim, dim])
    self.class_embedding = nn.Embedding(num_classes + 1, class_dim)

  def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor):
      """
      Args:
      - x: b d
      - t: b
      - y: b
      Returns:
      - u_t^theta(x|y): (b, c, h, w)
      """
      emb_y = self.class_embedding(y) # b, class_dim
      return self.mlp(torch.cat([x, emb_y, t.unsqueeze(1)], axis=1))


def test(guidance_strength, gmm, path, vector_field, device):

    fig, axes = plt.subplots(1, 3, figsize=(6 * 3, 6))

    # Panel 1: Target
    ax = axes[0]
    x_data, _ = gmm.sample(250)
    x_data = x_data.detach().cpu().numpy()
    ax.scatter(x_data[:, 0], x_data[:, 1], s=5, marker="*")
    ax.set_title("Target")

    # Panel 2: Conditioned on each mode
    ax = axes[1]
    cfg_vector_field = CFGVectorFieldODE(vector_field, guidance_scale=guidance_strength, null_label=3)
    simulator = EulerSimulator(cfg_vector_field)

    batch_size = 250
    labels = torch.arange(3).repeat_interleave(batch_size).to(device)
    x_init = path.p_simple.sample(3 * batch_size) # b 2, 注意GaussianConditionalProbabilityPath中使用的randn而不是p_simple(虽然一样)
    ts = torch.linspace(0, 1, 100).expand(3 * batch_size, -1).to(device) # b nt
    xs = simulator.simulate(x_init, ts, y=labels) # b 2
    for idx in range(3):
        xs_idx = xs[idx * batch_size: (idx + 1) * batch_size].detach().cpu().numpy()
        ax.scatter(xs_idx[:, 0], xs_idx[:, 1], s=5, label=f"Mode {idx}", marker="*")
    ax.legend()
    ax.set_title(f"CFG w/ Guidance Strength {guidance_strength:.2f}")

    # Panel 3: Unconditioned
    ax = axes[2]
    batch_size = 750
    labels = torch.ones(batch_size).long().to(device) * 3
    x_init = path.p_simple.sample(batch_size) # b 2
    ts = torch.linspace(0, 1, 100).expand(batch_size, -1).to(device) # b nt
    xs = simulator.simulate(x_init, ts, y=labels).detach().cpu().numpy() # b 2
    ax.scatter(xs[:, 0], xs[:, 1], s=5, label=f"Mode {idx}", marker="*")
    ax.set_title(f"Unguided Samples")


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eta_thd = 0.25
    guidance_strength = 1.0

    # Initialize GMM
    angles = [0, 2 * math.pi / 3, 4 * math.pi / 3]
    means = 2 * torch.tensor([[math.cos(a), math.sin(a)] for a in angles])
    covs = torch.tensor([0.2, 0.2, 0.2])
    weights = torch.tensor([1/3, 1/3, 1/3])
    gmm = GMM(means, covs, weights).to(device)

    # Initialize probability path
    path = GaussianConditionalProbabilityPath(
        p_data = gmm,
        p_simple_shape = [2],
        alpha = LinearAlpha(),
        beta = LinearBeta()
    ).to(device)
    vector_field = MLPConditionalVectorField(
        dim = 2,
        hidden_dim = 256,
        class_dim = 2,
        num_classes = 3
    ).to(device)

    # Train vector field
    trainer = CFGTrainer(
        path=path,
        eta=eta_thd,
        null_label=3,
    )
    losses, steps = trainer.train(model=vector_field, num_steps=3000, lr=1e-3, batch_size=250)
    plt.plot(steps, losses)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.show()

    test(guidance_strength, gmm, path, vector_field, device)


if __name__=="main":
   train()

