import torch

from trainer.base import Trainer
from diffusion.path_gaussian import GaussianConditionalProbabilityPath


class CFGTrainer(Trainer):
    def __init__(self, path: GaussianConditionalProbabilityPath, eta: float, null_label: int, eps: float = 0.001, **kwargs):
        assert eta > 0 and eta < 1
        super().__init__(**kwargs)
        self.eta = eta
        self.eps = eps
        self.path = path
        self.null_label = null_label

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        # Step 1: Sample z,y from p_data
        z, y = self.path.p_data.sample(batch_size)

        # Step 2: Set each label to 10 (i.e., null) with probability eta
        mask = torch.rand(batch_size).to(y.device) < self.eta
        y_input = torch.where(mask, torch.full_like(y, self.null_label), y)

        # Step 3: Sample t and x
        t = torch.rand(batch_size).to(y.device) # b,1
        x = self.path.sample_conditional_path(z, t)

        # Step 4: Regress and output loss
        target_u = self.path.conditional_vector_field(x, z, t)
        pred_u = self.model(x, t, y_input)
        loss = ((pred_u - target_u)**2).mean()
        return loss

