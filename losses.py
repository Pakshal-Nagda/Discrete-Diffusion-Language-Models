from torch import nn
import torch.nn.functional as F

class DiffusionLoss(nn.Module):
    '''Base class for losses used in diffusion'''
    def __init__(self, dlm):
        super().__init__()
        self.dlm = dlm

    def forward(self, y_pred, y, t=None):
        pass

class MDLMLoss(DiffusionLoss):
    '''Simplified NELBO loss under SUBS parameterization (Sahoo et al.)'''
    def forward(self, y_pred, y, t=None):
        if t is None:
            raise ValueError('t is required for the computation of MDLMLoss')
        alpha = self.dlm.noise.alpha(t)
        rate = self.dlm.noise.alpha.rate(t)
        ce = F.cross_entropy(
            y_pred.flatten(0, -2),
            y.flatten(),
            reduction='none',
            ignore_index=self.dlm.model.pad_idx
        ).reshape_as(y)
        return -(rate / (1 - alpha)) @ ce.sum(dim=-1) / len(y)
