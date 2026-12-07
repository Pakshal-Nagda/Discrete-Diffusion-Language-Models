import torch
from torch import nn
import torch.nn.functional as F
from models import BaseModel
from noise_schedule import Schedule
from sampler import Sampler

class DLM(nn.Module):
    '''
    The backbone class to construct any diffusion language model. It has three main components:
    - `base_model`: the neural network that predicts the denoised sequence given a noisy sequence at any timestep.
    - `noise`: the noising mechanism that converts a clean sequence to a noisy one required for forward and reverse processes.
    - `sampler`: the sampling strategy to generate timesteps and intermediate sequences.
    
    Its forward pass logic is slightly unconventional:
    - If `t` is not None (typically during inference), it is assumed that `X` is a corrupted input at timestep `t`
    and the model denoises the input.
    - If `t` is None (typically during training), it is assumed that `X` is a clean input.
    The model samples a random `t` using its `sampler`, runs the forward process on `X` to get the corrupted input
    at time `t` which is denoised by the model.
    
    In both cases, the output is a tuple containing `t` (unchanged if it was passed as a parameter) and
    the logits of the denoised sample.

    Example:

    >>> # model is an instance of DLM; batch size b = 2, sequence length n = 3, vocab size V = 4
    >>> X = torch.rand((2, 3))
    >>> # Training
    >>> t, logits = model(X)
    >>> t.shape
    torch.Size([2])
    >>> logits.shape
    torch.Size([2, 3, 4])
    >>> # Inference
    >>> t_old = torch.rand((2,))
    >>> t_new, logits = model(X, t_old)
    >>> logits.shape
    torch.Size([2, 3, 4])
    >>> torch.allclose(t_new, t_old)
    True
    '''
    def __init__(self, base_model: BaseModel, noise: Schedule, sampler: Sampler):
        super().__init__()
        self.model = base_model
        self.noise = noise
        self.sampler = sampler

    def forward(self, X, t=None):
        X = self._preprocess(X)                                         # Shape: [b, n]
        if t is None:
            t = self.sampler.init(X)                                    # Shape: [b]
            Xt = self.noise.forward(X, t)                               # Shape: [b, n, Vt]
            X = self.sampler.sample(Xt)                                 # Shape: [b, n]
        return t, self.model(X)                                         # Shape: [b, n, V0]

    @torch.no_grad()
    def generate(self, X, n_steps=None):
        '''Generates a batch of sequence from a prefill `X` iteratively through `n_steps` steps'''
        self.eval()
        X = self._preprocess(X)                                         # Shape: [b, n]
        Xt = F.one_hot(X, self.model.vocab_size).float()                # Shape: [b, n, Vt]
        for s, t in self.sampler.steps(Xt, n_steps):
            Xt = self.sampler.sample(Xt)                                # Shape: [b, n]
            X0 = self.model(Xt)                                         # Shape: [b, n, V0]
            Xt = self.noise.infer(X0.softmax(dim=-1), Xt, s, t)         # Shape: [b, n, Vs]
        probs = self.model(self.sampler.sample(Xt)).softmax(dim=-1)     # Shape: [b, n, V0]
        return self.sampler.sample(probs)                               # Shape: [b, n]

    def _preprocess(self, X):
        if not isinstance(X, torch.Tensor):
            raise ValueError('The input should be a tensor of indices')
        if len(X.shape) == 1:
            X = X.unsqueeze(0)                                          # Shape: [b, n]
        return X

    def _apply(self, fn):
        '''A trick to ensure that the noise scheduler remains on the same device as the model'''
        super()._apply(fn)
        self.noise._dummy = fn(self.noise._dummy)
        return self

    @property
    def device(self):
        return next(self.parameters()).device
