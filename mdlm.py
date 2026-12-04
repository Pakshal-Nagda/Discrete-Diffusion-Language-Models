import torch
from torch import nn
import torch.nn.functional as F

class MDLM(nn.Module):
    def __init__(self, base_model, noise, sampler):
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
        super()._apply(fn)
        fn(self.sampler._dummy)
        fn(self.noise._dummy)
        return self

    @property
    def device(self):
        return next(self.parameters()).device
