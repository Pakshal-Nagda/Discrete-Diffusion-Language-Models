import torch
import torch.nn.functional as F
from utils import batch_index

class Alpha:
    '''Base class for alphas used in noise schedules'''
    def __call__(self, t):
        pass

    def rate(self, t):
        pass

class Linear(Alpha):
    def __init__(self, M=10):
        self.M = M

    def __call__(self, t):
        return torch.exp(-self.M * t)

    def rate(self, t):
        return -self.M * torch.exp(-self.M * t)

class Loglinear(Alpha):
    def __call__(self, t):
        return 1 - t

    def rate(self, t):
        return -1

class Cosine(Alpha):
    def __call__(self, t):
        return torch.cos(torch.pi / 2 * t)

    def rate(self, t):
        return -torch.pi / 2 * torch.sin(torch.pi / 2 * t)

class CosineSq(Alpha):
    def __call__(self, t):
        return torch.cos(torch.pi / 2 * t) ** 2

    def rate(self, t):
        return -torch.pi / 2 * torch.sin(torch.pi * t)

class Schedule:
    '''Base class for noise schedule that defines how sequences get corrupted'''
    def __init__(self, vocab_size: int, alpha: Alpha, pad_idx: int, device=None):
        self.V = vocab_size
        self.alpha = alpha
        self.pad_idx = pad_idx
        self._dummy = torch.empty(0, device=device)
        # self._dummy is a trick to determine the device of the model
        # Whenever the model is moved to a device using model.to(device),
        # the device of noise_schedule is also updated accordingly.

    @property
    def device(self):
        return self._dummy.device

    def pi(self, shape):
        '''Stationary distribution of the noise schedule'''
        pass

    def prod(self, s, t=None):
        '''Effective transition matrix from source timestep `s` to target timestep `t`
        (or 0 to `s` if `t` is None)'''
        pass

    def forward(self, X, t):
        '''Run forward process starting with clean indices `X` and target timestep `t`'''
        corrupted = batch_index(self.prod(t), X)
        corrupted[..., self.pad_idx] = 0
        corrupted[X == self.pad_idx, self.pad_idx] = 1
        corrupted /= corrupted.sum(dim=-1, keepdim=True)
        return corrupted

    def infer(self, X0, Xt, s, t):
        '''
        Infer the probability distribution over a batch of sequences at timestep `s` given
        - `X0`: probability distribution predicted by model at timestep 0
        - `Xt`: sequence indices at timestep `t`
        - `s`: target timestep
        - `t`: source timestep
        
        using Bayes' rule on Markov chain.
        '''
        # WARNING: Very inefficient implementation with memory requirements O(BNV^2)
        # Redefine for all inherited classes by simplifying mathematically
        Qst = self.prod(s, t)                               # Shape: [b, Vs, Vt]
        Qs = self.prod(s)                                   # Shape: [b, V0, Vs]
        Qt = self.prod(t)                                   # Shape: [b, V0, Vt]
        term_1 = batch_index(Qst.mT, Xt)                    # Shape: [b, n, Vs]
        term_2 = Qs.mT                                      # Shape: [b, Vs, V0]
        deno = batch_index(Qt.mT, Xt)                       # Shape: [b, n, V0]
        num = term_1.unsqueeze(-1) * term_2.unsqueeze(-3)   # Shape: [b, n, Vs, V0]
        Xs = torch.einsum('bnv,bnsv->bns', X0, (num / deno.unsqueeze(-2)))
        Xs /= Xs.sum(dim=-1, keepdim=True)                  # Shape: [b, n, Vs]
        return Xs

class Uniform(Schedule):
    def pi(self, shape):
        return torch.ones(shape + (self.V,), device=self.device) / self.V

    def prod(self, s, t=None):
        if t is None:
            s, t = torch.zeros_like(s), s
        alpha = (self.alpha(t) / self.alpha(s))[:, None, None]
        return alpha * torch.eye(self.V, device=self.device) + (1 - alpha) * self.pi((self.V,))

class Absorbing(Schedule):
    def pi(self, shape):
        pi_vec = torch.zeros(shape + (self.V,), device=self.device)
        pi_vec[..., -1] = 1
        return pi_vec

    def prod(self, s, t=None):
        if t is None:
            s, t = torch.zeros_like(s), s
        alpha = (self.alpha(t) / self.alpha(s))[:, None, None]
        return alpha * torch.eye(self.V, device=self.device) + (1 - alpha) * self.pi((self.V,))

    def forward(self, X, t):
        alpha = self.alpha(t)[:, None, None]
        corrupted = alpha * F.one_hot(X, self.V) + (1 - alpha) * self.pi(X.shape)
        corrupted[X == self.pad_idx] = 0
        corrupted[X == self.pad_idx, self.pad_idx] = 1
        return corrupted

    def infer(self, X0, Xt, s, t):
        mask = (Xt != self.V - 1)
        alpha_s, alpha_t = self.alpha(s)[:, None, None], self.alpha(t)[:, None, None]
        Xs = ((1 - alpha_s) * self.pi(Xt.shape) + (alpha_s - alpha_t) * X0) / (1 - alpha_t)
        Xs[mask] = 0
        Xs[mask, Xt[mask]] = 1
        return Xs
