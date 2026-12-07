import torch

class Sampler:
    def __init__(self, n_steps, eps=1e-3, seed=108, device=None):
        self.n_steps = n_steps
        self.eps = eps
        self.rng_cpu = torch.Generator(device='cpu').manual_seed(seed)
        self.rng = torch.Generator(device=device).manual_seed(seed)

    def init(self, X):
        n = len(X)
        t = self.eps + (1 - self.eps) * (torch.arange(0, n) + torch.rand((n,), generator=self.rng_cpu)) / n
        return t.to(X.device)

    def steps(self, X, n_steps=None):
        n_steps = n_steps or self.n_steps
        t = torch.arange(n_steps, 0, -1) / n_steps
        t = t[:, None].to(X.device)
        return zip(t[1:], t[:-1])

    def sample(self, probs):
        return torch.multinomial(
            probs.flatten(0, -2).to(self.rng.device),
            num_samples=1,
            generator=self.rng
        ).reshape(probs.shape[:-1]).to(probs.device)
