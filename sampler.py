import torch

class Sampler:
    def __init__(self, n_steps, eps=1e-6, seed=108, device=None):
        self.n_steps = n_steps
        self.eps = eps
        self.rng_cpu = torch.Generator(device='cpu').manual_seed(seed)
        self.rng = torch.Generator(device=device).manual_seed(seed)

    def init(self, X):
        out = torch.rand(X.shape[:-1], generator=self.rng_cpu).to(X.device)
        out[out == 0] += self.eps
        out[out == 1] -= self.eps
        return out

    def steps(self, X, n_steps=None):
        n_steps = n_steps or self.n_steps
        t = (torch.linspace(0, 1, n_steps)[:, None] + 
             torch.rand((n_steps,) + X.shape[:1], generator=self.rng_cpu) / n_steps).to(X.device)
        t[-1] = 1
        return zip(reversed(t[:-1]), reversed(t[1:]))

    def sample(self, probs):
        return torch.multinomial(
            probs.flatten(0, -2).to(self.rng.device),
            num_samples=1,
            generator=self.rng
        ).reshape(probs.shape[:-1]).to(probs.device)
