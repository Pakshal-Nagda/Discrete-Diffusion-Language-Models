import torch

class Sampler:
    def __init__(self, n_steps, eps=1e-6, seed=108, device=None):
        self.n_steps = n_steps
        self.eps = eps
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self._dummy = torch.empty(0, device=device)

    @property
    def device(self):
        return self._dummy.device

    def init(self, X):
        out = torch.rand(X.shape[:-1], generator=self.rng, device=self.device)
        out[out == 0] += self.eps
        out[out == 1] -= self.eps
        return out

    def steps(self, X, n_steps=None):
        n_steps = n_steps or self.n_steps
        t = torch.linspace(0, 1, n_steps, device=self.device)[:, None] + \
            torch.rand((n_steps,) + X.shape[:1], generator=self.rng, device=self.device) / n_steps
        t[-1] = 1
        return zip(reversed(t[:-1]), reversed(t[1:]))

    def sample(self, probs):
        return torch.multinomial(
            probs.flatten(0, -2),
            num_samples=1,
            generator=self.rng if self.rng.device == probs.device else torch.Generator(probs.device).set_state(self.rng.get_state())
        ).reshape(probs.shape[:-1])
