import torch

class Sampler:
    '''
    Deals with all the randomness in the DLM other than that associated with
    model weights initialization and dataset preparation
    '''
    def __init__(self, n_steps: int, eps: float=1e-3, seed=108, device=None):
        self.n_steps = n_steps
        self.eps = eps
        self.rng_cpu = torch.Generator(device='cpu').manual_seed(seed)
        self.rng = torch.Generator(device=device).manual_seed(seed)
        # torch.rand works only on CPU RNG hence two different RNGs have been initialized

    def init(self, X):
        '''Initialize timesteps `t` for a batch of input sequences `X`'''
        n = len(X)
        return self.eps + (1 - self.eps) * torch.rand((n,), generator=self.rng_cpu)

    def steps(self, X, n_steps=None):
        '''Generates `n_steps` timesteps to iteratively denoised and
        returns an iterator over source timestep `s` and target timestep `t` (where s < t)'''
        n_steps = n_steps or self.n_steps
        t = torch.arange(n_steps, 0, -1) / n_steps
        t = t[:, None].to(X.device)
        return zip(t[1:], t[:-1])

    def sample(self, probs):
        '''Samples from a probability distribution'''
        return torch.multinomial(
            probs.flatten(0, -2).to(self.rng.device),
            num_samples=1,
            generator=self.rng
        ).reshape(probs.shape[:-1]).to(probs.device)

class Stratified:
    '''
    Samples each timestep t_i uniformly from the interval [i/b, (i + 1)/b]
    Proposed by Kingma et al and used in MDLM
    '''
    def init(self, X):
        n = len(X)
        t = self.eps + (1 - self.eps) * (torch.arange(0, n) + torch.rand((n,), generator=self.rng_cpu)) / n
        return t.to(X.device)
