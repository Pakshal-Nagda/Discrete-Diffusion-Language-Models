import torch
import torch.nn.functional as F

@torch.no_grad()
def ppl_single_pass(model, dataloader):
    logppl = 0
    for t, corrupted, clean in dataloader:
        _, pred = model(corrupted, t)
        alpha = model.noise.alpha(t)
        rate = model.noise.alpha.rate(t)
        ce = F.cross_entropy(pred.flatten(0, -2), clean.flatten(), reduction='none').reshape_as(clean)
        length = (clean != model.model.pad_idx).sum(dim=-1)
        logppl += (1 / length) @ (-(rate / (1 - alpha)) * ce.sum(dim=-1)) / len(clean)
    return torch.exp(logppl / len(dataloader))
