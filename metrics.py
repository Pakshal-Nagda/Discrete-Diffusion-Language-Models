import torch
import torch.nn.functional as F
from diffusion import DLM
from torch.utils.data import DataLoader

@torch.no_grad()
def ppl_single_pass(model: DLM, dataloader: DataLoader):
    '''Estimates the upper bound on perplexity of `model` on `dataloader` using a single denoising step'''
    logppl = 0
    model.eval()
    for t, corrupted, clean in dataloader:
        _, pred = model(corrupted, t)
        alpha = model.noise.alpha(t)
        rate = model.noise.alpha.rate(t)
        ce = F.cross_entropy(pred.flatten(0, -2), clean.flatten(), reduction='none', ignore_index=model.model.pad_idx).reshape_as(clean)
        length = (clean != model.model.pad_idx).sum(dim=-1)
        logppl += (1 / length) @ (-(rate / (1 - alpha)) * ce.sum(dim=-1)) / len(clean)
    return torch.exp(logppl / len(dataloader))

@torch.no_grad()
def mdlm_loss_and_ppl(model: DLM, dataloader: DataLoader):
    '''Computes MDLM loss and upper bound on perplexity of `model` on `dataloader`'''
    loss = 0
    logppl = 0
    model.eval()
    for t, corrupted, clean in dataloader:
        _, pred = model(corrupted, t)
        alpha = model.noise.alpha(t)
        rate = model.noise.alpha.rate(t)
        ce = F.cross_entropy(pred.flatten(0, -2), clean.flatten(), reduction='none', ignore_index=model.model.pad_idx).reshape_as(clean)
        loss += -(rate / (1 - alpha)) @ ce.sum(dim=-1) / len(clean)
        length = (clean != model.model.pad_idx).sum(dim=-1)
        logppl += (1 / length) @ (-(rate / (1 - alpha)) * ce.sum(dim=-1)) / len(clean)
    return {"Val Loss": loss / len(dataloader), "Val Perplexity": torch.exp(logppl / len(dataloader))}
