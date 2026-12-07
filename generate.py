import os
import torch
from transformers import PreTrainedTokenizer
import hydra
from hydra.utils import instantiate, to_absolute_path, UNSAFE_DISABLE_EXECUTION_CHECKS
from omegaconf import DictConfig
from diffusion import DLM
from models import DiffusionTokenizer
from utils import verify_tokenizer

def generate(model: DLM, tokenizer: PreTrainedTokenizer, prefill: str, length: int):
    verify_tokenizer(tokenizer)
    if model.model.max_length < length:
        raise ValueError('Input longer than context length')
    mask_idx = tokenizer.mask_token_id
    X = tokenizer(prefill, add_special_tokens=False, truncation=True).input_ids
    if len(X) > length:
        raise ValueError('No space for new tokens!')
    X += [mask_idx] * (length - len(X))
    X = torch.tensor([X], dtype=torch.long, device=model.device)
    generation = model.generate(X)
    return tokenizer.decode(generation)

@hydra.main('.', 'hyperparams', execution_whitelist=UNSAFE_DISABLE_EXECUTION_CHECKS)
def main(cfg: DictConfig):
    device = cfg.device if cfg.device != 'auto' else 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = DiffusionTokenizer(to_absolute_path(cfg.data.vocab), model_max_length=cfg.model.max_length)
    tokenizer.add_mask_token()
    model = DLM(
        instantiate(cfg.model, vocab_size=tokenizer.vocab_size, pad_idx=tokenizer.pad_token_id, seed=cfg.seed),
        instantiate(cfg.noise, V=tokenizer.vocab_size, pad_idx=tokenizer.pad_token_id, device=device),
        instantiate(cfg.sampler, seed=cfg.seed, device=device)
    )
    weightfile = cfg.weightfile or max(os.listdir(to_absolute_path(cfg.weights)), key=lambda x: int(x[6:-3]))
    model.load_state_dict(torch.load(os.path.join(cfg.weights, weightfile), map_location=device))
    print(generate(model, tokenizer, cfg.prefill, cfg.length))

if __name__== '__main__':
    main()
