import torch
from mdlm import MDLM
from utils import verify_tokenizer
from transformers import PreTrainedTokenizer

def generate(model: MDLM, tokenizer: PreTrainedTokenizer, prefill: str, length: int):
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

if __name__ == '__main__':
    
    from noise_schedule import Absorbing, Linear
    from sampler import Sampler
    from models import BaseModel, DiffusionTokenizer

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = DiffusionTokenizer("vocab.json", mask_token='[MASK]', model_max_length=1024)

    model = MDLM(BaseModel(8, tokenizer.vocab_size, 2, 2, 1024, tokenizer.pad_token_id),
                Absorbing(tokenizer.vocab_size, Linear(), tokenizer.pad_token_id),
                Sampler(5, device=device)).to(device)

    print(generate(model, tokenizer, 'Diff[MASK]si[MASK]n LL[MASK]s are[MASK]pretty [MASK]wesom[MASK]', 35))
