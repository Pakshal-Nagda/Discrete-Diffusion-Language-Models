import torch
from mdlm import MDLM
from utils import verify_tokenizer

def generate(model: MDLM, tokenizer, prefill: str, length: int):
    verify_tokenizer(tokenizer)
    mask_idx = tokenizer.encode(tokenizer.mask_token)
    X = tokenizer(prefill).input_ids
    if len(X) >= length:
        raise ValueError('No space for new tokens!')
    X += mask_idx * (length - len(X))
    X = torch.tensor([X], dtype=torch.long)
    generation = model.generate(X)
    return tokenizer.decode(generation)

if __name__ == '__main__':
    
    from noise_schedule import Absorbing, Linear
    from sampler import Sampler
    from transformers import AutoTokenizer
    from models import BaseModel

    tokenizer = AutoTokenizer.from_pretrained('gpt2', pad_token='<|endoftext|>', mask_token='[MASK]')

    model = MDLM(BaseModel(8, len(tokenizer.vocab), 2, 2, 1024, tokenizer.convert_tokens_to_ids(tokenizer.pad_token)),
                Absorbing(len(tokenizer.vocab), Linear()),
                Sampler(5))

    print(generate(model, tokenizer, 'This is about', 10))
