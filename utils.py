import torch
import re
from anyascii import anyascii
from textwrap import wrap

def verify_tokenizer(tokenizer):
    '''Check if the mask token is at the end of the vocabulary'''
    mask_idx = tokenizer.encode(tokenizer.mask_token)[0]
    if mask_idx != tokenizer.vocab_size - 1:
        raise ValueError('Mask should be the last token of the vocabulary')

def batch_index(Q, X):
    '''
    If Q is a tensor of shape [b, V0, V1] and X is an index tensor of shape [b, n],
    return an output tensor of shape [b, n, V1] indexed according to batch dimension
    '''
    return torch.gather(
        Q,
        dim=-2,
        index=X.unsqueeze(-1).expand(-1, -1, Q.shape[-1])
    )

def clean(dataset, max_length):
    '''Applies basic cleaning and preprocessing to a given Dataset'''
    def clean_batch(batch):
        cleaned = []
        for text in batch["text"]:
            text = text.strip()
            text = anyascii(text)
            text = re.sub(r'[^\x00-\x7F]', '', text)
            text = re.sub(r'\s+', ' ', text)
            text = re.sub(r'\s(?=[.?,!;:)\]\}])', '', text)
            text = re.sub(r'(?<=[\(\[\{])\s', '', text)
            text = re.sub(r'\s@(.)@\s', r'\1', text)
            text = re.sub(r'\s(?=\'([stmd]|[vr]e|ll)\s)', '', text)
            text = re.sub(r'(?<=s)\s\'', '\'', text)
            text = re.sub(r'\s\'\s(\S*\s?\S*)\s\'\s', r" '\1' ", text)
            if text.count('"') % 2 == 0:
                text = re.sub(r'"\s(.*?)\s"', r'"\1"', text)
            if not text:
                continue
            if re.fullmatch(r'\s*(=\s?)+.*(=\s?)+', text):
                continue
            cleaned.append(text)
        cleaned = wrap('\n'.join(cleaned), max_length, replace_whitespace=False)
        return {"text": cleaned}
    return dataset.map(clean_batch, batched=True, num_proc=4).filter(lambda x: len(x["text"]) > 100)
