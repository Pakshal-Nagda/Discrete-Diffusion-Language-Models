import os
import json
import torch
from torch import nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizer

class BaseModel(nn.Module):
    '''Base class of a simple transformer encoder with bidirectional attention'''
    def __init__(self, d_model, vocab_size, n_layers, n_head, max_length, pad_idx, seed=108):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.pad_idx = pad_idx
        torch.random.manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embed = nn.Embedding(max_length, d_model)
        self.unembed = nn.Linear(d_model, vocab_size)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, batch_first=True),
            n_layers
        )

    def forward(self, X):
        X_embed = self.embed(X) + self.positional(X)
        X_enc = self.encoder(X_embed, src_key_padding_mask=(X == self.pad_idx))
        logits = self.unembed(X_enc)
        logits[..., self.pad_idx] = -torch.inf
        logits[X == self.pad_idx] = -torch.inf
        logits[X == self.pad_idx, self.pad_idx] = 0
        return logits

    def positional(self, X):
        idx = ((X != self.pad_idx).cumsum(dim=1) - 1).clamp(0)
        if idx.max() >= self.max_length:
            raise ValueError('Input longer than context window size')
        return self.pos_embed(idx)

class SUBS(BaseModel):
    '''
    SUBS Parameterization (Sahoo et al.) improves the performance of masked diffusion models
    by simplifying the MDLM objective:
    - Zero masking probabilities: Mask tokens are never predicted
    - Carry over unmasking: Unmasked tokens are never rewritten
    '''
    def __init__(self, d_model, vocab_size, n_layers, n_head, max_length, pad_idx, seed=108):
        super().__init__(d_model, vocab_size, n_layers, n_head, max_length, pad_idx, seed)
        self.unembed = nn.Linear(d_model, vocab_size - 1)

    def forward(self, X):
        X_embed = self.embed(X) + self.positional(X)
        X_enc = self.encoder(X_embed, src_key_padding_mask=(X == self.pad_idx))
        logits = self.unembed(X_enc)
        logits[..., self.pad_idx] = -torch.inf

        # Zero masking probabilities
        logits = F.pad(logits, (0, 1), "constant", -torch.inf)

        # Carry over unmasking
        unmask = torch.where(X != self.vocab_size - 1)
        logits[unmask] = -torch.inf
        logits[*unmask, X[unmask]] = 0

        return logits

class DiffusionTokenizer(PreTrainedTokenizer):
    '''A minimal implementation of a custom pretrained tokenizer that supports'''
    def __init__(self, vocab_file, pad_token="[PAD]", **kwargs):
        self.vocab_files_names = {"vocab_file": vocab_file}
        with open(vocab_file, "r", encoding="utf-8") as f:
            self.vocab = dict(json.load(f))
        self.ids_to_tokens = {v: k for k, v in self.vocab.items()}
        super().__init__(pad_token=pad_token, **kwargs)

    @property
    def vocab_size(self):
        return len(self.vocab) + len(self.added_tokens_encoder)

    def get_vocab(self):
        return self.vocab | self.added_tokens_encoder

    def _tokenize(self, text):
        # NOTE: This is currently valid only for character-based vocabularies.
        out = []
        i = 0
        while i < len(text):
            if self.pad_token and text.startswith(self.pad_token, i):
                out.append(self.pad_token)
                i += len(self.pad_token)
            elif self.mask_token and text.startswith(self.mask_token, i):
                out.append(self.mask_token)
                i += len(self.mask_token)
            elif text[i] in self.vocab:
                out.append(text[i])
                i += 1
            else:
                raise ValueError(f'Invalid character: {text[i]} at position {i}')
        return out

    def _convert_token_to_id(self, token):
        return self.vocab.get(token)

    def _convert_id_to_token(self, index):
        return self.ids_to_tokens.get(index)

    def convert_tokens_to_string(self, tokens):
        return ''.join(tokens)

    def decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=True):
        def _decode (token_ids, skip_special_tokens, clean_up_tokenization_spaces):
            tokens = self.convert_ids_to_tokens(token_ids, skip_special_tokens=skip_special_tokens)
            text = self.convert_tokens_to_string(tokens)
            return self.clean_up_tokenization(text) if clean_up_tokenization_spaces else text

        if ((isinstance(token_ids, torch.Tensor) and len(token_ids.shape) == 2) or
            (isinstance(token_ids, list) and token_ids and isinstance(token_ids[0], list))):
            return [_decode(seq, skip_special_tokens, clean_up_tokenization_spaces) for seq in token_ids]
        else:
            return _decode(token_ids, skip_special_tokens, clean_up_tokenization_spaces)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        vocab_file = os.path.join(save_directory, (f"{filename_prefix}-" if filename_prefix else "") + "vocab.json")
        with open(vocab_file, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False)
        return (vocab_file,)

    def add_mask_token(self, mask_token='[MASK]'):
        '''Adds a mask token to the vocabulary of the tokenizer'''
        self.add_special_tokens(self.special_tokens_map | {"mask_token": mask_token})
