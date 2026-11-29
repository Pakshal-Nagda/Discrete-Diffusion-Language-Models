import torch
from torch import nn
import torch.nn.functional as F

class BaseModel(nn.Module):
    def __init__(self, d_model, vocab_size, n_layers, n_head, max_length, pad_idx):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.pad_idx = pad_idx
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embed = nn.Embedding(max_length, d_model)
        self.unembed = nn.Linear(d_model, vocab_size - 1)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, batch_first=True),
            n_layers
        )

    def forward(self, X):
        X_embed = self.embed(X) + self.positional(X)
        X_enc = self.encoder(X_embed)
        logits = F.pad(self.unembed(X_enc), (0, 1), "constant", -torch.inf)
        unmask = torch.where(X != self.vocab_size - 1)
        logits[unmask] = -torch.inf
        logits[*unmask, X[unmask]] = 0
        return logits

    def positional(self, X):
        idx = (X != self.pad_idx).cumsum(dim=1)
        return self.pos_embed(idx)
