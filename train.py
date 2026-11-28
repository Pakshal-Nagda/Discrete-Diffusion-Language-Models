import torch
from torch import optim
from torch.utils.data import Dataset, DataLoader
from mdlm import MDLM
from losses import DiffusionLoss
from utils import verify_tokenizer

class DLMDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        return self.data[key]

def collate_fn(tokenizer):
    return lambda batch: tokenizer(batch, padding=True, return_tensors='pt')['input_ids']

def train_one_epoch(model: MDLM, dataloader: DataLoader, loss_fn: DiffusionLoss, optimizer: optim.Optimizer):
    total_loss = 0
    model.train()
    for batch in dataloader:
        t, pred = model(batch)
        loss = loss_fn(pred, batch, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

@torch.no_grad()
def validate(model: MDLM, dataloader: DataLoader, loss_fn: DiffusionLoss):
    total_loss = 0
    model.eval()
    for t, corrupted, clean in dataloader:
        pred = model(corrupted)
        loss = loss_fn(pred, clean, t)
        total_loss += loss.item()
    return total_loss / len(dataloader)

def train(
    model: MDLM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: DiffusionLoss,
    optimizer: optim.Optimizer,
    epochs: int
):
    # Redefine val loader
    val_batches = []
    for batch in val_loader:
        t = model.sampler.init(batch)
        probs = model.noise.forward(batch, t)
        corrupted = model.sampler.sample(probs)
        val_batches.append((t, corrupted, batch))
    val_loader = DataLoader(val_batches, batch_size=None, shuffle=False)
    del val_batches

    # Run epochs
    train_history = []
    val_history = []
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_loss = validate(model, val_loader, loss_fn)
        train_history.append(train_loss)
        val_history.append(val_loss)
        print(f'Epoch: {epoch} | Train loss: {train_loss:.3f} | Val loss: {val_loss:.3f}')
    return train_history, val_history

def generate(model: MDLM, tokenizer, prefill: str, length: int):
    verify_tokenizer(tokenizer)
    mask_idx = tokenizer.encode(tokenizer.mask_token)
    X = tokenizer.encode(prefill)
    if len(X) >= length:
        raise ValueError('No space for new tokens!')
    X += mask_idx * (length - len(X))
    X = torch.tensor([X], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        logits = model(X)
    prob = torch.softmax(logits, dim=-1)
    generation = prob.argmax(dim=-1)
    return tokenizer.decode(generation)

if __name__ == '__main__':
    
    from noise_schedule import Absorbing, Loglinear
    from sampler import Sampler
    from models import BaseModel
    from losses import MDLMLoss
    from transformers import AutoTokenizer
    from datasets import load_dataset

    tokenizer = AutoTokenizer.from_pretrained('gpt2', pad_token='<|endoftext|>')

    #dataset = load_dataset("Salesforce/wikitext", "wikitext-2-v1")
    dataset = {"train": {"text": ["hello how are you", "hi I am just fine", "what about you", "I am also very fine", "How do you do", "I am happy this is working"]},
               "validation": {"text": ["Diffusion LLMs are pretty awesome", "Hope this code works", "I need more examples", "More more more more"]}}
    train_data = DLMDataset(dataset["train"]["text"])
    val_data = DLMDataset(dataset["validation"]["text"])

    batch_size = 2
    train_loader = DataLoader(train_data, batch_size, collate_fn=collate_fn(tokenizer), drop_last=True,
                              shuffle=True, generator=torch.Generator().manual_seed(42))
    val_loader = DataLoader(val_data, batch_size, collate_fn=collate_fn(tokenizer), drop_last=True, shuffle=False)

    tokenizer.add_special_tokens({'mask_token': '[MASK]'})
    model = MDLM(BaseModel(8, len(tokenizer.vocab), 2, 2),
                Absorbing(len(tokenizer.vocab), Loglinear()),
                Sampler(4))

    loss_fn = MDLMLoss(model)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)

    train(model, train_loader, val_loader, loss_fn, optimizer, 100)
