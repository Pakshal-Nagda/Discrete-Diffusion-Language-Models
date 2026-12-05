import torch
from torch import optim
from torch.utils.data import Dataset, DataLoader
from mdlm import MDLM
from losses import DiffusionLoss
from metrics import ppl_single_pass
from tqdm import tqdm

class DLMDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        return self.data[key]

def collate_fn(tokenizer):
    return lambda batch: tokenizer(batch, padding=True, truncation=True, return_tensors='pt', add_special_tokens=False).input_ids

def train_one_epoch(model: MDLM, dataloader: DataLoader, loss_fn: DiffusionLoss, optimizer: optim.Optimizer):
    total_loss = 0
    model.train()
    for batch in tqdm(dataloader):
        batch = batch.to(model.device)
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
        t, corrupted, clean = t.to(model.device), corrupted.to(model.device), clean.to(model.device)
        _, pred = model(corrupted, t)
        loss = loss_fn(pred, clean, t)
        total_loss += loss.item()
    return total_loss / len(dataloader), ppl_single_pass(model, dataloader)

def train(
    model: MDLM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: DiffusionLoss,
    optimizer: optim.Optimizer,
    epochs: int,
    checkpoint_dir='checkpoints/'
):
    # Redefine val loader
    val_batches = []
    for batch in val_loader:
        batch = batch.to(model.device)
        t = model.sampler.init(batch)
        probs = model.noise.forward(batch, t)
        corrupted = model.sampler.sample(probs)
        val_batches.append((t, corrupted, batch))
    val_loader = DataLoader(val_batches, batch_size=None, shuffle=False)
    del val_batches

    # Run epochs
    train_history = []
    val_history = []
    ppl_history = []
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_ppl = validate(model, val_loader, loss_fn)
        train_history.append(train_loss)
        val_history.append(val_loss)
        ppl_history.append(val_ppl)
        print(f'Epoch: {epoch} | Train loss: {train_loss:.3f} | Val loss: {val_loss:.3f} | Val PPL: {val_ppl:.3f}')
        if epoch % 25 == 0:
            torch.save(model.state_dict(), f'{checkpoint_dir}epoch_{epoch}.pt')
    return train_history, val_history, ppl_history

if __name__ == '__main__':
    
    from noise_schedule import Absorbing, Loglinear
    from sampler import Sampler
    from models import BaseModel, DiffusionTokenizer
    from losses import MDLMLoss
    from datasets import load_dataset
    from utils import clean

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    max_length = 1024
    tokenizer = DiffusionTokenizer('vocab.json', model_max_length=max_length)
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    dataset = clean(dataset)
    dataset = {"train": {"text": ["hello how are you", "hi I am just fine", "what about you", "I am also very fine", "How do you do", "I am happy this is working"]},
               "validation": {"text": ["Diffusion LLMs are pretty awesome", "Hope this code works", "I need more examples", "More more more more"]}}
    train_data = DLMDataset(dataset["train"]["text"])
    val_data = DLMDataset(dataset["validation"]["text"])

    batch_size = 2
    train_loader = DataLoader(train_data, batch_size, collate_fn=collate_fn(tokenizer), drop_last=True,
                              shuffle=True, generator=torch.Generator().manual_seed(42))
    val_loader = DataLoader(val_data, batch_size, collate_fn=collate_fn(tokenizer), drop_last=True, shuffle=False)

    tokenizer.add_mask_token()
    model = MDLM(BaseModel(256, tokenizer.vocab_size, 6, 4, max_length, tokenizer.pad_token_id),
                Absorbing(tokenizer.vocab_size, Loglinear(), tokenizer.pad_token_id),
                Sampler(4, device=device)).to(device)

    loss_fn = MDLMLoss(model)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)

    train(model, train_loader, val_loader, loss_fn, optimizer, 100)
