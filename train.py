import os
import torch
from torch import optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import hydra
from hydra.utils import instantiate, to_absolute_path, UNSAFE_DISABLE_EXECUTION_CHECKS
from omegaconf import DictConfig, OmegaConf
import wandb
from tqdm import tqdm
from datasets import load_dataset

from diffusion import DLM
from models import DiffusionTokenizer
from losses import DiffusionLoss
from utils import clean

class DLMDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = [
            tokenizer(seq, truncation=True, return_tensors='pt', add_special_tokens=False).input_ids.flatten()
            for seq in data
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        return self.data[key]

def collate_fn(tokenizer):
    return lambda batch: pad_sequence(batch, batch_first=True, padding_value=tokenizer.pad_token_id)

def train_one_epoch(model: DLM, dataloader: DataLoader, loss_fn: DiffusionLoss, optimizer: optim.Optimizer):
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

def train(
    model: DLM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: DiffusionLoss,
    optimizer: optim.Optimizer,
    epochs: int,
    checkpoint_dir: os.PathLike,
    save_checkpoints_every: int,
    metrics_fn: DictConfig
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
    os.makedirs(checkpoint_dir, exist_ok=True)
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_metrics = instantiate(metrics_fn, model, val_loader)
        wandb.log({"Epoch": epoch, "Train Loss": train_loss} | val_metrics)
        print(f'Epoch: {epoch} | Train loss: {train_loss:.3f} |',
              ' | '.join(f'{met}: {val:.3f}' for met, val in val_metrics.items()))
        if epoch % save_checkpoints_every == 0:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, f'epoch_{epoch}.pt'))

@hydra.main('.', 'hyperparams', execution_whitelist=UNSAFE_DISABLE_EXECUTION_CHECKS)
def main(cfg: DictConfig):
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    wandb.init(entity=cfg.wandb.entity, project=cfg.wandb.project, config=resolved_cfg, mode=cfg.wandb.mode)
    device = cfg.device if cfg.device != 'auto' else 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = DiffusionTokenizer(to_absolute_path(cfg.data.vocab), model_max_length=cfg.model.max_length)
    dataset = clean(load_dataset(cfg.data.path, cfg.data.name), cfg.model.max_length)
    train_data = DLMDataset(dataset["train"]["text"], tokenizer)
    val_data = DLMDataset(dataset["validation"]["text"], tokenizer)
    train_loader = DataLoader(train_data, cfg.training.batch_size, collate_fn=collate_fn(tokenizer), drop_last=True,
                              shuffle=True, generator=torch.Generator().manual_seed(cfg.seed))
    val_loader = DataLoader(val_data, cfg.training.batch_size, collate_fn=collate_fn(tokenizer), drop_last=True, shuffle=False)
    tokenizer.add_mask_token()
    model = DLM(
        instantiate(cfg.model, vocab_size=tokenizer.vocab_size, pad_idx=tokenizer.pad_token_id, seed=cfg.seed),
        instantiate(cfg.noise, vocab_size=tokenizer.vocab_size, pad_idx=tokenizer.pad_token_id, device=device),
        instantiate(cfg.sampler, seed=cfg.seed, device=device)
    ).to(device)
    loss_fn = instantiate(cfg.training.loss, dlm=model)
    optimizer = instantiate(cfg.training.optimizer, params=model.parameters())
    train(model, train_loader, val_loader, loss_fn, optimizer, cfg.training.epochs,
        cfg.weights, cfg.training.save_checkpoints_every, cfg.training.metrics_fn)
    wandb.finish()

if __name__== '__main__':
    main()
