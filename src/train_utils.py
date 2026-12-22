import json
import random
import importlib.metadata
import time
import platform
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def environment():
    versions = {name: importlib.metadata.version(name) for name in
                ['torch', 'torchvision', 'pandas', 'numpy', 'scikit-learn', 'Pillow', 'streamlit', 'shap']}
    versions.update(python=platform.python_version(), platform=platform.platform(), cuda_runtime=torch.version.cuda)
    return versions


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_weight, targets, guesses = 0., 0., [], []
    started = time.monotonic()
    with torch.set_grad_enabled(training):
        for step, (images, metadata, labels) in enumerate(loader, 1):
            images, metadata, labels = images.to(device), metadata.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                logits = model(images, metadata)
                loss = loss_fn(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss: inspect inputs/learning rate; no checkpoint saved for this epoch.')
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                scaler.step(optimizer)
                scaler.update()
            batch_weight = loss_fn.weight[labels].sum().item() if loss_fn.weight is not None else len(labels)
            total_loss += loss.item() * batch_weight
            total_weight += batch_weight
            targets.extend(labels.cpu().tolist())
            guesses.extend(logits.argmax(1).detach().cpu().tolist())
            if training and step % 100 == 0:
                print(f'  batch {step}/{len(loader)}; elapsed {time.monotonic()-started:.0f}s', flush=True)
    return {'loss': total_loss / total_weight, 'accuracy': float(np.mean(np.array(targets) == guesses)),
            'macro_f1': float(f1_score(targets, guesses, labels=list(range(7)), average='macro', zero_division=0))}


def save_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def plot_history(history, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ['loss', 'accuracy']):
        for split in ['train', 'val']:
            ax.plot([h[split][metric] for h in history], label=split)
        ax.set(xlabel='Epoch', ylabel=metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
