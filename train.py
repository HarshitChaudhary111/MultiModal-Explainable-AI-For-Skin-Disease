"""Audit, freeze splits, and train all three models without reading test targets for selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader
from config import CLASSES
from src.dataset import audit_dataset, make_splits, SkinDataset
from src.model import SkinModel
from src.preprocessing import clinical_frame, make_preprocessor
from src.train_utils import seed_everything, environment, run_epoch, save_checkpoint, plot_history


def main():
    os.environ.setdefault('TORCH_HOME', str(Path('.cache/torch').resolve()))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--output', default='outputs/run')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--patience', type=int, default=7)
    p.add_argument('--backbone', choices=['b0', 'b2'], default='b0')
    p.add_argument('--modes', nargs='+', choices=['image', 'metadata', 'multimodal'], default=['image', 'metadata', 'multimodal'])
    p.add_argument('--allow-random', action='store_true')
    p.add_argument('--no-pretrained', action='store_true', help='Explicitly train from scratch; mainly for pipeline smoke tests.')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--audit-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.epochs < 1 or args.batch_size < 1 or args.size < 32 or args.patience < 1 or args.workers < 0 or args.lr <= 0:
        p.error('epochs, batch-size, patience and lr must be positive; workers >=0; image size >=32')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'evaluation').exists():
        raise ValueError('This run has used its test set. Further training would violate the evaluation protocol.')
    if not args.resume and (out / 'protocol.json').exists():
        raise ValueError('Existing run: use --resume or a new output directory.')
    df, audit = audit_dataset(args.data, out / 'dataset_audit.json')
    print(json.dumps(audit, indent=2))
    if args.audit_only:
        return
    splits = make_splits(df, args.seed)
    fingerprint = hashlib.sha256(df[['image_id', 'lesion_id', 'dx', 'age', 'sex', 'localization', 'pixel_hash']].to_csv(index=False).encode()).hexdigest()
    protocol = {k: v for k, v in vars(args).items() if k not in {'resume', 'epochs', 'audit_only', 'data', 'output'}}
    protocol['dataset_fingerprint'] = fingerprint
    if args.resume:
        old = json.loads((out / 'protocol.json').read_text())
        if old != protocol:
            raise ValueError('Resume configuration/dataset differs from the original run.')
    else:
        (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    for name, part in splits.items():
        part.to_csv(out / f'{name}.csv', index=False)
    prep = make_preprocessor().fit(clinical_frame(splits['train']))
    joblib.dump(prep, out / 'preprocessor.joblib')
    # Real training rows form the joint SHAP background; no generated patient data.
    clinical_frame(splits['train']).sample(min(32, len(splits['train'])), random_state=args.seed).to_csv(out / 'background.csv', index=False)
    (out / 'class_mapping.json').write_text(json.dumps(dict(enumerate(CLASSES)), indent=2))
    (out / 'environment.json').write_text(json.dumps(environment(), indent=2))
    dim = prep.transform(clinical_frame(splits['train'].iloc[:1])).shape[1]
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    print(f'Training on {device}; CUDA available: {torch.cuda.is_available()}')
    selection = {}
    for mode in args.modes:
        seed_everything(args.seed)
        folder = out / mode
        folder.mkdir(exist_ok=True)
        last = folder / 'last.pth'
        resuming = args.resume and last.exists()
        model_args = dict(metadata_dim=dim, mode=mode, backbone=args.backbone)
        model = SkinModel(**model_args, pretrained=not resuming and not args.no_pretrained, allow_random=args.allow_random).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=.5)
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
        counts = np.bincount([CLASSES.index(x) for x in splits['train'].dx], minlength=7)
        weights = torch.tensor(len(splits['train']) / (7 * counts), dtype=torch.float32, device=device)
        loss = torch.nn.CrossEntropyLoss(weight=weights)
        loaders = {k: DataLoader(SkinDataset(splits[k], prep, args.size, k == 'train', load_images=mode != 'metadata'),
                                batch_size=args.batch_size, shuffle=k == 'train', num_workers=args.workers,
                                pin_memory=device.type == 'cuda', persistent_workers=args.workers > 0) for k in ['train', 'val']}
        start, best, stale, history = 0, -1., 0, []
        if resuming:
            ck = torch.load(last, map_location=device, weights_only=False)  # only own trusted training files
            model.load_state_dict(ck['state_dict'])
            optimizer.load_state_dict(ck['optimizer'])
            scheduler.load_state_dict(ck['scheduler'])
            scaler.load_state_dict(ck['scaler'])
            start, best, stale, history = ck['epoch'] + 1, ck['best'], ck['stale'], ck['history']
            model.initialization = ck['initialization']
            torch.set_rng_state(ck['torch_rng'].cpu())
            np.random.set_state(ck['numpy_rng'])
            import random
            random.setstate(ck['python_rng'])
            if device.type == 'cuda' and ck['cuda_rng'] is not None:
                torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
        for epoch in range(start, args.epochs):
            if stale >= args.patience:
                break
            tr = run_epoch(model, loaders['train'], loss, device, optimizer, scaler)
            va = run_epoch(model, loaders['val'], loss, device)
            scheduler.step(va['macro_f1'])
            improved = va['macro_f1'] > best
            best, stale = (va['macro_f1'], 0) if improved else (best, stale + 1)
            history.append({'epoch': epoch + 1, 'train': tr, 'val': va})
            import random
            state = dict(state_dict=model.state_dict(), model_args=model_args, size=args.size,
                         epoch=epoch, best=best, stale=stale, history=history, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), trained=True,
                         classes=CLASSES, initialization=model.initialization, dataset_fingerprint=fingerprint,
                         torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                         python_rng=random.getstate(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None)
            save_checkpoint(last, state)
            if improved:
                save_checkpoint(folder / 'best.pth', state)
            (folder / 'history.json').write_text(json.dumps(history, indent=2))
            plot_history(history, folder / 'training_curves.png')
            print(f'{mode} epoch {epoch+1}: {history[-1]}', flush=True)
        selection[mode] = best
    # Choose within this run on validation macro-F1 only, before test evaluation.
    (out / 'selection.json').write_text(json.dumps({'validation_macro_f1': selection,
                                                   'selected_mode': max(selection, key=selection.get)}, indent=2))


if __name__ == '__main__':
    main()
