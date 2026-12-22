"""One-time held-out evaluation. Never use this output for hyperparameter selection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import CLASSES
from src.dataset import SkinDataset
from src.inference import Predictor


def calculate_metrics(y, probabilities):
    guesses = probabilities.argmax(1)
    precision, recall, f1, _ = precision_recall_fscore_support(y, guesses, labels=list(range(7)), average='macro', zero_division=0)
    confidence = probabilities.max(1)
    reliability, ece = [], 0.
    for low in np.arange(0, 1, .1):
        mask = (confidence >= low) & ((confidence < low + .1) if low < .9 else (confidence <= 1.))
        if mask.any():
            accuracy = float(np.mean(guesses[mask] == y[mask]))
            mean_confidence = float(confidence[mask].mean())
            ece += mask.mean() * abs(accuracy - mean_confidence)
            reliability.append({'confidence': mean_confidence, 'accuracy': accuracy, 'count': int(mask.sum())})
    auc = {name: float(roc_auc_score(y == i, probabilities[:, i])) if len(np.unique(y == i)) == 2 else None
           for i, name in enumerate(CLASSES)}
    return {'accuracy': float(accuracy_score(y, guesses)), 'macro_precision': float(precision),
            'macro_recall': float(recall), 'macro_f1': float(f1), 'roc_auc_ovr': auc,
            'macro_auc': float(np.mean([v for v in auc.values() if v is not None])),
            'brier_multiclass': float(np.mean(np.sum((probabilities - np.eye(7)[y])**2, axis=1))),
            'ece_10_bins': float(ece), 'reliability': reliability,
            'per_class': classification_report(y, guesses, labels=list(range(7)), target_names=CLASSES, output_dict=True, zero_division=0)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', default='outputs/run')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    run = Path(args.run)
    output = run / 'evaluation'
    if output.exists():
        raise ValueError('Evaluation already started or completed. Preserve untouched-test protocol; inspect existing evaluation.')
    selection = json.loads((run / 'selection.json').read_text())
    frames = {s: pd.read_csv(run / f'{s}.csv') for s in ['train', 'val', 'test']}
    test = frames['test']
    for s in ['train', 'val']:
        for key in ['group', 'lesion_id', 'pixel_hash', 'image_id']:
            if set(test[key]) & set(frames[s][key]):
                raise ValueError(f'Test contamination in {key}')
    # Verify images still match the audited pixels before test use.
    from PIL import Image, ImageOps
    for row in test.itertuples():
        with Image.open(row.path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
        if digest != row.pixel_hash:
            raise ValueError(f'Changed test image: {row.image_id}')
    output.mkdir()
    results = {}
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    for mode in selection['validation_macro_f1']:
        predictor = Predictor(run, mode, device)
        protocol = json.loads((run / 'protocol.json').read_text())
        if predictor.fingerprint != protocol['dataset_fingerprint']:
            raise ValueError('Model/dataset mismatch')
        loader = DataLoader(SkinDataset(test, predictor.preprocessor, predictor.size, load_images=mode != 'metadata'), batch_size=args.batch_size)
        ys, ps = [], []
        with torch.no_grad():
            for x, z, y in loader:
                ps.append(predictor.model(x.to(device), z.to(device)).softmax(1).cpu().numpy())
                ys.extend(y.tolist())
        ys, ps = np.array(ys), np.concatenate(ps)
        metrics = calculate_metrics(ys, ps)
        results[mode] = metrics
        folder = output / mode
        folder.mkdir()
        (folder / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        pd.DataFrame(ps, columns=CLASSES).assign(image_id=test.image_id.to_list(), target=ys).to_csv(folder / 'predictions.csv', index=False)
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay(confusion_matrix(ys, ps.argmax(1), labels=range(7)), display_labels=CLASSES).plot(ax=ax)
        fig.tight_layout(); fig.savefig(folder / 'confusion_matrix.png'); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, label in enumerate(CLASSES):
            if metrics['roc_auc_ovr'][label] is not None:
                fpr, tpr, _ = roc_curve(ys == i, ps[:, i])
                ax.plot(fpr, tpr, label=f'{label}: {metrics["roc_auc_ovr"][label]:.3f}')
        ax.plot([0, 1], [0, 1], '--', color='gray'); ax.legend(); ax.set(xlabel='False positive rate', ylabel='True positive rate')
        fig.tight_layout(); fig.savefig(folder / 'roc_curves.png'); plt.close(fig)
        fig, ax = plt.subplots()
        bins = metrics['reliability']
        ax.plot([b['confidence'] for b in bins], [b['accuracy'] for b in bins], 'o-')
        ax.plot([0, 1], [0, 1], '--'); ax.set(xlabel='Mean softmax score', ylabel='Observed accuracy')
        fig.savefig(folder / 'reliability.png'); plt.close(fig)
    pd.DataFrame({k: {m: v[m] for m in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc', 'ece_10_bins']} for k, v in results.items()}).T.to_csv(output / 'comparison.csv')
    selected = selection['selected_mode']
    weakest = sorted(CLASSES, key=lambda c: results[selected]['per_class'][c]['recall'])
    (output / 'summary.json').write_text(json.dumps({'selected_on_validation': selected,
        'test_accuracy': results[selected]['accuracy'], 'target_90_percent_achieved': results[selected]['accuracy'] >= .9,
        'test_class_counts': test.dx.value_counts().to_dict(),
        'lowest_recall_categories': weakest[:3],
        'interpretation': 'Inspect per-class recall, validation learning curves and the ablation comparison. '
                          'Class imbalance, small minority samples and domain variability are plausible limitations, '
                          'not demonstrated causal explanations. Do not retune on this test set.',
        'results': results}, indent=2))
    report = ['# Measured HAM10000 results', '',
              f'Validation-selected model: **{selected}**. Test images: **{len(test)}**.', '',
              '| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Macro AUC |',
              '|---|---:|---:|---:|---:|---:|']
    for mode, m in results.items():
        report.append(f'| {mode} | {m["accuracy"]:.2%} | {m["macro_precision"]:.4f} | '
                      f'{m["macro_recall"]:.4f} | {m["macro_f1"]:.4f} | {m["macro_auc"]:.4f} |')
    report += ['', f'90% test-accuracy target achieved by the validation-selected model: '
               f'**{results[selected]["accuracy"] >= .9}**.', '',
               '## Selected model: per-class results', '',
               '| Category | Precision | Recall | F1 | Test images |', '|---|---:|---:|---:|---:|']
    for label in CLASSES:
        m = results[selected]['per_class'][label]
        report.append(f'| {label} | {m["precision"]:.4f} | {m["recall"]:.4f} | {m["f1-score"]:.4f} | {int(m["support"])} |')
    report += ['', '## Interpretation and limits', '',
               f'Lowest-recall categories: {", ".join(weakest[:3])}. Inspect their false negatives in the '
               'confusion matrix and compare validation learning curves and both ablations. Severe class '
               'imbalance and small minority-class test samples limit conclusions; they are plausible '
               'limitations, not proven causal explanations for errors.', '',
               'These are image-level metrics on one lesion-disjoint split. Patient/site independence '
               'and external performance have not been established. Softmax confidence is not a calibrated '
               'personal disease probability. Results do not validate smartphone photography or establish '
               'safety across skin tones, devices, or populations. Further tuning must not reuse this '
               'test set as an untouched benchmark. Research and education only.']
    (output / 'results.md').write_text('\n'.join(report), encoding='utf-8')
    print((output / 'comparison.csv').read_text())


if __name__ == '__main__':
    main()
