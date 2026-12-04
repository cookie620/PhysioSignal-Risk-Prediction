"""Train PulseAttNet on the PTB-XL five-class dataset.

Run from the repository root: python -m ptb_xl.train --data-root PATH
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .dataset import build_datasets, CLASS_NAMES
from .models.pulseattnet import PulseAttNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    targets, predictions, probabilities = [], [], []

    with torch.set_grad_enabled(training):
        for signals, labels in loader:
            signals = signals.to(device)
            labels = labels.to(device).reshape(-1)
            if training:
                optimizer.zero_grad()
            _, logits, _ = model(signals)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += loss.item()
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
            if not training:
                probabilities.extend(logits.detach().softmax(dim=1).cpu().tolist())

    if not targets:
        raise ValueError('Empty data loader; check dataset and batch size.')
    metrics = {
        'loss': total_loss / len(loader),
        'accuracy': accuracy_score(targets, predictions),
        'f1': f1_score(targets, predictions, average='weighted', zero_division=0),
    }
    if not training:
        try:
            metrics['auroc'] = roc_auc_score(
                targets, probabilities, labels=list(range(len(CLASS_NAMES))),
                multi_class='ovr', average='weighted')
        except ValueError as exc:
            print(f'AUROC unavailable: {exc}')
            metrics['auroc'] = float('nan')
    return metrics


def main(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    train_set, val_set, _ = build_datasets(args.data_root, seed=args.seed)
    if args.batch_size < 2 or len(train_set) < 2 or not len(val_set):
        raise ValueError('Training requires at least two samples per batch and nonempty validation data.')
    # BatchNorm in the classifier cannot train on a singleton batch.
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, drop_last=len(train_set) % args.batch_size == 1)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    model = PulseAttNet(input_channels=12, num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_f1, best_loss = -float('inf'), float('inf')
    stale = 0
    fields = ['epoch', 'train_loss', 'train_accuracy', 'train_f1',
              'val_loss', 'val_accuracy', 'val_f1', 'val_auroc']
    with (output_dir / 'history.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(args.epochs):
            train = run_epoch(model, train_loader, criterion, device, optimizer)
            val = run_epoch(model, val_loader, criterion, device)
            row = {'epoch': epoch + 1, **{f'train_{k}': v for k, v in train.items()},
                   **{f'val_{k}': v for k, v in val.items()}}
            writer.writerow(row)
            file.flush()
            print(f'Epoch {epoch+1}/{args.epochs} | train loss={train["loss"]:.4f} '
                  f'F1={train["f1"]:.4f} | val loss={val["loss"]:.4f} '
                  f'acc={val["accuracy"]:.4f} F1={val["f1"]:.4f} AUROC={val["auroc"]:.4f}')
            if val['f1'] > best_f1 or (val['f1'] == best_f1 and val['loss'] < best_loss):
                best_f1, best_loss = val['f1'], val['loss']
                stale = 0
                torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'val_loss': best_loss, 'val_f1': best_f1,
                            'val_acc': val['accuracy'], 'val_auroc': val['auroc'],
                            'seed': args.seed, 'class_names': CLASS_NAMES},
                           output_dir / 'best_model.pth')
                print('Saved best model.')
            else:
                stale += 1
                if stale >= args.patience:
                    print(f'Early stopping at epoch {epoch+1}.')
                    break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-dir', default='outputs/ptb_xl')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=15)
    main(parser.parse_args())
