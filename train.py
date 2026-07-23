import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import sklearn.metrics
from sklearn.metrics import roc_auc_score, average_precision_score

from pykan.kan import KAN
from dataset import TraversabilityDataset
from metrics import compute_metrics, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Kolmogorov-Arnold Networks (KAN) for point cloud traversability analysis."
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to directory containing dataset binary files.",
    )
    parser.add_argument(
        "--basename",
        type=str,
        default="eastpark_feats",
        help="Basename of the dataset files (e.g. 'eastpark_feats' for 'eastpark_feats_train.bin').",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["geom", "geom+remission", "all"],
        default="all",
        help="Feature mode: 'geom' (17 geometric features), 'geom+remission' (29 features), or 'all' (all features).",
    )
    parser.add_argument(
        "--grid",
        "--grid_size",
        type=int,
        default=8,
        dest="grid_size",
        help="Grid size for KAN splines (default: 8).",
    )
    parser.add_argument(
        "--hidden_size",
        type=int,
        default=24,
        help="Hidden layer size of KAN model (default: 24).",
    )
    parser.add_argument(
        "--logdir",
        type=str,
        default="./logs",
        help="Directory to save training logs and model checkpoints.",
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=-1,
        help="Number of samples to use from dataset (-1 to use all samples).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-2,
        help="Initial learning rate (default: 0.01).",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-5,
        help="Weight decay for optimizer (default: 1e-5).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=50000,
        help="Batch size for training and validation (default: 50000).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=8,
        help="Spline order for KAN (default: 8).",
    )
    parser.add_argument(
        "--coarse_epochs",
        type=int,
        default=100,
        help="Maximum epochs for coarse training stage (default: 100).",
    )
    parser.add_argument(
        "--fine_epochs_1",
        type=int,
        default=20,
        help="Maximum epochs for first fine-tuning stage (default: 20).",
    )
    parser.add_argument(
        "--fine_epochs_2",
        type=int,
        default=30,
        help="Maximum epochs for second fine-tuning stage (default: 30).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes (default: 0).",
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, dataloader, criterion=None, split="evaluation", device="cpu"):
    if dataloader is None:
        print(f"[{split}] DataLoader is None, skipping evaluation.")
        return None, None

    model.eval()
    all_preds = []
    all_probas = []
    total_loss = 0.0

    for batch_inputs, batch_labels in tqdm(dataloader, desc=f"Evaluating ({split})"):
        batch_inputs = batch_inputs.to(device)
        batch_labels = batch_labels.to(device)
        logits = model(batch_inputs).detach()
        probs = torch.sigmoid(logits)
        positive_probs = probs[:, 1]
        preds = (positive_probs >= 0.5).long()

        all_preds.append(preds.cpu())
        all_probas.append(positive_probs.cpu())

        if criterion is not None:
            loss = criterion(logits, batch_labels)
            total_loss += loss.item() * batch_inputs.size(0)

    if criterion is not None and len(dataloader.dataset) > 0:
        total_loss /= len(dataloader.dataset)
    else:
        total_loss = float("nan")

    all_preds = torch.cat(all_preds)
    all_probas = torch.cat(all_probas)
    labels = dataloader.dataset.labels.cpu()

    roc_auc = roc_auc_score(labels, all_probas)
    pr_auc = average_precision_score(labels, all_probas)

    print(f"[{split}] ROC AUC: {roc_auc:.4f}")
    print(f"[{split}] PR AUC:  {pr_auc:.4f}")

    confusion_matrix = sklearn.metrics.confusion_matrix(labels, all_preds)
    metrics = compute_metrics(confusion_matrix)
    print_metrics(metrics, split=split)
    return metrics, total_loss


def train_stage(
    model,
    train_loader,
    valid_loader,
    optimizer,
    scheduler,
    criterion,
    num_epochs,
    checkpoint_path,
    device,
):
    min_valid_loss = float("inf")
    epoch_no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        for batch_inputs, batch_labels in tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}"
        ):
            batch_inputs = batch_inputs.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            logits = model(batch_inputs)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * batch_inputs.size(0)

        epoch_loss /= len(train_loader.dataset)
        print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {epoch_loss:.4f}")

        print("Evaluating on validation set...")
        _, valid_loss = evaluate(model, valid_loader, criterion, split="valid", device=device)
        print(f"Epoch {epoch + 1}/{num_epochs}, Valid Loss: {valid_loss:.4f}")

        if valid_loss < min_valid_loss:
            min_valid_loss = valid_loss
            torch.save(model.state_dict(), checkpoint_path)
            print(f"\033[93mSaved best model to {checkpoint_path} with valid loss: {min_valid_loss:.4f}\033[0m")
            epoch_no_improve = 0
        else:
            epoch_no_improve += 1
            print(f"\033[96mEpochs without improvement: {epoch_no_improve}\033[0m")

        if epoch_no_improve >= 5:
            print(f"\033[96mEarly stopping triggered after {epoch_no_improve} epochs without improvement.\033[0m")
            break

        scheduler.step(valid_loss)


def load_best_weights(model, checkpoint_path):
    if os.path.exists(checkpoint_path):
        weights = torch.load(checkpoint_path)
        status = model.load_state_dict(weights)
        print(f"[i] Loaded best model weights from {checkpoint_path}: {status}")
    else:
        print(f"[warning] Checkpoint {checkpoint_path} not found.")


def main():
    args = parse_args()

    os.makedirs(args.logdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[i] Using device: {device}")

    mode_clean = args.mode.replace("+", "_")
    save_model_name = f"best_model_{mode_clean}.pth"
    checkpoint_path = os.path.join(args.logdir, save_model_name)

    print("Configuration:")
    print(f"  - Dataset path: {args.dataset_path}")
    print(f"  - File basename: {args.basename}")
    print(f"  - Mode: {args.mode}")
    print(f"  - Grid size: {args.grid_size}")
    print(f"  - Hidden size: {args.hidden_size}")
    print(f"  - Log directory: {args.logdir}")
    print(f"  - Subsample: {args.subsample if args.subsample > 0 else 'All samples'}")
    print(f"  - Learning rate: {args.lr}")
    print(f"  - Weight decay: {args.weight_decay}")
    print(f"  - Model checkpoint target: {checkpoint_path}")

    # Dataset file paths
    train_path = os.path.join(args.dataset_path, f"{args.basename}_valid.bin")
    valid_path = os.path.join(args.dataset_path, f"{args.basename}_valid.bin")
    test_path = os.path.join(args.dataset_path, f"{args.basename}_test.bin")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training dataset file not found: {train_path}")
    if not os.path.exists(valid_path):
        raise FileNotFoundError(f"Validation dataset file not found: {valid_path}")

    has_test = os.path.exists(test_path)
    if not has_test:
        print(f"[i] Test split file not found at '{test_path}'. Evaluation will only run on validation set.")

    print("\nLoading datasets...")
    print("[i] Loading train dataset from:", train_path)
    train_dataset = TraversabilityDataset(train_path, subsample=args.subsample)
    print("[i] Loading valid dataset from:", valid_path)
    valid_dataset = TraversabilityDataset(
        valid_path, mean=train_dataset.mean, std=train_dataset.std, subsample=-1
    )
    print("[i] Loading  test dataset from:", test_path) if has_test else print("[i] Skipping test dataset loading (file not found).")
    test_dataset = (
        TraversabilityDataset(
            test_path, mean=train_dataset.mean, std=train_dataset.std, subsample=-1
        )
        if has_test
        else None
    )

    total_features = train_dataset.data.shape[1]
    if args.mode == "geom":
        features_to_keep_indexes = np.arange(min(17, total_features))
    elif args.mode == "geom+remission":
        features_to_keep_indexes = np.arange(min(29, total_features))
    else:
        features_to_keep_indexes = np.arange(total_features)

    print(f"[i] Selected feature indices ({len(features_to_keep_indexes)} total): {features_to_keep_indexes}")

    train_dataset.data = train_dataset.data[:, features_to_keep_indexes]
    valid_dataset.data = valid_dataset.data[:, features_to_keep_indexes]
    if test_dataset is not None:
        test_dataset.data = test_dataset.data[:, features_to_keep_indexes]

    num_workers = args.num_workers
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=num_workers
    )
    test_loader = (
        DataLoader(
            test_dataset, batch_size=10000, shuffle=False, drop_last=False, num_workers=num_workers
        )
        if test_dataset is not None
        else None
    )

    # Calculate class weights for loss balancing
    classes, counts = np.unique(train_dataset.labels.cpu(), return_counts=True)
    n_classes = len(classes)
    n_total = train_dataset.labels.shape[0]
    weights = n_total / (n_classes * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    feat_len = train_dataset.data.shape[1]
    width = [feat_len, args.hidden_size, 2]
    grid = args.grid_size
    k = args.k

    print(f"\n[i] Initializing KAN Model: width={width}, grid={grid}, k={k}")
    model = KAN(width=width, grid=grid, k=k)
    model.to(device)

    # Loss and optimizer setup
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )

    # 1. Coarse Training Stage
    print("\n==================== [1/3] Coarse Training Stage ====================")
    train_stage(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        num_epochs=args.coarse_epochs,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    load_best_weights(model, checkpoint_path)
    if test_loader is not None:
        evaluate(model, test_loader, split="test", device=device)

    evaluate(model, valid_loader, split="valid", device=device)

    # Pruning & Refining 1
    print("\n[i] Pruning redundant parameters and refining spline grid to 40 points...")
    model.prune()
    model.refine(40)

    # 2. Fine Training Stage 1
    print("\n==================== [2/3] Fine Training Stage 1 ====================")
    fine_lr_1 = args.lr / 8.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=fine_lr_1, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )

    train_stage(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        num_epochs=args.fine_epochs_1,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    load_best_weights(model, checkpoint_path)
    if test_loader is not None:
        evaluate(model, test_loader, split="test", device=device)

    evaluate(model, valid_loader, split="valid", device=device)

    # Pruning & Refining 2
    print("\n[i] Pruning redundant parameters and refining spline grid to 48 points...")
    model.prune()
    model.refine(48)

    # 3. Fine Training Stage 2
    print("\n==================== [3/3] Fine Training Stage 2 ====================")
    fine_lr_2 = fine_lr_1 / 8.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=fine_lr_2, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )

    train_stage(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        num_epochs=args.fine_epochs_2,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    load_best_weights(model, checkpoint_path)
    print("\n[i] Final Evaluation on Validation Set:")
    evaluate(model, valid_loader, split="valid", device=device)

    if test_loader is not None:
        print("\n[i] Final Evaluation on Test Set:")
        evaluate(model, test_loader, split="test", device=device)
    else:
        print("\n[i] Skipping Final Test Set Evaluation (test binary file not present).")


if __name__ == "__main__":
    main()
