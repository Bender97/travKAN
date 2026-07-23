import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import sklearn.metrics
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score

from pykan.kan import KAN
from dataset import TraversabilityDataset
from metrics import compute_metrics, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained KAN deep learning model checkpoint on validation and test datasets."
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
        help="Basename of dataset files (e.g. 'eastpark_feats' for 'eastpark_feats_train.bin').",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["geom", "geom+remission", "all"],
        default="geom",
        help="Feature mode used during model training ('geom', 'geom+remission', or 'all').",
    )
    parser.add_argument(
        "--grid",
        "--grid_size",
        type=int,
        default=8,
        dest="grid_size",
        help="Grid size used during KAN training (default: 8).",
    )
    parser.add_argument(
        "--hidden_size",
        type=int,
        default=24,
        help="Hidden layer size of trained KAN model (default: 24).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=8,
        help="Spline order used during training (default: 8).",
    )
    parser.add_argument(
        "--logdir",
        type=str,
        default="./logs",
        help="Directory containing log files, mean_std.txt, and model checkpoints.",
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=-1,
        help="Subsample count for mean/std computation if needed (-1 for all samples).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=50000,
        help="Batch size for DataLoader (default: 50000).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of worker processes for DataLoader (default: 0).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Custom probability threshold for evaluation. If not specified, optimal threshold will be searched on validation set.",
    )
    return parser.parse_args()


@torch.no_grad()
def predict_probabilities(model, dataloader, device):
    model.eval()
    all_probas = []
    runtimes = []
    sample_counts = []

    for batch_inputs, _ in tqdm(dataloader, desc="Evaluating KAN Model"):
        batch_inputs = batch_inputs.to(device)

        t0 = time.time()
        logits = model(batch_inputs)
        probs = torch.sigmoid(logits)
        positive_probs = probs[:, 1].cpu()
        t1 = time.time()

        runtimes.append(t1 - t0)
        sample_counts.append(batch_inputs.size(0))
        all_probas.append(positive_probs)

    total_time_ms = np.sum(runtimes) * 1000.0
    total_samples = np.sum(sample_counts)
    per_sample_ms = total_time_ms / total_samples if total_samples > 0 else 0.0

    print(f"[i] Total inference time: {total_time_ms:.2f} ms for {total_samples} samples ({per_sample_ms:.5f} ms/sample)")
    return torch.cat(all_probas).numpy()


@torch.no_grad()
def evaluate_model(model, dataloader, device, split="evaluation", threshold=0.5):
    if dataloader is None:
        print(f"[{split}] DataLoader is None, skipping evaluation.")
        return None

    labels = dataloader.dataset.labels.cpu().numpy()
    probas = predict_probabilities(model, dataloader, device)
    preds = (probas >= threshold).astype(int)

    roc_auc = roc_auc_score(labels, probas)
    pr_auc = average_precision_score(labels, probas)

    print(f"[{split}] Operating Threshold: {threshold:.4f}")
    print(f"[{split}] ROC AUC: {roc_auc:.4f}")
    print(f"[{split}] PR AUC:  {pr_auc:.4f}")

    confusion_matrix = sklearn.metrics.confusion_matrix(labels, preds)
    metrics = compute_metrics(confusion_matrix)
    print_metrics(metrics, split=split)
    return metrics, probas


def find_optimal_threshold(model, dataloader, device):
    print("\n[i] Searching for optimal classification threshold on validation set...")
    labels = dataloader.dataset.labels.cpu().numpy()
    val_probas = predict_probabilities(model, dataloader, device)

    thresholds = np.linspace(0.01, 0.99, 200)
    ba_scores = []

    for t in thresholds:
        preds = (val_probas >= t).astype(int)
        ba = balanced_accuracy_score(labels, preds)
        ba_scores.append(ba)

    ba_scores = np.array(ba_scores)
    best_idx = np.argmax(ba_scores)
    best_threshold = thresholds[best_idx]
    best_ba = ba_scores[best_idx]

    print(f"\033[93m[✓] Optimal threshold: {best_threshold:.4f} (Validation Balanced Accuracy: {best_ba:.4f})\033[0m")
    return best_threshold


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[i] Using device: {device}")

    # Checkpoint path selection
    mode_clean = args.mode.replace("+", "_")
    checkpoint_name = f"best_model_{mode_clean}.pth"
    checkpoint_path = os.path.join(args.logdir, checkpoint_name)

    if not os.path.exists(checkpoint_path):
        fallback_path = os.path.join(args.logdir, "best_model.pth")
        if os.path.exists(fallback_path):
            checkpoint_path = fallback_path
        else:
            raise FileNotFoundError(f"KAN model checkpoint not found at '{checkpoint_path}'.")

    print(f"[i] Model checkpoint: {checkpoint_path}")

    # Dataset file paths
    train_path = os.path.join(args.dataset_path, f"{args.basename}_train.bin")
    valid_path = os.path.join(args.dataset_path, f"{args.basename}_valid.bin")
    test_path = os.path.join(args.dataset_path, f"{args.basename}_test.bin")

    if not os.path.exists(valid_path):
        raise FileNotFoundError(f"Validation dataset file not found: {valid_path}")

    has_test = os.path.exists(test_path)
    if not has_test:
        print(f"[i] Test split file not found at '{test_path}'. Evaluation will proceed on validation set only.")

    # Load normalization stats
    meanstd_path = os.path.join(args.logdir, "mean_std.txt")
    if not os.path.exists(meanstd_path):
        print("[i] Computing mean and std from training dataset...")
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Training dataset required for normalization stats not found: {train_path}")
        train_dataset = TraversabilityDataset(train_path, subsample=args.subsample)
        np.savetxt(
            meanstd_path,
            np.vstack((train_dataset.mean, train_dataset.std)),
            header="mean,std",
            delimiter=",",
        )
        print(f"[i] Saved mean and std to: {meanstd_path}")

    stats = np.loadtxt(meanstd_path, delimiter=",", unpack=True)
    mean = stats[:, 0]
    std = stats[:, 1]

    print("\nLoading datasets...")
    valid_dataset = TraversabilityDataset(valid_path, mean=mean, std=std, subsample=-1)
    test_dataset = (
        TraversabilityDataset(test_path, mean=mean, std=std, subsample=-1)
        if has_test
        else None
    )

    total_features = valid_dataset.data.shape[1]
    if args.mode == "geom":
        features_to_keep_indexes = np.arange(min(17, total_features))
    elif args.mode == "geom+remission":
        features_to_keep_indexes = np.arange(min(29, total_features))
    else:
        features_to_keep_indexes = np.arange(total_features)

    print(f"[i] Selected feature indices ({len(features_to_keep_indexes)} total): {features_to_keep_indexes}")

    valid_dataset.data = valid_dataset.data[:, features_to_keep_indexes]
    if test_dataset is not None:
        test_dataset.data = test_dataset.data[:, features_to_keep_indexes]

    num_workers = args.num_workers
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=num_workers
    )
    test_loader = (
        DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=num_workers
        )
        if test_dataset is not None
        else None
    )

    feat_len = valid_dataset.data.shape[1]
    width = [feat_len, args.hidden_size, 2]
    grid = args.grid_size
    k = args.k

    print(f"\n[i] Initializing KAN Model: width={width}, grid={grid}, k={k}")
    model = KAN(width=width, grid=grid, k=k)
    model.to(device)

    weights = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(weights)
    print(f"[i] Successfully loaded model weights from {checkpoint_path}")

    # Determine threshold
    if args.threshold is not None:
        eval_threshold = args.threshold
        print(f"[i] Using specified evaluation threshold: {eval_threshold}")
    else:
        eval_threshold = find_optimal_threshold(model, valid_loader, device)

    print("\n==================== Validation Set Evaluation ====================")
    evaluate_model(model, valid_loader, device, split="valid", threshold=eval_threshold)

    if test_loader is not None:
        print("\n==================== Test Set Evaluation ====================")
        evaluate_model(model, test_loader, device, split="test", threshold=eval_threshold)
    else:
        print("\n[i] Test dataset unavailable. Skipping test evaluation.")


if __name__ == "__main__":
    main()

