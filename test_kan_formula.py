import os
import time
import argparse
import importlib.util
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import sklearn.metrics
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score

from dataset import TraversabilityDataset
from metrics import compute_metrics, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate an extracted symbolic KAN formula on validation and test datasets."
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
        "--logdir",
        type=str,
        default="./logs",
        help="Directory containing log files, mean_std.txt, and extracted kanformula script.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=3,
        help="Decimal precision of exported formula file (e.g. 3 for kanformula_03.py).",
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
        default=100000,
        help="Batch size for formula evaluation DataLoader (default: 100000).",
    )
    return parser.parse_args()


def load_kan_formula_function(logdir, decimals):
    decimals_str = str(decimals).zfill(2)
    formula_filename = f"kanformula_{decimals_str}.py"
    formula_path = os.path.join(logdir, formula_filename)

    if not os.path.exists(formula_path):
        raise FileNotFoundError(
            f"Extracted KAN formula file not found at '{formula_path}'. "
            f"Please run produce_kan_formula.py --decimals {decimals} first."
        )

    print(f"[i] Loading kan_formula function from: {formula_path}")
    spec = importlib.util.spec_from_file_location("kanformula_module", formula_path)
    kanformula_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kanformula_module)

    if hasattr(kanformula_module, "kan_formula"):
        return getattr(kanformula_module, "kan_formula")
    elif hasattr(kanformula_module, "travkan_formula"):
        return getattr(kanformula_module, "travkan_formula")
    else:
        raise AttributeError(f"No formula function found in {formula_path}")


@torch.no_grad()
def compute_formula_probabilities(kan_formula_func, dataloader):
    all_probas = []
    runtimes = []
    sample_counts = []

    for batch_inputs, _ in tqdm(dataloader, desc="Computing probabilities with symbolic formula"):
        inputs_np = batch_inputs.numpy() if isinstance(batch_inputs, torch.Tensor) else np.asarray(batch_inputs)
        
        t0 = time.time()
        batch_probs = kan_formula_func(inputs_np)
        t1 = time.time()

        runtimes.append(t1 - t0)
        sample_counts.append(inputs_np.shape[0])
        all_probas.append(batch_probs)

    total_time_ms = np.sum(runtimes) * 1000.0
    total_samples = np.sum(sample_counts)
    per_sample_ms = total_time_ms / total_samples if total_samples > 0 else 0.0

    print(f"[i] Total evaluation time: {total_time_ms:.2f} ms for {total_samples} samples ({per_sample_ms:.5f} ms/sample)")
    return np.concatenate(all_probas)


def evaluate_formula(kan_formula_func, dataloader, split="evaluation", threshold=0.5):
    if dataloader is None:
        print(f"[{split}] DataLoader is None, skipping evaluation.")
        return None

    labels = dataloader.dataset.labels.cpu().numpy()
    probas = compute_formula_probabilities(kan_formula_func, dataloader)
    preds = (probas >= threshold).astype(int)

    roc_auc = roc_auc_score(labels, probas)
    pr_auc = average_precision_score(labels, probas)

    print(f"[{split}] Operating Threshold: {threshold:.4f}")
    print(f"[{split}] ROC AUC: {roc_auc:.4f}")
    print(f"[{split}] PR AUC:  {pr_auc:.4f}")

    confusion_matrix = sklearn.metrics.confusion_matrix(labels, preds)
    metrics = compute_metrics(confusion_matrix)
    print_metrics(metrics, split=split)
    return metrics


def find_optimal_threshold(kan_formula_func, dataloader):
    print("\n[i] Searching for optimal classification threshold on validation set...")
    labels = dataloader.dataset.labels.cpu().numpy()
    val_probas = compute_formula_probabilities(kan_formula_func, dataloader)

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

    kan_formula_func = load_kan_formula_function(args.logdir, args.decimals)

    train_path = os.path.join(args.dataset_path, f"{args.basename}_train.bin")
    valid_path = os.path.join(args.dataset_path, f"{args.basename}_valid.bin")
    test_path = os.path.join(args.dataset_path, f"{args.basename}_test.bin")

    if not os.path.exists(valid_path):
        raise FileNotFoundError(f"Validation dataset file not found: {valid_path}")

    has_test = os.path.exists(test_path)
    if not has_test:
        print(f"[i] Test split file not found at '{test_path}'. Evaluation will proceed on validation set only.")

    # Load mean and std normalization stats
    meanstd_path = os.path.join(args.logdir, "mean_std.txt")
    if not os.path.exists(meanstd_path):
        print("[i] Computing mean and std from training dataset...")
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Training dataset file required for stats not found: {train_path}")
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

    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False
    )
    test_loader = (
        DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
        if test_dataset is not None
        else None
    )

    # Find optimal threshold using validation set
    optimal_threshold = find_optimal_threshold(kan_formula_func, valid_loader)

    # Evaluate formula with optimal threshold
    print("\n==================== Validation Set Evaluation ====================")
    evaluate_formula(kan_formula_func, valid_loader, split="valid", threshold=optimal_threshold)

    if test_loader is not None:
        print("\n==================== Test Set Evaluation ====================")
        evaluate_formula(kan_formula_func, test_loader, split="test", threshold=optimal_threshold)
    else:
        print("\n[i] Test dataset unavailable. Skipping test evaluation.")


if __name__ == "__main__":
    main()
