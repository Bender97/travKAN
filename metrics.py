import torch
import numpy as np

def compute_metrics(confusion_matrix):
    accuracy = (confusion_matrix[0, 0] + confusion_matrix[1, 1]) / confusion_matrix.sum().item()
    balanced_accuracy = (confusion_matrix[0, 0] / (confusion_matrix[0, 0] + confusion_matrix[0, 1] + 1e-8) + confusion_matrix[1, 1] / (confusion_matrix[1, 1] + confusion_matrix[1, 0] + 1e-8)) / 2
    iouP = confusion_matrix[1, 1] / (confusion_matrix[1, 1] + confusion_matrix[0, 1] + confusion_matrix[1, 0] + 1e-8)
    iouN = confusion_matrix[0, 0] / (confusion_matrix[0, 0] + confusion_matrix[0, 1] + confusion_matrix[1, 0] + 1e-8)
    F1P = 2 * confusion_matrix[1, 1] / (2 * confusion_matrix[1, 1] + confusion_matrix[0, 1] + confusion_matrix[1, 0] + 1e-8)
    F1N = 2 * confusion_matrix[0, 0] / (2 * confusion_matrix[0, 0] + confusion_matrix[0, 1] + confusion_matrix[1, 0] + 1e-8)
    mIoU = (iouP + iouN) / 2
    mF1 = (F1P + F1N) / 2
    return {"accuracy": accuracy, "balanced_accuracy": balanced_accuracy, "iouP": iouP, "iouN": iouN, "F1P": F1P, "F1N": F1N, "mIoU": mIoU, "mF1": mF1}

def print_metrics(metrics, split):
    print(f"[{split}] Accuracy: {metrics['accuracy']:.4f}, Balanced Accuracy: {metrics['balanced_accuracy']:.4f}, IoU Positive: {metrics['iouP']:.4f}, IoU Negative: {metrics['iouN']:.4f}, F1 Positive: {metrics['F1P']:.4f}, F1 Negative: {metrics['F1N']:.4f}, mIoU: {metrics['mIoU']:.4f}, mF1: {metrics['mF1']:.4f}")
