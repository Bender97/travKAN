import os
import re
import argparse
import numpy as np
import torch
from sympy import pycode

from pykan.kan import KAN
from pykan.kan.utils import ex_round
from dataset import TraversabilityDataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract and export symbolic mathematical formulas from a trained KAN model."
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
        help="Directory containing trained model checkpoints and where formula will be exported.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=3,
        help="Number of decimal places for rounding formula coefficients (default: 3).",
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=1000,
        help="Number of samples to use for symbolic activation fitting (default: 1000).",
    )
    return parser.parse_args()


def export_formula_code(formulas, n_features, decimals, func_name="kan_formula"):
    """
    Converts SymPy formula expressions into a standalone, vectorized Python script using NumPy.
    """
    if len(formulas[0]) >= 2:
        f0_expr = ex_round(formulas[0][0], decimals)
        f1_expr = ex_round(formulas[0][1], decimals)

        code0 = pycode(f0_expr).replace("math.", "np.")
        code0 = re.sub(r"\bx_(\d+)\b", r"x\1", code0)

        code1 = pycode(f1_expr).replace("math.", "np.")
        code1 = re.sub(r"\bx_(\d+)\b", r"x\1", code1)

        aliases = "\n".join(
            f"    x{i} = X[:, {i-1}]" for i in range(1, n_features + 1)
        )

        template = f'''import numpy as np

def {func_name}(X):
    """
    Evaluates the extracted symbolic KAN formula on input features X.
    X: numpy array of shape (N, {n_features}) or (1D array of shape ({n_features},))
    Returns positive class probability (values in [0, 1]).
    """
    X = np.asarray(X)
    single_input = False
    if X.ndim == 1:
        X = X.reshape(1, -1)
        single_input = True

{aliases}

    out0 = {code0}
    out1 = {code1}

    # Logit difference for binary classification & sigmoid mapping
    diff = np.clip(out1 - out0, -50.0, 50.0)
    prob = 1.0 / (1.0 + np.exp(-diff))

    if single_input:
        return prob[0]
    return prob
'''
    else:
        f_expr = ex_round(formulas[0][0], decimals)
        code = pycode(f_expr).replace("math.", "np.")
        code = re.sub(r"\bx_(\d+)\b", r"x\1", code)

        aliases = "\n".join(
            f"    x{i} = X[:, {i-1}]" for i in range(1, n_features + 1)
        )

        template = f'''import numpy as np

def {func_name}(X):
    """
    Evaluates the extracted symbolic KAN formula on input features X.
    X: numpy array of shape (N, {n_features}) or (1D array of shape ({n_features},))
    Returns positive class probability (values in [0, 1]).
    """
    X = np.asarray(X)
    single_input = False
    if X.ndim == 1:
        X = X.reshape(1, -1)
        single_input = True

{aliases}

    out = {code}

    diff = np.clip(out, -50.0, 50.0)
    prob = 1.0 / (1.0 + np.exp(-diff))

    if single_input:
        return prob[0]
    return prob
'''
    return template


def main():
    args = parse_args()
    os.makedirs(args.logdir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[i] Using device: {device}")

    mode_clean = args.mode.replace("+", "_")
    checkpoint_name = f"best_model_{mode_clean}.pth"
    checkpoint_path = os.path.join(args.logdir, checkpoint_name)

    if not os.path.exists(checkpoint_path):
        # Fallback check
        fallback_path = os.path.join(args.logdir, "best_model.pth")
        if os.path.exists(fallback_path):
            checkpoint_path = fallback_path
        else:
            raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}")

    print(f"[i] Loading checkpoint from: {checkpoint_path}")

    # Dataset paths
    train_path = os.path.join(args.dataset_path, f"{args.basename}_train.bin")
    valid_path = os.path.join(args.dataset_path, f"{args.basename}_valid.bin")

    target_data_path = valid_path if os.path.exists(valid_path) else train_path
    if not os.path.exists(target_data_path):
        raise FileNotFoundError(f"Dataset binary file not found: {target_data_path}")

    # Save / Load feature mean & std
    meanstd_path = os.path.join(args.logdir, "mean_std.txt")
    if not os.path.exists(meanstd_path):
        print("[i] Computing mean and std from training dataset...")
        raw_train_dataset = TraversabilityDataset(train_path, subsample=args.subsample)
        np.savetxt(
            meanstd_path,
            np.vstack((raw_train_dataset.mean, raw_train_dataset.std)),
            header="mean,std",
            delimiter=",",
        )
        print(f"[i] Saved mean and std to: {meanstd_path}")

    stats = np.loadtxt(meanstd_path, delimiter=",", unpack=True)
    mean = stats[:, 0]
    std = stats[:, 1]

    subsample_count = args.subsample if args.subsample > 0 else 1000
    dataset = TraversabilityDataset(
        target_data_path, mean=mean, std=std, subsample=subsample_count
    )

    total_features = dataset.data.shape[1]
    if args.mode == "geom":
        features_to_keep_indexes = np.arange(min(17, total_features))
    elif args.mode == "geom+remission":
        features_to_keep_indexes = np.arange(min(29, total_features))
    else:
        features_to_keep_indexes = np.arange(total_features)

    dataset.data = dataset.data[:, features_to_keep_indexes]
    feat_len = dataset.data.shape[1]
    print(f"[i] Selected feature count: {feat_len}")

    # Initialize KAN model
    width = [feat_len, args.hidden_size, 2]
    grid = args.grid_size
    k = args.k

    print(f"[i] Initializing KAN model: width={width}, grid={grid}, k={k}")
    model = KAN(width=width, grid=grid, k=k)
    model.to(device)

    weights = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(weights)
    print("[i] Successfully loaded model weights.")

    # Library of symbolic functions
    lib = [
        "x",
        "x^2",
        "x^3",
        "x^4",
        "x^5",
        "1/x",
        "1/x^2",
        "sqrt",
        "1/sqrt(x)",
        "1/(1+x)",
        "1/(1+x^2)",
        "x/(1+abs(x))",
        "exp",
        "exp(-x^2)",
        "log(1+abs(x))",
        "log",
        "sigmoid",
        "abs",
        "sin",
        "sin(x)^2",
        "sinh",
        "cos",
        "cos(x)^2",
        "cosh",
        "tan",
        "tanh",
        "sgn",
        "arcsin",
        "arccos",
        "arctan",
        "arctanh",
    ]

    print("[i] Collecting activations and fitting symbolic functions...")
    with torch.no_grad():
        model.get_act(dataset.data.to(device))
        model.auto_symbolic(lib=lib)

    print("[i] Extracting symbolic formulas...")
    formulas = model.symbolic_formula()

    formula_script = export_formula_code(
        formulas=formulas,
        n_features=feat_len,
        decimals=args.decimals,
        func_name="kan_formula",
    )

    decimals_str = str(args.decimals).zfill(2)
    output_filename = f"kanformula_{decimals_str}.py"
    output_path = os.path.join(args.logdir, output_filename)

    with open(output_path, "w") as f:
        f.write(formula_script)

    print(f"\033[92m[✓] Successfully exported symbolic formula to: {output_path}\033[0m")


if __name__ == "__main__":
    main()

