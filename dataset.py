import numpy as np
import torch
#Dataset
from torch.utils.data import Dataset
import os
dtype = torch.float32

class TraversabilityDataset(Dataset):
    
    def prepare_data(self, filepath, tot_samples=10000, mean=None, std=None, seed=42):
        assert os.path.exists(filepath), f"File {filepath} does not exist"

        data = np.fromfile(filepath, dtype=np.float32).reshape(-1, 37)


        if mean is None:
            assert std is None, "If mean is None, std must also be None"
            mean = data[:, :-1].astype(np.float64).mean(axis=0)
            std = data[:, :-1].astype(np.float64).std(axis=0)

        if tot_samples>0:
            np.random.seed(42)
            sample_indices = np.random.choice(data.shape[0], size=min(data.shape[0], tot_samples), replace=False)
            data = data[sample_indices]

        X = data[:, :-1]
        y = data[:, -1]

        if "eastpark" not in filepath:
            print("warning: dataset has more than 29 features, keeping only the first 29 features")
            X = X[:, :29]  # Keep only the* first 20 features
            mean = mean[:29]
            std = std[:29]

        # assert (np.abs(mean) > 1e-3).all(), "Mean values are too close to zero, which may indicate an issue with the data or preprocessing."
        # assert (std > 1e-3).all(), "Standard deviation values are too close to zero, which may indicate an issue with the data or preprocessing."

        # Standardize the features
        X = (X - mean) / std

        # Convert labels from -1, 1 to 0, 1
        y = (y + 1) / 2

        # Convert to PyTorch tensors
        X = torch.tensor(X, dtype=dtype)#.cuda()
        y = torch.tensor(y, dtype=dtype).long()#.cuda()
        return X, y, mean, std
    
    def __init__(self, dataset_path, mean=None, std=None,  subsample=-1, seed=42):
        self.data, self.labels, self.mean, self.std = self.prepare_data(dataset_path, tot_samples=subsample, mean=mean, std=std)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        features, label = self.data[idx], self.labels[idx]
        return features, label
    
    
def prepare_data(filepath, seed=42):
    assert os.path.exists(filepath), f"File {filepath} does not exist"

    data = np.fromfile(filepath, dtype=np.float32).reshape(-1, 37)

    # split data in train and valid, 80% train, 20% valid
    np.random.seed(seed)
    tot_idxs = np.arange(data.shape[0])
    # shuffle
    np.random.shuffle(tot_idxs)
    data_train = data[tot_idxs[:int(0.8*len(tot_idxs))]]
    data_valid = data[tot_idxs[int(0.8*len(tot_idxs)):]]

    X_train = data_train[:, :-1]
    y_train = data_train[:, -1]

    X_valid = data_valid[:, :-1]
    y_valid = data_valid[:, -1]

    X_train = X_train[:, :29]
    X_valid = X_valid[:, :29]

    mean = X_train.astype(np.float64).mean(axis=0)
    std = X_train.astype(np.float64).std(axis=0)

    # assert (np.abs(mean) > 1e-6).all(), "Mean values are too close to zero, which may indicate an issue with the data or preprocessing."
    # assert (std > 1e-3).all(), "Standard deviation values are too close to zero, which may indicate an issue with the data or preprocessing."

    # Standardize the features
    X_train = (X_train - mean) / std
    X_valid = (X_valid - mean) / std

    # Convert labels from -1, 1 to 0, 1
    y_train = (y_train + 1) / 2
    y_valid = (y_valid + 1) / 2

    # Convert to PyTorch tensors
    X_train = torch.tensor(X_train, dtype=dtype).cuda()
    y_train = torch.tensor(y_train, dtype=dtype).long().cuda()

    X_valid = torch.tensor(X_valid, dtype=dtype).cuda()
    y_valid = torch.tensor(y_valid, dtype=dtype).long().cuda()


    return X_train, y_train, X_valid, y_valid, mean, std
    
class TraversabilityDatasetTrainValid(Dataset):
    
    def __init__(self, data, labels, mean, std, subsample=-1):
        self.data = data
        self.labels = labels
        self.mean = mean
        self.std = std

        if subsample>0:
            np.random.seed(42)
            sample_indices = np.random.choice(self.data.shape[0], size=min(self.data.shape[0], subsample), replace=False)
            self.data = self.data[sample_indices]
            self.labels = self.labels[sample_indices]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        features, label = self.data[idx], self.labels[idx]
        return features, label