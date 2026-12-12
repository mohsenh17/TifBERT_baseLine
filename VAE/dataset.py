import torch
from torch.utils.data import Dataset

class SampleDataset(Dataset):
    def __init__(self, data_dict, normalize=False, log1p=False):
        """
        data_dict["tensor"]: [genes, samples, 5]
        """
        X = data_dict["tensor"][:, :, 0].T.float()  # [samples, genes]

        if log1p:
            X = torch.log1p(X)

        if normalize:
            self.mean = X.mean(0)
            self.std = X.std(0) + 1e-6
            X = (X - self.mean) / self.std
        else:
            self.mean = None
            self.std = None

        self.X = X

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx]
