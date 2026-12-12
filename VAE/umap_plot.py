import torch
import umap.umap_ as umap
import matplotlib.pyplot as plt
import numpy as np
import pickle

# -------- Load real data --------
data_dict = torch.load("/home/mohsen/work/yorku/datasets/PANCAN/gene_expression_RNAseq/processed/gene_expression_tensor.pt")

real = data_dict["tensor"][:, :, 0].T.float().numpy()   # [8000, 9932]

# -------- Load synthetic data --------
synthetic = torch.load("synthetic_400_gan.pt")["synthetic_samples"].numpy()  # [400, 9932]

# -------- Subsample real for visualization (optional) --------
idx = np.random.choice(len(real), size=1000, replace=False)
real_sub = real[idx]

# -------- Combine --------
X = np.vstack([real_sub, synthetic])
labels = np.array([0]*len(real_sub) + [1]*len(synthetic))  # 0=real, 1=synthetic

# -------- UMAP --------
reducer = umap.UMAP(n_components=2, random_state=42)

emb = reducer.fit_transform(X)

# -------- Plot --------
plt.figure(figsize=(7, 6))
plt.scatter(emb[labels == 0, 0], emb[labels == 0, 1], s=10, alpha=0.4, label="Real")
plt.scatter(emb[labels == 1, 0], emb[labels == 1, 1], s=30, alpha=0.8, label="Synthetic")
plt.legend()
plt.title("UMAP of real vs synthetic samples")
plt.tight_layout()
plt.savefig("umap_gan.pdf")
plt.show()
