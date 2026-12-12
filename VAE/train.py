import torch
from torch.utils.data import DataLoader
from dataset import SampleDataset
from model import VAE
import torch.nn.functional as F
import pickle

# -------- Load your data --------
data_dict = torch.load("/home/mohsen/work/yorku/datasets/PANCAN/gene_expression_RNAseq/processed/gene_expression_tensor.pt")

# -------- Dataset / Loader --------
dataset = SampleDataset(data_dict, normalize=False, log1p=False)
loader = DataLoader(dataset, batch_size=64, shuffle=True, pin_memory=True)

# -------- Model --------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = VAE(input_dim=dataset.X.shape[1], latent_dim=32).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# -------- Loss --------
def vae_loss(x, x_hat, mu, logvar, beta=1.0):
    recon = F.mse_loss(x_hat, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kl

# -------- Training --------
epochs = 200

for epoch in range(epochs):
    beta = min(1.0, epoch / 50)
    total = 0

    for x in loader:
        x = x.to(device, non_blocking=True)
        x_hat, mu, logvar = model(x)
        loss = vae_loss(x, x_hat, mu, logvar, beta)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item()

    print(f"Epoch {epoch:03d} | β={beta:.2f} | Loss {total/len(dataset):.4f}")

# -------- Save model --------
torch.save({
    "model_state": model.state_dict(),
    "mean": dataset.mean,
    "std": dataset.std,
}, "vae_model.pt")

# -------- Generate samples --------
model.eval()
with torch.no_grad():
    z = torch.randn(10, 32).to(device)
    synthetic = model.decode(z).cpu()

# Undo normalization
if dataset.mean is not None:
    synthetic = synthetic * dataset.std + dataset.mean

print("Generated synthetic samples:", synthetic.shape)
