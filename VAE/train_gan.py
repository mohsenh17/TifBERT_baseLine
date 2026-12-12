import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import SampleDataset
from model_gan import Generator, Discriminator
import pickle

# -------- Load data --------
data_dict = torch.load("/home/mohsen/work/yorku/datasets/PANCAN/gene_expression_RNAseq/processed/gene_expression_tensor.pt")


dataset = SampleDataset(data_dict, normalize=False, log1p=False)
loader = DataLoader(dataset, batch_size=64, shuffle=True, pin_memory=True)

# -------- Config --------
device = "cuda" if torch.cuda.is_available() else "cpu"
latent_dim = 128

G = Generator(latent_dim=latent_dim, output_dim=dataset.X.shape[1]).to(device)
D = Discriminator(input_dim=dataset.X.shape[1]).to(device)

opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

# -------- Training --------
epochs = 200

for epoch in range(epochs):
    for x in loader:
        x = x.to(device)

        # --- Train Discriminator ---
        z = torch.randn(x.size(0), latent_dim, device=device)
        fake = G(z).detach()

        d_real = D(x)
        d_fake = D(fake)

        loss_D = (
            F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real)) +
            F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake))
        )

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # --- Train Generator ---
        z = torch.randn(x.size(0), latent_dim, device=device)
        fake = G(z)
        d_fake = D(fake)

        loss_G = F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

    print(f"Epoch {epoch:03d} | D {loss_D.item():.4f} | G {loss_G.item():.4f}")

# -------- Save --------
torch.save(G.state_dict(), "gan_generator.pt")
torch.save(D.state_dict(), "gan_discriminator.pt")
