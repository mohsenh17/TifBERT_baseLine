import torch
from model_gan import Generator

device = "cuda" if torch.cuda.is_available() else "cpu"

latent_dim = 128
N = 400

G = Generator(latent_dim=latent_dim, output_dim=9932).to(device)
G.load_state_dict(torch.load("gan_generator.pt", map_location=device))
G.eval()

with torch.no_grad():
    z = torch.randn(N, latent_dim).to(device)
    synthetic = G(z).cpu()

torch.save({"synthetic_samples": synthetic}, "synthetic_400_gan.pt")
print("Generated:", synthetic.shape)
