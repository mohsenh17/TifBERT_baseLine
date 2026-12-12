import torch
from model import VAE

# -------- Config --------
MODEL_PATH = "vae_model.pt"
N_SAMPLES = 400
LATENT_DIM = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------- Load checkpoint --------
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

mean = ckpt.get("mean", None)
std = ckpt.get("std", None)

# Infer input dimension
if mean is not None:
    input_dim = mean.shape[0]
else:
    # fallback: load from model weight
    input_dim = ckpt["model_state"]["enc1.weight"].shape[1]

model = VAE(input_dim=input_dim, latent_dim=LATENT_DIM).to(DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()

# -------- Generate --------
with torch.no_grad():
    z = torch.randn(N_SAMPLES, LATENT_DIM).to(DEVICE)
    synthetic = model.decode(z).cpu()

# -------- No inverse transform --------
# because normalize=False and log1p=False during training

torch.save({"synthetic_samples": synthetic}, "synthetic_400.pt")

print("Generated:", synthetic.shape)
