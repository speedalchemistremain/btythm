# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA, KernelPCA
import matplotlib.pyplot as plt

# Generate synthetic vol surface time series
def generate_vol_surface_ts(n_days=500, n_k=20, n_tau=6, seed=42):
    """ Generate synthetic daily vol surfaces using SVI with random params """
    np.random.seed(seed)
    k_grid = np.linspace(-0.4, 0.3, n_k)
    tau_grid = np.array([1/12, 2/12, 3/12, 6/12, 1.0, 2.0])

    # Random walk in SVI parameters
    a_path = 0.010 + np.cumsum(np.random.normal(0, 0.001, n_days))
    b_path = 0.100 + np.cumsum(np.random.normal(0, 0.002, n_days))
    rho_path = -0.70 + np.cumsum(np.random.normal(0, 0.010, n_days))

    b_path = np.clip(b_path, 0.01, 0.30)
    rho_path = np.clip(rho_path, -0.99, -0.01)

    surfaces = []
    for i in range(n_days):
        surface = np.zeros((n_tau, n_k))
        for j, tau in enumerate(tau_grid):
            a = max(a_path[i] * tau, 1e-4)
            b = b_path[i]
            rho = rho_path[i]
            m, sigma = 0.01, 0.15
            w = a + b * (rho * (k_grid - m) + np.sqrt((k_grid - m)**2 + sigma**2))
            surface[j, :] = np.sqrt(np.maximum(w / tau, 1e-6))
        surfaces.append(surface.flatten())

    return np.array(surfaces), k_grid, tau_grid

X, k_grid, tau_grid = generate_vol_surface_ts(n_days=500)
print(f"Surface matrix shape: {X.shape}") # (500, 120)

# Linear PCA
pca = PCA(n_components=10)
X_pca = pca.fit_transform(X)
explained_var = np.cumsum(pca.explained_variance_ratio_)
print(f"\nPCA explained variance:")
for i, ev in enumerate(explained_var[:6], 1):
    print(f" {i} components : {ev * 100:.2f}%")

# VAE embedding
class VolSurfaceVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=4, hidden=64):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu_layer = nn.Linear(hidden, latent_dim)
        self.logvar_layer = nn.Linear(hidden, latent_dim)
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, input_dim), nn.Softplus() # vols > 0
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu_layer(h), self.logvar_layer(h)

    def reparameterise(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterise(mu, logvar)
        return self.decode(z), mu, logvar

    def elbo_loss(self, x, recon, mu, logvar, beta=1.0):
        recon_loss = nn.functional.mse_loss(recon, x, reduction='mean')
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + beta * kl_loss, recon_loss, kl_loss

# Training
X_tensor = torch.FloatTensor(X)
vae = VolSurfaceVAE(input_dim=X.shape[1], latent_dim=4)
optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)

for epoch in range(200):
    optimizer.zero_grad()
    recon, mu, logvar = vae(X_tensor)
    loss, rl, kl = vae.elbo_loss(X_tensor, recon, mu, logvar, beta=0.1)
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item():.5f}, Recon = {rl.item():.5f}, KL = {kl.item():.5f}")

with torch.no_grad():
    mu_vae, _ = vae.encode(X_tensor)
    X_vae = mu_vae.numpy()

print(f"\nPCA latent shape: {X_pca.shape}") # (500, 10)
print(f"VAE latent shape: {X_vae.shape}") # (500, 4)

