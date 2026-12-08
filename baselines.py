"""
baselines.py - Modèles "simples" du projet :
  - SimpleCNN : classifieur utilisé comme ÉVALUATEUR (reconnaît-il la classe demandée sur les images générées ?)
  - CVAE      : VAE conditionnel convolutif, la méthode générative de RÉFÉRENCE à laquelle on compare le DDPM.

Les deux fonctionnent en 32x32 et en 64x64 (4 réductions de résolution par 2).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import NUM_CLASSES


# ====================================================================== classifieur évaluateur
def conv_block(c_in, c_out):
    """Bloc conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2 (divise la résolution par 2)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """4 blocs conv-BN-ReLU-maxpool, puis moyenne globale et couche linéaire. Entrée en [-1, 1]."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256))
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        h = self.features(x).mean(dim=(2, 3))  # moyenne globale : indépendant de la taille d'image
        return self.fc(self.dropout(h))


# ====================================================================== VAE conditionnel
class CVAE(nn.Module):
    """VAE conditionnel (Kingma & Welling 2014 ; Sohn et al. 2015).

    Encodeur q(z | x, y) : l'image + la classe (one-hot étalée en 10 cartes constantes) -> (mu, log sigma^2).
    Décodeur p(x | z, y) : [z, one-hot(y)] -> image.
    Génération : z ~ N(0, I), puis décodage avec la classe voulue.
    """

    def __init__(self, img_size=64, z_dim=128):
        super().__init__()
        self.z_dim = z_dim
        self.s = img_size // 16  # résolution après 4 réductions par 2 (4 en 64x64, 2 en 32x32)
        ch = [32, 64, 128, 256]

        layers, c_in = [], 3 + NUM_CLASSES
        for c in ch:  # chaque conv de stride 2 divise la résolution par 2
            layers += [nn.Conv2d(c_in, c, 4, stride=2, padding=1), nn.BatchNorm2d(c), nn.LeakyReLU(0.2)]
            c_in = c
        self.encoder = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(256 * self.s * self.s, z_dim)
        self.fc_logvar = nn.Linear(256 * self.s * self.s, z_dim)

        self.fc_dec = nn.Linear(z_dim + NUM_CLASSES, 256 * self.s * self.s)
        layers = []
        for c_in, c_out in [(256, 128), (128, 64), (64, 32)]:  # chaque conv transposée double la résolution
            layers += [nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2)]
        layers += [nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Tanh()]  # sortie dans [-1, 1]
        self.decoder = nn.Sequential(*layers)

    def encode(self, x, y):
        onehot = F.one_hot(y, NUM_CLASSES).float()
        cond_maps = onehot[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = self.encoder(torch.cat([x, cond_maps], dim=1)).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z, y):
        onehot = F.one_hot(y, NUM_CLASSES).float()
        h = self.fc_dec(torch.cat([z, onehot], dim=1)).view(-1, 256, self.s, self.s)
        return self.decoder(h)

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        # Astuce de reparamétrisation : z = mu + sigma * eps, dérivable par rapport à mu et sigma
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z, y), mu, logvar

    @torch.no_grad()
    def sample(self, y):
        z = torch.randn(len(y), self.z_dim, device=y.device)
        return self.decode(z, y)


def vae_loss(x_rec, x, mu, logvar, beta=1.0):
    """- ELBO (par image) = reconstruction + beta * KL( q(z|x,y) || N(0, I) ).
    Reconstruction : erreur quadratique sommée sur les pixels (vraisemblance gaussienne).
    KL en forme fermée : -1/2 * sum(1 + log sigma^2 - mu^2 - sigma^2)."""
    rec = F.mse_loss(x_rec, x, reduction="sum") / x.shape[0]
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape[0]
    return rec + beta * kl, rec, kl
