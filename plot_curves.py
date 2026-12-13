"""
plot_curves.py - Courbes d'apprentissage (CPU uniquement) -> figures/loss_ddpm.png, figures/loss_vae.png

  python plot_curves.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on écrit directement des fichiers PNG
import matplotlib.pyplot as plt

Path("figures").mkdir(exist_ok=True)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        # Une extinction brutale du PC peut laisser des octets NUL dans le fichier : on ignore ces lignes
        lines = [line for line in f if "\0" not in line]
    return list(csv.DictReader(lines))


# DDPM : loss MSE sur le bruit, moyennée par paquets de 50 steps
# (après une reprise sur checkpoint, certains steps apparaissent deux fois : on garde la dernière valeur)
by_step = {int(r["step"]): float(r["loss"]) for r in read_csv("runs/ddpm64/loss.csv")}
steps = sorted(by_step)
loss = [by_step[s] for s in steps]
plt.figure(figsize=(6, 3.5))
plt.plot(steps, loss, lw=1)
plt.yscale("log")
plt.xlabel("step")
plt.ylabel("MSE sur la cible du réseau (v ou ε)  (échelle log)")
plt.title("DDPM : loss d'entraînement")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/loss_ddpm.png", dpi=150)

# VAE : reconstruction et KL par epoch
rows = read_csv("runs/vae64/loss.csv")
epochs = [int(r["epoch"]) for r in rows]
plt.figure(figsize=(6, 3.5))
plt.plot(epochs, [float(r["rec"]) for r in rows], label="reconstruction")
plt.plot(epochs, [float(r["kl"]) for r in rows], label="KL")
plt.xlabel("epoch")
plt.ylabel("par image")
plt.title("CVAE : termes de la loss (−ELBO)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/loss_vae.png", dpi=150)
print("-> figures/loss_ddpm.png, figures/loss_vae.png")
