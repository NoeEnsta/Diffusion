"""
evaluate.py - Métriques chiffrées des jeux d'images générés (produits par sample.py --mode dataset).

Pour chaque fichier samples/*.pt :
  - FID (Fréchet Inception Distance) contre le split TEST réel : distance entre deux gaussiennes
    ajustées sur les features Inception-v3 (2048 dim.) des images réelles et générées.
      FID = ||mu_r - mu_g||^2 + Tr(S_r + S_g - 2 (S_r S_g)^(1/2))       (plus bas = mieux)
  - KID (Kernel Inception Distance) : même idée avec un noyau polynomial, sans biais pour les petits
    échantillons (moyenne +- écart-type sur des sous-ensembles).
  - Précision du CNN évaluateur : fraction des images générées classées dans la classe DEMANDÉE.

Références :
  - "réel train vs réel test" : FID plancher (deux échantillons de la même distribution ne donnent
    pas 0 à cause de la taille finie des échantillons) ;
  - précision du CNN sur le test réel : plafond de la précision.

  python evaluate.py                       (évalue tous les samples/*.pt)
  python evaluate.py samples/vae.pt ...    (ou une liste précise)
"""
import csv
import sys
from glob import glob
from pathlib import Path

import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

from baselines import SimpleCNN
from common import get_device, load_eurosat, set_seed, to_float

IMG_SIZE = 64
BATCH = 200

set_seed(0)
device = get_device()
data = load_eurosat(IMG_SIZE)
real_test = data["test_x"]  # 5 400 images uint8

files = sys.argv[1:] or sorted(glob("samples/*.pt"))
print("Jeux évalués :", files)

# ---------------------------------------------------------------- métriques (features réelles calculées une seule fois)
# normalize=False : les images sont données en uint8 [0, 255], comme attendu par l'Inception de torch-fidelity
fid = FrechetInceptionDistance(feature=2048, reset_real_features=False, normalize=False).to(device)
kid = KernelInceptionDistance(subset_size=1000, reset_real_features=False, normalize=False).to(device)
for i in range(0, len(real_test), BATCH):
    batch = real_test[i:i + BATCH].to(device)
    fid.update(batch, real=True)
    kid.update(batch, real=True)

ck = torch.load(f"runs/classifier{IMG_SIZE}/clf.pt", map_location=device, weights_only=True)
clf = SimpleCNN().to(device).eval()
clf.load_state_dict(ck["model"])


@torch.no_grad()
def classifier_accuracy(x_uint8, y):
    correct = 0
    for i in range(0, len(x_uint8), BATCH):
        pred = clf(to_float(x_uint8[i:i + BATCH].to(device))).argmax(1)
        correct += (pred.cpu() == y[i:i + BATCH]).sum().item()
    return correct / len(y)


def evaluate(name, x_uint8, y, seconds=None):
    fid.reset()  # vide seulement les features "générées" (les réelles sont conservées)
    kid.reset()
    for i in range(0, len(x_uint8), BATCH):
        batch = x_uint8[i:i + BATCH].to(device)
        fid.update(batch, real=False)
        kid.update(batch, real=False)
    kid.subset_size = min(1000, len(x_uint8))  # le KID tire des sous-ensembles de cette taille
    kid_mean, kid_std = kid.compute()
    row = {
        "modele": name,
        "n_images": len(x_uint8),
        "FID": round(fid.compute().item(), 2),
        "KID_x1000": f"{kid_mean.item() * 1000:.2f} ± {kid_std.item() * 1000:.2f}",
        "precision_CNN": round(classifier_accuracy(x_uint8, y), 4),
        "ms_par_image": round(seconds / len(x_uint8) * 1000, 1) if seconds else "",
    }
    print(row, flush=True)
    return row


rows = []
# Référence : un échantillon réel du TRAIN contre le TEST, avec AUTANT d'images que les jeux générés
# (le FID est biaisé par la taille d'échantillon : il faut la même taille pour comparer équitablement)
n_ref = len(torch.load(files[0], weights_only=True)["y"]) if files else len(real_test)
idx = torch.randperm(len(data["train_x"]))[:n_ref]
rows.append(evaluate("réel (train) vs réel (test)", data["train_x"][idx], data["train_y"][idx]))
for f in files:
    s = torch.load(f, weights_only=True)
    rows.append(evaluate(Path(f).stem, s["x"], s["y"], s.get("seconds")))

# ---------------------------------------------------------------- tableaux CSV + markdown
Path("results").mkdir(exist_ok=True)
with open("results/metrics.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with open("results/metrics.md", "w", encoding="utf-8") as f:
    keys = list(rows[0].keys())
    f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
    for r in rows:
        f.write("| " + " | ".join(str(r[k]) for k in keys) + " |\n")
    f.write(f"\nPrécision du CNN sur le test réel (plafond) : {ck['test_acc']:.4f}\n")
print(open("results/metrics.md", encoding="utf-8").read())
