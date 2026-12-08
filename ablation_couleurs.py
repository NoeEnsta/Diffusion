"""
ablation_couleurs.py - Ablation "cible du réseau" : prédiction du bruit (eps) contre v-prédiction.

Constat de départ : avec eps, les images générées ont des couleurs aberrantes (saturées, aléatoires).
Mesure : pour chaque image, on calcule sa couleur moyenne (R, G, B), puis
  - la moyenne de ces couleurs sur le jeu  -> doit être proche de celle du réel ;
  - leur écart-type entre images            -> dispersion des couleurs ; trop grand = couleurs aléatoires.
Les deux modèles comparés ont le même budget (mêmes steps, même seed) : seule la cible change.

  python train_ddpm.py --img_size 32 --pred eps --max_steps 1500 --sample_every 1000 --out runs/abl32_eps
  python train_ddpm.py --img_size 32 --pred v   --max_steps 1500 --sample_every 1000 --out runs/abl32_v
  python ablation_couleurs.py runs/abl32_eps runs/abl32_v
"""
import sys
from pathlib import Path

import torch

from common import NUM_CLASSES, get_device, load_eurosat, save_grid, to_float
from diffusion import Diffusion, make_unet

device = get_device()


def color_stats(x):
    """Renvoie (moyenne, écart-type entre images) des couleurs moyennes par image, arrondis."""
    per_image = x.mean(dim=(2, 3))  # [N, 3] : couleur moyenne de chaque image
    return [round(v, 3) for v in per_image.mean(0).tolist()], [round(v, 3) for v in per_image.std(0).tolist()]


for run in sys.argv[1:]:
    ck = torch.load(Path(run) / "ckpt.pt", map_location=device, weights_only=True)
    a = ck["args"]
    if run == sys.argv[1]:  # référence réelle, à la même taille d'image que les modèles
        real = to_float(load_eurosat(a["img_size"])["test_x"][:500])
        print(f"réel : moyenne RGB {color_stats(real)[0]}, dispersion {color_stats(real)[1]}")
    model = make_unet(a["img_size"], tuple(int(c) for c in a["channels"].split(","))).to(device).eval()
    model.load_state_dict(ck["ema"])
    diffusion = Diffusion(T=1000, schedule=a["schedule"], device=device, pred=a.get("pred", "eps"))
    y = torch.arange(NUM_CLASSES, device=device).repeat_interleave(25)  # 250 images, 25 par classe
    for s in [1.0, 3.0]:
        torch.manual_seed(0)  # même bruit de départ pour tous les modèles
        x = diffusion.sample_ddim(model, y, (len(y), 3, a["img_size"], a["img_size"]), steps=50, guidance=s)
        mean, disp = color_stats(x)
        print(f"{run} (pred={a.get('pred', 'eps')}, step {ck['step']}) s={s:g} : moyenne RGB {mean}, dispersion {disp}")
        # grille : 10 images par classe, une ligne par classe
        grid = x.view(NUM_CLASSES, 25, *x.shape[1:])[:, :10].reshape(-1, *x.shape[1:])
        save_grid(grid, f"figures/ablation_{Path(run).name}_s{s:g}.png", nrow=10)
