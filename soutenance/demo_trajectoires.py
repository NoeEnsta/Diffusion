"""
demo_trajectoires.py - Données de la démo de soutenance : enregistre la trajectoire complète de génération,
c'est-à-dire l'image bruitée x_t ET l'image finale prédite x0_pred à chaque pas, en DDPM (1000 pas) et en
DDIM (50 pas), pour une image par classe.

À lancer depuis la racine du projet, sur la machine qui a le checkpoint (quelques secondes sur GPU) :
  python soutenance/demo_trajectoires.py --ckpt runs/ddpm64/ckpt.pt
  python soutenance/demo_trajectoires.py --ckpt runs/ddpm64/ckpt.pt --ckpt_eps runs/<modele_eps>/ckpt.pt

Sorties dans soutenance/demo/ (lues par demo.html) :
  traj_<nom>_xt.png, traj_<nom>_x0.png : une ligne de 10 images (une par classe) par pas enregistré ;
  trajectoires.js                      : les instants t et les temps mesurés.

Les boucles reprennent exactement celles de diffusion.py (sample_ddpm et sample_ddim), avec en plus
l'enregistrement de x0_pred : diffusion.py n'est pas modifié.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pour importer common et diffusion
from common import NUM_CLASSES, get_device, set_seed, to_uint8
from diffusion import Diffusion, make_unet

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]

p = argparse.ArgumentParser()
p.add_argument("--ckpt", type=str, default="runs/ddpm64/ckpt.pt", help="modèle final (v-prédiction)")
p.add_argument("--ckpt_eps", type=str, default=None, help="optionnel : premier modèle (prédiction de eps)")
p.add_argument("--guidance", type=float, default=3.0)
p.add_argument("--every", type=int, default=10, help="DDPM : un pas enregistré tous les N pas")
p.add_argument("--seed", type=int, default=0, help="0 : même bruit de départ que le GIF de sample.py")
p.add_argument("--out", type=str, default="soutenance/demo")
args = p.parse_args()

device = get_device()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
y = torch.arange(NUM_CLASSES, device=device)  # une image par classe


def load(ckpt_path):
    """Reconstruit le UNet depuis les args du checkpoint et charge les poids EMA (comme sample.py)."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    a = ck["args"]
    model = make_unet(a["img_size"], tuple(int(c) for c in a["channels"].split(","))).to(device).eval()
    model.load_state_dict(ck["ema"])
    diffusion = Diffusion(T=1000, schedule=a["schedule"], device=device, pred=a.get("pred", "eps"))
    print(f"{ckpt_path} : pred={diffusion.pred}, step {ck['step']}")
    return model, diffusion, a["img_size"]


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def run_ddpm(model, diffusion, size, record=True):
    """Comme Diffusion.sample_ddpm. Renvoie (liste des t, liste des x_t, liste des x0_pred)."""
    set_seed(args.seed)
    x = torch.randn((NUM_CLASSES, 3, size, size), device=device)
    ts, xts, x0s = [], [], []
    for t in reversed(range(diffusion.T)):
        out_net = diffusion.model_output(model, x, t, y, args.guidance)
        x0 = diffusion.predict_x0(x, t, out_net)
        if record and ((diffusion.T - 1 - t) % args.every == 0):
            ts.append(t); xts.append(to_uint8(x).cpu()); x0s.append(to_uint8(x0).cpu())
        mean = diffusion.post_coef_x0[t] * x0 + diffusion.post_coef_xt[t] * x
        x = mean + diffusion.post_var[t].sqrt() * torch.randn_like(x) if t > 0 else mean
    ts.append(-1); xts.append(to_uint8(x).cpu()); x0s.append(to_uint8(x).cpu())  # -1 : image finale
    return ts, xts, x0s


@torch.no_grad()
def run_ddim(model, diffusion, size, steps=50, record=True):
    """Comme Diffusion.sample_ddim avec eta = 0 (déterministe)."""
    set_seed(args.seed)
    seq = torch.linspace(diffusion.T - 1, 0, steps).round().long().tolist()
    x = torch.randn((NUM_CLASSES, 3, size, size), device=device)
    ts, xts, x0s = [], [], []
    for i, t in enumerate(seq):
        out_net = diffusion.model_output(model, x, t, y, args.guidance)
        x0 = diffusion.predict_x0(x, t, out_net)
        if record:
            ts.append(t); xts.append(to_uint8(x).cpu()); x0s.append(to_uint8(x0).cpu())
        ab = diffusion.alpha_bar[t]
        ab_prev = diffusion.alpha_bar[seq[i + 1]] if i + 1 < len(seq) else torch.tensor(1.0, device=device)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    ts.append(-1); xts.append(to_uint8(x).cpu()); x0s.append(to_uint8(x).cpu())
    return ts, xts, x0s


def timed(fn, *a):
    """Temps d'une génération SANS enregistrement (les copies vers le CPU fausseraient le chrono)."""
    fn(*a, record=False)  # chauffe (allocations, noyaux cuDNN)
    sync()
    t0 = time.time()
    fn(*a, record=False)
    sync()
    return (time.time() - t0) * 1000


def save_sprite(frames, path):
    """Une ligne par pas enregistré : les 10 images côte à côte. frames : liste de [10, 3, H, W] uint8."""
    rows = [torch.cat(list(f), dim=2) for f in frames]  # [3, H, 10 W]
    sheet = torch.cat(rows, dim=1).permute(1, 2, 0).numpy()  # [N H, 10 W, 3]
    Image.fromarray(sheet).save(path, optimize=True)


meta = {"classes": CLASSES, "guidance": args.guidance, "seed": args.seed, "device": str(torch.cuda.get_device_name(0)
        if device.type == "cuda" else "cpu"), "runs": {}}


def export(name, ts, xts, x0s, ms_total, steps):
    save_sprite(xts, out / f"traj_{name}_xt.png")
    save_sprite(x0s, out / f"traj_{name}_x0.png")
    meta["runs"][name] = {"t": ts, "size": xts[0].shape[-1], "steps": steps, "ms_total": round(ms_total, 1),
                          "xt": f"traj_{name}_xt.png", "x0": f"traj_{name}_x0.png"}
    print(f"-> {name} : {len(ts)} pas enregistrés, {ms_total:.0f} ms pour {NUM_CLASSES} images ({steps} pas)")


model, diffusion, size = load(args.ckpt)
export("ddpm", *run_ddpm(model, diffusion, size), timed(run_ddpm, model, diffusion, size), diffusion.T)
export("ddim", *run_ddim(model, diffusion, size), timed(run_ddim, model, diffusion, size), 50)

if args.ckpt_eps:
    model, diffusion, size = load(args.ckpt_eps)
    export("eps_ddpm", *run_ddpm(model, diffusion, size), timed(run_ddpm, model, diffusion, size), diffusion.T)

# Fichier .js plutôt que .json : un navigateur refuse de lire un .json local ouvert en file://
(out / "trajectoires.js").write_text("window.TRAJ = " + json.dumps(meta, indent=1) + ";\n", encoding="utf-8")
print(f"-> {out / 'trajectoires.js'}")
