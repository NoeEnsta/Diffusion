"""
sample.py - Génération d'images à partir d'un checkpoint (DDPM ou VAE).

Modes (--mode) :
  grid     : une grille par valeur de guidance s (une ligne par classe)       -> figures/
  dataset  : N images par classe pour les métriques, sauvegardées en .pt      -> samples/
  gif      : animation de la trajectoire de débruitage                        -> figures/
  compare  : DDPM 1000 pas vs DDIM 50 pas (temps par image + grilles)         -> figures/

Exemples :
  python sample.py --ckpt runs/ddpm64/ckpt.pt --mode grid --guidance 1 2 3 5
  python sample.py --ckpt runs/ddpm64/ckpt.pt --mode dataset --n_per_class 500 --guidance 3
  python sample.py --ckpt runs/vae64/vae.pt --mode dataset --n_per_class 500
"""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from baselines import CVAE
from common import NUM_CLASSES, get_device, load_eurosat, save_grid, set_seed, to_uint8
from diffusion import Diffusion, make_unet

p = argparse.ArgumentParser()
p.add_argument("--ckpt", type=str, required=True)
p.add_argument("--mode", type=str, default="grid", choices=["grid", "dataset", "gif", "compare"])
p.add_argument("--guidance", type=float, nargs="+", default=[3.0], help="valeur(s) de s (DDPM uniquement)")
p.add_argument("--sampler", type=str, default="ddim", choices=["ddim", "ddpm"])
p.add_argument("--steps", type=int, default=50, help="nombre de pas DDIM")
p.add_argument("--eta", type=float, default=0.0)
p.add_argument("--n_per_class", type=int, default=500, help="mode dataset : images par classe")
p.add_argument("--batch_size", type=int, default=250)
p.add_argument("--pause_s", type=float, default=0, help="pause entre deux batchs (limite la chauffe du GPU)")
p.add_argument("--name", type=str, default=None, help="nom des fichiers de sortie (défaut : déduit des options)")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

device = get_device()
Path("figures").mkdir(exist_ok=True)
Path("samples").mkdir(exist_ok=True)
classes = load_eurosat(64)["classes"]

# ---------------------------------------------------------------- chargement du modèle
ck = torch.load(args.ckpt, map_location=device, weights_only=True)
is_vae = "z_dim" in ck["args"]
img_size = ck["args"]["img_size"]
if is_vae:
    model = CVAE(img_size, ck["args"]["z_dim"]).to(device).eval()
    model.load_state_dict(ck["model"])
    print("Modèle : CVAE")
else:
    channels = tuple(int(c) for c in ck["args"]["channels"].split(","))
    model = make_unet(img_size, channels).to(device).eval()
    model.load_state_dict(ck["ema"])  # on génère toujours avec les poids EMA
    diffusion = Diffusion(T=1000, schedule=ck["args"]["schedule"], device=device,
                          pred=ck["args"].get("pred", "eps"))  # anciens checkpoints : eps
    print(f"Modèle : DDPM (step {ck['step']}, epoch {ck['epoch']})")
shape = lambda n: (n, 3, img_size, img_size)


def generate(y, guidance, sampler=args.sampler, steps=args.steps):
    """Génère une image par label de y, en float [-1, 1]."""
    if is_vae:
        return model.sample(y)
    if sampler == "ddpm":
        return diffusion.sample_ddpm(model, y, shape(len(y)), guidance=guidance)
    return diffusion.sample_ddim(model, y, shape(len(y)), steps=steps, eta=args.eta, guidance=guidance)


def tag(g):
    """Nom court décrivant le réglage, ex. 'ddim50_s3'."""
    if is_vae:
        return "vae"
    return f"{args.sampler}{args.steps if args.sampler == 'ddim' else 1000}_s{g:g}"


n_grid = 8
y_grid = torch.arange(NUM_CLASSES, device=device).repeat_interleave(n_grid)  # une ligne par classe

# ---------------------------------------------------------------- modes
if args.mode == "grid":
    for g in args.guidance:
        set_seed(args.seed)  # même bruit de départ pour toutes les valeurs de s : comparaison équitable
        x = generate(y_grid, g)
        path = f"figures/grid_{args.name or tag(g)}.png"
        save_grid(x, path, nrow=n_grid)
        print(f"-> {path}")
    print("Lignes (de haut en bas) :", ", ".join(classes))

elif args.mode == "dataset":
    # Jeu équilibré : n_per_class images de chaque classe, stockées en uint8 comme le jeu réel
    for g in args.guidance:
        set_seed(args.seed)
        y_all = torch.arange(NUM_CLASSES, device=device).repeat_interleave(args.n_per_class)
        xs = []
        t0, t_pause = time.time(), 0.0
        for i in range(0, len(y_all), args.batch_size):
            xs.append(to_uint8(generate(y_all[i:i + args.batch_size], g)).cpu())
            print(f"  {i + len(xs[-1])}/{len(y_all)} images ({time.time() - t0:.0f} s)", flush=True)
            time.sleep(args.pause_s)  # le temps de pause est exclu du temps de génération (voir t_pause)
            t_pause += args.pause_s
        path = f"samples/{args.name or tag(g)}.pt"
        torch.save({"x": torch.cat(xs), "y": y_all.cpu(), "seconds": time.time() - t0 - t_pause}, path)
        print(f"-> {path} ({time.time() - t0:.0f} s)")

elif args.mode == "gif":
    # Trajectoire de débruitage : une image par classe, DDPM 1000 pas, une frame tous les 20 pas
    assert not is_vae, "le GIF n'a de sens que pour la diffusion"
    set_seed(args.seed)
    y = torch.arange(NUM_CLASSES, device=device)
    g = args.guidance[0]
    if args.sampler == "ddpm":
        _, traj = diffusion.sample_ddpm(model, y, shape(len(y)), guidance=g, traj_every=20)
    else:
        _, traj = diffusion.sample_ddim(model, y, shape(len(y)), steps=args.steps, guidance=g, traj_every=1)
    frames = []
    for x in traj:  # chaque frame : les 10 classes côte à côte, agrandies x2
        row = to_uint8(torch.cat(list(x), dim=2)).permute(1, 2, 0).cpu().numpy()
        img = Image.fromarray(row)
        frames.append(img.resize((img.width * 2, img.height * 2), Image.NEAREST))
    frames += [frames[-1]] * 15  # pause sur l'image finale
    path = f"figures/denoising_{tag(g)}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=60, loop=0)
    frames[-1].save(path.replace(".gif", "_final.png"))
    print(f"-> {path} ({len(traj)} étapes)")

elif args.mode == "compare":
    # Même bruit de départ, même guidance : DDPM (1000 évaluations du réseau) vs DDIM (50)
    assert not is_vae
    g = args.guidance[0]
    for sampler, steps in [("ddpm", 1000), ("ddim", args.steps)]:
        set_seed(args.seed)
        torch.cuda.synchronize()
        t0 = time.time()
        x = generate(y_grid, g, sampler=sampler, steps=steps)
        torch.cuda.synchronize()
        dt = time.time() - t0
        name = f"{sampler}{steps}_s{g:g}"
        save_grid(x, f"figures/compare_{name}.png", nrow=n_grid)
        print(f"{name} : {dt:.1f} s pour {len(y_grid)} images ({dt / len(y_grid) * 1000:.0f} ms/image)")
