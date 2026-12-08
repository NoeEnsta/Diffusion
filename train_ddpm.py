"""
train_ddpm.py - Entraînement du DDPM conditionnel (classifier-free guidance) sur EuroSAT.

Exemples :
  python train_ddpm.py --img_size 32 --max_steps 300 --out runs/smoke      (test de fumée)
  python train_ddpm.py --img_size 64 --max_minutes 90 --out runs/ddpm64    (entraînement long)

Sorties dans --out : loss.csv, samples/epoch_XXX.png, ckpt.pt (dernier checkpoint, reprise auto).
"""
import argparse
import copy
import csv
import time
from pathlib import Path

import torch

from common import NUM_CLASSES, batch_iterator, get_device, load_eurosat, save_grid, set_seed
from diffusion import Diffusion, make_unet

p = argparse.ArgumentParser()
p.add_argument("--img_size", type=int, default=64, choices=[32, 64])
p.add_argument("--channels", type=str, default="32,64,128,256", help="largeur des 4 niveaux du UNet")
p.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "linear"])
p.add_argument("--pred", type=str, default="v", choices=["eps", "v"], help="cible du réseau : bruit eps ou v-prédiction")
p.add_argument("--batch_size", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--warmup", type=int, default=500, help="nombre de steps de montée linéaire du lr")
p.add_argument("--ema_decay", type=float, default=0.999)
p.add_argument("--epochs", type=int, default=1000)
p.add_argument("--sample_every", type=int, default=5, help="grille d'échantillons tous les N epochs")
p.add_argument("--max_minutes", type=float, default=0, help="arrêt propre après ce temps (0 = pas de limite)")
p.add_argument("--max_steps", type=int, default=0, help="arrêt après ce nombre de steps (tests rapides)")
p.add_argument("--pause_ms", type=float, default=0, help="pause après chaque step pour limiter la chauffe du GPU (portable)")
p.add_argument("--out", type=str, default="runs/ddpm64")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

set_seed(args.seed)
device = get_device()
out = Path(args.out)
(out / "samples").mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- données (entièrement en VRAM)
data = load_eurosat(args.img_size)
train_x = data["train_x"].to(device)  # uint8 : 21 600 x 3 x 64 x 64 = 265 Mo
train_y = data["train_y"].to(device)
steps_per_epoch = len(train_x) // args.batch_size

# ---------------------------------------------------------------- modèle, EMA, optimiseur
channels = tuple(int(c) for c in args.channels.split(","))
model = make_unet(args.img_size, channels).to(device)
ema = copy.deepcopy(model).eval().requires_grad_(False)  # copie moyennée des poids, utilisée pour générer
print(f"UNet : {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M paramètres")

diffusion = Diffusion(T=1000, schedule=args.schedule, device=device, pred=args.pred)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
# Warmup : le lr monte linéairement de 0 à args.lr pendant `warmup` steps, puis reste constant
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))

# ---------------------------------------------------------------- reprise éventuelle
ckpt_path = out / "ckpt.pt"
step, start_epoch = 0, 0
if ckpt_path.exists():
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    for key in ["pred", "channels", "schedule", "img_size"]:  # une reprise doit garder le même modèle et la même cible
        old = ck["args"].get(key, "eps" if key == "pred" else None)
        if old != getattr(args, key):
            raise SystemExit(f"Reprise impossible : {key}={old} dans le checkpoint, {getattr(args, key)} demandé. "
                             f"Changer --out ou l'option.")
    model.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    step, start_epoch = ck["step"], ck["epoch"] + 1
    print(f"Reprise depuis {ckpt_path} : epoch {start_epoch}, step {step}")


def save_checkpoint(epoch):
    ck = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
          "sched": sched.state_dict(), "step": step, "epoch": epoch, "args": vars(args)}
    torch.save(ck, out / "ckpt_tmp.pt")
    (out / "ckpt_tmp.pt").replace(ckpt_path)  # écriture atomique : pas de checkpoint corrompu si on coupe


@torch.no_grad()
def update_ema():
    # Decay progressif au début : (1 + step) / (10 + step) -> sinon l'EMA resterait
    # longtemps proche des poids aléatoires initiaux (problème visible sur les runs courts).
    decay = min(args.ema_decay, (1 + step) / (10 + step))
    for p_ema, p_model in zip(ema.parameters(), model.parameters()):
        p_ema.lerp_(p_model, 1 - decay)  # p_ema = decay * p_ema + (1 - decay) * p_model


@torch.no_grad()
def sample_grid(epoch, n_per_class=8):
    """Grille avec une ligne par classe : modèle EMA, DDIM 50 pas, guidance s = 3, bruit fixe."""
    y = torch.arange(NUM_CLASSES, device=device).repeat_interleave(n_per_class)
    with torch.random.fork_rng(devices=[device]):  # bruit identique à chaque grille, sans perturber l'entraînement
        torch.manual_seed(1234)
        x = diffusion.sample_ddim(ema, y, (len(y), 3, args.img_size, args.img_size), steps=50, guidance=3.0)
    save_grid(x, out / "samples" / f"epoch_{epoch:03d}.png", nrow=n_per_class)


# ---------------------------------------------------------------- boucle d'entraînement
log_path = out / "loss.csv"
write_header = not log_path.exists() or log_path.stat().st_size == 0
log_file = open(log_path, "a", newline="")  # "a" : on complète le fichier en cas de reprise
log = csv.writer(log_file)
if write_header:
    log.writerow(["step", "epoch", "loss", "lr", "minutes"])

t0 = time.time()
stop = False
for epoch in range(start_epoch, args.epochs):
    model.train()
    t_epoch, running = time.time(), []
    for xb, yb in batch_iterator(train_x, train_y, args.batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):  # calcul en bf16 : ~2x plus rapide, pas de GradScaler nécessaire
            loss = diffusion.loss(model, xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # évite les pics de gradient
        opt.step()
        sched.step()
        update_ema()
        step += 1
        running.append(loss.item())  # .item() attend la fin du calcul GPU : la pause suivante est donc réelle
        if args.pause_ms:
            time.sleep(args.pause_ms / 1000)  # le GPU refroidit un peu entre deux steps

        if step % 50 == 0:
            minutes = (time.time() - t0) / 60
            log.writerow([step, epoch, sum(running[-50:]) / len(running[-50:]), sched.get_last_lr()[0], f"{minutes:.2f}"])
            log_file.flush()
        if step % 200 == 0:
            print(f"epoch {epoch} step {step} loss {sum(running[-200:]) / len(running[-200:]):.4f} "
                  f"({(time.time() - t_epoch) / len(running) * 1000:.0f} ms/step, "
                  f"~{(time.time() - t_epoch) / len(running) * steps_per_epoch / 60:.1f} min/epoch)", flush=True)
        if (args.max_steps and step >= args.max_steps) or \
           (args.max_minutes and time.time() - t0 > args.max_minutes * 60):
            stop = True
            break

    print(f"== epoch {epoch} terminée : loss moyenne {sum(running) / len(running):.4f}, "
          f"{(time.time() - t_epoch) / 60:.1f} min", flush=True)
    save_checkpoint(epoch)
    if stop or epoch % args.sample_every == 0:
        sample_grid(epoch)
    if stop:
        print(f"Arrêt demandé (step {step}, {(time.time() - t0) / 60:.1f} min).")
        break

log_file.close()
