"""
train_vae.py - Entraîne la baseline générative : un VAE conditionnel (CVAE) sur les mêmes données que le DDPM.

  python train_vae.py --img_size 64 --epochs 60
"""
import argparse
import csv
import time
from pathlib import Path

import torch

from baselines import CVAE, vae_loss
from common import NUM_CLASSES, batch_iterator, get_device, load_eurosat, save_grid, set_seed

p = argparse.ArgumentParser()
p.add_argument("--img_size", type=int, default=64, choices=[32, 64])
p.add_argument("--z_dim", type=int, default=128)
p.add_argument("--beta", type=float, default=1.0, help="poids du terme KL")
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--batch_size", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--out", type=str, default=None)
args = p.parse_args()
out = Path(args.out or f"runs/vae{args.img_size}")
(out / "samples").mkdir(parents=True, exist_ok=True)

set_seed(0)
device = get_device()
data = load_eurosat(args.img_size)
train_x, train_y = data["train_x"].to(device), data["train_y"].to(device)

model = CVAE(args.img_size, args.z_dim).to(device)
print(f"CVAE : {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M paramètres")
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

log_file = open(out / "loss.csv", "w", newline="")
log = csv.writer(log_file)
log.writerow(["epoch", "loss", "rec", "kl"])
t0 = time.time()
for epoch in range(args.epochs):
    model.train()
    tot = [0.0, 0.0, 0.0]
    n = 0
    for xb, yb in batch_iterator(train_x, train_y, args.batch_size):
        x_rec, mu, logvar = model(xb, yb)
        loss, rec, kl = vae_loss(x_rec, xb, mu, logvar, args.beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot = [tot[0] + loss.item(), tot[1] + rec.item(), tot[2] + kl.item()]
        n += 1
    sched.step()
    log.writerow([epoch] + [f"{v / n:.2f}" for v in tot])
    log_file.flush()
    print(f"epoch {epoch}: loss {tot[0] / n:.1f} (rec {tot[1] / n:.1f}, KL {tot[2] / n:.1f}) "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    if epoch % 10 == 0 or epoch == args.epochs - 1:
        model.eval()
        y = torch.arange(NUM_CLASSES, device=device).repeat_interleave(8)
        save_grid(model.sample(y), out / "samples" / f"epoch_{epoch:03d}.png", nrow=8)

torch.save({"model": model.state_dict(), "args": vars(args)}, out / "vae.pt")
log_file.close()
print(f"Modèle sauvegardé : {out / 'vae.pt'}")
