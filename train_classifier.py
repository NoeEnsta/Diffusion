"""
train_classifier.py - Entraîne le CNN évaluateur sur les VRAIES images d'EuroSAT (split train),
puis mesure sa précision sur le split test réel.

Ce classifieur sert ensuite dans evaluate.py : si on demande au générateur une image de la
classe "Forest", le CNN doit la classer "Forest". Sa précision sur le test réel donne le plafond.

  python train_classifier.py --img_size 64 --epochs 15
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from baselines import SimpleCNN
from common import batch_iterator, get_device, load_eurosat, set_seed, to_float

p = argparse.ArgumentParser()
p.add_argument("--img_size", type=int, default=64, choices=[32, 64])
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--batch_size", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--out", type=str, default=None)
args = p.parse_args()
out = Path(args.out or f"runs/classifier{args.img_size}")
out.mkdir(parents=True, exist_ok=True)

set_seed(0)
device = get_device()
data = load_eurosat(args.img_size)
train_x, train_y = data["train_x"].to(device), data["train_y"].to(device)
test_x, test_y = data["test_x"].to(device), data["test_y"].to(device)

model = SimpleCNN().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
total_steps = args.epochs * (len(train_x) // args.batch_size)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps)


@torch.no_grad()
def accuracy(x_uint8, y):
    model.eval()
    correct = 0
    for i in range(0, len(x_uint8), 500):
        logits = model(to_float(x_uint8[i:i + 500]))
        correct += (logits.argmax(1) == y[i:i + 500]).sum().item()
    return correct / len(y)


for epoch in range(args.epochs):
    model.train()
    losses = []
    for xb, yb in batch_iterator(train_x, train_y, args.batch_size):
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    print(f"epoch {epoch}: loss {sum(losses) / len(losses):.4f}, précision test {accuracy(test_x, test_y):.4f}", flush=True)

acc = accuracy(test_x, test_y)
torch.save({"model": model.state_dict(), "test_acc": acc, "img_size": args.img_size}, out / "clf.pt")
print(f"Précision finale sur le test réel : {acc:.4f} -> {out / 'clf.pt'}")
