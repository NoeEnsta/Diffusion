"""
common.py - Outils partagés par tous les scripts du projet.

Contenu :
  - chargement d'EuroSAT (torchvision) une seule fois, puis cache dans data/eurosat_{size}.pt
    (tenseurs uint8 + labels), pour éviter les DataLoader multi-process, lents sous Windows ;
  - split train/test 80/20 fixe (seed 0) ;
  - conversions uint8 [0, 255] <-> float [-1, 1] ;
  - itérateur de batchs avec flips aléatoires faits directement sur GPU ;
  - petite fonction pour sauvegarder une grille d'images.
"""
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

DATA_DIR = Path("data")
NUM_CLASSES = 10  # EuroSAT a 10 classes ; le label 10 est réservé au label "nul" (CFG)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_eurosat(img_size=64):
    """Renvoie un dict {train_x, train_y, test_x, test_y, classes}.

    Les images sont des tenseurs uint8 de forme [N, 3, H, W] (sur CPU).
    Le premier appel télécharge EuroSAT (~90 Mo) et construit le cache ;
    les appels suivants relisent simplement le fichier .pt (quelques secondes).
    """
    cache = DATA_DIR / f"eurosat_{img_size}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=True)

    DATA_DIR.mkdir(exist_ok=True)
    ds = torchvision.datasets.EuroSAT(root=str(DATA_DIR), download=True)
    print(f"Construction du cache {cache} ({len(ds)} images)...")

    images, labels = [], []
    for img, label in ds:  # img est une image PIL 64x64 RGB
        if img_size != 64:
            img = img.resize((img_size, img_size), Image.BICUBIC)
        images.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
        labels.append(label)
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()  # [N, 3, H, W]
    y = torch.tensor(labels, dtype=torch.long)

    # Split 80/20 fixe : la même permutation (seed 0) pour toutes les tailles d'image
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(x), generator=g)
    n_train = int(0.8 * len(x))
    tr, te = perm[:n_train], perm[n_train:]

    data = {
        "train_x": x[tr], "train_y": y[tr],
        "test_x": x[te], "test_y": y[te],
        "classes": list(ds.classes),
    }
    torch.save(data, cache)
    print(f"Cache écrit : {len(tr)} train / {len(te)} test")
    return data


def to_float(x_uint8):
    """uint8 [0, 255] -> float [-1, 1] (l'échelle utilisée par la diffusion)."""
    return x_uint8.float() / 127.5 - 1.0


def to_uint8(x):
    """float [-1, 1] -> uint8 [0, 255] (pour sauvegarder ou évaluer)."""
    return ((x.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)


def batch_iterator(x, y, batch_size, flip=True):
    """Parcourt UNE epoch en batchs mélangés. x (uint8) et y doivent déjà être sur le GPU.

    Augmentation : flips horizontaux et verticaux aléatoires. Sur des images satellite
    vues du dessus, il n'y a pas de "haut" ni de "bas", donc les deux flips sont légitimes.
    Le dernier batch incomplet est ignoré (batchs de taille constante).
    """
    n = len(x)
    perm = torch.randperm(n, device=x.device)
    for i in range(0, n - batch_size + 1, batch_size):
        idx = perm[i:i + batch_size]
        xb = to_float(x[idx])
        if flip:
            # Un tirage par image : on applique le flip là où le masque vaut True
            mask_h = torch.rand(batch_size, device=x.device) < 0.5
            mask_v = torch.rand(batch_size, device=x.device) < 0.5
            xb = torch.where(mask_h[:, None, None, None], xb.flip(3), xb)
            xb = torch.where(mask_v[:, None, None, None], xb.flip(2), xb)
        yield xb, y[idx]


def save_grid(x, path, nrow):
    """Sauvegarde un batch d'images float [-1, 1] en une grille PNG."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torchvision.utils.save_image((x.float().clamp(-1, 1) + 1) / 2, str(path), nrow=nrow, padding=1)
