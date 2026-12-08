# DDPM conditionnel (classifier-free guidance) sur EuroSAT

Projet de Deep Learning — ENSTA Bretagne, filière IA / vision.

Un **modèle de diffusion débruiteur (DDPM)**, conditionné par la classe et guidé sans classifieur
(*classifier-free guidance*, CFG), est entraîné **depuis zéro** sur **EuroSAT** (27 000 images satellite
Sentinel-2 RGB, 64×64, 10 classes d'occupation du sol). Il est comparé à une méthode générative de
référence, un **VAE conditionnel**, avec des métriques chiffrées (FID, KID, précision d'un classifieur).

## 1. Principe

**Processus aller** : on bruite une image x₀ en T = 1000 étapes. Grâce à la forme fermée, on obtient
directement l'état à l'instant t :

    x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε,     ε ~ N(0, I),     ᾱ_t = ∏_{s≤t} (1 − β_s)

**Entraînement** : un UNet ε_θ(x_t, t, y) prédit le bruit ε. La loss est `MSE(ε, ε_θ(x_t, t, y))`,
avec t tiré uniformément. Dans 10 % des cas, la classe y est remplacée par un label « nul » : le même
réseau apprend ainsi le modèle conditionnel **et** le modèle inconditionnel.

**Cible du réseau : v-prédiction.** Plutôt que ε, le réseau prédit v = √ᾱ_t·ε − √(1−ᾱ_t)·x₀
(Salimans & Ho, 2022), et on reconstruit x̂₀ = √ᾱ_t·x_t − √(1−ᾱ_t)·v̂ sans aucune division. Avec ε,
x̂₀ = (x_t − √(1−ᾱ_t)·ε̂)/√ᾱ_t amplifie les erreurs aux grands t, ce qui a donné des couleurs aberrantes
dans notre premier entraînement. L'ablation est détaillée dans `results/ablation_couleurs.md`
(option `--pred eps` pour la reproduire).

**Génération** : on part de x_T ~ N(0, I) et on débruite.
- **DDPM** (1000 pas) : on prédit x̂₀ = (x_t − √(1−ᾱ_t) ε̂)/√ᾱ_t (clampé dans [−1, 1]), puis on tire
  x_{t−1} selon la loi a posteriori q(x_{t−1} | x_t, x̂₀), qui est gaussienne et connue en forme fermée.
- **DDIM** (50 pas, η = 0) : on saute directement de t à t_prev,
  x_{t_prev} = √ᾱ_prev · x̂₀ + √(1−ᾱ_prev) · ε̂. C'est le **même réseau**, sans réentraînement, et c'est 20× plus rapide.
- **Guidage** : ε̂ = ε_u + s · (ε_c − ε_u). Avec s = 1, on obtient le modèle conditionnel pur. Avec s > 1,
  on obtient des images plus typiques de la classe, mais moins diverses. Les deux passes sont faites dans un seul batch.

**Schedule cosinus** (Nichol & Dhariwal) : ᾱ(t) = cos²(((t/T + s)/(1 + s)) · π/2). À mi-parcours,
ᾱ vaut 0,49, contre 0,08 pour le schedule linéaire : l'image est détruite plus progressivement et
moins d'étapes sont « gaspillées » sur du bruit pur.

## 2. Organisation du code

| Fichier | Rôle |
|---|---|
| `common.py` | Chargement d'EuroSAT puis cache `data/eurosat_{32,64}.pt` (uint8), split 80/20 fixe (seed 0), conversions uint8 ↔ [−1, 1], itérateur de batchs avec flips H/V faits sur GPU |
| `diffusion.py` | **Écrit à la main** : schedules cosinus/linéaire, `q_sample`, loss avec label nul, samplers DDPM et DDIM, guidage CFG. Construction du UNet (`diffusers.UNet2DModel`) |
| `train_ddpm.py` | AdamW (lr 2e-4, warmup 500 steps), autocast bf16, gradient clipping (1.0), EMA des poids (0,999), CSV des losses, grilles, checkpoint à chaque epoch (reprise automatique), `--max_minutes`, `--max_steps`, `--pause_ms` |
| `baselines.py` | `SimpleCNN` (classifieur évaluateur) et `CVAE` (baseline générative) |
| `train_classifier.py` | Entraîne le CNN sur les vraies images |
| `train_vae.py` | Entraîne le VAE conditionnel |
| `sample.py` | Grilles par classe et par valeur de s, jeux d'images pour les métriques (`samples/*.pt`), GIF du débruitage, comparaison DDPM 1000 pas / DDIM 50 pas |
| `evaluate.py` | FID et KID contre le test réel, précision du CNN sur les images générées, référence réel/réel → `results/metrics.{md,csv}` |
| `plot_curves.py` | Courbes de loss → `figures/` |
| `ablation_couleurs.py` | Ablation ε / v : statistiques de couleurs des images générées → `results/ablation_couleurs.md` |

## 3. Installation et commandes

Testé sous Windows 11, Python 3.10.11, RTX 4060 Laptop 8 Go.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

```bash
# test de fumée (32x32, ~1 min)
python train_ddpm.py --img_size 32 --max_steps 400 --warmup 100 --out runs/smoke
# entraînements
python train_ddpm.py --img_size 64 --epochs 60 --out runs/ddpm64   # --pause_ms 400 sur un portable qui chauffe
python train_classifier.py --img_size 64 --epochs 15
python train_vae.py --img_size 64 --epochs 60
# génération
python sample.py --ckpt runs/ddpm64/ckpt.pt --mode grid --guidance 1 2 3 5
python sample.py --ckpt runs/ddpm64/ckpt.pt --mode dataset --n_per_class 300 --guidance 1 2 3 5
python sample.py --ckpt runs/vae64/vae.pt  --mode dataset --n_per_class 300
python sample.py --ckpt runs/ddpm64/ckpt.pt --mode gif --sampler ddpm --guidance 3
python sample.py --ckpt runs/ddpm64/ckpt.pt --mode compare --guidance 3
# métriques et figures
python evaluate.py
python plot_curves.py
```

<!-- RESULTATS -->

## Sources

Code repris :
- **diffusers** (Hugging Face) : seule l'architecture `UNet2DModel` est utilisée — https://github.com/huggingface/diffusers.
  Le processus de diffusion (schedules, loss, samplers, guidage) n'utilise **pas** diffusers : il est réécrit dans `diffusion.py`.
- **torchmetrics / torch-fidelity** pour le FID et le KID — https://github.com/Lightning-AI/torchmetrics, https://github.com/toshas/torch-fidelity
- **torchvision** pour le jeu de données EuroSAT.

Ressources pédagogiques (aucun code copié) :
- J.-B. Bouvier, *intro-to-diffusion* — https://github.com/Jean-BaptisteBouvier/intro-to-diffusion et https://jean-baptistebouvier.github.io/assets/blog_posts/diffusion

Articles :
- Ho, Jain, Abbeel (2020), *Denoising Diffusion Probabilistic Models*, NeurIPS — arXiv:2006.11239
- Song, Meng, Ermon (2021), *Denoising Diffusion Implicit Models*, ICLR — arXiv:2010.02502
- Ho & Salimans (2022), *Classifier-Free Diffusion Guidance* — arXiv:2207.12598
- Salimans & Ho (2022), *Progressive Distillation for Fast Sampling of Diffusion Models* (v-prédiction) — arXiv:2202.00512
- Nichol & Dhariwal (2021), *Improved Denoising Diffusion Probabilistic Models* (schedule cosinus) — arXiv:2102.09672
- Kingma & Welling (2014), *Auto-Encoding Variational Bayes* ; Sohn et al. (2015), *Conditional VAE*
- Heusel et al. (2017), FID ; Bińkowski et al. (2018), KID
- Helber et al. (2019), *EuroSAT* — arXiv:1709.00029

## Usage d'IA générative

Le code et ce README ont été écrits avec l'assistance de **Claude (Anthropic), via Claude Code**.
Les choix de conception (protocole, architecture, hyperparamètres) ont été discutés pendant le travail,
puis nous avons relu, exécuté et vérifié l'ensemble du code, que nous sommes en mesure d'expliquer.
