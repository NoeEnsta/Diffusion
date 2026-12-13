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

**Entraînement** (formulation d'origine) : un UNet ε_θ(x_t, t, y) prédit le bruit ε. La loss est
`MSE(ε, ε_θ(x_t, t, y))`, avec t tiré uniformément. Notre modèle final prédit v plutôt que ε (voir plus bas). Dans 10 % des cas, la classe y est remplacée par un label « nul » : le même
réseau apprend ainsi le modèle conditionnel **et** le modèle inconditionnel.

**Cible du réseau : v-prédiction.** Plutôt que ε, le réseau prédit v = √ᾱ_t·ε − √(1−ᾱ_t)·x₀
(Salimans & Ho, 2022), et on reconstruit x̂₀ = √ᾱ_t·x_t − √(1−ᾱ_t)·v̂ sans aucune division. Avec ε,
x̂₀ = (x_t − √(1−ᾱ_t)·ε̂)/√ᾱ_t amplifie les erreurs aux grands t, ce qui a donné des couleurs aberrantes
dans notre premier entraînement. L'ablation est détaillée dans `results/ablation_couleurs.md`
(option `--pred eps` pour la reproduire).

**Génération** : on part de x_T ~ N(0, I) et on débruite.
- **DDPM** (1000 pas) : on prédit x̂₀ à partir de la sortie du réseau (clampé dans [−1, 1]), puis on tire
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

Testé sous Windows 11 : Python 3.10.11 avec une RTX 4060 Laptop 8 Go (développement), et Python 3.12.9
avec une RTX 4080 Laptop (entraînement final et résultats ci-dessous).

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
python train_ddpm.py --img_size 64 --epochs 150 --out runs/ddpm64  # --pause_ms 400 sur un portable qui chauffe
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

## 4. Résultats

### Entraînement

DDPM : v-prédiction, UNet (32, 64, 128, 256) de 14,5 M de paramètres, 150 epochs (50 550 steps,
batch 64), soit environ 1 h 35 sur une RTX 4080 Laptop (104 ms par step). Les résultats sont produits
avec les poids EMA. Le VAE conditionnel (z de dimension 128) est entraîné 60 epochs, en environ 1 min.

![Loss du DDPM](figures/loss_ddpm.png)

La loss chute en quelques milliers de steps puis plafonne vers 0,038, alors que la qualité des images
continue de progresser nettement. Les grilles de suivi (`runs/ddpm64/samples/`) montrent d'abord les
couleurs de chaque classe (vers 1 700 steps), puis les textures, et enfin les structures : routes et
rivières vers 5 000 à 7 000 steps, parcelles rectilignes d'AnnualCrop au-delà de 17 000 steps. La loss
seule ne suffit donc pas à juger un modèle de diffusion.

### Métriques

Chaque jeu contient 3 000 images générées (300 par classe), comparées aux 5 400 images du split test
réel. Échantillonnage DDIM 50 pas, avec η = 0.

| Modèle | FID ↓ | KID ×1000 ↓ | Précision CNN ↑ | ms / image |
|---|---|---|---|---|
| Réel (train) vs réel (test) — référence | 11,92 | −0,03 ± 0,18 | 96,6 % | — |
| DDPM, s = 1 (sans guidage) | 52,05 | 24,39 ± 1,53 | 86,7 % | 30,2 |
| **DDPM, s = 2** | **51,28** | 19,36 ± 1,39 | 98,4 % | 64,8 |
| DDPM, s = 3 | 55,45 | 18,52 ± 1,20 | **99,4 %** | 64,8 |
| DDPM, s = 5 | 63,09 | 18,42 ± 1,07 | 95,8 % | 64,7 |
| VAE conditionnel | 337,37 | 319,06 ± 5,33 | 18,3 % | 0,1 |

Précision du CNN évaluateur sur le test réel : 95,85 %. Tableau brut : `results/metrics.md`.

- **FID** : la référence réel/réel (11,9) est le plancher atteignable avec n = 3 000. Le FID dépend de
  n, d'où la même taille pour tous les jeux.
- **Précision CNN** : un CNN entraîné sur les vraies images classe chaque image générée. On mesure la
  part d'images reconnues dans la classe **demandée**.

### DDPM contre VAE

Le DDPM domine nettement : son FID est 6,5 fois plus bas, et ses images sont reconnues dans la bonne
classe dans 98 à 99 % des cas. Le VAE produit des images floues : on y retrouve les couleurs propres à
chaque classe (SeaLake bleu, Forest vert sombre), mais aucune structure. Le CNN, entraîné sur des
images nettes, ne les reconnaît presque plus (18 %, contre 10 % pour le hasard). En contrepartie, le VAE
génère une image en une seule passe, 650 fois plus vite que le DDPM.

| DDPM, s = 3 | VAE conditionnel |
|---|---|
| ![DDPM s=3](figures/grid_ddim50_s3.png) | ![VAE](figures/grid_vae.png) |

Une ligne par classe, de haut en bas : AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial,
Pasture, PermanentCrop, Residential, River, SeaLake.

### Effet du guidage s : qualité contre diversité

| s = 1 | s = 5 |
|---|---|
| ![s=1](figures/grid_ddim50_s1.png) | ![s=5](figures/grid_ddim50_s5.png) |

- **s = 1** (modèle conditionnel pur) : les images sont très variées (éclairages, teintes, compositions),
  mais certaines sont peu typiques de leur classe, d'où 86,7 % de précision.
- **Quand s augmente**, les images deviennent plus « caricaturales ». À s = 3, la précision (99,4 %)
  dépasse même celle du CNN sur des images réelles. Elles se ressemblent aussi davantage : à s = 5, les
  parcelles d'AnnualCrop ont toutes la même teinte saumon, et SeaLake est un aplat bleu uniforme.
- **Le FID mesure ce compromis.** Il s'améliore légèrement de s = 1 à s = 2 (meilleure fidélité), puis se
  dégrade (perte de diversité). **s = 2 est le meilleur compromis** selon le FID, et s = 3 le meilleur
  pour la précision. À s = 5, même la précision rechute, car les images sortent de la distribution réelle.
- Le KID, moins sensible à la diversité, continue de s'améliorer légèrement avec s.
- Avec s = 1, il n'est pas utile de calculer la passe non conditionnelle : la génération est 2 fois plus rapide.

### DDPM 1000 pas contre DDIM 50 pas

| | Temps par image | |
|---|---|---|
| DDPM, 1000 pas | 1 149 ms | ![DDPM](figures/compare_ddpm1000_s3.png) |
| DDIM, 50 pas | 57 ms | ![DDIM](figures/compare_ddim50_s3.png) |

Avec le **même réseau**, sans réentraînement, DDIM est **20 fois plus rapide** pour une qualité visuelle
équivalente. C'est pour cela que tous les jeux évalués utilisent DDIM 50 pas. Le GIF
`figures/denoising_ddpm1000_s3.gif` montre la trajectoire complète du débruitage, du bruit pur à l'image.

### Problème rencontré : couleurs aberrantes avec la prédiction de ε

Notre premier modèle 64×64 prédisait ε. Il produisait des couleurs quasi aléatoires
(`figures/eps64/`), alors que les formes étaient correctes. Diagnostic : x̂₀ = (x_t − √(1−ᾱ)·ε̂)/√ᾱ
divise par √ᾱ, qui vaut 0,014 à t = 990. L'erreur de ε̂ est donc amplifiée justement aux instants où se
décident les couleurs globales de l'image. Correction : la v-prédiction, qui ne fait aucune division.
Une ablation contrôlée en 32×32 (même réseau, même seed, seule la cible change) le confirme : avec ε, la
dispersion des couleurs vaut 0,40 à 0,48, contre 0,13 à 0,34 avec v et 0,18 à 0,33 dans le réel. Voir
`results/ablation_couleurs.md` et `figures/ablation_abl32_*`.

### Limites

- **Résolution 64×64** et modèle petit (14,5 M de paramètres) : les détails fins (voitures, bâtiments
  isolés) restent approximatifs.
- **Le FID reste loin du plancher** (51 contre 12). Un réseau plus large ou un entraînement plus long
  réduiraient probablement l'écart. La loss plafonnant, il faudrait surveiller le FID au fil des epochs
  pour le vérifier.
- **Les métriques reposent sur Inception-v3**, entraîné sur ImageNet (photos d'objets) et non sur des
  images satellite. Le FID reste utile pour comparer nos modèles entre eux, mais sa valeur absolue est
  moins parlante.
- **La précision CNN récompense les images typiques**, pas la diversité : elle doit toujours être lue
  avec le FID.
- Quelques images ont une teinte inhabituelle (par exemple, une image de Pasture bleutée à s = 1).
- Un seul entraînement (une seule seed) : nous n'avons pas mesuré la variance des métriques entre
  entraînements.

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
L'assistant a aussi lancé et surveillé les entraînements, et proposé une première rédaction de la
section Résultats. Nous avons vérifié les chiffres dans `results/metrics.md` et relu les analyses.
