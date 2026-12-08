# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Contexte

Projet de cours en binôme (ENSTA Bretagne, Deep Learning, filière IA/vision) : un DDPM conditionnel par
classe avec classifier-free guidance, entraîné depuis zéro sur EuroSAT 64×64 (10 classes), et comparé à
un VAE conditionnel avec des métriques chiffrées. Soutenance : 15 min avec démo, puis dépôt du code.
Le README.md (en français) est le document rendu : principe, commandes, résultats, sources, usage d'IA.

Le travail a commencé le 2026-12-08 sur un portable (RTX 4060 Laptop). Il **reprend sur la machine du
binôme (RTX 4080)**. Les entraînements longs se font désormais là-bas.

Contraintes du cours, à respecter dans toute modification :
- les étudiants doivent pouvoir expliquer **tout** le code : scripts Python simples, commentaires en
  français, pas d'abstraction inutile, pas de notebook ;
- le processus de diffusion reste **écrit à la main** dans `diffusion.py` ; diffusers ne fournit que
  `UNet2DModel` (ne pas utiliser ses schedulers ni ses pipelines) ;
- citer tout code repris dans le README et y signaler l'usage d'IA générative ;
- modèles petits, pas de MNIST ni de CIFAR pour les résultats ;
- expliquer brièvement les choix et les formules au fil du travail, et signaler les choix risqués.

## Installation sur une nouvelle machine

`.venv/`, `data/`, `runs/` et `samples/` ne sont pas versionnés : tout se régénère.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

- **diffusers est figé à 0.32.2** (avec `huggingface_hub<1.0`) car il est compatible avec torch 2.5. Les
  diffusers plus récents exigent `torch.accelerator`. Ne pas monter l'un sans l'autre.
- Sur le portable d'origine, le venv héritait du torch de WinPython (`--system-site-packages`), car
  torch 2.14 y échouait au chargement de `c10.dll`. Ce contournement n'est pas nécessaire ailleurs : venv propre.
- Au premier lancement, `common.load_eurosat` télécharge EuroSAT (~90 Mo) et construit
  `data/eurosat_{taille}.pt`. Le split 80/20 est fixe (seed 0), donc identique sur toutes les machines.
- La première exécution d'`evaluate.py` télécharge les poids Inception de torch-fidelity depuis GitHub.
  Si la connexion est coupée, les récupérer avec curl dans
  `~/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth`.
- Lancer les scripts depuis la racine du projet (chemins relatifs). Pour rediriger les sorties vers un
  fichier sous Windows, définir `PYTHONIOENCODING=utf-8` (accents).

## Commandes

```bash
python train_ddpm.py --img_size 32 --max_steps 400 --warmup 100 --out runs/smoke   # test de fumée
python train_ddpm.py --img_size 64 --epochs 150 --out runs/ddpm64   # reprise auto ; --epochs = nombre TOTAL
python train_classifier.py --img_size 64 --epochs 15                 # -> runs/classifier64/clf.pt
python train_vae.py --img_size 64 --epochs 60                        # -> runs/vae64/vae.pt
python sample.py --ckpt runs/ddpm64/ckpt.pt --mode grid --guidance 1 2 3 5
python sample.py --ckpt runs/ddpm64/ckpt.pt --mode dataset --n_per_class 300 --guidance 1 2 3 5
python sample.py --ckpt runs/vae64/vae.pt --mode dataset --n_per_class 300
python sample.py --ckpt runs/ddpm64/ckpt.pt --mode gif --sampler ddpm --guidance 3
python sample.py --ckpt runs/ddpm64/ckpt.pt --mode compare --guidance 3
python evaluate.py              # évalue tous les samples/*.pt -> results/metrics.{md,csv}
python plot_curves.py           # -> figures/loss_ddpm.png, figures/loss_vae.png
python ablation_couleurs.py runs/abl32_eps runs/abl32_v
```

Il n'y a ni tests unitaires ni linter. On valide avec le test de fumée, puis en regardant les grilles
`runs/*/samples/epoch_XXX.png` (ligne i = classe i, dans l'ordre de `classes` : AnnualCrop, Forest,
HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake).

**Un seul job GPU à la fois**, `sample.py` et `evaluate.py` compris : un `evaluate.py` lancé pendant un
entraînement a divisé la vitesse de ce dernier par trois.

## Architecture

- **Données** (`common.py`) : cache uint8 + labels. Le jeu d'entraînement est chargé entièrement en VRAM
  et `batch_iterator` fait les flips H/V sur GPU. Il n'y a pas de DataLoader. Les modèles travaillent en [-1, 1].
- **Label nul** : l'indice `NUM_CLASSES = 10` est le label « sans condition » du CFG, d'où
  `num_class_embeds = 11`. Il remplace la vraie classe dans 10 % des cas dans `Diffusion.loss`.
- **Cible du réseau** (`Diffusion(pred=...)`, option `--pred`) : `"v"` (défaut) ou `"eps"`. Toutes les
  conversions passent par `Diffusion.predict_x0`, qui renvoie x̂₀ clampé. DDIM recalcule ε à partir de
  x̂₀, donc les samplers ne dépendent pas de la cible. Le CFG combine les sorties brutes (v ou ε) : à x_t
  et t fixés, les deux sont liées linéairement, donc c'est équivalent.
- **Checkpoints** : `ckpt.pt` contient `model`, `ema`, `opt`, `sched`, `step`, `epoch` et `args`.
  L'écriture est atomique (fichier temporaire puis renommage), une fois par epoch. `sample.py`
  reconstruit le modèle depuis `args` (`pred` absent = `"eps"`) et génère **toujours avec l'EMA**. Un
  checkpoint VAE se reconnaît à `z_dim` dans ses `args`. La reprise refuse un changement de `pred`,
  `channels`, `schedule` ou `img_size` : changer `--out` dans ce cas.
- **Évaluation** (`evaluate.py`) : FID et KID via torchmetrics (features du split **test** réel
  calculées une seule fois), précision du CNN `runs/classifier64/clf.pt` sur la classe **demandée**, et
  une référence réel (train) contre réel (test) **de même taille que le premier jeu évalué** (le FID
  dépend de n, donc tous les jeux doivent avoir la même taille). Les fichiers `samples/*.pt` contiennent
  `x` (uint8), `y` et `seconds` (temps de génération, pauses exclues).
- `SimpleCNN` et `CVAE` sont dans `baselines.py`, pour être importés par `sample.py` et `evaluate.py`.

## Choix tranchés (ne pas revenir dessus sans raison)

- **v-prédiction** : avec ε, les couleurs étaient aberrantes. L'ablation contrôlée est dans
  `results/ablation_couleurs.md`, et les figures du modèle ε 64×64 dans `figures/eps64/`. Les deux
  serviront en soutenance, comme un « problème rencontré → diagnostic → correction ».
- UNet (32,64,128,256), 14,5 M de paramètres, attention seulement en 16×16. Le (64,128,256,256) prévu au
  départ était 2,3× plus lent sur le portable. Avec une 4080, l'élargir reste possible, mais il vaut mieux
  dépenser le temps de calcul en steps et garder le modèle de l'ablation.
- Schedule cosinus, T = 1000. AdamW lr 2e-4 avec warmup de 500 steps, bf16, clipping à 1, EMA 0,999
  avec warmup (decay = min(0,999, (1+step)/(10+step))). Batch 64.
- Jeux d'évaluation : 300 images par classe (3 000 au total).

## Chauffe (portable d'origine uniquement)

Le portable s'est éteint (Kernel-Power 41), puis le pilote NVIDIA a planté (nvlddmkm 153) vers 88 °C
sous charge prolongée. D'où `train_ddpm.py --pause_ms` et `sample.py --pause_s` (0 par défaut). Sur la
4080, ne les utiliser que si la carte dépasse ~85 °C de façon durable
(`nvidia-smi --query-gpu=temperature.gpu --format=csv`).

## Où on en est (2026-12-08, soir, machine RTX 4080) et suite du travail

Fait sur la 4080 (venv sur WinPython 3.12.9, `WPy64-31290`) :
- validations `sample.py --mode dataset` et `evaluate.py` complètes : OK ;
- classifieur (95,85 %), VAE, DDPM v 64×64 de 150 epochs (50 550 steps, 104 ms/step, ~1 h 35) ;
- toute l'étape de génération, `results/metrics.{md,csv}`, figures, section Résultats du README ;
- lien Bouvier vérifié (GitHub et blog répondent).
- Résultats : FID 51,3 à s = 2 (meilleur), précision CNN 99,4 % à s = 3, VAE FID 337 / CNN 18 %.
- Piège : les overlays Steam, Epic et Overwolf partagent le GPU. Un jeu de samples a mis 10× plus de
  temps (chrono faussé, images identiques) : les fermer avant de mesurer des temps.

Reste : relire le README, préparer la soutenance (démo), commit.

Historique, fait et validé sur le portable :
- toute la chaîne d'entraînement : test de fumée, run long, reprise sur checkpoint (testée plusieurs fois) ;
- classifieur évaluateur : 95,8 % sur le test réel ; CVAE : flou mais bien conditionné ;
- `sample.py` modes `grid`, `gif`, `compare` (DDPM) et `grid`, `dataset` (VAE) ;
- `ablation_couleurs.py` ;
- référence réel/réel avec 5 400 images : FID 8,5, KID ≈ 0, CNN 96,4 %. À recalculer avec n = 3 000.

**Jamais exécuté jusqu'au bout. À valider en premier, sur de petites tailles :**
1. `sample.py --mode dataset` sur un checkpoint DDPM (par exemple `--n_per_class 20 --name _test`) ;
2. `evaluate.py` complet, jusqu'à l'écriture de `results/metrics.md`. Il a été interrompu après la ligne réel/réel.

Ensuite, dans l'ordre :
1. `train_classifier.py` et `train_vae.py`, car `runs/` n'est pas versionné (quelques minutes).
2. DDPM v en 64×64 dans `runs/ddpm64`. Sur le portable, un step prenait 218 ms (hors pause) ; la 4080
   devrait être 2 à 3× plus rapide. Lire la ligne « ms/step, ~min/epoch » au step 200, puis choisir
   `--epochs` (cible : 30 000 à 50 000 steps ; 337 steps par epoch). Regarder les grilles tous les 5 epochs.
3. Générer : grilles s = 1, 2, 3, 5, jeux de 300 images par classe (DDPM pour chaque s, et VAE), GIF,
   comparaison DDPM/DDIM. Puis lancer `evaluate.py` et `plot_curves.py`.
4. Compléter le README à l'emplacement `<!-- RESULTATS -->` : tableau des métriques, figures, ablation,
   compromis qualité/diversité selon s, temps DDPM contre DDIM, limites. Mettre à jour la section
   « Usage d'IA générative » (rédigée à la première personne du singulier, alors que le projet est en binôme).
5. Vérifier le lien `github.com/Jean-BaptisteBouvier/intro-to-diffusion`, trouvé uniquement via un miroir.
