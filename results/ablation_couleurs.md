# Ablation : prédiction du bruit (ε) contre v-prédiction

EuroSAT 32×32, UNet (32,64,128,256), 1 500 steps (batch 64), seed 0. Seule la cible du réseau change.
Sampler : DDIM 50 pas, 250 images (25 par classe), même bruit de départ pour les deux modèles.
Produit par `python ablation_couleurs.py runs/abl32_eps runs/abl32_v` (2026-12-08).

« Dispersion » : écart-type, entre images, de la couleur moyenne de chaque image. Une valeur trop
grande signifie que les couleurs sont quasi aléatoires.

| | Guidance s | Moyenne RGB | Dispersion RGB |
|---|---|---|---|
| Réel (test) | — | −0,318 / −0,242 / −0,189 | 0,331 / 0,212 / 0,180 |
| ε-prédiction | 1 | −0,049 / 0,030 / −0,031 | 0,434 / 0,481 / 0,456 |
| ε-prédiction | 3 | −0,046 / 0,029 / −0,035 | 0,405 / 0,461 / 0,440 |
| **v-prédiction** | 1 | **−0,326 / −0,243 / −0,186** | **0,247 / 0,166 / 0,133** |
| **v-prédiction** | 3 | −0,296 / −0,223 / −0,175 | 0,336 / 0,224 / 0,179 |

Grilles correspondantes : `figures/ablation_abl32_{eps,v}_s{1,3}.png`.

Explication : avec ε, x̂₀ = (x_t − √(1−ᾱ)·ε̂)/√ᾱ. Aux grands t, √ᾱ est minuscule (0,014 à t = 990),
donc l'erreur sur ε̂ est fortement amplifiée. Le clamp dans [−1, 1] la transforme alors en couleurs
saturées, et les couleurs globales de l'image se décident justement à ces instants. Avec v,
x̂₀ = √ᾱ·x_t − √(1−ᾱ)·v̂ : il n'y a aucune division.

Même constat en 64×64 après 11 epochs (~3 700 steps) avec ε : sur des images réelles bruitées,
l'erreur sur x̂₀ vaut 0,002 à t = 100, mais 0,87 à t = 990. Dispersion des couleurs générées :
0,46-0,53, contre 0,15-0,29 dans le réel (`figures/eps64/`).
