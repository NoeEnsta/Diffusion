# Aide-mémoire pour l'oral

Format : 13 à 15 min de présentation, 4 min de démo, 5 min de questions.
**A = Thomas** (slides 1 à 9, démo scènes 1-2) · **B = Noé** (slides 10 à 21, démo scènes 3-4).

## Répartition et timing (21 slides)

| # | Slide | Qui | Durée |
|---|---|---|---|
| 1 | Titre | A | 0:15 |
| 2 | Plan | A | 0:20 |
| 3 | Contexte et objectif | A | 1:00 |
| 4 | Données : EuroSAT | A | 1:00 |
| 5 | Principe : bruiter puis débruiter | A | 1:00 |
| 6 | Entraînement : un seul réseau pour deux modèles | A | 1:00 |
| 7 | Génération et guidage | A | 1:00 |
| 8 | Organisation du code (schéma du pipeline) | A | 0:45 |
| 9 | Génération en pseudo-code et schéma du UNet | A | 0:50 |
| 10 | Réseau et entraînement | **B** | 1:00 |
| 11 | Protocole d'évaluation | B | 0:45 |
| 12 | Résultats chiffrés | B | 1:00 |
| 13 | DDPM contre VAE | B | 0:40 |
| 14 | Effet du guidage | B | 0:50 |
| 15 | DDPM contre DDIM | B | 0:30 |
| 16 | Problème rencontré | B | 1:00 |
| 17 | Démonstration (page HTML) | A (scènes 1-2) puis B (scènes 3-4) | 4:00 |
| 18 | Bilan et limites | B | 0:45 |
| 19 | Améliorations et retour d'expérience | B | 0:50 |
| 20 | Références | B | 0:10 |
| 21 | Merci, questions | B | — |

Total hors démo : environ 14 min 40 (A : 7 min 10, B : 7 min 30), plus 2 min de démo chacun.
Un seul relais dans la présentation, entre les slides 9 et 10, à annoncer à voix haute (« Je laisse B vous
présenter l'entraînement et les résultats »). A ouvre, B conclut. Celui qui ne parle pas fait défiler les slides.
Si vous débordez, raccourcissez les slides 8, 13 et 15 (le jury les a sous les yeux).

## Démo (4 min) : `soutenance/demo/demo.html`

### À faire une fois, sur la machine de la RTX 4080 (fin d'après-midi)

Depuis la racine du projet, avec le venv du projet activé :

```bash
python soutenance/demo_trajectoires.py --ckpt runs/ddpm64/ckpt.pt
# si le checkpoint du premier modèle (prédiction de ε) est encore quelque part, l'ajouter :
python soutenance/demo_trajectoires.py --ckpt runs/ddpm64/ckpt.pt --ckpt_eps <dossier_du_modele_eps>/ckpt.pt
```

Moins d'une minute sur GPU (fermer Steam, Epic et Overwolf avant : ils faussent les chronos). Le script écrit
`traj_*.png` et `trajectoires.js` dans `soutenance/demo/`. Copier ensuite tout le dossier `soutenance/demo/`
sur le PC de la soutenance. Sans ces fichiers, la page marche quand même : la scène 1 montre seulement x_t,
la scène 3 des images fixes, et la scène 4 x_t seulement (à partir des GIF existants).

### Pendant la soutenance

Ouvrir la page dans le navigateur **avant** la soutenance, en plein écran (F11). Rien n'est calculé en direct.
Flèches ← → : changer de scène · Espace : lecture / pause · R : rejouer · le curseur permet de se placer sur
n'importe quel pas (utile pour répondre à une question).

1. **Débruitage** (A, ~1 min 15) : en haut x_t, l'image en cours ; en bas x̂₀, l'image finale que le réseau
   prédit à ce pas. « À chaque pas, le réseau devine l'image finale, on fait un petit pas vers elle, et on
   recommence. » Mettre en pause vers t = 600 : x̂₀ est déjà une image floue mais avec les bonnes couleurs,
   alors que x_t est encore du bruit. Puis les formes (route, rivière, bâtiments vers t = 400), puis les détails.
2. **Guidage** (A, ~45 s) : laisser tourner l'animation, puis cliquer s = 1 et s = 5 pour comparer.
   À s = 1, une image de Pasture est bleutée et une de Residential est bleue ; à s = 5, SeaLake est un aplat
   uniforme. Rappeler les chiffres : FID minimal à s = 2, précision maximale à s = 3.
3. **Course DDPM contre DDIM** (B, ~1 min) : cliquer « Lancer la course ». Même réseau, même bruit de départ :
   DDIM termine ses 50 pas pendant que DDPM fait ses premiers pas, et les deux arrivent à des images très
   proches. Les temps affichés sont ceux mesurés par le script, sur un batch de 10 images : ils diffèrent un
   peu des 1 149 et 57 ms par image du README (mesurés sur 80 images), mais le rapport d'environ 20 reste le même.
4. **ε contre v** (B, ~1 min) : lancer la lecture. Même bruit de départ, seule la cible change. Avec ε, les
   formes apparaissent mais les couleurs partent dans tous les sens. Si le checkpoint ε a été fourni au
   script, la ligne x̂₀ montre la cause : aux grands t, la prédiction du modèle ε a des couleurs saturées
   (division par √ᾱ ≈ 0,014), alors que celle du modèle v reste neutre.

## Questions probables et éléments de réponse

**Pourquoi la diffusion plutôt qu'un GAN ?** Entraînement stable (une simple MSE, pas de jeu à deux
réseaux), pas d'effondrement des modes, meilleure couverture de la diversité. Le prix : la génération est
lente (beaucoup de passes du réseau), d'où DDIM.

**Pourquoi DDIM marche-t-il sans réentraînement ?** La loss ne dépend que des lois q(x_t | x_0), qui sont
les mêmes pour DDPM et DDIM. DDIM définit un autre processus retour, déterministe, qui respecte ces mêmes
lois ; le réseau entraîné reste donc valable.

**Comment la classe entre-t-elle dans le réseau ?** Par un embedding appris (11 vecteurs : 10 classes et
le label nul), ajouté à l'embedding du temps t dans chaque bloc résiduel du UNet.

**Pourquoi 10 % de label nul ?** Valeur de l'article de Ho & Salimans. Assez pour que le modèle non
conditionnel soit correct, sans trop priver le modèle conditionnel d'exemples. Nous ne l'avons pas fait varier.

**Pourquoi la précision du CNN dépasse-t-elle celle obtenue sur les vraies images (99,4 % contre 96,6 %) ?**
Le guidage produit des images très typiques de leur classe, donc plus faciles que les vraies images, dont
certaines sont ambiguës (une prairie près d'une route, par exemple). C'est pour cela que la précision se
lit toujours avec le FID, qui pénalise le manque de diversité.

**Pourquoi le FID reste-t-il à 51 alors que la référence est à 12 ?** Petit modèle (14,5 M de paramètres),
1 h 35 d'entraînement, résolution 64×64. Pistes : un UNet plus large et plus de pas. La loss plafonne, mais
la qualité visuelle progressait encore : il faudrait suivre le FID au fil des epochs.

**Le FID est-il pertinent pour des images satellite ?** Partiellement : Inception-v3 a été entraîné sur
ImageNet. Il reste utile pour comparer nos modèles entre eux (même protocole, même taille d'échantillon),
mais sa valeur absolue est peu parlante. C'est pour cela que nous avons ajouté un CNN entraîné sur EuroSAT.

**Le modèle recopie-t-il les images d'entraînement ?** Nous ne l'avons pas mesuré. On pourrait chercher, pour
chaque image générée, son plus proche voisin dans le jeu d'entraînement. Les grilles à s = 1 sont
variées, et les images générées ne ressemblent pas à des copies, mais ce n'est pas une preuve.

**Pourquoi le VAE est-il flou ?** Sa loss de reconstruction (une MSE, donc une vraisemblance gaussienne)
pousse à prédire la moyenne des images possibles, et une moyenne est floue. Le VAE génère en une seule passe
du décodeur, alors que le DDPM affine l'image en 50 à 1000 passes.

**À quoi sert l'EMA ?** On génère avec une moyenne glissante des poids (0,999). Elle lisse le bruit de
l'optimisation et donne des images plus stables que les derniers poids.

**Pourquoi le schedule cosinus ?** Avec le schedule linéaire, à mi-parcours, l'image est déjà presque
détruite (ᾱ = 0,08 contre 0,49) : beaucoup de pas sont « gaspillés » sur du bruit pur, surtout en petites images.

**Pourquoi clamper x̂₀ dans [−1, 1] ?** Les vraies images y sont. Mais avec ε, ce clamp transformait les
grosses erreurs des grands t en couleurs saturées : c'est une partie du problème de couleurs.

**Qu'avez-vous codé vous-mêmes ?** Tout le processus de diffusion (`diffusion.py` : schedules, bruitage,
loss, DDPM, DDIM, guidage), l'entraînement, l'évaluation, le VAE et le CNN. Diffusers ne fournit que
l'architecture du UNet. Nous avons utilisé Claude Code comme assistant ; tout le code a été relu, exécuté et
vérifié, et c'est indiqué dans le README.
