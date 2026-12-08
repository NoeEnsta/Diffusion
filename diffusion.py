"""
diffusion.py - Le processus de diffusion (DDPM / DDIM / classifier-free guidance), écrit à la main.

Notations (Ho et al. 2020) :
  beta_t            variance du bruit ajouté à l'étape t
  alpha_t     = 1 - beta_t
  alpha_bar_t = prod_{s<=t} alpha_s

Processus "aller" (on bruite), en une seule étape grâce à la forme fermée :
  x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,   eps ~ N(0, I)

Le réseau eps_theta(x_t, t, y) apprend à prédire eps (loss MSE).
Processus "retour" (on génère) : on part de x_T ~ N(0, I) et on débruite pas à pas.

Les indices t vont de 0 à T-1 dans le code (t = 0 correspond à la première étape de bruitage).
"""
import math
import os

os.environ.setdefault("USE_TF", "0")  # empêche diffusers d'importer TensorFlow s'il est installé
import torch
import torch.nn.functional as F
from diffusers import UNet2DModel

from common import NUM_CLASSES

NULL_LABEL = NUM_CLASSES  # label "nul" = absence de condition (pour le classifier-free guidance)


def make_unet(img_size=64, channels=(64, 128, 256, 256)):
    """UNet de diffusers, conditionné par le temps t ET par la classe (num_class_embeds).

    L'embedding de classe est simplement ajouté à l'embedding de temps dans chaque bloc
    résiduel. On prévoit NUM_CLASSES + 1 embeddings : le dernier sert de label "nul".
    Attention (self-attention) seulement à une résolution intermédiaire (16x16 en 64x64) :
    à 64x64 ou 32x32 elle coûterait trop cher (coût quadratique en nombre de pixels).
    """
    return UNet2DModel(
        sample_size=img_size,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=channels,
        # Résolutions des blocs descendants (64x64) : 64 -> 32 -> 16 -> 8
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        # Remontée symétrique : 8 -> 16 -> 32 -> 64
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
        num_class_embeds=NUM_CLASSES + 1,
    )


def cosine_betas(T, s=0.008):
    """Schedule cosinus (Nichol & Dhariwal 2021).
    alpha_bar(t) = f(t) / f(0) avec f(t) = cos^2( (t/T + s) / (1 + s) * pi/2 ).
    Il détruit l'information plus progressivement que le schedule linéaire,
    ce qui aide beaucoup pour les petites images (moins d'étapes "inutiles" en pur bruit).
    """
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=0.999).float()  # clamp pour éviter beta = 1 à la toute fin


def linear_betas(T):
    """Schedule linéaire de Ho et al. 2020 : beta de 1e-4 à 0.02."""
    return torch.linspace(1e-4, 0.02, T)


class Diffusion:
    def __init__(self, T=1000, schedule="cosine", device="cuda", pred="eps"):
        self.T = T
        self.pred = pred  # ce que prédit le réseau : "eps" (le bruit) ou "v" (v-prédiction)
        self.device = device
        betas = cosine_betas(T) if schedule == "cosine" else linear_betas(T)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1), alpha_bar[:-1]])  # alpha_bar_{t-1}, avec alpha_bar_{-1} = 1

        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alpha_bar = alpha_bar.to(device)
        self.alpha_bar_prev = alpha_bar_prev.to(device)
        # Loi a posteriori q(x_{t-1} | x_t, x_0) = N(mu, beta_tilde) avec
        #   mu        = coef_x0 * x_0 + coef_xt * x_t
        #   beta_tilde = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
        self.post_var = (betas * (1 - alpha_bar_prev) / (1 - alpha_bar)).to(device)
        self.post_coef_x0 = (betas * alpha_bar_prev.sqrt() / (1 - alpha_bar)).to(device)
        self.post_coef_xt = ((1 - alpha_bar_prev) * alphas.sqrt() / (1 - alpha_bar)).to(device)

    # ------------------------------------------------------------------ entraînement
    def q_sample(self, x0, t, noise):
        """x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps  (forme fermée)."""
        ab = self.alpha_bar[t][:, None, None, None]  # [B] -> [B, 1, 1, 1] pour le broadcast
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, model, x0, y, p_uncond=0.1):
        """Loss "simple" de Ho et al. : || cible - sortie_theta(x_t, t, y) ||^2.

        Cible selon self.pred :
          "eps" : le bruit eps (Ho et al. 2020) ;
          "v"   : v = sqrt(ab) eps - sqrt(1 - ab) x_0 (Salimans & Ho 2022), bien conditionné à tous les t.
        Pour le classifier-free guidance, on remplace le label par NULL_LABEL dans 10 % des cas :
        le MÊME réseau apprend ainsi le modèle conditionnel ET le modèle inconditionnel.
        """
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)  # un instant t aléatoire par image
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        drop = torch.rand(B, device=x0.device) < p_uncond
        y = torch.where(drop, torch.full_like(y, NULL_LABEL), y)
        out = model(xt, t, class_labels=y).sample
        if self.pred == "eps":
            target = noise
        else:
            ab = self.alpha_bar[t][:, None, None, None]
            target = ab.sqrt() * noise - (1 - ab).sqrt() * x0
        return F.mse_loss(out.float(), target)

    # ------------------------------------------------------------------ guidage
    def model_output(self, model, x, t, y, guidance):
        """Sortie du réseau (eps ou v) avec classifier-free guidance (Ho & Salimans 2022) :
            out = out_u + s * (out_c - out_u)
        s = 1 : modèle conditionnel pur ; s > 1 : on "pousse" vers la classe demandée
        (images plus typiques, moins diverses). Les deux passes (conditionnelle et
        inconditionnelle) sont regroupées dans UN seul batch de taille 2B (plus rapide).
        Combiner les v ou combiner les eps revient au même : à x_t et t fixés, eps et v sont liés linéairement.
        """
        B = x.shape[0]
        t_batch = torch.full((B,), t, device=x.device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if guidance == 1.0:  # pas besoin de la passe inconditionnelle
                return model(x, t_batch, class_labels=y).sample.float()
            x2 = torch.cat([x, x])
            t2 = torch.cat([t_batch, t_batch])
            y2 = torch.cat([y, torch.full_like(y, NULL_LABEL)])
            eps_c, eps_u = model(x2, t2, class_labels=y2).sample.float().chunk(2)
        return eps_u + guidance * (eps_c - eps_u)

    def predict_x0(self, x, t, out):
        """Estimation de x_0 à partir de la sortie du réseau, clampée dans [-1, 1] (les vraies images y sont).
          "eps" : x_0 = (x_t - sqrt(1 - ab) eps) / sqrt(ab)
                  -> division par sqrt(ab) : aux grands t (sqrt(ab) = 0.014 à t = 990), l'erreur sur eps
                     est multipliée par ~70, d'où des couleurs saturées si le réseau n'est pas très précis ;
          "v"   : x_0 = sqrt(ab) x_t - sqrt(1 - ab) v       -> aucune division, stable à tous les t."""
        ab = self.alpha_bar[t]
        if self.pred == "eps":
            x0 = (x - (1 - ab).sqrt() * out) / ab.sqrt()
        else:
            x0 = ab.sqrt() * x - (1 - ab).sqrt() * out
        return x0.clamp(-1, 1)

    # ------------------------------------------------------------------ samplers
    @torch.no_grad()
    def sample_ddpm(self, model, y, shape, guidance=3.0, traj_every=0):
        """Sampler DDPM ancestral : T étapes (1000), x_{t-1} ~ q(x_{t-1} | x_t, x0_pred).
        Si traj_every > 0, renvoie aussi la liste des x0_pred / x_t intermédiaires (pour le GIF)."""
        x = torch.randn(shape, device=self.device)
        traj = []
        for t in reversed(range(self.T)):
            out = self.model_output(model, x, t, y, guidance)
            x0 = self.predict_x0(x, t, out)
            mean = self.post_coef_x0[t] * x0 + self.post_coef_xt[t] * x
            if t > 0:
                x = mean + self.post_var[t].sqrt() * torch.randn_like(x)
            else:
                x = mean  # dernière étape : pas de bruit ajouté
            if traj_every and (t % traj_every == 0):
                traj.append(x.clone())
        return (x, traj) if traj_every else x

    @torch.no_grad()
    def sample_ddim(self, model, y, shape, steps=50, eta=0.0, guidance=3.0, traj_every=0):
        """Sampler DDIM (Song et al. 2021) : on saute des étapes, sur une sous-suite de `steps` instants.

        À partir de x0_pred et eps à l'instant t, on va directement à t_prev :
          x_{t_prev} = sqrt(ab_prev) x0 + sqrt(1 - ab_prev - sigma^2) eps + sigma z
          sigma = eta * sqrt((1 - ab_prev) / (1 - ab)) * sqrt(1 - ab / ab_prev)
        eta = 0 : déterministe (même bruit initial -> même image) ; eta = 1 : proche de DDPM.
        Le MÊME réseau que DDPM est utilisé : aucun réentraînement nécessaire.
        """
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()  # ex. 999, 979, ..., 0
        x = torch.randn(shape, device=self.device)
        traj = []
        for i, t in enumerate(ts):
            out = self.model_output(model, x, t, y, guidance)
            x0 = self.predict_x0(x, t, out)
            ab = self.alpha_bar[t]
            ab_prev = self.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=self.device)
            # On (re)calcule eps à partir du x0 clampé : cohérent avec x0, et valable en mode eps comme en mode v
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            sigma = eta * ((1 - ab_prev) / (1 - ab)).sqrt() * (1 - ab / ab_prev).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and i + 1 < len(ts):
                x = x + sigma * torch.randn_like(x)
            if traj_every and (i % traj_every == 0 or i == len(ts) - 1):
                traj.append(x.clone())
        return (x, traj) if traj_every else x
