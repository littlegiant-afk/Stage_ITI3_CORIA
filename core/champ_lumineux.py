"""
Analyse du champ lumineux du fond diffus à partir des rayons rétro-tracés
(core.caustique), agrégés sur plusieurs photos de gouttes.

Répond directement aux questions du sujet de stage :
  1. Le fond correspond-il à une source surfacique uniforme et lambertienne ?
     -> Test : pour une source lambertienne, la radiance L est INDÉPENDANTE de l'angle
        d'incidence θ. Pour une source uniforme, L est indépendante de la position (r)
        sur le disque. On trace L(θ) et L(r) et on ajuste des modèles concurrents.
  2. Trouver et implémenter un modèle de source adéquat dans la scène jumelle.
     -> Ajustement de modèles paramétriques (uniforme lambertien / lobe cos^m /
        vignettage radial), export d'une carte de radiance (bitmap EXR) directement
        utilisable comme texture d'émetteur par core.scene.disque_config.
"""

import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

import mitsuba as mi
from constantes.constantes import VARIANT
mi.set_variant(VARIANT)

from core.logger import Log


# ----------------------------------------------------------------------------------
# Agrégation
# ----------------------------------------------------------------------------------

def charger_rayons(dossier_rayons):
    """
    Charge et concatène tous les fichiers rayons_*.npz d'un dossier (un par photo,
    produits par core.caustique.pipeline_caustique).

    Retourne un dict {impacts, directions_incidentes, radiances, angles_incidence_deg,
    centre_disque, normale_disque, n_images}, ou None si le dossier est vide.
    """
    fichiers = sorted(glob.glob(os.path.join(dossier_rayons, "rayons_*.npz")))
    if not fichiers:
        Log.error(f"Aucun fichier rayons_*.npz dans {dossier_rayons} : lancer d'abord "
                  f"le rétro-tracé (option -rt).")
        return None

    impacts, dirs, rads, angles = [], [], [], []
    centre, normale = None, None
    for f in fichiers:
        d = np.load(f)
        impacts.append(d["impacts"])
        dirs.append(d["directions_incidentes"])
        rads.append(d["radiances"])
        angles.append(d["angles_incidence_deg"])
        centre = d["centre_disque"]
        normale = d["normale_disque"]

    Log.info(f"{len(fichiers)} image(s) chargée(s), "
             f"{sum(len(r) for r in rads)} rayons au total.")
    return {
        "impacts": np.concatenate(impacts),
        "directions_incidentes": np.concatenate(dirs),
        "radiances": np.concatenate(rads),
        "angles_incidence_deg": np.concatenate(angles),
        "centre_disque": centre,
        "normale_disque": normale,
        "n_images": len(fichiers),
    }


def _coordonnees_locales_disque(impacts, centre, normale):
    """Projette les impacts 3D dans le repère 2D local du plan du disque.
    Retourne (x_loc, y_loc, r) en mm."""
    nd = normale / np.linalg.norm(normale)
    ref = np.array([0.0, 1.0, 0.0])
    if abs(nd @ ref) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, nd); e1 /= np.linalg.norm(e1)
    e2 = np.cross(nd, e1)
    rel = impacts - centre
    x_loc, y_loc = rel @ e1, rel @ e2
    return x_loc, y_loc, np.sqrt(x_loc ** 2 + y_loc ** 2)


# ----------------------------------------------------------------------------------
# Modèles de source et tests d'hypothèse
# ----------------------------------------------------------------------------------

def _modele_lambertien(theta_deg, L0):
    """H0 du sujet : radiance constante, indépendante de l'angle."""
    return np.full_like(np.asarray(theta_deg, dtype=float), L0)


def _modele_lobe(theta_deg, L0, m):
    """Lobe d'émission non-lambertien : L(θ) = L0 · cos^m(θ). m=0 <=> lambertien."""
    return L0 * np.cos(np.radians(theta_deg)) ** m


def _modele_radial(r_mm, L0, a2, a4):
    """Vignettage radial (non-uniformité spatiale) : L(r) = L0 (1 + a2 r² + a4 r⁴)."""
    return L0 * (1.0 + a2 * r_mm ** 2 + a4 * r_mm ** 4)


def _r_carre(y, y_pred):
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _binner(x, y, nb_bins=18):
    """Moyenne et écart-type de y par bin de x. Retourne (centres, moyennes, stds, n)."""
    bords = np.linspace(x.min(), x.max() + 1e-9, nb_bins + 1)
    centres, moys, stds, ns = [], [], [], []
    for i in range(nb_bins):
        m = (x >= bords[i]) & (x < bords[i + 1])
        if m.sum() >= 5:
            centres.append(0.5 * (bords[i] + bords[i + 1]))
            moys.append(y[m].mean())
            stds.append(y[m].std())
            ns.append(int(m.sum()))
    return (np.array(centres), np.array(moys), np.array(stds), np.array(ns))


def analyser_champ_lumineux(donnees, dossier_sortie):
    """
    Teste l'hypothèse « source surfacique uniforme et lambertienne » et ajuste les
    modèles concurrents. Produit une figure de synthèse et retourne un dict de
    paramètres/verdicts, également sauvegardé en JSON.
    """
    theta = donnees["angles_incidence_deg"]
    L = donnees["radiances"]
    _, _, r = _coordonnees_locales_disque(donnees["impacts"], donnees["centre_disque"],
                                          donnees["normale_disque"])

    # --- Dépendance angulaire (lambertien ?) ---
    c_t, m_t, s_t, n_t = _binner(theta, L)
    resultats = {"n_rayons": int(len(L)), "n_images": donnees["n_images"]}

    if len(c_t) >= 3:
        p_lamb, _ = curve_fit(_modele_lambertien, c_t, m_t, p0=[m_t.mean()])
        r2_lamb = _r_carre(m_t, _modele_lambertien(c_t, *p_lamb))
        try:
            p_lobe, _ = curve_fit(_modele_lobe, c_t, m_t, p0=[m_t.mean(), 0.0],
                                  maxfev=5000)
            r2_lobe = _r_carre(m_t, _modele_lobe(c_t, *p_lobe))
        except RuntimeError:
            p_lobe, r2_lobe = (float('nan'), float('nan')), float('nan')

        variation_rel = (m_t.max() - m_t.min()) / m_t.mean() if m_t.mean() > 0 else 0.0
        resultats["angulaire"] = {
            "L0_lambertien": float(p_lamb[0]),
            "R2_lambertien": float(r2_lamb),
            "exposant_lobe_m": float(p_lobe[1]),
            "R2_lobe": float(r2_lobe),
            "variation_relative_L_sur_theta": float(variation_rel),
            "plage_theta_deg": [float(theta.min()), float(theta.max())],
        }
        # Verdict : lambertien si la variation binée de L sur la plage d'angles reste
        # faible ET si le lobe ajusté est quasi plat (|m| petit).
        lambertien = variation_rel < 0.10 and abs(p_lobe[1]) < 0.5
        resultats["angulaire"]["verdict_lambertien"] = bool(lambertien)
    else:
        Log.warning("Plage angulaire trop étroite pour conclure sur le caractère "
                     "lambertien : multiplier les positions de goutte (translation "
                     "multi-axes) pour élargir l'échantillonnage angulaire.")
        resultats["angulaire"] = {"verdict_lambertien": None,
                                  "plage_theta_deg": [float(theta.min()), float(theta.max())]}

    # --- Dépendance spatiale (uniforme ?) ---
    c_r, m_r, s_r, n_r = _binner(r, L)
    if len(c_r) >= 4:
        p_rad, _ = curve_fit(_modele_radial, c_r, m_r, p0=[m_r.mean(), 0.0, 0.0],
                             maxfev=5000)
        r2_rad = _r_carre(m_r, _modele_radial(c_r, *p_rad))
        variation_rel_r = (m_r.max() - m_r.min()) / m_r.mean() if m_r.mean() > 0 else 0.0
        resultats["spatial"] = {
            "L0": float(p_rad[0]), "a2_par_mm2": float(p_rad[1]),
            "a4_par_mm4": float(p_rad[2]), "R2_radial": float(r2_rad),
            "variation_relative_L_sur_r": float(variation_rel_r),
            "verdict_uniforme": bool(variation_rel_r < 0.10),
        }
    else:
        resultats["spatial"] = {"verdict_uniforme": None}

    # --- Figure de synthèse ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].errorbar(c_t, m_t, yerr=s_t / np.sqrt(np.maximum(n_t, 1)), fmt='o',
                     capsize=3, label="Mesures (binées)")
    if len(c_t) >= 3:
        tt = np.linspace(c_t.min(), c_t.max(), 200)
        axes[0].plot(tt, _modele_lambertien(tt, *p_lamb), '--',
                     label=f"Lambertien (R²={r2_lamb:.3f})")
        if np.isfinite(r2_lobe):
            axes[0].plot(tt, _modele_lobe(tt, *p_lobe), '-',
                         label=f"cos^m, m={p_lobe[1]:.2f} (R²={r2_lobe:.3f})")
    axes[0].set_xlabel("Angle d'incidence θ (°)")
    axes[0].set_ylabel("Radiance relative L / L_fond")
    axes[0].set_title("Dépendance angulaire — test lambertien")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].errorbar(c_r, m_r, yerr=s_r / np.sqrt(np.maximum(n_r, 1)), fmt='o',
                     capsize=3, label="Mesures (binées)")
    if len(c_r) >= 4:
        rr = np.linspace(0, c_r.max(), 200)
        axes[1].plot(rr, _modele_radial(rr, *p_rad), '-',
                     label=f"Radial ordre 4 (R²={r2_rad:.3f})")
    axes[1].set_xlabel("Distance au centre du disque r (mm)")
    axes[1].set_ylabel("Radiance relative L / L_fond")
    axes[1].set_title("Dépendance spatiale — test d'uniformité")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    chemin_fig = os.path.join(dossier_sortie, "analyse_champ_lumineux.png")
    plt.savefig(chemin_fig, dpi=150)
    plt.show()

    chemin_json = os.path.join(dossier_sortie, "champ_lumineux.json")
    with open(chemin_json, "w", encoding="utf-8") as f:
        json.dump(resultats, f, indent=4, ensure_ascii=False)

    # Restitution lisible
    ang = resultats["angulaire"]
    spa = resultats["spatial"]
    if ang.get("verdict_lambertien") is not None:
        (Log.success if ang["verdict_lambertien"] else Log.warning)(
            f"Lambertien : {'OUI' if ang['verdict_lambertien'] else 'NON'} "
            f"(variation L(θ) : {ang['variation_relative_L_sur_theta']*100:.1f}%, "
            f"lobe m = {ang['exposant_lobe_m']:.2f})")
    if spa.get("verdict_uniforme") is not None:
        (Log.success if spa["verdict_uniforme"] else Log.warning)(
            f"Uniforme : {'OUI' if spa['verdict_uniforme'] else 'NON'} "
            f"(variation L(r) : {spa['variation_relative_L_sur_r']*100:.1f}%)")
    Log.success(f"Analyse sauvegardée : {chemin_json}")

    return resultats


# ----------------------------------------------------------------------------------
# Export du modèle de source vers la scène jumelle
# ----------------------------------------------------------------------------------

def generer_texture_radiance(donnees, diametre_disque_mm, dossier_sortie,
                             resolution=128, sigma_lissage_mm=1.5):
    """
    Construit une carte de radiance 2D du disque à partir des impacts mesurés
    (moyenne par cellule + lissage gaussien pondéré par la densité d'échantillons,
    repli sur la médiane globale là où aucun rayon n'est passé), et l'exporte en EXR :
    directement utilisable comme texture d'émetteur (voir scene.disque_config,
    paramètre chemin_texture).

    Retourne le chemin du fichier EXR.
    """
    from scipy.ndimage import gaussian_filter

    x, y, _ = _coordonnees_locales_disque(donnees["impacts"], donnees["centre_disque"],
                                          donnees["normale_disque"])
    L = donnees["radiances"]
    rayon = diametre_disque_mm / 2.0

    somme = np.zeros((resolution, resolution))
    compte = np.zeros((resolution, resolution))
    ix = np.clip(((x + rayon) / (2 * rayon) * resolution).astype(int), 0, resolution - 1)
    iy = np.clip(((y + rayon) / (2 * rayon) * resolution).astype(int), 0, resolution - 1)
    np.add.at(somme, (iy, ix), L)
    np.add.at(compte, (iy, ix), 1.0)

    sigma_px = sigma_lissage_mm / (2 * rayon) * resolution
    somme_l = gaussian_filter(somme, sigma_px)
    compte_l = gaussian_filter(compte, sigma_px)

    mediane = float(np.median(L))
    carte = np.where(compte_l > 1e-3, somme_l / np.maximum(compte_l, 1e-9), mediane)
    carte = np.clip(carte, 0.0, None).astype(np.float32)

    chemin_exr = os.path.join(dossier_sortie, "radiance_disque.exr")
    mi.Bitmap(np.stack([carte] * 3, axis=-1)).write(chemin_exr)

    plt.figure(figsize=(6, 5))
    plt.imshow(carte, cmap='inferno', extent=[-rayon, rayon, -rayon, rayon])
    plt.colorbar(label="Radiance relative")
    plt.title("Carte de radiance mesurée du fond diffus")
    plt.xlabel("x (mm)"); plt.ylabel("y (mm)")
    plt.savefig(os.path.join(dossier_sortie, "radiance_disque.png"), dpi=150)
    plt.show()

    couverture = float((compte > 0).mean()) * 100.0
    Log.info(f"Couverture du disque par les rayons : {couverture:.1f}% "
             f"(le reste est extrapolé à la médiane).")
    Log.success(f"Texture de radiance exportée : {chemin_exr}")
    return chemin_exr


def pipeline_champ_lumineux(chemin_destination, chemin_calib_json):
    """
    Pipeline d'analyse du champ lumineux : agrège les rayons rétro-tracés de toutes les
    photos traitées, teste l'hypothèse lambertienne/uniforme, ajuste les modèles de
    source, et exporte la carte de radiance pour la scène jumelle.
    """
    Log.step("Analyse du champ lumineux du fond diffus")

    dossier = os.path.join(chemin_destination, "champ_lumineux")
    donnees = charger_rayons(dossier)
    if donnees is None:
        return None

    resultats = analyser_champ_lumineux(donnees, dossier)

    diametre = None
    if os.path.exists(chemin_calib_json):
        with open(chemin_calib_json, "r", encoding="utf-8") as f:
            diametre = json.load(f).get("diametre_disque_mm")
    if diametre:
        if Log.ask("Exporter la carte de radiance en texture d'émetteur ? (o/n) :")\
                .strip().lower() == 'o':
            generer_texture_radiance(donnees, diametre, dossier)
    else:
        Log.warning("diametre_disque_mm absent de la calibration : texture non générée.")

    return resultats
