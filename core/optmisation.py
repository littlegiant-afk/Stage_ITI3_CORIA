"""Optimisation par différentiation automatique (Mitsuba/DrJIT) :

  - PASSE 1 (géométrie) : position et échelle du disque lumineux, contre un masque
    binaire extrait d'une photo réelle sans aiguille.
  - PASSE 2 (radiométrie) : carte de radiance du disque (texture bitmap optimisable),
    contre la photo réelle LINÉAIRE elle-même — c'est la voie « rendu différentiable »
    vers le modèle de source du sujet de stage, complémentaire du rétro-tracé
    géométrique de core.caustique.

Correctif majeur par rapport à la version précédente : l'échelle `s` était calculée
(`sca`) mais jamais appliquée à la transformation du disque — son gradient était nul et
la valeur sauvegardée restait la valeur initiale. La transformation est désormais
composée translation @ échelle, et les deux reçoivent un gradient réel.
"""

import os
import json
import cv2
import numpy as np
import mitsuba as mi
import drjit as dr
from matplotlib import pyplot as plt

from core.scene import scene_final_config
from core.outil import obtenir_image, obtenir_image_lineaire, obtenir_taille
from constantes.constantes import SPP
from core.logger import Log

# SPP réduit pendant l'optimisation : le gradient n'a pas besoin de la qualité du rendu
# final, et chaque itération rend l'image complète.
SPP_OPTIMISATION = 64


def extraire_masque_disque_robuste(image_gray):
    """Génère un masque de vérité terrain du disque lumineux (cercle englobant plein, sans
    érosion), avec une bordure de sécurité pour éviter toute liaison parasite au cadre."""
    blurred = cv2.GaussianBlur(image_gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    h, w = thresh.shape
    cv2.rectangle(thresh, (0, 0), (w - 1, h - 1), 0, thickness=5)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_filled = np.zeros_like(thresh)
    if not contours:
        return mask_filled

    meilleur_contour = max(contours, key=cv2.contourArea)
    ((cx, cy), rayon) = cv2.minEnclosingCircle(meilleur_contour)
    cv2.circle(mask_filled, (int(cx), int(cy)), int(rayon), 255, thickness=cv2.FILLED)

    return mask_filled


def maj_json_optimisation(chemin_json, element, correction_xyz, scale, extra=None):
    """Met à jour (ou crée) le fichier JSON d'optimisation avec la correction de position
    et l'échelle trouvées pour un élément de la scène (disque, aiguille, ...)."""
    donnees = {}
    os.makedirs(os.path.dirname(chemin_json), exist_ok=True)

    if os.path.exists(chemin_json):
        try:
            with open(chemin_json, "r", encoding="utf-8") as f:
                donnees = json.load(f)
        except Exception:
            pass

    donnees[element] = {"correction_XYZ": correction_xyz, "scale": scale}
    if extra:
        donnees[element].update(extra)

    with open(chemin_json, "w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=4, ensure_ascii=False)


# ----------------------------------------------------------------------------------
# PASSE 1 : géométrie du disque (position + échelle)
# ----------------------------------------------------------------------------------

def optimisation_disque(chemin_photo_sans_aiguille, chemin_calib_json, chemin_opti_json,
                        nb_iterations, optimiser_position=False):
    """
    Optimise l'échelle (et optionnellement la position) du disque lumineux par descente
    de gradient, en comparant le rendu virtuel à un masque de vérité terrain extrait de
    la photo réelle (sans aiguille).

    Retourne l'historique de la fonction de perte.
    """
    Log.step("PASSE 1 : géométrie du disque")

    image_ref = obtenir_image(chemin_photo_sans_aiguille)
    taille_image = obtenir_taille(image_ref)
    image_ref_down = cv2.resize(image_ref, taille_image, interpolation=cv2.INTER_AREA)
    gray_ref = cv2.cvtColor(image_ref_down, cv2.COLOR_RGB2GRAY) \
        if len(image_ref_down.shape) == 3 else image_ref_down

    mask_filled = extraire_masque_disque_robuste(gray_ref)
    ref_tensor = mi.TensorXf(np.stack([mask_filled] * 3, axis=-1).astype(np.float32) / 255.0)

    scene_dict = scene_final_config(taille_image, chemin_calib_json=chemin_calib_json,
                                    chemin_opti_json=chemin_opti_json,
                                    inclure_aiguille=False, integrateur=True)
    scene_dict['integrator'] = {'type': 'prb_projective', 'max_depth': 3, 'sppi': 0}
    scene = mi.load_dict(scene_dict)
    params = mi.traverse(scene)

    cle_disque = "disque.to_world"
    transform_initiale = mi.Transform4f(params[cle_disque])

    opt = mi.ad.Adam(lr=0.04)
    opt["s"] = mi.Float(1.0)
    if optimiser_position:
        opt["x"], opt["y"], opt["z"] = mi.Float(0.0), mi.Float(0.0), mi.Float(0.0)

    historique = []
    for i in range(nb_iterations):
        opt["s"] = dr.clamp(opt["s"], 0.2, 5.0)

        # CORRECTIF : l'échelle est désormais réellement appliquée à la transformation.
        # L'échelle en Z du disque est sans effet (surface plane) mais reste à s pour
        # l'homogénéité.
        transfo = mi.Transform4f.scale([opt["s"], opt["s"], opt["s"]])
        if optimiser_position:
            transfo = mi.Transform4f.translate([opt["x"], opt["y"], opt["z"]]) @ transfo
        params[cle_disque] = transform_initiale @ transfo
        params.update()

        image_virtuelle = mi.render(scene, params, spp=SPP_OPTIMISATION, seed=i)
        image_virtuelle_clamped = dr.clamp(image_virtuelle, 0.0, 1.0)

        loss = dr.mean(dr.sqr(image_virtuelle_clamped - ref_tensor))
        dr.backward(loss)
        opt.step()

        historique.append(dr.ravel(loss)[0])
        if i % 5 == 0 or i == nb_iterations - 1:
            msg = f"Disque -> Iter {i:03d} | Loss: {historique[-1]:.6f} | " \
                  f"Échelle: {float(opt['s'][0]):.4f}"
            if optimiser_position:
                msg += f" | dX: {float(opt['x'][0]):+.4f} mm"
            print(msg)

    correction = [float(opt["x"][0]), float(opt["y"][0]), float(opt["z"][0])] \
        if optimiser_position else [0.0, 0.0, 0.0]
    maj_json_optimisation(chemin_opti_json, "disque", correction, float(opt["s"][0]))

    return historique


# ----------------------------------------------------------------------------------
# PASSE 2 : radiométrie du disque (carte de radiance optimisable)
# ----------------------------------------------------------------------------------

def optimisation_radiance_disque(chemin_photo_sans_aiguille, chemin_calib_json,
                                 chemin_opti_json, nb_iterations,
                                 resolution_texture=64,
                                 chemin_texture_sortie="./resultats/optimisation/radiance_disque_opti.exr"):
    """
    Optimise la CARTE DE RADIANCE du disque lumineux (texture bitmap, résolution modérée)
    contre la photo réelle linéaire, par rendu différentiable. La géométrie (position,
    échelle) est figée aux valeurs de la passe 1.

    C'est l'implémentation « rendu inverse » du modèle de source du sujet : au lieu de
    supposer une radiance uniforme, on laisse la comparaison rendu/réel dicter la
    distribution spatiale d'émission. À confronter à la carte issue du rétro-tracé
    géométrique (core.champ_lumineux.generer_texture_radiance) : la concordance des deux
    méthodes indépendantes est un résultat en soi.

    Retourne (historique de perte, chemin de la texture EXR).
    """
    Log.step("PASSE 2 : radiance du disque (texture)")

    # Référence LINÉAIRE : indispensable pour comparer des radiances (le rendu Mitsuba
    # est linéaire ; la photo postprocessée par défaut est gamma-encodée).
    image_ref = obtenir_image_lineaire(chemin_photo_sans_aiguille)
    taille_image = obtenir_taille(image_ref)
    image_ref_down = cv2.resize(image_ref, taille_image, interpolation=cv2.INTER_AREA)
    if image_ref_down.ndim == 2:
        image_ref_down = np.stack([image_ref_down] * 3, axis=-1)
    # Normalisation par la médiane du disque pour caler les échelles radiométriques.
    gray = image_ref_down.mean(axis=2)
    masque = extraire_masque_disque_robuste(
        (np.clip(gray / max(gray.max(), 1e-9), 0, 1) * 255).astype(np.uint8))
    ref_med = float(np.median(gray[masque > 0])) if (masque > 0).any() else float(gray.max())
    ref_tensor = mi.TensorXf((image_ref_down / max(ref_med, 1e-9)).astype(np.float32))

    # Scène avec texture initiale uniforme sur l'émetteur.
    texture_init = np.ones((resolution_texture, resolution_texture, 3), dtype=np.float32)
    os.makedirs(os.path.dirname(chemin_texture_sortie), exist_ok=True)
    chemin_texture_init = chemin_texture_sortie.replace(".exr", "_init.exr")
    mi.Bitmap(texture_init).write(chemin_texture_init)

    scene_dict = scene_final_config(taille_image, chemin_calib_json=chemin_calib_json,
                                    chemin_opti_json=chemin_opti_json,
                                    inclure_aiguille=False, integrateur=True,
                                    chemin_texture_disque=chemin_texture_init)
    scene_dict['integrator'] = {'type': 'prb', 'max_depth': 3}
    scene = mi.load_dict(scene_dict)
    params = mi.traverse(scene)

    # Repère la clé de la texture d'émission dans le graphe de paramètres.
    cle_radiance = next((k for k in params.keys()
                         if k.startswith("disque") and "radiance" in k and "data" in k), None)
    if cle_radiance is None:
        Log.error("Clé de radiance texturée introuvable dans la scène : "
                  "vérifier disque_config(chemin_texture=...).")
        return None, None

    opt = mi.ad.Adam(lr=0.05)
    opt[cle_radiance] = params[cle_radiance]

    historique = []
    for i in range(nb_iterations):
        opt[cle_radiance] = dr.clamp(opt[cle_radiance], 0.0, 10.0)  # radiance positive
        params[cle_radiance] = opt[cle_radiance]
        params.update()

        image_virtuelle = mi.render(scene, params, spp=SPP_OPTIMISATION, seed=i)
        loss = dr.mean(dr.sqr(image_virtuelle - ref_tensor))
        dr.backward(loss)
        opt.step()

        historique.append(dr.ravel(loss)[0])
        if i % 5 == 0 or i == nb_iterations - 1:
            print(f"Radiance -> Iter {i:03d} | Loss: {historique[-1]:.6f}")

    carte_finale = np.array(opt[cle_radiance])
    mi.Bitmap(carte_finale.astype(np.float32)).write(chemin_texture_sortie)
    maj_json_optimisation(chemin_opti_json, "radiance_disque", [0.0, 0.0, 0.0], 1.0,
                          extra={"texture": chemin_texture_sortie,
                                 "resolution": resolution_texture})

    plt.figure(figsize=(6, 5))
    plt.imshow(carte_finale.mean(axis=2) if carte_finale.ndim == 3 else carte_finale,
               cmap='inferno')
    plt.colorbar(label="Radiance relative optimisée")
    plt.title("Carte de radiance du disque (rendu inverse)")
    plt.savefig(chemin_texture_sortie.replace(".exr", ".png"), dpi=150)
    plt.show()

    Log.success(f"Texture de radiance optimisée : {chemin_texture_sortie}")
    return historique, chemin_texture_sortie


# ----------------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------------

def pipeline_gradient(chemin_photos, chemin_destination,
                      chemin_calib_json="./donnees_calibration/calibration.json",
                      chemin_opti_json="./resultats/optimisation/opti.json"):
    """
    Menu interactif d'optimisation par gradient : géométrie du disque (passe 1) puis,
    au choix, sa carte de radiance (passe 2). Affiche et sauvegarde les courbes de
    convergence.
    """
    os.makedirs(chemin_destination, exist_ok=True)

    Log.step("OPTIMISATION PAR RENDU DIFFÉRENTIABLE")

    numero = Log.ask("Numéro de la photo SANS aiguille (ex: 0022) :").strip()
    nb_iterations = int(Log.ask("Nombre d'itérations (ex: 60) :").strip())
    chemin_photo = os.path.join(chemin_photos, f"DB0A{numero}.CR2")

    historique_disque = optimisation_disque(chemin_photo, chemin_calib_json,
                                            chemin_opti_json, nb_iterations)

    historique_radiance = None
    if Log.ask("Optimiser aussi la carte de radiance du disque ? (o/n) :")\
            .strip().lower() == 'o':
        historique_radiance, _ = optimisation_radiance_disque(
            chemin_photo, chemin_calib_json, chemin_opti_json, nb_iterations)

    nb_courbes = 2 if historique_radiance else 1
    plt.figure(figsize=(6 * nb_courbes, 5))
    plt.subplot(1, nb_courbes, 1)
    plt.plot(historique_disque, color="blue")
    plt.title("Convergence — géométrie disque")
    plt.xlabel("Itérations"); plt.grid(True)
    if historique_radiance:
        plt.subplot(1, nb_courbes, 2)
        plt.plot(historique_radiance, color="orange")
        plt.title("Convergence — radiance disque")
        plt.xlabel("Itérations"); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(chemin_destination, "convergence_optimisation.png"), dpi=150)
    plt.show()

    Log.success(f"Optimisation terminée : {chemin_opti_json}")
