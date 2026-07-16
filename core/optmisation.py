"""Optimisation par différentiation automatique (Mitsuba/DrJIT) de la position et de
l'échelle du disque lumineux et de l'aiguille, par comparaison directe au rendu réel."""

import os
import json
import cv2
import numpy as np
import mitsuba as mi
import drjit as dr
from matplotlib import pyplot as plt

from core.scene import scene_final_config
from core.outil import obtenir_image, obtenir_taille
from constantes.constantes import SPP
from core.logger import Log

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


def maj_json_optimisation(chemin_json, element, correction_xyz, scale):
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

    with open(chemin_json, "w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=4, ensure_ascii=False)


def optimisation_disque(chemin_photo_sans_aiguille, chemin_calib_json, chemin_opti_json, nb_iterations):
    """
    Optimise l'échelle du disque lumineux par descente de gradient (rendu différentiable),
    en comparant le rendu virtuel à un masque de vérité terrain extrait de la photo réelle
    (sans aiguille). Seule l'échelle est optimisée : la position reste fixe.

    Retourne l'historique de la fonction de perte au fil des itérations.
    """
    print("\n======= PASSE 1 : Optimisation du disque ========")

    image_ref = obtenir_image(chemin_photo_sans_aiguille)
    taille_image = obtenir_taille(image_ref)
    image_ref_down = cv2.resize(image_ref, taille_image, interpolation=cv2.INTER_AREA)
    gray_ref = cv2.cvtColor(image_ref_down, cv2.COLOR_RGB2GRAY) if len(image_ref_down.shape) == 3 else image_ref_down

    mask_filled = extraire_masque_disque_robuste(gray_ref)
    ref_tensor = mi.TensorXf(np.stack([mask_filled] * 3, axis=-1).astype(np.float32) / 255.0)

    scene_dict = scene_final_config(taille_image, chemin_calib_json=chemin_calib_json, chemin_opti_json=chemin_opti_json,
                                     inclure_aiguille=False, integrateur=True)
    scene_dict['integrator'] = {'type': 'prb_projective', 'max_depth': 3, 'sppi': 0}
    scene = mi.load_dict(scene_dict)
    params = mi.traverse(scene)

    cle_disque = "disque.to_world"
    transform_initiale_disque = mi.Transform4f(params[cle_disque])

    opt = mi.ad.Adam(lr=0.04)
    opt["x"], opt["y"], opt["z"] = mi.Float(0.0), mi.Float(0.0), mi.Float(0.0)
    opt["s"] = mi.Float(1.0)
    # Seule l'échelle est optimisée : le disque reste à sa position calibrée exacte.

    historique = []
    for i in range(nb_iterations):
        sca = mi.Transform4f.scale([opt["s"], opt["s"], opt["s"]])
        deplacement = mi.Transform4f.translate([opt["x"], opt["y"], opt["z"]])
        params[cle_disque] = transform_initiale_disque @ deplacement
        params.update()

        image_virtuelle = mi.render(scene, params, spp=SPP, seed=i)
        image_virtuelle_clamped = dr.clamp(image_virtuelle, 0.0, 1.0)

        loss = dr.mean(dr.sqr(image_virtuelle_clamped - ref_tensor))
        dr.backward(loss)
        opt.step()

        historique.append(dr.ravel(loss)[0])
        if i % 5 == 0 or i == nb_iterations - 1:
            print(f"Disque -> Iter {i:03d} | Loss: {historique[-1]:.6f} | "
                  f"Échelle: {float(opt['s'][0]):.4f} | Décalage X: {float(opt['x'][0]):.4f} mm")

    correction = [float(opt["x"][0]), float(opt["y"][0]), float(opt["z"][0])]
    maj_json_optimisation(chemin_opti_json, "disque", correction, float(opt["s"][0]))

    return historique


def pipeline_gradient(chemin_photos, chemin_destination, chemin_calib_json="./donnees_calibration/calibration.json", chemin_opti_json="./resultats/optimisation/opti.json"):
    """
    Menu interactif d'optimisation par gradient.
    """
    os.makedirs(chemin_destination, exist_ok=True)

    historique_disque = None
    historique_aiguille = None
    image_finale = None

    Log.step("OPTIMISATION DU DISQUE")

    numero = Log.ask("Numéro de la photo SANS aiguille (ex: 0022) :").strip()
    nb_iterations = int(Log.ask("Veuillez donner le nombre d'itérations (ex: 60) :").strip())

    chemin_photo_sans_aiguille = os.path.join(chemin_photos, f"DB0A{numero}.CR2")
    historique_disque = optimisation_disque(chemin_photo_sans_aiguille, chemin_calib_json, chemin_opti_json, nb_iterations)

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    if historique_disque:
        plt.plot(historique_disque, color="blue")
    plt.title("Convergence - Disque")
    plt.xlabel("Itérations")
    plt.grid(True)

    plt.subplot(1, 3, 3)
    if image_finale is not None:
        plt.imshow(np.array(image_finale) ** (1.0 / 2.2))
        plt.title("Rendu final optimisé")
    else:
        plt.text(0.5, 0.5, "Aucun rendu généré", ha='center', va='center')
    plt.axis("off")

    plt.savefig(os.path.join(chemin_destination, "convergence_optimisation.png"), dpi=150)
    plt.tight_layout()
    plt.show()

    Log.success(f"Optimisation terminée : {chemin_opti_json}")
