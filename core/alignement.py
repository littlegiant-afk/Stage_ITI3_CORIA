"""Vérification de l'alignement entre le rendu forward (jumeau numérique) et une photo
réelle, par comparaison de contours (IoU + distance de Chamfer)."""

import json
import cv2
import numpy as np
from matplotlib import pyplot as plt
import mitsuba as mi

from core.outil import obtenir_taille, obtenir_image
from core.scene import scene_final_config
from core.goutte import corriger_position_aiguille_3D
from constantes.constantes import SPP


def extraire_contours_robustes(image_gray):
    """Binarise (Otsu) et extrait les contours (Canny) d'une image en niveaux de gris, après
    un léger flou pour lisser le bruit du capteur."""
    if image_gray.dtype != np.uint8:
        image_gray = (np.clip(image_gray, 0, 1) * 255).astype(np.uint8)

    blurred = cv2.GaussianBlur(image_gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(thresh, 50, 150)
    return thresh, edges


def calculer_distance_chamfer(edges_ref, edges_virt):
    """Distance de Chamfer moyenne entre deux images de contours (idéalement proche de 0
    px). Chaque arête virtuelle/réelle est comparée à la carte de distance de l'autre."""
    dist_map_ref = cv2.distanceTransform(cv2.bitwise_not(edges_ref), cv2.DIST_L2, 5)
    dist_map_virt = cv2.distanceTransform(cv2.bitwise_not(edges_virt), cv2.DIST_L2, 5)

    distances_v_vers_r = dist_map_ref[edges_virt > 0]
    distances_r_vers_v = dist_map_virt[edges_ref > 0]
    if len(distances_v_vers_r) == 0 or len(distances_r_vers_v) == 0:
        return float('inf')

    return (np.mean(distances_v_vers_r) + np.mean(distances_r_vers_v)) / 2.0


def verifier_alignement_robuste(image_ref, image_virtuelle, chemin_sauvegarde=None):
    """
    Compare l'image réelle et le rendu virtuel : score IoU (recouvrement des masques) et
    distance de Chamfer (écart moyen entre contours, en pixels). Sauvegarde une figure de
    contrôle (masque réel, contours virtuels, superposition) si un chemin est fourni.

    Retourne (iou, chamfer).
    """
    if image_ref.max() <= 1.0:
        image_ref = (image_ref * 255).astype(np.uint8)
    if image_virtuelle.max() <= 1.0:
        image_virtuelle = (image_virtuelle * 255).astype(np.uint8)

    gray_r = cv2.cvtColor(image_ref, cv2.COLOR_RGB2GRAY) if len(image_ref.shape) == 3 else image_ref
    gray_v = cv2.cvtColor(image_virtuelle, cv2.COLOR_RGB2GRAY) if len(image_virtuelle.shape) == 3 else image_virtuelle

    mask_r, edges_r = extraire_contours_robustes(gray_r)
    mask_v, edges_v = extraire_contours_robustes(gray_v)

    intersection = np.logical_and(mask_r > 0, mask_v > 0).sum()
    union = np.logical_or(mask_r > 0, mask_v > 0).sum()
    iou = intersection / (union + 1e-6)
    chamfer = calculer_distance_chamfer(edges_r, edges_v)

    overlay = cv2.cvtColor(gray_r, cv2.COLOR_GRAY2RGB)
    overlay = (overlay * 0.5).astype(np.uint8)
    overlay[edges_r > 0] = [255, 0, 0]  # réalité en rouge
    overlay[edges_v > 0] = [0, 255, 0]  # virtuel en vert

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(mask_r, cmap='gray')
    axes[0].set_title("Masque réel")
    axes[1].imshow(edges_v, cmap='gray')
    axes[1].set_title("Contours virtuels")
    axes[2].imshow(overlay)
    axes[2].set_title(f"IoU : {iou:.3f}  |  Chamfer : {chamfer:.2f} px")
    if chemin_sauvegarde:
        plt.savefig(chemin_sauvegarde, dpi=150)
    plt.show()

    return iou, chamfer


def pipeline_alignement(chemin_image, chemin_res, numero, chemin_calib_json, chemin_opti_json=None):
    """
    Vérifie l'alignement entre le rendu forward et une photo réelle : demande la
    configuration de la scène (aiguille, goutte), corrige la position 3D de l'aiguille pour
    coller à la photo, rend la scène et affiche les scores IoU / Chamfer.
    """
    chemin_image_complete = f"{chemin_image}/DB0A{numero}.CR2"
    image_ref = obtenir_image(chemin_image_complete)
    taille_image = obtenir_taille(image_ref)

    # Vue collectée pour une future correction de distorsion (non encore appliquée : les
    # matrices caméra ne portent pas de distorsion mesurée à ce stade du projet).
    vue = input("Veuillez indiquer la vue (A ou B) pour la correction de distorsion : ").strip().upper()

    try:
        with open(chemin_calib_json, "r", encoding="utf-8") as f:
            calib_data = json.load(f)
    except Exception as e:
        print(f"Impossible de charger la calibration : {e}")

    inclure_aiguille = input("Voulez-vous inclure l'aiguille dans la scène ? (o/n) : ").strip().lower() == 'o'
    inclure_goutte = False
    if inclure_aiguille:
        inclure_goutte = input("Voulez-vous inclure la goutte dans la scène ? (o/n) : ").strip().lower() == 'o'
    else:
        print("Pas d'aiguille -> pas de goutte (elle s'y accroche), question sautée.")

    # Correction ponctuelle de la position 3D de l'aiguille (voir
    # core.goutte.corriger_position_aiguille_3D) : la position triangulée à la calibration
    # peut diverger nettement de la position réelle sur une photo donnée. Sans cette
    # correction, la goutte peut avoir la bonne forme mais être rendue légèrement au mauvais
    # endroit, dégradant le score d'alignement (Chamfer) indépendamment de la qualité de la
    # reconstruction de la goutte elle-même.
    correction_aiguille_xyz = None
    if inclure_aiguille:
        try:
            with open(chemin_calib_json, "r", encoding="utf-8") as f:
                calib_data = json.load(f)
            P_A = np.array(calib_data["A"]["matrice_projection_P"])
            aiguille_3D = np.array(calib_data["aiguille_3D"])
            correction_aiguille_xyz = corriger_position_aiguille_3D(image_ref, P_A, aiguille_3D)
            if abs(correction_aiguille_xyz[0]) > 0.05:
                print(f"\nCorrection de position aiguille appliquée : "
                      f"{correction_aiguille_xyz[0]:+.2f}mm en X (position triangulée décalée "
                      f"par rapport à la position réelle sur cette photo).")
        except Exception as e:
            print(f"Correction de position aiguille impossible : {e}")

    scene_dict = scene_final_config(
        taille_image, chemin_calib_json=chemin_calib_json, chemin_opti_json=chemin_opti_json,
        inclure_aiguille=inclure_aiguille, inclure_goutte=inclure_goutte, integrateur=True,
        correction_aiguille_xyz=correction_aiguille_xyz
    )

    print("Rendu et vérification de l'alignement...")

    scene = mi.load_dict(scene_dict)
    image_virtuelle = np.array(mi.render(scene, spp=SPP))

    image_virtuelle_8u = (np.clip(image_virtuelle, 0, 1) * 255).astype(np.uint8)
    if len(image_virtuelle_8u.shape) == 3:
        image_virtuelle_8u = cv2.cvtColor(image_virtuelle_8u, cv2.COLOR_RGB2GRAY)

    image_ref_down = cv2.resize(image_ref, taille_image, interpolation=cv2.INTER_AREA)

    iou, chamfer = verifier_alignement_robuste(image_ref_down, image_virtuelle_8u, chemin_sauvegarde=chemin_res)

    print("============================================================")
    print(f" - Score IoU      : {iou:.4f}  (cible > 0.85)")
    print(f" - Dist. Chamfer  : {chamfer:.2f} px  (cible < 5.0 px)")
    if chamfer < 5.0:
        print(" -> Rendu et réalité : très bien alignés.")
    elif chamfer < 10.0:
        print(" -> Rendu et réalité : alignement moyen.")
    else:
        print(" -> Rendu et réalité : mauvais alignement détecté !")
