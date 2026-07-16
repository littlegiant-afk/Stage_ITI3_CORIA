"""Affichage du repère 3D (axes X/Y/Z) projeté sur une photo de calibration, pour vérifier
visuellement la cohérence de la pose caméra retrouvée."""

import os
import json
import cv2
import numpy as np
from core.outil import obtenir_image
from core.logger import Log

def generer_scene_jumelle(chemin_image, dossier_json_res, taille_axe_mm=10.0,
                           dossier_sortie="./donnees_calibration/resultat"):
    """
    Projette un repère 3D (axes X, Y, Z) sur une photo de calibration, à l'origine connue
    de cette image, en utilisant la pose caméra retrouvée pour la vue correspondante.

    Retourne le chemin de l'image annotée sauvegardée, ou None en cas d'échec.
    """
    chemin_calib = os.path.join(dossier_json_res, "calibration_res.json")
    chemin_donnees = os.path.join(dossier_json_res, "donnees.json")

    nom_fichier = os.path.basename(chemin_image)
    img_rgb = obtenir_image(chemin_image)
    if img_rgb is None:
        print(f"[ ! ] Erreur de lecture : {chemin_image}")
        return None

    try:
        with open(chemin_calib, "r", encoding="utf-8") as f:
            calibration = json.load(f)
        with open(chemin_donnees, "r", encoding="utf-8") as f:
            donnees = json.load(f)
    except FileNotFoundError:
        print("[ ! ] JSON de calibration introuvables.")
        return None

    vue_trouvee = next((vue for vue, images in donnees.items() if nom_fichier in images), None)
    if vue_trouvee is None:
        print(f"[ ! ] Image non trouvée dans aucune vue : {nom_fichier}")
        return None

    res_vue = calibration[vue_trouvee]
    K = np.array(res_vue["matrice_intrinseque_K"], dtype=np.float32)
    dist = np.array(res_vue["coefficients_distortion_dist"], dtype=np.float32)
    rvec = np.array(res_vue["rvec"], dtype=np.float32)
    tvec = np.array(res_vue["tvec"], dtype=np.float32)

    coords_3d = None
    for vue, images_dict in donnees.items():
        for nom, coords in images_dict.items():
            if nom == nom_fichier:
                coords_3d = coords

    if coords_3d is None:
        print(f"[ ! ] Image absente des données de calibration : {nom_fichier}")
        return None

    x_origine = float(coords_3d["X_mm"])
    y_origine = -float(coords_3d["Y_mm"])  # inversion de l'axe Y (convention monde)
    z_origine = float(coords_3d["Z_mm"])

    points_3D = np.array([
        [x_origine, y_origine, z_origine],
        [x_origine + taille_axe_mm, y_origine, z_origine],
        [x_origine, y_origine + taille_axe_mm, z_origine],
        [x_origine, y_origine, z_origine + taille_axe_mm]
    ], dtype=np.float32)

    points_2D, _ = cv2.projectPoints(points_3D, rvec, tvec, K, dist)
    origine, pt_X, pt_Y, pt_Z = points_2D.reshape(-1, 2).astype(int)

    epaisseur = 2
    cv2.line(img_rgb, tuple(origine), tuple(pt_X), (0, 0, 255), epaisseur)
    cv2.line(img_rgb, tuple(origine), tuple(pt_Y), (0, 255, 0), epaisseur)
    cv2.line(img_rgb, tuple(origine), tuple(pt_Z), (255, 0, 0), epaisseur)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img_rgb, "X", tuple(pt_X), font, 1.0, (0, 0, 255), 2)
    cv2.putText(img_rgb, "Y", tuple(pt_Y), font, 1.0, (0, 255, 0), 2)
    cv2.putText(img_rgb, "Z", tuple(pt_Z), font, 1.0, (255, 0, 0), 2)

    os.makedirs(dossier_sortie, exist_ok=True)
    chemin_sortie = os.path.join(dossier_sortie, f"repere_{nom_fichier}.png")
    cv2.imwrite(chemin_sortie, img_rgb)

    return chemin_sortie


def afficher_rendu_numpy(chemin_image, dossier_sortie, dossier_json_res="./donnees_calibration/resultat/"):
    """Demande un numéro d'image et génère son repère 3D projeté."""
    numero = Log.ask("Donnez un numéro d'image :").strip()
    chemin_image_complet = f"{chemin_image}/DB0A{numero}.CR2"
    
    Log.info(f"Projection du repère 3D : {chemin_image_complet}")

    chemin_sortie = generer_scene_jumelle(chemin_image_complet, dossier_json_res, taille_axe_mm=10.0,
                                           dossier_sortie=dossier_sortie)
    if chemin_sortie:
        Log.success(f"Repère généré : {chemin_sortie}")
