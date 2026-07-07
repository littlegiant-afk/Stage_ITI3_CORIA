import os
import json
import cv2
import numpy as np
from core.outil import obtenir_image

def generer_scene_jumelle(chemin_image, dossier_json_res, taille_axe_mm=10.0, dossier_sortie="./donnees_calibration/resultat"):
    chemin_calib = os.path.join(dossier_json_res, "calibration_res.json")
    chemin_donnees = os.path.join(dossier_json_res, "donnees.json")

    nom_fichier = os.path.basename(chemin_image)
    img_rgb = obtenir_image(chemin_image)
    if img_rgb is None:
        print(f"Erreur : Impossible de lire {chemin_image}")
        return None

    try:
        with open(chemin_calib, "r", encoding="utf-8") as f:
            calibration = json.load(f)
        with open(chemin_donnees, "r", encoding="utf-8") as f:
            donnees = json.load(f)
    except FileNotFoundError:
        print("Erreur : Fichiers JSON de calibration introuvables.")
        return None

    vue_trouvee = None
    for vue, dict_images in donnees.items():
        if nom_fichier in dict_images:
            vue_trouvee = vue
            break
    
    if vue_trouvee is None:
        print(f"Erreur : {nom_fichier} n'est dans aucune vue.")
        return None

    # Maintenant on récupère les paramètres de la VUE spécifique
    res_vue = calibration[vue_trouvee]
    K = np.array(res_vue["matrice_intrinseque_K"], dtype=np.float32)
    dist = np.array(res_vue["coefficients_distortion_dist"], dtype=np.float32)
    rvec = np.array(res_vue["rvec"], dtype=np.float32)
    tvec = np.array(res_vue["tvec"], dtype=np.float32)

    coords_3d = None
    idx_image = -1
    
    # Recherche de l'image dans la base de données (pour savoir dans quelle vue elle est)
    # Et surtout, on récupère son index car rvecs/tvecs sont des listes ordonnées.
    compteur_images_valides = 0
    for vue, images_dict in donnees.items():
        for nom, coords in images_dict.items():
            if nom == nom_fichier:
                coords_3d = coords
                idx_image = compteur_images_valides
            compteur_images_valides += 1

    if coords_3d is None or idx_image == -1:
        print(f"Erreur : L'image {nom_fichier} n'a pas été trouvée dans les données ou la calibration.")
        return None

    x_origine = float(coords_3d["X_mm"])
    y_origine = -float(coords_3d["Y_mm"])  # CRUCIAL : L'inversion de l'axe Y
    z_origine = float(coords_3d["Z_mm"])

    K = np.array(res_vue["matrice_intrinseque_K"], dtype=np.float32)
    dist = np.array(res_vue["coefficients_distortion_dist"], dtype=np.float32)
    rvec = np.array(res_vue["rvec"], dtype=np.float32)
    tvec = np.array(res_vue["tvec"], dtype=np.float32)

    points_3D = np.array([
        [x_origine, y_origine, z_origine],
        [x_origine + taille_axe_mm, y_origine, z_origine],
        [x_origine, y_origine + taille_axe_mm, z_origine],
        [x_origine, y_origine, z_origine + taille_axe_mm] 
    ], dtype=np.float32)

    points_2D, _ = cv2.projectPoints(points_3D, rvec, tvec, K, dist)
    points_2D = points_2D.reshape(-1, 2).astype(int)

    origine, pt_X, pt_Y, pt_Z = points_2D[0], points_2D[1], points_2D[2], points_2D[3]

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
    
    numero = input("Donnez un numéro d'image : ").strip()
    chemin_image = f"{chemin_image}/DB0A{numero}.CR2"
    print(f"--> Projection du repère 3D sur l'image : \n{chemin_image}")
    chemin_sortie = generer_scene_jumelle(chemin_image, dossier_json_res, taille_axe_mm=10.0, dossier_sortie=dossier_sortie)
    
    if chemin_sortie:
        chemin_calib = f"{dossier_json_res}/calibration_res.json"
        try:
            # with open(chemin_calib, "r", encoding="utf-8") as f:
            #     erreur = json.load(f)
            #     print(erreur)
            print(f"Repère généré avec succès : \n{chemin_sortie}")
            # print(f"Rappel - Erreur quadratique moyenne (RMS) : {erreur:.4f} px")
        except FileNotFoundError:
            pass
