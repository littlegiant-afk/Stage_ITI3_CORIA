import os
import json
import cv2
import numpy as np

def generer_scene_jumelle(chemin_image_redressee, chemin_json_res, taille_axe_mm=10.0):
    chemin_calib = f"{chemin_json_res}/calibration_res.json"
    chemin_donnees = f"{chemin_json_res}/donnees.json"

    if not os.path.exists(chemin_image_redressee):
        print(f"Erreur : L'image redressée est introuvable : {chemin_image_redressee}")
        return None
    
    numero = input("Choississez un numéro d'image : ").split()[0]
    nom_complet = f"DB0A{numero}.CR2"
    
    img_path = f"{chemin_image_redressee}/DB0A{numero}_tracked.png"
    img = cv2.imread(img_path)
    if img is None:
        print(f"Erreur : Impossible de lire {img_path}")
        return None

    if not os.path.exists(chemin_calib) or not os.path.exists(chemin_donnees):
        print("Erreur : Fichiers JSON introuvables.")
        return None

    with open(chemin_calib, "r", encoding="utf-8") as file:
        calibration = json.load(file)

    with open(chemin_donnees, "r", encoding="utf-8") as file:
        donnees = json.load(file)

    vue_actuelle = None
    idx_image = -1
    
    if nom_complet in donnees.get("A", {}):
        vue_actuelle = "A"
        idx_image = 0
    elif nom_complet in donnees.get("B", {}):
        vue_actuelle = "B"
        idx_image = 1

    if not vue_actuelle:
        print(f"Erreur : L'image {nom_complet} n'est pas dans donnees.json.")
        return None

    x_aiguille = donnees[vue_actuelle][nom_complet]["X_mm"]
    y_aiguille = donnees[vue_actuelle][nom_complet]["Y_mm"]
    z_aiguille = donnees[vue_actuelle][nom_complet]["Z_mm"]

    try:
        K = np.array(calibration["matrice_intrinseque_K"], dtype=np.float32)
        rvec = np.array(calibration["rvecs"][idx_image], dtype=np.float32)
        tvec = np.array(calibration["tvecs"][idx_image], dtype=np.float32)
    except KeyError as e:
        print(f"Erreur : Clé manquante dans le fichier JSON : {e}")
        return None

    dist_nulle = np.zeros(5, dtype=np.float32)

    points_3D = np.array([
        [x_aiguille, y_aiguille, z_aiguille],
        [x_aiguille + taille_axe_mm, y_aiguille, z_aiguille],
        [x_aiguille, y_aiguille + taille_axe_mm, z_aiguille],
        [x_aiguille, y_aiguille, z_aiguille + taille_axe_mm] 
    ], dtype=np.float32)

    points_2D, _ = cv2.projectPoints(points_3D, rvec, tvec, K, dist_nulle)
    points_2D = points_2D.reshape(-1, 2).astype(int)

    origine = tuple(points_2D[0])
    pt_X = tuple(points_2D[1])
    pt_Y = tuple(points_2D[2])
    pt_Z = tuple(points_2D[3])

    epaisseur = 3
    cv2.line(img, origine, pt_X, (0, 0, 255), epaisseur)   # Rouge -> Axe X
    cv2.line(img, origine, pt_Y, (0, 255, 0), epaisseur)   # Vert  -> Axe Y
    cv2.line(img, origine, pt_Z, (255, 0, 0), epaisseur)   # Bleu  -> Axe Z

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "X", pt_X, font, 0.7, (0, 0, 255), 2)
    cv2.putText(img, "Y", pt_Y, font, 0.7, (0, 255, 0), 2)
    cv2.putText(img, "Z", pt_Z, font, 0.7, (255, 0, 0), 2)

    dossier_parent = os.path.dirname(chemin_image_redressee)
    chemin_sortie = os.path.join(dossier_parent, "scene_jumelle_rendu.png")
    cv2.imwrite(chemin_sortie, img)
    
    print(f"Image enregistrée avec succès ici : {chemin_sortie}")
    return chemin_sortie
