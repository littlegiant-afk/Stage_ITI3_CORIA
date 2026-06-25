#!/usr/bin/env python3

import os
import glob
import json
import cv2
import numpy as np
from core.outil import obtenir_image, obtenir_taille

def calibrer_camera_aiguille(chemin_source, chemin_destination):
    images = (
        glob.glob(os.path.join(chemin_source, "*.CR2"))
        + glob.glob(os.path.join(chemin_source, "*.cr2"))
    )

    donnees_tracking = []

    for fname in images:

        nom_fichier = os.path.basename(fname)
        print(f"Traitement de : {nom_fichier}")

        img_rgb = obtenir_image(fname)
        taille_image = obtenir_taille(img_rgb)
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
        hauteur_img, largeur_img = img_gray.shape[:2]

        img_gray = cv2.GaussianBlur(img_gray, (5,5), 0)
        _, thresh = cv2.threshold(img_gray, 120, 255, cv2.THRESH_BINARY_INV)
        contour, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contour:
            print(f"Aucun contour trouvé dans {fname}")
            continue

        contour_aiguille = max(contour, key=cv2.contourArea)
        index_bas = np.argmax(contour_aiguille[:, 0, 1])
        point_le_plus_bas = tuple(contour_aiguille[index_bas][0])
        
        M = cv2.moments(contour_aiguille)
        if M["m00"] != 0:
            centre_geometrique = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
        else:
            centre_geometrique = (0, 0)

        line = cv2.fitLine(contour_aiguille, distType=cv2.DIST_L2, param=0, reps=0.01, aeps=0.01)

        donnees_tracking.append({
            "fichier": nom_fichier,
            "pixel_bas": point_le_plus_bas,
            "pixel_centre": centre_geometrique,
            "axes": line
        })

        image_visu = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        image_visu = cv2.resize(image_visu, taille_image, interpolation=cv2.INTER_AREA)
        cv2.circle(image_visu, point_le_plus_bas, radius=12, color=(0, 0, 255), thickness=-1)

        nom_image = os.path.splitext(nom_fichier)[0] + "_tracked.png"
        chemin_complet_image = os.path.join(chemin_destination, nom_image)
        cv2.imwrite(chemin_complet_image, image_visu)

    return donnees_tracking, hauteur_img, largeur_img

def ajouter_xyz(chemin_donnees_calibration, point_vue):
    nom_image = "DB0A" + input("Numéro de l'image : ").strip() + ".CR2"

    if not nom_image:
        print("Erreur : nom de l'image est vide")
        return
    
    try:
        x = float(input("Entrez la position réelle X (en mm) : "))
        y = float(input("Entrez la position réelle Y (en mm) : "))
        z = float(input("Entrez la position réelle Z (en mm) : "))
    except ValueError:
        print("Erreur : nombre invalide")
        return
    
    donnees_existantes = {}

    if os.path.exists(chemin_donnees_calibration):
        with open(chemin_donnees_calibration, "r", encoding="utf-8") as file:
            try:
                donnees_existantes = json.load(file)
            except json.JSONDecodeError:
                donnees_existantes = {}
    
    if point_vue not in donnees_existantes:
        donnees_existantes[point_vue] = {}

    donnees_existantes[point_vue][nom_image] = {"X_mm": x, "Y_mm": y, "Z_mm": z}

    with open(chemin_donnees_calibration, "w", encoding="utf-8") as file:
        json.dump(donnees_existantes, file, indent=4, ensure_ascii=False)

    return point_vue, nom_image, x, y, z

def lancer_calibration(chemin_donnees, chemin_image, chemin_destination):
    if not os.path.exists(chemin_donnees):
        print("Erreur : Il n'y a pas de donnees.json")
        return
    
    with open(chemin_donnees, "r", encoding="utf-8") as file:
        bdd = json.load(file)

    if not bdd:
        print("Erreur : Le fichier est vide.")
        return
    
    donnes_tracking, h, w = calibrer_camera_aiguille(chemin_image, chemin_destination)

    if not donnes_tracking:
        print("Erreur : Pas d'image trackée")
        return

    pts_3d_A, pts_2d_A = [], []
    pts_3d_B, pts_2d_B = [], []

    for d in donnes_tracking:
        nom = d['fichier']
        if nom in bdd.get("A", {}):
            pts_3d_A.append([bdd["A"][nom]["X_mm"], -bdd["A"][nom]["Y_mm"], bdd["A"][nom]["Z_mm"]])
            pts_2d_A.append([d["pixel_bas"][0], d["pixel_bas"][1]])
        elif nom in bdd.get("B", {}):
            pts_3d_B.append([bdd["B"][nom]["X_mm"], -bdd["B"][nom]["Y_mm"], bdd["B"][nom]["Z_mm"]])
            pts_2d_B.append([d["pixel_bas"][0], d["pixel_bas"][1]])

    object_points = [np.array(pts_3d_A, dtype=np.float32), np.array(pts_3d_B, dtype=np.float32)]
    image_points = [np.array(pts_2d_A, dtype=np.float32), np.array(pts_2d_B, dtype=np.float32)]

    object_points = [np.array(pts, dtype=np.float32).reshape(-1, 3) for pts in object_points]
    image_points = [np.array(pts, dtype=np.float32).reshape(-1, 2) for pts in image_points]

    return fit_hw2XYZ(image_points, object_points, h, w)

def fit_hw2XYZ(image_points, object_points, h, w):
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS #|
            # cv2.CALIB_FIX_ASPECT_RATIO #|
            # cv2.CALIB_FIX_PRINCIPAL_POINT |      #Bloque cx et cy au milieu
            # cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 |  #Bloque distorsion radiale à 0
            # cv2.CALIB_FIX_TANGENT_DIST #Bloque distorsion tangentielle
            )

    K_init = np.array([
        [w, 0, w/2],
        [0, w, h/2],
        [0, 0, 1]
    ], dtype=np.float32)

    dist_init = np.zeros(5)

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, (w, h), K_init, dist_init, flags=flags
    )
 
    R, _ = cv2.Rodrigues(rvecs[0])
    Rt = np.hstack((R, tvecs[0]))
    P = K @ Rt

    return P, ret, K, dist, rvecs, tvecs
