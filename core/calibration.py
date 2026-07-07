#!/usr/bin/env python3

import os
import json
import cv2
import glob
import numpy as np
from matplotlib import pyplot as plt

from skimage.measure import find_contours
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from core.outil import obtenir_image

def calibrer_camera(chemin_donnees_json, dico_pointes_2d, h, w):
    print(chemin_donnees_json)
    try:
        with open(chemin_donnees_json, "r", encoding="utf-8") as f:
            bdd = json.load(f)
    except FileNotFoundError:
        print(f"Erreur : Le fichier {chemin_donnees_json} est introuvable.")
        return None

    resultats_par_vue = {}
    vues_valides = []
    object_points_list = []
    image_points_list = []

    # Collecte des points pour toutes les vues
    for vue, images_dict in bdd.items():
        pts_3d = []
        pts_2d = []
        
        for nom_fichier, coords_3d in images_dict.items():
            if nom_fichier in dico_pointes_2d:
                x = float(coords_3d["X_mm"])
                y = float(coords_3d["Y_mm"])
                z = float(coords_3d["Z_mm"])
                
                pts_3d.append([x, -y, z]) 
                pts_2d.append(dico_pointes_2d[nom_fichier])

        # Verification du nombre minimum de points
        if len(pts_2d) < 4:
            print(f"Attention : Pas assez de points pour calibrer la vue {vue}")
            continue
            
        vues_valides.append(vue)
        object_points_list.append(np.array(pts_3d, dtype=np.float32))
        image_points_list.append(np.array(pts_2d, dtype=np.float32))

    if not vues_valides:
        return None

    distance = {}

    # Calibration globale forcant une focale unique
    ret, K, dist, rvecs, tvecs = calibration_globale(image_points_list, object_points_list, h, w)

    # Extraction des poses pour chaque vue
    for index, vue in enumerate(vues_valides):
        rvec = rvecs[index]
        tvec = tvecs[index]
        
        R, _ = cv2.Rodrigues(rvec)
        Rt = np.hstack((R, tvec))
        P = K @ Rt
        
        t_matrix = tvec.reshape(3, 1)
        C_opencv = -R.T @ t_matrix
        
        gaze_direction_opencv = R.T @ np.array([[0], [0], [1]], dtype=np.float32)
        
        # Point de visee devant la camera le long de son axe local
        Target_opencv = C_opencv + gaze_direction_opencv * 100.0
        
        camera_pos_world = [float(C_opencv[0, 0]), float(-C_opencv[1, 0]), float(C_opencv[2, 0])]
        camera_target_world = [float(Target_opencv[0, 0]), float(-Target_opencv[1, 0]), float(Target_opencv[2, 0])]
        
        print(f"\nCoordonnées calculées pour la vue {vue} :")
        print(f"  -> Position Caméra : X = {camera_pos_world[0]:.3f} mm, Y = {camera_pos_world[1]:.3f} mm, Z = {camera_pos_world[2]:.3f} mm")
        
        distance[vue] = [float(camera_pos_world[0]), float(camera_pos_world[1]), float(camera_pos_world[2])]

        resultats_par_vue[vue] = {
            "erreur_reprojection_ret": float(ret),
            "matrice_projection_P": P.tolist(),
            "matrice_intrinseque_K": K.tolist(),
            "coefficients_distortion_dist": dist.tolist(),
            "rvec": rvec.flatten().tolist(),
            "tvec": tvec.flatten().tolist(),
            "position_camera_monde": camera_pos_world,
            "cible_camera_monde": camera_target_world
        }

    print("\n Distance gloable de déplacement :")
    dx = distance[vues_valides[0]][0] - distance[vues_valides[1]][0]
    dy = distance[vues_valides[0]][1] - distance[vues_valides[1]][1]
    dz = distance[vues_valides[0]][2] - distance[vues_valides[1]][2]
    print(f" -> Distance totale = {np.sqrt(dx**2 + dy**2 + dz**2):.3f} mm")

    return resultats_par_vue

def ajouter_xyz(chemin_donnees_calibration):
    point_vue = input("Point de vue : ").strip().upper()
    numero = input("Numéro de image : ").strip()

    if not numero:
        print("Erreur : le numéro de image est vide.")
        return
    
    nom_image = f"DB0A{numero.zfill(4)}.CR2"
    
    try:
        x = float(input("Entrez la position réelle X : "))
        y = float(input("Entrez la position réelle Y : "))
        z = float(input("Entrez la position réelle Z : "))
    except ValueError:
        print("Erreur : veuillez entrer un nombre valide.")
        return
    
    donnees_existantes = {}
    os.makedirs(os.path.dirname(chemin_donnees_calibration), exist_ok=True)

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

    print(f"\n[SUCCÈS] L'image {nom_image} a été ajoutée.")

def extraire_derivees_aiguille(img_gray):
    img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    contours = find_contours(img_blur, 120)
    if not contours:
        return None
        
    contour = max(contours, key=len)
    y_brut = contour[:, 0]
    x_brut = contour[:, 1]
    
    ds = np.sqrt(np.diff(x_brut)**2 + np.diff(y_brut)**2)
    s_brut = np.concatenate(([0], np.cumsum(ds)))
    
    nb_points = len(s_brut)
    s_regulier = np.linspace(0, s_brut[-1], nb_points)
    
    fx = interp1d(s_brut, x_brut, kind='cubic')
    fy = interp1d(s_brut, y_brut, kind='cubic')
    
    x_reg = fx(s_regulier)
    y_reg = fy(s_regulier)
    
    window = 51 if nb_points > 51 else (nb_points // 2 * 2 - 1)
    if window < 5:
        window = 5
        
    pas = s_regulier[1] - s_regulier[0]
    dx_ds = savgol_filter(x_reg, window_length=window, polyorder=3, deriv=1, delta=pas)
    dy_ds = savgol_filter(y_reg, window_length=window, polyorder=3, deriv=1, delta=pas)
    
    return contour, s_regulier, x_reg, y_reg, dx_ds, dy_ds

def calibration_globale(image_points_list, object_points_list, h, w):
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS |
             cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_FIX_PRINCIPAL_POINT |      
             cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 |  
             cv2.CALIB_FIX_TANGENT_DIST)

    K_init = np.array([
        [w, 0, w/2],
        [0, w, h/2],
        [0, 0, 1]
    ], dtype=np.float32)

    dist_init = np.zeros(5)

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points_list, image_points_list, (w, h), K_init, dist_init, flags=flags
    )
 
    return ret, K, dist, rvecs, tvecs

def trouver_pointe_aiguille(x_reg, y_reg, dx_ds):
    y_max = np.max(y_reg)
    indices_bout = np.where(y_reg >= y_max - 0.5)[0]
    x_pointe = np.mean(x_reg[indices_bout])
    y_pointe = np.mean(y_reg[indices_bout])
    return (float(x_pointe), float(y_pointe))

def afficher_espace_3D_jumeau(chemin_json_res):
    chemin_donnees = f"{chemin_json_res}/donnees.json"

    try:
        with open(chemin_donnees, "r", encoding="utf-8") as file:
            donnees = json.load(file)
    except FileNotFoundError:
        return

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    taille_axe = 15.0
    ax.scatter(0, 0, 0, color='black', s=100, label='Origine')
    ax.plot([0, taille_axe], [0, 0], [0, 0], color='red', linewidth=3, label='Axe X')
    ax.plot([0, 0], [0, 0], [0, taille_axe], color='green', linewidth=3, label='Axe Y')
    ax.plot([0, 0], [0, taille_axe], [0,0], color='blue', linewidth=3, label='Axe Z')
    couleurs_vues = {'A': 'orange', 'B': 'yellow'}

    for vue, images in donnees.items():
        if vue not in couleurs_vues:
            continue

        for nom_image, coords in images.items():
            x = coords.get("X_mm", 0)
            y = coords.get("Y_mm", 0)
            z = coords.get("Z_mm", 0)

            ax.scatter(x, y, z, color=couleurs_vues[vue], s=60, edgecolors='black')
            ax.text(x + 2, y, z, nom_image.replace('.CR2', ''), fontsize=9, color='black')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_box_aspect([1, 1, 1]) 
    ax.invert_yaxis()

    plt.legend()
    plt.show()

def sauvegarder_visualisation_aiguille(image, contour_brut, s_regulier, x_reg, y_reg, dx_ds, dy_ds, chemin_source, dico_pointes, dossier_sortie="./donnees_calibration/images/aiguille"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    numero = chemin_source[-12:]
    cv2.circle(image, center=(int(dico_pointes[numero][0]), int(dico_pointes[numero][1])), radius=30, color=(0, 0, 255), thickness=2)
    axes[0].imshow(image, cmap='gray')
    axes[0].plot(contour_brut[:, 1], contour_brut[:, 0], 'r-', linewidth=1.5)
    axes[0].axis('off')

    axes[1].plot(s_regulier, x_reg, color='blue')
    axes[1].plot(s_regulier, y_reg, color='green')
    
    axes[2].plot(s_regulier, dx_ds, color='blue', alpha=0.8)
    axes[2].plot(s_regulier, dy_ds, color='green', alpha=0.8)

    plt.tight_layout()
    os.makedirs(dossier_sortie, exist_ok=True)
    nom_fichier = os.path.basename(chemin_source)
    nom_sortie = f"{os.path.splitext(nom_fichier)[0]}_tracked.png"
    chemin_sortie = os.path.join(dossier_sortie, nom_sortie)
    plt.savefig(chemin_sortie, dpi=150)
    plt.close()

def pipeline_extraction_calibration(source, destination):
    dico_pointes = {}
    h_img, w_img = None, None
    images = glob.glob(os.path.join(source, "*.CR2")) + glob.glob(os.path.join(source, "*.cr2"))
    # print(sorted(images))
    for chemin in sorted(images):
        nom = os.path.basename(chemin)
        img_gray = cv2.cvtColor(obtenir_image(chemin), cv2.COLOR_BGR2GRAY)
        if h_img is None: h_img, w_img = img_gray.shape[:2]
        print(f"-> Traitement image : {nom}")
        res = extraire_derivees_aiguille(img_gray)
        if res:
            dico_pointes[nom] = trouver_pointe_aiguille(res[2], res[3], res[4])
            sauvegarder_visualisation_aiguille(img_gray, *res, chemin, dico_pointes, f"{destination}/aiguille")
    
    res_calib = calibrer_camera(f"{destination}/donnees.json", dico_pointes, h_img, w_img)
    
    with open(f"{destination}/calibration_res.json", "w") as f:
        json.dump(res_calib, f, indent=4)
    if res_calib:
        print("\nCalibration terminée et sauvegardée.")
