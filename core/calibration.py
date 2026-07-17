"""Calibration caméra : extraction des points de repère (pointe d'aiguille) sur les photos
de calibration, puis calcul des paramètres intrinsèques/extrinsèques de chaque vue."""

import os
import json
import glob
import cv2
import numpy as np
from matplotlib import pyplot as plt

from skimage.measure import find_contours
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from core.outil import obtenir_image
from core.logger import Log

def calibrer_camera(chemin_donnees_json, dico_pointes_2d, h, w):
    """
    Calibre les caméras (une par vue) à partir de correspondances points 3D connus <->
    positions 2D détectées, avec une focale commune forcée entre toutes les vues.

    Retourne un dict {vue: résultats de calibration} avec matrices intrinsèque/projection,
    pose de la caméra et erreur de reprojection, ou None si aucune vue n'a assez de points.
    """
    try:
        with open(chemin_donnees_json, "r", encoding="utf-8") as f:
            bdd = json.load(f)
    except FileNotFoundError:
        print(f"Fichier absent : {chemin_donnees_json}")
        return None

    resultats_par_vue = {}
    vues_valides = []
    object_points_list = []
    image_points_list = []

    for vue, images_dict in bdd.items():
        pts_3d = []
        pts_2d = []
        for nom_fichier, coords_3d in images_dict.items():
            if nom_fichier in dico_pointes_2d:
                pts_3d.append([float(coords_3d["X_mm"]), -float(coords_3d["Y_mm"]), float(coords_3d["Z_mm"])])
                pts_2d.append(dico_pointes_2d[nom_fichier])

        if len(pts_2d) < 4:
            print(f"Pas assez de points pour calibrer la vue {vue} (minimum 4).")
            continue

        vues_valides.append(vue)
        object_points_list.append(np.array(pts_3d, dtype=np.float32))
        image_points_list.append(np.array(pts_2d, dtype=np.float32))

    if not vues_valides:
        return None

    ret, K, dist, rvecs, tvecs = calibration_globale(image_points_list, object_points_list, h, w)

    positions_camera = {}
    for index, vue in enumerate(vues_valides):
        rvec = rvecs[index]
        tvec = tvecs[index]

        R, _ = cv2.Rodrigues(rvec)
        P = K @ np.hstack((R, tvec))

        # Position et point de visée de la caméra dans le repère monde (convention OpenCV
        # -> monde : inversion de l'axe Y).
        C_opencv = -R.T @ tvec.reshape(3, 1)
        gaze_direction_opencv = R.T @ np.array([[0], [0], [1]], dtype=np.float32)
        target_opencv = C_opencv + gaze_direction_opencv * 100.0

        camera_pos_world = [float(C_opencv[0, 0]), float(-C_opencv[1, 0]), float(C_opencv[2, 0])]
        camera_target_world = [float(target_opencv[0, 0]), float(-target_opencv[1, 0]), float(target_opencv[2, 0])]

        print(f"\nVue {vue} : caméra à X={camera_pos_world[0]:.2f} mm, "
              f"Y={camera_pos_world[1]:.2f} mm, Z={camera_pos_world[2]:.2f} mm")

        positions_camera[vue] = camera_pos_world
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

    p1, p2 = positions_camera[vues_valides[0]], positions_camera[vues_valides[1]]
    distance = np.linalg.norm(np.array(p1) - np.array(p2))
    print(f"\nDistance entre les deux caméras (base stéréo) : {distance:.2f} mm")

    return resultats_par_vue


def ajouter_xyz(chemin_donnees_calibration):
    """Ajoute interactivement la position 3D réelle (X, Y, Z en mm) associée à une photo
    de calibration dans le fichier de données JSON."""
    point_vue = Log.ask("Point de vue (A ou B) :").strip().upper()
    numero = Log.ask("Numéro de l'image :").strip()

    if not numero:
        Log.error("Numéro image vide.")
        return

    nom_image = f"DB0A{numero.zfill(4)}.CR2"

    try:
        x = float(Log.ask("Entrez la position réelle X :"))
        y = float(Log.ask("Entrez la position réelle Y :"))
        z = float(Log.ask("Entrez la position réelle Z :"))
    except ValueError:
        Log.error("Position invalide : un nombre est attendu.")
        return

    donnees_existantes = {}
    os.makedirs(os.path.dirname(chemin_donnees_calibration), exist_ok=True)

    if os.path.exists(chemin_donnees_calibration):
        with open(chemin_donnees_calibration, "r", encoding="utf-8") as file:
            try:
                donnees_existantes = json.load(file)
            except json.JSONDecodeError:
                donnees_existantes = {}

    donnees_existantes.setdefault(point_vue, {})[nom_image] = {"X_mm": x, "Y_mm": y, "Z_mm": z}

    with open(chemin_donnees_calibration, "w", encoding="utf-8") as file:
        json.dump(donnees_existantes, file, indent=4, ensure_ascii=False)

    Log.success(f"Image {nom_image} ajoutée avec succès.")


def extraire_derivees_aiguille(img_gray):
    """
    Extrait le contour de l'aiguille et calcule ses dérivées premières (dx/ds, dy/ds) le
    long de l'abscisse curviligne, après ré-échantillonnage régulier et lissage.

    Retourne (contour, s_regulier, x_reg, y_reg, dx_ds, dy_ds), ou None si aucun contour
    n'est détecté.
    """
    img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    contours = find_contours(img_blur, 120)
    if not contours:
        return None

    contour = max(contours, key=len)
    y_brut, x_brut = contour[:, 0], contour[:, 1]

    ds = np.sqrt(np.diff(x_brut) ** 2 + np.diff(y_brut) ** 2)
    s_brut = np.concatenate(([0], np.cumsum(ds)))

    nb_points = len(s_brut)
    s_regulier = np.linspace(0, s_brut[-1], nb_points)

    x_reg = interp1d(s_brut, x_brut, kind='cubic')(s_regulier)
    y_reg = interp1d(s_brut, y_brut, kind='cubic')(s_regulier)

    window = 51 if nb_points > 51 else (nb_points // 2 * 2 - 1)
    window = max(window, 5)

    pas = s_regulier[1] - s_regulier[0]
    dx_ds = savgol_filter(x_reg, window_length=window, polyorder=3, deriv=1, delta=pas)
    dy_ds = savgol_filter(y_reg, window_length=window, polyorder=3, deriv=1, delta=pas)

    return contour, s_regulier, x_reg, y_reg, dx_ds, dy_ds


def calibration_globale(image_points_list, object_points_list, h, w):
    """Calibre l'ensemble des vues avec une focale unique partagée (pas de distorsion, pas
    de décentrement du point principal — hypothèses adaptées à une caméra macro fixe)."""
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS |
             cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 |
             cv2.CALIB_FIX_TANGENT_DIST)

    K_init = np.array([
        [w, 0, w / 2],
        [0, w, h / 2],
        [0, 0, 1]
    ], dtype=np.float32)

    return cv2.calibrateCamera(
        object_points_list, image_points_list, (w, h), K_init, np.zeros(5), flags=flags
    )


def trouver_pointe_aiguille(x_reg, y_reg, dx_ds):
    """Retourne la position (x, y) moyenne du bout de l'aiguille (les points les plus bas
    à ±0.5 px du minimum) sur le contour ré-échantillonné."""
    y_max = np.max(y_reg)
    indices_bout = np.where(y_reg >= y_max - 0.5)[0]
    return float(np.mean(x_reg[indices_bout])), float(np.mean(y_reg[indices_bout]))


def afficher_espace_3D_jumeau(chemin_json_res):
    """Affiche en 3D le nuage de points de calibration des vues A et B, pour vérifier
    visuellement leur étendue spatiale."""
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
    ax.plot([0, 0], [0, taille_axe], [0, 0], color='blue', linewidth=3, label='Axe Z')
    couleurs_vues = {'A': 'orange', 'B': 'yellow'}

    for vue, images in donnees.items():
        if vue not in couleurs_vues:
            continue
        for nom_image, coords in images.items():
            x, y, z = coords.get("X_mm", 0), coords.get("Y_mm", 0), coords.get("Z_mm", 0)
            ax.scatter(x, y, z, color=couleurs_vues[vue], s=60, edgecolors='black')
            ax.text(x + 2, y, z, nom_image.replace('.CR2', ''), fontsize=9, color='black')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_box_aspect([1, 1, 1])
    ax.invert_yaxis()
    plt.legend()
    plt.show()


def sauvegarder_visualisation_aiguille(image, contour_brut, s_regulier, x_reg, y_reg, dx_ds, dy_ds,
                                        chemin_source, dico_pointes,
                                        dossier_sortie="./donnees_calibration/images/aiguille"):
    """Sauvegarde une figure de contrôle (contour détecté, position/dérivées le long de
    l'abscisse curviligne) pour une photo de calibration donnée."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    numero = chemin_source[-12:]
    
    cv2.circle(image, center=(int(dico_pointes[numero][0]), int(dico_pointes[numero][1])),
               radius=30, color=(0, 0, 255), thickness=2)
               
    axes[0].imshow(image, cmap='gray')
    axes[0].plot(contour_brut[:, 1], contour_brut[:, 0], 'r-', linewidth=1.5)
    axes[0].axis('off')

    axes[1].plot(s_regulier, x_reg, color='blue', label='x')
    axes[1].plot(s_regulier, y_reg, color='green', label='y')
    axes[1].set_xlabel("Points obtenus de l'aiguille")
    axes[1].set_ylabel("Positions x et y")
    axes[1].legend()

    axes[2].plot(s_regulier, dx_ds, color='blue', alpha=0.8, label='dx/ds')
    axes[2].plot(s_regulier, dy_ds, color='green', alpha=0.8, label='dy/ds')
    axes[2].set_xlabel("Points obtenus de l'aiguille")
    axes[2].set_ylabel("Variations des dx et dy")
    axes[2].legend()

    plt.tight_layout()
    os.makedirs(dossier_sortie, exist_ok=True)
    nom_fichier = os.path.basename(chemin_source)
    chemin_sortie = os.path.join(dossier_sortie, f"{os.path.splitext(nom_fichier)[0]}_tracked.png")
    plt.savefig(chemin_sortie, dpi=150)
    plt.close()


def pipeline_extraction_calibration(source, destination):
    """Traite toutes les photos de calibration d'un dossier : détecte la pointe de
    l'aiguille sur chacune, calibre les caméras, puis sauvegarde le résultat en JSON."""
    dico_pointes = {}
    h_img, w_img = None, None
    images = glob.glob(os.path.join(source, "*.CR2")) + glob.glob(os.path.join(source, "*.cr2"))

    for chemin in sorted(images):
        nom = os.path.basename(chemin)
        img_gray = cv2.cvtColor(obtenir_image(chemin), cv2.COLOR_BGR2GRAY)
        if h_img is None:
            h_img, w_img = img_gray.shape[:2]
        
        Log.info(f"Traitement : {nom}")
        res = extraire_derivees_aiguille(img_gray)
        if res:
            dico_pointes[nom] = trouver_pointe_aiguille(res[2], res[3], res[4])
            sauvegarder_visualisation_aiguille(img_gray, *res, chemin, dico_pointes, f"{destination}/aiguille")

    res_calib = calibrer_camera(f"{destination}/donnees.json", dico_pointes, h_img, w_img)

    with open(f"{destination}/calibration_res.json", "w") as f:
        json.dump(res_calib, f, indent=4)

    if res_calib:
        Log.success(f"Calibration enregistrée dans {destination}/calibration_res.json")
