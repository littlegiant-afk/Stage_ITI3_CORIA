import json

import cv2
import numpy as np
from matplotlib import pyplot as plt
import mitsuba as mi
from core.outil import obtenir_taille, obtenir_image, redressement_image
from core.scene import scene_final_config
from constantes.constantes import SPP

def extraire_contours_robustes(image_gray):
    """
    Extrait les contours sans seuil fixe en utilisant la méthode d'Otsu et Canny.
    """
    # Léger flou pour lisser le bruit du capteur
    if image_gray.dtype != np.uint8:
        image_gray = (np.clip(image_gray, 0, 1) * 255).astype(np.uint8)

    blurred = cv2.GaussianBlur(image_gray, (5, 5), 0)
    
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Extraction stricte des arêtes
    edges = cv2.Canny(thresh, 50, 150)
    return thresh, edges

def calculer_distance_chamfer(edges_ref, edges_virt):
    """
    Calcule la distance moyenne entre les contours virtuels et réels.
    """
    # Inverser l'image des arêtes réelles pour la carte de distance (0 = arête, >0 = fond)
    inv_edges_ref = cv2.bitwise_not(edges_ref)
    inv_edges_virt = cv2.bitwise_not(edges_virt)

    dist_map_ref = cv2.distanceTransform(inv_edges_ref, cv2.DIST_L2, 5)
    dist_map_virt = cv2.distanceTransform(inv_edges_virt, cv2.DIST_L2, 5)
    
    # On prélève les distances uniquement là où le modèle virtuel dessine une arête
    distances_v_vers_r = dist_map_ref[edges_virt > 0]
    distances_r_vers_v = dist_map_virt[edges_ref > 0]
    
    if len(distances_v_vers_r) == 0 or len(distances_r_vers_v) == 0:
        return float('inf')
    
    # Retourne la distance moyenne en pixels (idéalement proche de 0)
    return (np.mean(distances_v_vers_r) + np.mean(distances_r_vers_v)) / 2.0

def verifier_alignement_robuste(image_ref, image_virtuelle, chemin_sauvegarde=None):
    """
    Fonction principale de validation : calcule les scores et génère l'overlay.
    """
    # Normalisation propre des entrées
    if image_ref.max() <= 1.0:
        image_ref = (image_ref * 255).astype(np.uint8)
    if image_virtuelle.max() <= 1.0:
        image_virtuelle = (image_virtuelle * 255).astype(np.uint8)

    gray_r = cv2.cvtColor(image_ref, cv2.COLOR_RGB2GRAY) if len(image_ref.shape) == 3 else image_ref
    gray_v = cv2.cvtColor(image_virtuelle, cv2.COLOR_RGB2GRAY) if len(image_virtuelle.shape) == 3 else image_virtuelle

    # Extraction
    mask_r, edges_r = extraire_contours_robustes(gray_r)
    mask_v, edges_v = extraire_contours_robustes(gray_v)

    #IoU (Intersection des masques)
    intersection = np.logical_and(mask_r > 0, mask_v > 0).sum()
    union = np.logical_or(mask_r > 0, mask_v > 0).sum()
    iou = intersection / (union + 1e-6)
    
    #distance de Chamfer
    chamfer = calculer_distance_chamfer(edges_r, edges_v)

    # Visualisation de contrôle
    overlay = cv2.cvtColor(gray_r, cv2.COLOR_GRAY2RGB)
    overlay = (overlay * 0.5).astype(np.uint8)
    
    overlay[edges_r > 0] = [255, 0, 0]   #réalité en Rouge
    overlay[edges_v > 0] = [0, 255, 0]   #virtuel en Vert

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(mask_r, cmap='gray')
    axes[0].set_title("Masque Réel")
    axes[1].imshow(edges_v, cmap='gray')
    axes[1].set_title("Contours Virtuels")
    axes[2].imshow(overlay)
    axes[2].set_title(f"IoU: {iou:.3f} | Chamfer: {chamfer:.2f} px")
    
    if chemin_sauvegarde:
        plt.savefig(chemin_sauvegarde, dpi=150)
    plt.close()
    
    return iou, chamfer

def pipeline_alignement(chemin_image, chemin_res, numero, chemin_opti_json=None):
    
    chemin_image_complete = f"{chemin_image}/DB0A{numero}.CR2"
    image_ref = obtenir_image(chemin_image_complete)
    taille_image = obtenir_taille(image_ref)

    chemin_calib = "./donnees_calibration/resultat/calibration_res.json"

    vue = input("Veuillez indiquer la vue (A ou B) pour la correction de distorsion : ").strip().upper()

    try:
        with open(chemin_calib, "r", encoding="utf-8") as f:
            calib_data = json.load(f)
            if vue in calib_data:
                K = np.array(calib_data[vue]["matrice_intrinseque_K"], dtype=np.float32)
                dist = np.array(calib_data[vue]["coefficients_distortion_dist"], dtype=np.float32)
                print(f"-> [Physique] Application de la correction de distorsion (Vue {vue})...")
                image_ref = redressement_image(image_ref, K, dist)
    except Exception as e:
        print(f"Attention : impossible de charger la calibration pour corriger la distorsion : {e}")
        
    if input("Voulez-vous inclure l'aiguille dans la scène ? (o/n) : ").strip().lower() == 'o':
        if input("Voulez-vous inclure la goutte dans la scène ? (o/n) : ").strip().lower() == 'o':
            scene_dict = scene_final_config(taille_image, chemin_opti_json=chemin_opti_json, inclure_aiguille=True, inclure_goutte=True, integrateur=True)
        else:
            scene_dict = scene_final_config(taille_image, chemin_opti_json=chemin_opti_json, inclure_aiguille=True, inclure_goutte=False, integrateur=True)
    else:
        scene_dict = scene_final_config(taille_image, chemin_opti_json=chemin_opti_json, inclure_aiguille=False, inclure_goutte=False, integrateur=True)


    print("Vérification de l'alignement...")

    scene = mi.load_dict(scene_dict)
    image_virtuelle = np.array(mi.render(scene, spp=SPP))
    
    #conversion 8 bits
    image_virtuelle_8u = (np.clip(image_virtuelle, 0, 1) * 255).astype(np.uint8)
    if len(image_virtuelle_8u.shape) == 3:
        image_virtuelle_8u = cv2.cvtColor(image_virtuelle_8u, cv2.COLOR_RGB2GRAY)

    image_ref_down = cv2.resize(image_ref, taille_image, interpolation=cv2.INTER_AREA)
    
    # Appel de notre nouvel outil robuste
    iou, chamfer = verifier_alignement_robuste(
        image_ref_down, 
        image_virtuelle_8u,
        chemin_sauvegarde=chemin_res
    )  
    
    print("--------------------------------------------------------")
    print(f"Score de surface (IoU) : {iou:.4f} (Viser > 0.85)")
    print(f"Distance aux bords (Chamfer) : {chamfer:.2f} pixels (Viser < 3.0 px)")
    
    if chamfer < 3.0:
        print("Le forward et l'image réelle sont excellemment alignés.")
    elif chamfer < 8.0:
        print("Alignement moyen. Le gradient devra travailler un peu.")
    else:
        print("Mauvais alignement détecté. Risque d'échec du rendu inverse !")
