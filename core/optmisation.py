"""optimisation de positionnement pour le disque et l'aiguille avec rendu mitsuba."""

import mitsuba as mi
import drjit as dr
import numpy as np
import json
import os
import cv2
from matplotlib import pyplot as plt

from core.scene import scene_final_config
from core.outil import obtenir_image, obtenir_taille
from constantes.constantes import SPP

def extraire_masque_disque_robuste(image_gray):
    """genere un masque de verite terrain a la taille exacte sans erosion."""
    blurred = cv2.GaussianBlur(image_gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # securite anti-cadre reduite a 5 pixels (suffisant pour casser la liaison au bord)
    h, w = thresh.shape
    cv2.rectangle(thresh, (0, 0), (w-1, h-1), 0, thickness=5)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    mask_filled = np.zeros_like(thresh)
    if not contours:
        return mask_filled
        
    meilleur_contour = max(contours, key=cv2.contourArea)
    
    # on calcule le cercle et on le trace a sa taille 100% reelle (pas de * 0.95)
    ((cx, cy), rayon) = cv2.minEnclosingCircle(meilleur_contour)
    cv2.circle(mask_filled, (int(cx), int(cy)), int(rayon), 255, thickness=cv2.FILLED)
    
    return mask_filled

def maj_json_optimisation(chemin_json, element, correction_xyz, scale):
    """met a jour le fichier json d'optimisation avec la correction et l'echelle."""
    donnees = {}
    os.makedirs(os.path.dirname(chemin_json), exist_ok=True)

    if os.path.exists(chemin_json):
        try:
            with open(chemin_json, "r", encoding="utf-8") as f:
                donnees = json.load(f)
        except Exception:
            pass  

    donnees[element] = {
        "correction_XYZ": correction_xyz,
        "scale": scale,
    }

    with open(chemin_json, "w", encoding="utf-8") as f:
        json.dump(donnees, f, indent=4, ensure_ascii=False)

def optimisation_disque(chemin_photo_sans_aiguille, chemin_opti_json, nb_iterations):
    print("\n--- PASSE 1 : Optimisation du Disque ---")

    image_ref = obtenir_image(chemin_photo_sans_aiguille)
    taille_image = obtenir_taille(image_ref)

    image_ref_down = cv2.resize(image_ref, taille_image, interpolation=cv2.INTER_AREA)
    gray_ref = cv2.cvtColor(image_ref_down, cv2.COLOR_RGB2GRAY) if len(image_ref_down.shape) == 3 else image_ref_down
    
    mask_filled = extraire_masque_disque_robuste(gray_ref)
    ref_tensor = mi.TensorXf(np.stack([mask_filled] * 3, axis=-1).astype(np.float32) / 255.0)

    scene_dict = scene_final_config(taille_image, chemin_opti_json=chemin_opti_json, inclure_aiguille=False, integrateur=True)
    
    scene_dict['integrator'] = {
        'type': 'prb_projective',
        'max_depth': 3,
        'sppi': 0
    }
    scene = mi.load_dict(scene_dict)
    params = mi.traverse(scene)

    cle_disque = "disque.to_world"
    transform_initiale_disque = mi.Transform4f(params[cle_disque])

    # on augmente legerement le pas d'apprentissage pour forcer le deplacement z
    opt = mi.ad.Adam(lr=0.04)
    opt["x"], opt["y"], opt["z"] = mi.Float(0.0), mi.Float(0.0), mi.Float(0.0)
    # la clef absolue : l'echelle est supprimee de l'optimiseur. le disque restera a 60mm exacts.
    
    historique = []

    for i in range(nb_iterations):
        tra = mi.Transform4f.translate([opt["x"], opt["y"], opt["z"]])
        # aucune matrice d'echelle n'est appliquee
        params[cle_disque] = tra @ transform_initiale_disque
        params.update()

        image_virtuelle = mi.render(scene, params, spp=SPP, seed=i)
        image_virtuelle_clamped = dr.clamp(image_virtuelle, 0.0, 1.0)
        
        loss = dr.mean(dr.sqr(image_virtuelle_clamped - ref_tensor))
        dr.backward(loss)
        opt.step()

        historique.append(dr.ravel(loss)[0])

        if i % 5 == 0 or i == nb_iterations - 1:
            print(f"Disque -> Iter {i:03d} | Loss: {historique[-1]:.6f} | Scale: VERROUILLÉ (1.0)")

    correction = [float(opt["x"][0]), float(opt["y"][0]), float(opt["z"][0])]
    # sauvegarde avec un scale force a 1.0
    maj_json_optimisation(chemin_opti_json, "disque", correction, 1.0)

    return historique

def optimisation_aiguille(chemin_photo_avec_aiguille, chemin_opti_json, nb_iterations):
    print("\n--- PASSE 2 : Optimisation de l'Aiguille ---")

    image_ref = obtenir_image(chemin_photo_avec_aiguille)
    taille_image = obtenir_taille(image_ref)
    image_ref_down = cv2.resize(image_ref, taille_image, interpolation=cv2.INTER_AREA)
    gray_ref = cv2.cvtColor(image_ref_down, cv2.COLOR_RGB2GRAY) if len(image_ref_down.shape) == 3 else image_ref_down
    
    _, thresh = cv2.threshold(gray_ref, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU) 
    ref_tensor = mi.TensorXf(np.stack([thresh] * 3, axis=-1).astype(np.float32) / 255.0)

    scene_dict = scene_final_config(taille_image, chemin_opti_json=chemin_opti_json, inclure_aiguille=True, integrateur=True)
    
    scene_dict['integrator'] = {
        'type': 'prb_projective',
        'max_depth': 3,
        'sppi': 0
    }
    scene = mi.load_dict(scene_dict)
    params = mi.traverse(scene)

    cle_aiguille = "aiguille.to_world"
    if cle_aiguille not in params:
        print("Erreur : Paramètre de l'aiguille introuvable.")
        return [], None
        
    transform_initiale_aiguille = mi.Transform4f(params[cle_aiguille])

    opt = mi.ad.Adam(lr=0.02)
    opt["x"], opt["y"], opt["z"] = mi.Float(0.0), mi.Float(0.0), mi.Float(0.0)
    # l'echelle est conservee pour l'aiguille (pour ajuster sa longueur)
    opt["s"] = mi.Float(1.0)
    historique = []

    for i in range(nb_iterations):
        s_clamped = dr.clamp(opt["s"], 0.1, 5.0)
        tra = mi.Transform4f.translate([opt["x"], opt["y"], opt["z"]])
        sca = mi.Transform4f.scale([s_clamped, 1.0, 1.0])
        
        params[cle_aiguille] = tra @ transform_initiale_aiguille @ sca
        params.update()

        image_virtuelle = mi.render(scene, params, spp=SPP, seed=i)
        image_virtuelle_clamped = dr.clamp(image_virtuelle, 0.0, 1.0)
        
        loss = dr.mean(dr.sqr(image_virtuelle_clamped - ref_tensor))
        dr.backward(loss)
        opt.step()

        historique.append(dr.ravel(loss)[0])

        if i % 5 == 0 or i == nb_iterations - 1:
            print(f"Aiguille -> Iter {i:03d} | Loss: {historique[-1]:.6f} | Décalage X: {float(opt['x'][0]):.4f} mm")

    correction = [float(opt["x"][0]), float(opt["y"][0]), float(opt["z"][0])]
    maj_json_optimisation(chemin_opti_json, "aiguille", correction, float(dr.clamp(opt["s"], 0.1, 5.0)[0]))

    return historique, mi.render(scene, params, spp=SPP)

def pipeline_gradient(chemin_photos, chemin_destination, chemin_opti_json):
    os.makedirs(chemin_destination, exist_ok=True)
    
    historique_disque = None
    historique_aiguille = None
    image_finale = None

    print("\n================ MENU D'OPTIMISATION ================")
    opti_disque = input("Voulez-vous optimiser le DISQUE ? (o/n) : ").strip().lower() == 'o'
    opti_aiguille = input("Voulez-vous optimiser l'AIGUILLE ? (o/n) : ").strip().lower() == 'o'

    if not opti_disque and not opti_aiguille:
        print("Aucune optimisation sélectionnée. Fin du processus.")
        return

    nb_iterations = int(input("Veuillez donner le nombre d'itérations (ex: 60) : ").strip())

    if opti_disque:
        chemin_photo_sans_aiguille = os.path.join(
            chemin_photos,
            f"DB0A{input('Numéro de la photo SANS aiguille (ex: 0022) : ').strip()}.CR2",
        )
        historique_disque = optimisation_disque(chemin_photo_sans_aiguille, chemin_opti_json, nb_iterations)

    if opti_aiguille:
        chemin_photo_avec_aiguille = os.path.join(
            chemin_photos,
            f"DB0A{input('Numéro de la photo AVEC aiguille (ex: 0024) : ').strip()}.CR2",
        )
        historique_aiguille, image_finale = optimisation_aiguille(chemin_photo_avec_aiguille, chemin_opti_json, nb_iterations)

    # affichage des resultats
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    if historique_disque:
        plt.plot(historique_disque, color="blue")
    plt.title("Convergence - Disque")
    plt.xlabel("Itérations")
    plt.grid(True)

    plt.subplot(1, 3, 2)
    if historique_aiguille:
        plt.plot(historique_aiguille, color="green")
    plt.title("Convergence - Aiguille")
    plt.xlabel("Itérations")
    plt.grid(True)

    plt.subplot(1, 3, 3)
    if image_finale is not None:
        plt.imshow(np.array(image_finale) ** (1.0 / 2.2))
        plt.title("Rendu Final Optimisé")
    else:
        plt.text(0.5, 0.5, "Aucun rendu généré", ha='center', va='center')
    plt.axis("off")

    plt.savefig(os.path.join(chemin_destination, "convergence_optimisation.png"), dpi=150)
    plt.tight_layout()
    plt.show()
    
    print(f"-> Fichier d'optimisation mis à jour : {chemin_opti_json}")
