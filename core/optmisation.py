import mitsuba as mi
import drjit as dr
import numpy as np
import os
import cv2
from matplotlib import pyplot as plt

from core.scene import scene_final_config
from core.outil import obtenir_image, obtenir_taille
from constantes.constantes import POSITION_AIGUILLE_Y, SPP

def rendering_inversed(chemin_source, chemin_destination, nb_iterations,
                       matrice_intrinseque="matrice_intrinseque.txt",
                       matrice_distorsion="coeff_distorsion.txt"):

    image_ref = obtenir_image(chemin_source)
    taille_image = (obtenir_taille(image_ref))

    scene_dict = scene_final_config(taille_image, integrateur=True)
    scene = mi.load_dict(scene_dict)

    # Duplication canaux si image en niveaux de gris
    if len(image_ref.shape) == 2:
        image_ref = np.stack([image_ref, image_ref, image_ref], axis=-1)
        
    params = mi.traverse(scene)
    cle = "aiguille.to_world"

    opt = mi.ad.Adam(lr=0.005)
    opt["x"] = mi.Float(0)
    opt["y"] = mi.Float(0)
    opt["z"] = mi.Float(0)

    historique = []

    print(f"Début de la descente de gradient ({nb_iterations} itérations)...")
    verification_supperpostion = True

    for i in range(nb_iterations):
        translation = mi.Vector3f(opt["x"], opt["y"], opt["z"])
        params[cle] = mi.Transform4f.translate(translation)
        params.update() 

        image_virtuelle = mi.render(scene, params, spp=SPP, seed=i)

        # Calcul erreur avec redimensionnement et normalisation correcte
        image_ref_down = cv2.resize(image_ref, taille_image, interpolation=cv2.INTER_AREA)
        ref_tensor = mi.TensorXf(image_ref_down.astype(np.float32) / 255.0)
        
        # if verification_supperpostion:
        #     verification_supperpostion = verifier_superposition_difference(image_virtuelle, ref_tensor)
        # else:
        #     break

        loss = dr.mean(dr.sqr(image_virtuelle - ref_tensor))
        dr.backward(loss)
        opt.step()

        historique.append(dr.ravel(loss)[0])
        # historique.append(float(loss))
        if i % 5 == 0:
            print(f"Iteration {i} | Loss: {dr.ravel(loss)[0]:.4f} | Déplacement Y actuel: {opt['z'][2]:.4f}")

    print(f"\nPosition finale optimisée (Translation) : {opt['z']}")

    params[cle] = mi.Transform4f.translate(translation)
    params.update()
    
    return mi.render(scene, spp=SPP), historique

def verifier_superposition_difference(image_virtuelle, image_ref, chemin_sauvegarde="./debug_alignement.png", facteur_contraste=1.5, seuil_tolerance=0.01):

    print("\n[Analyse] Vérification automatique de la superposition...")

    v = np.array(image_virtuelle)
    r = image_ref.astype(np.float32) / 255.0

    r = (r * 255).astype(np.uint8)

    # Convertir en niveaux de gris
    v_gray = cv2.cvtColor((v * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    r_gray = cv2.cvtColor((r * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    # Seuillage pour isoler l'aiguille (sombre sur fond clair)
    _, mask_v = cv2.threshold(v_gray, 200, 255, cv2.THRESH_BINARY_INV)
    _, mask_r = cv2.threshold(r_gray, 200, 255, cv2.THRESH_BINARY)

    # Superposition colorée : vert=virtuelle, rouge=référence, jaune=overlap
    overlay = np.zeros((*mask_v.shape, 3), dtype=np.uint8)
    overlay[mask_v > 0] = [0, 255, 0]    # vert  → aiguille virtuelle
    overlay[mask_r > 0] = [255, 0, 0]    # rouge → aiguille réelle
    # là où les deux se chevauchent → bleu
    overlap = (mask_v > 0) & (mask_r > 0)
    overlay[overlap] = [0, 0, 255]

    # Métriques d'alignement
    intersection = np.sum(overlap)
    union = np.sum((mask_v > 0) | (mask_r > 0))
    iou = intersection / union if union > 0 else 0

    print(f"IoU (Intersection over Union) : {iou:.4f}")
    print(f"1.0 = alignement parfait, 0.0 = aucun overlap")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(mask_v, cmap='gray')
    axes[0].set_title("Masque virtuel")
    axes[1].imshow(mask_r, cmap='gray')
    axes[1].set_title("Masque réel")
    axes[2].imshow(overlay)
    axes[2].set_title(f"Superposition (IoU={iou:.3f})")
    plt.tight_layout()
    plt.savefig("debug_alignement_masque.png", dpi=150)
    plt.show()   

    return True