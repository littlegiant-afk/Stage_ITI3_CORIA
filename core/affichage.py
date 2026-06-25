"""
Module d'affichage des résultats de la calibration et de la modélisation.
"""

from matplotlib import pyplot as plt
import mitsuba as mi
import json

from core.calibration import lancer_calibration, ajouter_xyz
from core.jumelle import generer_scene_jumelle
from core.scene import scene_final_config
from core.optmisation import rendering_inversed
from constantes.constantes import SPP
from core.outil import obtenir_taille, obtenir_image

def afficher_calibration(chemin_donnees, chemin_image, chemin_destination):
    boucle = True
    print("==========================")

    while boucle:
        choix = input("Voulez-vous ajouter une image ? [y/n]\n").split()[0]

        if choix == 'y':
            print("Veuillez associer une image à des coordonées X, Y, Z\n")
            point_vue = input("Point de vue ? [A/B]\n").strip()
            
            if point_vue in ['A', 'B']:
                point_vue, nom_image, x, y, z = ajouter_xyz(chemin_donnees, point_vue)
                print(f" => Données enregistrées pour '{point_vue}' avec '{nom_image}' : X={x}mm, Y={y}mm, Z={z}mm\n")
            else:
                print("Erreur : Mauvais point de vue")
        
        elif choix == 'n':
            boucle = False
        else:
            print("Erreur : entrée non valide\n==========================\n")

    P, ret, K, dist, rvecs, tvecs = lancer_calibration(chemin_donnees, chemin_image, chemin_destination)

    resultats_matrices = {
        "erreur_reprojection_ret": float(ret),
        "matrice_projection_P": P.tolist(),
        "matrice_intrinseque_K": K.tolist(),
        "coefficients_distortion_dist": dist.tolist(),
        "rvecs": [r.tolist() for r in rvecs],
        "tvecs": [t.tolist() for t in tvecs]
    }

    chemin_json_res = "./donnees_calibration/resultat/calibration_res.json"

    with open(chemin_json_res, "w", encoding="utf-8") as f:
        json.dump(resultats_matrices, f, indent=4, ensure_ascii=False)

    print("\n========================================================")
    print("CALIBRATION RÉUSSIE !")
    print("========================================================")
    print(f"Erreur moyenne de reprojection (ret) : {ret:.4f} pixels")
    print(f"Fichier généré : calibration_res.json")
    print("========================================================")

    return chemin_json_res

def afficher_rendu_numpy(chemin_image, chemin_json_res):
    print("\n========================================================")
    generer_scene_jumelle(chemin_image, chemin_json_res)
    with open(f"{chemin_json_res}/calibration_res.json", "r", encoding="utf-8") as f:
        erreur = json.load(f)["erreur_reprojection_ret"]
    print(f"Erreur quadratique moyenne : {erreur:.4}px")
    print("========================================================\n")

def afficher_modelisation(taille_image, path_to_results):
    print("========================= DEBUT MODELISATION =========================")

    img = mi.render(mi.load_dict(scene_final_config(taille_image)), spp=SPP)
    mi.util.write_bitmap(f"{path_to_results}/goutte_rendu_forward.png", img, write_async=False)

    plt.imshow(img ** (1.0/2.2))
    plt.axis("off")
    plt.show()

    print(f"\nImage enregistrée dans {path_to_results} comme goutte_rendu_forward.png")
    print("========================================================================\n")

def afficher_rendu_mitsuba(chemin_source, chemin_destination, nb_iterations):
    print("========================= DEBUT MODELISATION =========================")
    
    image_finale, historique = rendering_inversed(chemin_source, chemin_destination, nb_iterations)

    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(historique)
    plt.title("Décroissance de la Loss")
    plt.xlabel("Itérations")
    plt.savefig("resultats/courbe_loss.png", dpi=300, bbox_inches='tight')

    plt.subplot(1, 2, 2)
    plt.imshow(image_finale ** (1.0 / 2.2))
    plt.title("Rendu Virtuel Final Calibré")
    plt.axis("off")
    plt.show()
    
    mi.util.write_bitmap("resultats/goutte_rendu_inverse.png", image_finale, write_async=False)
    print("========================================================================\n")
