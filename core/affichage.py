"""
Module d'affichage des résultats de la calibration et de la modélisation.
Fonctions :
    - afficher_calibration : Affiche les résultats de la calibration de la caméra.
    - afficher_modelisation : Affiche les résultats de la modélisation de la scène.
"""

import time
from matplotlib import pyplot as plt
import mitsuba as mi

from core.calibration import calibrer_camera
from core.scene import scene_final_config
from constantes.constantes import CHESSBOARD_SIZE, TIME, SPP

def afficher_calibration(path_to_images, path_to_results):
    """
    Affiche les résultats de la calibration de la caméra.
    Args:
        path_to_images (str): Chemin vers le dossier contenant les images de calibration.
        path_to_results (str): Chemin vers le dossier de destination pour les résultats.
    """

    print("\n######### DEBUT CALIBRATION #########")

    ret, matrice, distorsion, _, _ = calibrer_camera(
        images_path=path_to_images,
        chessboard_size=CHESSBOARD_SIZE
    )

    print(f"\nCalibration terminée en {time.time() - TIME:.2f} secondes\n")


    print(f"Erreur RMS : {ret}")
    print("\nMatrice caméra :")
    print(matrice)

    print("\nCoefficients de distorsion :")
    print(distorsion)

    with open(f"{path_to_results}/calibration.txt", "w") as file:
        file.write(f"Erreur RMS : {ret}\n")
        file.write("\nMatrice caméra :\n")
        file.write(str(matrice))
        file.write("\n\nCoefficients de distorsion :\n")
        file.write(str(distorsion))

    print("\nCalibration sauvegardée dans 'calibration.txt'")
    print("\n######### FIN CALIBRATION #########\n")

def afficher_modelisation(path_to_results):
    """
    Affiche les résultats de la modélisation de la scène.
    Args:
        path_to_results (str): Chemin vers le dossier de destination pour les résultats.
    """
    print("\n######### DEBUT MODELISTATION #########\n")

    img = mi.render(mi.load_dict(scene_final_config()), spp=SPP)

    mi.util.write_bitmap(f"{path_to_results}/goutte_rendu_forward.png", img, write_async=False)

    plt.imshow(img ** (1.0/2.2))
    plt.axis("off")
    plt.show()

    print(f"\nImage enregistrée dans {path_to_results} comme goutte_rendu_forward.png")

    print("\n######### FIN MODELISTATION #########\n")

def afficher_rendu(chemin):

    print("\n######### DEBUT RENDU INVERSE #########\n")

    

    print("\n######### FIN RENDU INVERSE #########\n")

