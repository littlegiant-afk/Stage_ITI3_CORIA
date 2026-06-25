#!/usr/bin/env python

import argparse
import cv2
import mitsuba as mi
import numpy as np
from matplotlib import pyplot as plt
from constantes.constantes import VARIANT, SPP
from core.affichage import afficher_modelisation, afficher_calibration,\
                           afficher_rendu_numpy, afficher_rendu_mitsuba
from core.optmisation import verifier_superposition_difference
from core.outil import obtenir_image, obtenir_taille
from core.scene import scene_final_config

def main():
    """
    Point d'entrée du programme.
    Calibre la caméra à partir d'images de damier et affiche les résultats.
    """
    
    mi.set_variant(VARIANT)

    args = setup_args()

    if args.calibration:
        print(f"\nCalibration en cours depuis {args.source}...\n")
        afficher_calibration("./donnees_calibration/resultat/donnees.json",
                    "./donnees_calibration/images/raw",
                    "./donnees_calibration/images/aiguille/")
        chemin_json_res = "./donnees_calibration/resultat/"
        afficher_rendu_numpy("./donnees_calibration/images/aiguille", chemin_json_res)

    elif args.preview or args.inversed:
        print("--- Mode Modélisation ---")

        if args.preview:
            print("Veuillez nous donner les dimensions de l'image :")
            hauteur = int(input("   - Hauteur : ").strip())
            largeur = int(input("   - Largeur : ").strip())
            print("Lancement du rendu forward...")
            afficher_modelisation((largeur, hauteur), args.destination)

        elif args.inversed:
            print("Lancement du rendu inverse...")
            image_ref = obtenir_image("./donnees_calibration/images/raw/DB0A0001.CR2")
            taille_image = (obtenir_taille(image_ref))
            scene_dict = scene_final_config(taille_image, integrateur=True)
            scene = mi.load_dict(scene_dict)
            image_virtuelle = mi.render(scene, spp=SPP)
            image_ref_down = cv2.resize(image_ref, taille_image, interpolation=cv2.INTER_AREA)

            verifier_superposition_difference(image_virtuelle, image_ref_down)        

            # afficher_rendu_mitsuba("./donnees_calibration/images/raw/DB0A0001.CR2", "./non", int(args.n_iteration))
        else:
            print("Commande inconnue")
            return

    else:
        
        print("Erreur : il faut choisir une action !")
        return

def setup_args():

    parser = argparse.ArgumentParser(description="Je n'ai pas d'idée.")
    
    parser.add_argument(
        "-c", "--calibration",
        action="store_true",
        help="Lance le calibrage."
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "-p",
        "--preview",
        action="store_true",
        help="Affiche le rendu forward"
                    )
    
    group.add_argument(
        "-i",
        "--inversed",
        action="store_true",
        help="Lance le rendu inverse"
    )

    parser.add_argument(
        "-s",
        "--source",
        default="./images",
        help="Dosssier source."
    )

    parser.add_argument(
        "-d",
        "--destination",
        default="./resultats",
        help="Dossier destination."
    )

    parser.add_argument(
        "-n",
        "--n_iteration",
        default=50,
        help="Nombre d'itérations pour l'inversion."
    )

    parser.add_argument(
        "-nf",
        "--nom_fichier",
        default="goutte.CR2",
        help="Nom du fichier."
    )

    return parser.parse_args()

if __name__ == "__main__":
    main()
