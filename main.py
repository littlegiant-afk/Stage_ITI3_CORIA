#!/usr/bin/env python

import argparse
import mitsuba as mi
import os
import glob
import rawpy

from constantes.constantes import VARIANT
from core.affichage import afficher_calibration, afficher_modelisation
from core.scene import scene_final_config 
from core.calibration import normalisation_image
from core.rendu3D import rendering_inversed


def main():
    """
    Point d'entrée du programme.
    Calibre la caméra à partir d'images de damier et affiche les résultats.
    """
    
    mi.set_variant(VARIANT)  # Variante de Mitsuba à utiliser
    

    args = setup_args()

    if args.calibration:
        print(f"\nCalibration en cours depuis {args.source}...")
        afficher_calibration(args.source, args.destination)

    elif args.preview or args.inversed:
        print("--- Mode Modélisation ---")

        if args.preview:
            print("Lancement du rendu forward...")
            afficher_modelisation(args.destination)

        elif args.inversed:
            print("Lancement du rendu inverse...")
            rendering_inversed(f"{args.source}/{args.nom_fichier}")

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
