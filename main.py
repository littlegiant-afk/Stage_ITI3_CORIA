#!/usr/bin/env python

import argparse

from constantes.constantes import VARIANT
from core.affichage import afficher_calibration, afficher_modelisation
from core.scene import scene_final_config 

import mitsuba as mi


def main():
    """
    Point d'entrée du programme.
    Calibre la caméra à partir d'images de damier et affiche les résultats.
    """
    
    mi.set_variant(VARIANT)  # Variante de Mitsuba à utiliser

    parser = argparse.ArgumentParser(description="Calibrage de la caméra et modélisation de la scène.")
    parser.add_argument(
        "-c", "--calibration",
        action="store_true",
        help="Calibre la caméra à partir d'images de damier et affiche les résultats."
    )
    parser.add_argument(
        "-m", "--modelisation",
        action="store_true",
        help="Modélise la scène et affiche les résultats."
    )

    parser.add_argument(
        "source",
        help="Chemin vers le dossier contenant les images de calibration (format CR2)."
    )

    parser.add_argument(
        "destination",
        help="Chemin vers le dossier de destination pour les images de modélisation."
    )

    args = parser.parse_args()

    if args.calibration:
        afficher_calibration(args.source, args.destination)

        if args.modelisation:
            afficher_modelisation(args.destination)

    if args.modelisation:
        afficher_modelisation(args.destination)

    afficher_modelisation("./resultats")
    # scene_final_config("./resultats")



if __name__ == "__main__":
    main()
