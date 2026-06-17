#!/usr/bin/env python

import argparse

from core.affichage import afficher_calibration, afficher_modelisation

def main():
    """
    Point d'entrée du programme.
    Calibre la caméra à partir d'images de damier et affiche les résultats.
    """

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

    args = parser.parse_args()

    if args.calibration:
        afficher_calibration(args.source)

    if args.modelisation:
        if args.source == "parfait":
            afficher_modelisation()



if __name__ == "__main__":
    main()
