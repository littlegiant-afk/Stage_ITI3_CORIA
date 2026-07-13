#!/usr/bin/env python3
"""Point d'entrée CLI du pipeline de traitement optique CORIA : calibration, triangulation,
génération de la goutte, rendu forward et vérification d'alignement."""

import argparse

from core.calibration import pipeline_extraction_calibration, ajouter_xyz
from core.jumelle import afficher_rendu_numpy
from core.scene import afficher_modelisation_forward
from core.optmisation import pipeline_gradient
from core.alignement import pipeline_alignement
from core.triangulation import pipeline_triangulation
from constantes.constantes import HAUTEUR_IMAGE, LARGEUR_IMAGE


def setup_args():
    """Déclare et parse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Pipeline de traitement optique CORIA.")
    parser.add_argument("-c", "--calibration", action="store_true", help="Lance la calibration")
    parser.add_argument("-np", "--numpy", help="Affiche le repère sur une image spécifique")
    parser.add_argument("-j", "--jumeau", action="store_true", help="Génère la scène jumelle")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("-aj", "--ajouter", action="store_true", help="Ajoute une image avec ses coordonnées XYZ dans le JSON")
    group.add_argument("-p", "--preview", action="store_true", help="Rendu forward")
    group.add_argument("-a", "--alignement", help="Vérifie l'alignement")
    group.add_argument("-i", "--inversed", action="store_true", help="Rendu inverse")
    group.add_argument("-t", "--triangulation", action="store_true", help="Calcule la distance de la lumière")

    parser.add_argument("-s", "--source", default="./donnees", help="Dossier source")
    parser.add_argument("-d", "--destination", default="./resultats", help="Dossier destination")
    parser.add_argument("-js", "--json", default="./donnees_calibration/calibration.json", help="Fichier JSON de calibration")
    return parser.parse_args()


def main():
    args = setup_args()

    if args.calibration:
        print("============== DÉBUT : CALIBRATION ==============")
        pipeline_extraction_calibration(args.source, args.destination)
        print("=============== FIN : CALIBRATION ===============")

    elif args.ajouter:
        print("=========== DÉBUT : AJOUT COORDONNÉES ===========")
        ajouter_xyz("./donnees_calibration/donnees.json")
        print("============ FIN : AJOUT COORDONNÉES ============")

    elif args.numpy:
        print("=========== DÉBUT : AFFICHAGE REPÈRE ===========")
        afficher_rendu_numpy(args.numpy, args.destination, args.json)
        print("============ FIN : AFFICHAGE REPÈRE ============")

    elif args.alignement:
        print("========== DÉBUT : VÉRIFICATION ALIGNEMENT ==========")
        pipeline_alignement(args.source, args.destination, args.alignement, args.json)
        print("========== FIN : VÉRIFICATION ALIGNEMENT ==========")

    elif args.inversed:
        print("========== DÉBUT : LANCEMENT RENDU INVERSE ==========")
        pipeline_gradient(args.source, args.destination, args.json)
        print("========== FIN : LANCEMENT RENDU INVERSE ==========")

    elif args.preview:
        print("========== DÉBUT : LANCEMENT RENDU PREVIEW ==========")
        afficher_modelisation_forward((LARGEUR_IMAGE, HAUTEUR_IMAGE), args.destination, args.json)
        print("========== FIN : LANCEMENT RENDU PREVIEW ==========")

    elif args.triangulation:
        print("\n========== DÉBUT : MENU DE TRIANGULATION ==========")
        pipeline_triangulation(args.source, args.json)
        print("========== FIN : MENU DE TRIANGULATION ==========")

    else:
        print("[ ! ] Aucune commande valide. Utilisez -h pour voir les options disponibles.")


if __name__ == "__main__":
    main()
