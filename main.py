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
from core.goutte import pipeline_goutte
from constantes.constantes import HAUTEUR_IMAGE, LARGEUR_IMAGE
from core.logger import Log

def setup_args():
    """Déclare et parse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Pipeline de traitement optique CORIA.")
    parser.add_argument("-c", "--calibration", action="store_true", help="Lance la calibration")
    parser.add_argument("-np", "--numpy", help="Affiche le repère sur une image spécifique")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("-aj", "--ajouter", action="store_true", help="Ajoute une image avec ses coordonnées XYZ dans le JSON")
    group.add_argument("-p", "--preview", action="store_true", help="Rendu forward")
    group.add_argument("-a", "--alignement", help="Vérifie l'alignement")
    group.add_argument("-i", "--inversed", action="store_true", help="Rendu inverse")
    group.add_argument("-t", "--triangulation", action="store_true", help="Calcule la distance de la lumière")
    group.add_argument("-g", "--goutte", action="store_true", help="Génère la goutte à partir d'une photo de calibration")

    parser.add_argument("-s", "--source", default="./donnees", help="Dossier source")
    parser.add_argument("-d", "--destination", default="./resultats", help="Dossier destination")
    parser.add_argument("-js", "--json", default="./donnees_calibration/calibration.json", help="Fichier JSON de calibration")
    return parser.parse_args()


def main():
    args = setup_args()

    if args.calibration:
        Log.step("CALIBRATION")
        pipeline_extraction_calibration(args.source, args.destination)
        Log.step("Calibration terminée")

    elif args.ajouter:
        Log.step("AJOUT COORDONNÉES")
        ajouter_xyz("./donnees_calibration/donnees.json")
        Log.step("Ajout des coordonnées terminé")

    elif args.numpy:
        Log.step("AFFICHAGE REPÈRE")
        afficher_rendu_numpy(args.numpy, args.destination, args.json)
        Log.step("Affichage du repère terminé")

    elif args.alignement:
        Log.step("VÉRIFICATION ALIGNEMENT")
        pipeline_alignement(args.source, args.destination, args.alignement, args.json)
        Log.step("Vérification d'alignement terminée")

    elif args.inversed:
        Log.step("LANCEMENT RENDU INVERSE")
        pipeline_gradient(args.source, args.destination, args.json)
        Log.step("Rendu inverse terminé")

    elif args.preview:
        Log.step("LANCEMENT RENDU PREVIEW")
        afficher_modelisation_forward((LARGEUR_IMAGE, HAUTEUR_IMAGE), args.destination, args.json)
        Log.step("Rendu preview terminé")

    elif args.triangulation:
        Log.step("MENU DE TRIANGULATION")
        pipeline_triangulation(args.source, args.json)
        Log.step("Menu de triangulation fermé")

    elif args.goutte:
        Log.step("GÉNÉRATION DE LA GOUTTE")
        pipeline_goutte(args.source, args.destination, args.json)
        Log.step("Génération de la goutte terminée")
        
    else:
        Log.error("Aucune commande valide. Utilisez -h pour voir les options disponibles.")

if __name__ == "__main__":
    main()
