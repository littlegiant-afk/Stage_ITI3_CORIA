#!/usr/bin/env python3

import argparse
from core.calibration import pipeline_extraction_calibration, ajouter_xyz
from core.jumelle import afficher_rendu_numpy
from core.scene import afficher_modelisation_forward
from core.optmisation import pipeline_gradient
from core.alignement import pipeline_alignement
from constantes.constantes import HAUTEUR_IMAGE, LARGEUR_IMAGE
from core.triangulation import pipeline_triangulation

import os
from core.outil import obtenir_image
# from core.optmisation import extraire_masque_goutte_opaque
from matplotlib import pyplot as plt

def setup_args():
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

#grand cercle, aiguille, caustique
#fit de cercle
#celui de l'aiguille en dehors
#causitque très petit
#fond pas fermé

def main():
    args = setup_args()

    if args.calibration:
        print("================== DÉBUT CALIBRATION ==================")
        pipeline_extraction_calibration(args.source, args.destination)
        print("================== FIN CALIBRATION ===================")

    elif args.ajouter:
        print("================== AJOUT COORDONNÉES ==================")
        # On cible explicitement le bon fichier de base de données
        chemin_donnees = "./donnees_calibration/resultat/donnees.json"
        ajouter_xyz(chemin_donnees)
        print("=======================================================")
    elif args.numpy:
        print("================== AFFICHAGE REPÈRE ===================")
        afficher_rendu_numpy(args.numpy, args.destination)
        print("=======================================================")

    elif args.alignement:
        print("================== VÉRIFICATION ALIGNEMENT ============")
        pipeline_alignement(args.source, args.destination, args.alignement, args.json)
        print("=======================================================")

    elif args.inversed:
        print("================== LANCEMENT RENDU INVERSE ============")
        pipeline_gradient(args.source, args.destination, args.json)
        print("=======================================================")
    
    elif args.preview:
        print("================== LANCEMENT RENDU PREVIEW ============")
        afficher_modelisation_forward((LARGEUR_IMAGE, HAUTEUR_IMAGE), args.destination, args.json)
        print("=======================================================")
    
    elif args.triangulation:
        print("\n================ MENU DE TRIANGULATION ================")    
        pipeline_triangulation(args.source, args.json)
    
    else:
        print("Erreur : Aucune commande valide choisie.")

def test():
    numero_image = "0021"
    chemin_test = f"./donnees_calibration/images/DB0A{numero_image}.CR2"
    
    print(f"Chargement de l'image : {chemin_test} ...")
    
    if not os.path.exists(chemin_test):
        print(f"Erreur : Le fichier {chemin_test} est introuvable.")
    else:
        # Chargement de l'image (en format numpy)
        image_rgb = obtenir_image(chemin_test)
        
        # Application de l'extraction
        masque = extraire_masque_goutte_opaque(image_rgb)
        
        # Affichage du résultat
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.title("Photo Originale")
        plt.imshow(image_rgb)
        plt.axis("off")
        
        plt.subplot(1, 2, 2)
        plt.title("Masque Extrait (Cible Mitsuba)")
        plt.imshow(masque, cmap="gray", vmin=0, vmax=1)
        plt.axis("off")
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()
