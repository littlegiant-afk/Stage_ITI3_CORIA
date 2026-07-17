#!/usr/bin/env python3
"""Point d'entrée CLI du pipeline de traitement optique CORIA.

Chaîne complète : calibration stéréo -> triangulation (fond lumineux, aiguille) ->
reconstruction de la goutte (Young-Laplace) -> jumeau numérique Mitsuba (rendu forward,
alignement, rendu inverse) -> rétro-tracé des caustiques -> analyse du champ lumineux.

Lancer `python main.py -h` pour l'aide détaillée et l'ordre d'exécution conseillé.
"""

import argparse

from core.calibration import pipeline_extraction_calibration, ajouter_xyz
from core.jumelle import afficher_rendu_numpy
from core.scene import afficher_modelisation_forward
from core.optmisation import pipeline_gradient
from core.alignement import pipeline_alignement
from core.triangulation import pipeline_triangulation
from core.goutte import pipeline_goutte
from core.caustique import pipeline_caustique
from core.champ_lumineux import pipeline_champ_lumineux
from constantes.constantes import HAUTEUR_IMAGE, LARGEUR_IMAGE
from core.logger import Log

DESCRIPTION = """\
Pipeline de traitement optique CORIA — reconstruction d'une goutte pendante et
caractérisation du champ lumineux du fond diffus, via un jumeau numérique Mitsuba 3."""

EPILOG = """\
ordre d'exécution conseillé :
  1. python main.py -aj            renseigner les positions XYZ des photos de calibration
  2. python main.py -c             calibrer les caméras (vues A et B)
  3. python main.py -np <dossier>  contrôle visuel : repère 3D projeté sur une photo
  4. python main.py -t             trianguler le fond lumineux et la pointe de l'aiguille
  5. python main.py -g             reconstruire la goutte (silhouette + Young-Laplace)
  6. python main.py -p             rendu forward du jumeau numérique
  7. python main.py -a <numero>    scores d'alignement rendu/photo (IoU, Chamfer)
  8. python main.py -i             rendu inverse : géométrie puis radiance du disque
  9. python main.py -rt            rétro-tracer les caustiques vers le fond diffus

exemples :
  python main.py -c  -s ./images/calibration -d ./donnees_calibration
  python main.py -a 0043 -s ./images/utile
  python main.py -rt -s ./images/utile -d ./resultats
"""
#  10. python main.py -cl            analyser le champ lumineux (test lambertien, texture)


def setup_args():
    """Déclare et parse les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- Commandes (une seule à la fois) -------------------------------------------
    commandes = parser.add_argument_group(
        "commandes", "action à exécuter — une seule par lancement")
    group = commandes.add_mutually_exclusive_group()

    # Préparation / calibration
    group.add_argument("-aj", "--ajouter", action="store_true",
                       help="associer interactivement des coordonnées XYZ (mm) à une "
                            "photo de calibration dans donnees.json")
    group.add_argument("-c", "--calibration", action="store_true",
                       help="détecter la pointe de l'aiguille sur toutes les photos de "
                            "SOURCE et calibrer les caméras (intrinsèques + poses)")
    group.add_argument("-np", "--numpy", metavar="DOSSIER",
                       help="projeter le repère 3D sur une photo de DOSSIER pour "
                            "vérifier visuellement la pose caméra (numéro demandé)")

    # Scène jumelle
    group.add_argument("-t", "--triangulation", action="store_true",
                       help="trianguler la position 3D du fond lumineux et/ou de la "
                            "pointe de l'aiguille (menu interactif)")
    group.add_argument("-g", "--goutte", action="store_true",
                       help="reconstruire le maillage 3D de la goutte à partir de sa "
                            "silhouette (ajustement Young-Laplace, export PLY)")
    group.add_argument("-p", "--preview", action="store_true",
                       help="rendu forward du jumeau numérique (aiguille et goutte "
                            "optionnelles, menu interactif)")
    group.add_argument("-a", "--alignement", metavar="NUMERO",
                       help="comparer le rendu forward à la photo NUMERO : "
                            "scores IoU et distance de Chamfer")
    group.add_argument("-i", "--inversed", action="store_true",
                       help="rendu inverse différentiable : géométrie du disque "
                            "(passe 1), puis carte de radiance (passe 2, optionnelle)")

    # Champ lumineux
    group.add_argument("-rt", "--retrace", action="store_true",
                       help="rétro-tracer les rayons de caustique à travers la goutte "
                            "jusqu'au plan du fond diffus (export NPZ par photo)")
    # group.add_argument("-cl", "--champ-lumineux", action="store_true",
    #                    help="agréger les rayons rétro-tracés : test de l'hypothèse "
    #                         "lambertienne/uniforme, modèles de source, texture EXR")

    # --- Chemins ---------------------------------------------------------------------
    chemins = parser.add_argument_group("chemins", "entrées/sorties communes")
    chemins.add_argument("-s", "--source", default="./donnees", metavar="DOSSIER",
                         help="dossier des photos sources (.CR2) "
                              "[défaut : %(default)s]")
    chemins.add_argument("-d", "--destination", default="./resultats", metavar="DOSSIER",
                         help="dossier de sortie des résultats "
                              "[défaut : %(default)s]")
    chemins.add_argument("-js", "--json", default="./donnees_calibration/calibration.json",
                         metavar="FICHIER",
                         help="fichier JSON de calibration "
                              "[défaut : %(default)s]")

    chemins.add_argument("-ply", "--ply", default="./ply/goutte.py",
                         metavar="FICHIER",
                         help="fichier PLY de la goutte"
                              "[défaut : %(default)s]")

    return parser.parse_args()


def main():
    args = setup_args()

    # Table de correspondance commande -> (titre, exécution). L'exécution est une
    # fermeture sans argument : tous les paramètres sont capturés depuis args.
    commandes = [
        (args.ajouter,        "AJOUT COORDONNÉES",
         lambda: ajouter_xyz("./donnees_calibration/donnees.json")),
        (args.calibration,    "CALIBRATION",
         lambda: pipeline_extraction_calibration(args.source, args.destination)),
        (bool(args.numpy),    "AFFICHAGE REPÈRE",
         lambda: afficher_rendu_numpy(args.numpy, args.destination, args.json)),
        (args.triangulation,  "TRIANGULATION",
         lambda: pipeline_triangulation(args.source, args.json)),
        (args.goutte,         "GÉNÉRATION DE LA GOUTTE",
         lambda: pipeline_goutte(args.source, args.destination, args.json)),
        (args.preview,        "RENDU FORWARD",
         lambda: afficher_modelisation_forward((LARGEUR_IMAGE, HAUTEUR_IMAGE),
                                               args.destination, args.json, args.ply)),
        (bool(args.alignement), "VÉRIFICATION ALIGNEMENT",
         lambda: pipeline_alignement(args.source, args.destination,
                                     args.alignement, args.json, args.ply)),
        (args.inversed,       "RENDU INVERSE",
         lambda: pipeline_gradient(args.source, args.destination, args.json)),
        (args.retrace,        "RÉTRO-TRACÉ DES CAUSTIQUES",
         lambda: pipeline_caustique(args.source, args.destination, args.json)),
        # (args.champ_lumineux, "ANALYSE DU CHAMP LUMINEUX",
        #  lambda: pipeline_champ_lumineux(args.destination, args.json)),
    ]

    for active, titre, executer in commandes:
        if active:
            Log.step(f"DÉBUT : {titre}")
            executer()
            Log.step(f"FIN : {titre}")
            return

    Log.error("Aucune commande fournie. Utilisez -h pour l'aide et l'ordre conseillé.")


if __name__ == "__main__":
    main()
