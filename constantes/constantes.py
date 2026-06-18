from time import time
import cv2

# Parametres de calibration
CHESSBOARD_SIZE = (4, 3) # Taille du damier (nombre de coins intérieurs)
PATH_TO_IMAGES = "./images" # Dossier contenant les images de calibration
CRITERE = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30, 
        0.001
    ) # Critère d'arrêt pour la recherche des coins du damier 
TIME = time() # Temps de départ pour mesurer la durée de la calibration

#Parametres de modelisation
VARIANT = "llvm_ad_rgb"  # Variante de Mitsuba à utiliser

FOCAL = 50  # Focale de la caméra en mm
RADIUS = 0.002  # Rayon de l'ouverture en mm
DISTANCE_FOCUS = 2  # Distance de mise au point en mm
ISO = 500 # ISO de la caméra
TAILLE_PIXEL = 0.005

DIAMETRE_AIGUILLE = 0.04  # Diamètre de l'aiguille en mm
RAYON_GOUTTE = 0.05  # Rayon de la goutte en mm
RAYON_DISQUE = 0.7  # Rayon du disque en mm

# Camera -> Goutte -> Disque -> Aiguille
POSITION_CAMERA_Z = 0  # Position sur l'axe Z en mm
POSITION_GOUTTE_Z = 2  # Position sur l'axe Z en mm
POSITION_DISQUE_Z = 5  # Position sur l'axe Z en mm
POSITION_AIGUILLE_Z = POSITION_GOUTTE_Z # Position sur l'axe Z en mm
POSITION_AIGUILLE_Y = RAYON_GOUTTE * 0.96  # Position sur l'axe Y en mm

IOR_EAU = 1.5 # Indice de réfraction de l'eau
IOR_AIR = 1.0 # Indice de réfraction de l'air
INTENSITE_LUMIERE = 10.0 # Intensité de la lumière émise par le disque

LARGEUR_IMAGE = 200  # Largeur de l'image en pixels
HAUTEUR_IMAGE = 200  # Hauteur de l'image en pixels
SPP = 256  # Samples per pixel
