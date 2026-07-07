# Parametres de modelisation
VARIANT = "llvm_ad_rgb"  # Variante de Mitsuba à utiliser

# Camera -> Goutte -> Disque -> Aiguille
HAUTEUR_CAMERA = 0.0  # Hauteur de la caméra en mm

OA_P = 400
OA = 340
# FOCAL = (OA_P * OA) / (OA_P - OA)
FOCAL = 150

RADIUS = 35.0  # Rayon de l'ouverture en mm
DISTANCE_FOCUS = 2.0  # Distance de mise au point en mm
ISO = 500  # ISO de la caméra
TEMPS_EXPOSITION = 100  # Temps expo en centieme
TAILLE_PIXEL = 0.005

RAYON_DISQUE = 100  # Rayon du disque en mm

RAYON_GOUTTE = 0.05  # Rayon de la goutte en mm

DIAMETRE_AIGUILLE = 0.9 # Diamètre de l'aiguille en mm

IOR_EAU = 1.33  # Indice de réfraction de l'eau
IOR_AIR = 1.0  # Indice de réfraction de l'air
INTENSITE_LUMIERE = 1  # Intensité de la lumière émise par le disque

LARGEUR_IMAGE = 512  # Largeur de l'image en pixels
HAUTEUR_IMAGE = 341  # Hauteur de l'image en pixels
SPP = 64  # Samples per pixel