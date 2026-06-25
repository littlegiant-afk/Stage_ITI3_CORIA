# Parametres de calibration
DISTANCE_X_DEFAUT = 34.5
DISTANCE_Y_DEFAUT = 0.0
DISTANCE_Z_DEFAUT = 3.0

# Parametres de modelisation
VARIANT = "llvm_ad_rgb"  # Variante de Mitsuba à utiliser

FOCAL = 22.5  # Focale de la caméra en degrés
RADIUS = FOCAL / 2.8  # Rayon de l'ouverture en mm
DISTANCE_FOCUS = 2.0  # Distance de mise au point en mm
ISO = 500  # ISO de la caméra
TEMPS_EXPOSITION = 100  # Temps expo en centieme
TAILLE_PIXEL = 0.005

DIAMETRE_AIGUILLE = 0.06  # Diamètre de l'aiguille en mm
RAYON_GOUTTE = 0.05  # Rayon de la goutte en mm
RAYON_DISQUE = 0.7  # Rayon du disque en mm

# Camera -> Goutte -> Disque -> Aiguille
POSITION_CAMERA_Z = 0.0  # Position sur l'axe Z en mm
POSITION_GOUTTE_Z = 2.8  # Position sur l'axe Z en mm
POSITION_DISQUE_Z = 5.1  # Position sur l'axe Z en mm
POSITION_AIGUILLE_Z = POSITION_GOUTTE_Z 
POSITION_AIGUILLE_Y = 0.045 # Position sur l'axe Y en mm
POSITION_AIGUILLE_X = -0.27  # Position sur l'axe X en mm

IOR_EAU = 1.5  # Indice de réfraction de l'eau
IOR_AIR = 1.0  # Indice de réfraction de l'air
INTENSITE_LUMIERE = 1.0  # Intensité de la lumière émise par le disque

LARGEUR_IMAGE = 512  # Largeur de l'image en pixels
HAUTEUR_IMAGE = 512  # Hauteur de l'image en pixels
SPP = 64  # Samples per pixel