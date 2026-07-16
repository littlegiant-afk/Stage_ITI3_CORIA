"""Constantes globales du pipeline (rendu Mitsuba, optique de la scène, résolution)."""

# --- Rendu Mitsuba ---
VARIANT = "llvm_ad_rgb"      # Variante de calcul Mitsuba
SPP = 512                      # Échantillons par pixel (qualité du rendu)
FOND = 0.0                    # Radiance ambiante de fond (débusque les objets noirs dans l'ombre)
REBONDS = 20

LARGEUR_IMAGE = 512           # Largeur de rendu en pixels
HAUTEUR_IMAGE = 341           # Hauteur de rendu en pixels

# --- Scène physique ---
LONGUEUR_AIGUILLE = 30.0      # Longueur du cylindre représentant l'aiguille, en mm
INTENSITE_LUMIERE = 1         # Intensité radiative du disque lumineux (émetteur)

# --- Optique de la goutte ---
IOR_EAU = 1.33                 # Indice de réfraction de l'eau
IOR_AIR = 1.0                  # Indice de réfraction de l'air
