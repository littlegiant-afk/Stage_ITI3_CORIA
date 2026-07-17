"""Fonctions utilitaires : lecture RAW (gamma-encodée et linéaire), redimensionnement,
séparation goutte/aiguille."""

import rawpy
import cv2
import numpy as np
import matplotlib.pyplot as plt


def redressement_image(image, matrice, distorsion):
    """Corrige la distorsion optique d'une image à partir de la matrice caméra et des
    coefficients de distorsion issus de la calibration."""
    nouvelle_matrice, _ = cv2.getOptimalNewCameraMatrix(
        matrice, distorsion,
        (image.shape[1], image.shape[0]), 1,
        (image.shape[1], image.shape[0])
    )
    return cv2.undistort(image, matrice, distorsion, None, nouvelle_matrice)


def obtenir_image(fname):
    """Charge un fichier RAW Canon (.CR2) et le convertit en image RGB (demi-résolution,
    balance des blancs caméra). Sortie GAMMA-ENCODÉE (défaut rawpy) : adaptée à
    l'affichage et à la détection de contours, PAS aux comparaisons radiométriques."""
    with rawpy.imread(fname) as raw:
        return raw.postprocess(use_camera_wb=True, half_size=True)


def obtenir_image_lineaire(fname):
    """
    Charge un fichier RAW Canon (.CR2) en RADIANCE LINÉAIRE (gamma 1.0, pas
    d'auto-exposition, 16 bits), normalisée en float64 dans [0, 1].

    À utiliser pour toute mesure radiométrique : radiance des caustiques
    (core.caustique), comparaison au rendu Mitsuba linéaire (core.optmisation,
    passe radiance). Les valeurs de pixels y sont proportionnelles au flux capté,
    ce qui n'est PAS le cas de obtenir_image (courbe gamma appliquée).
    """
    with rawpy.imread(fname) as raw:
        img16 = raw.postprocess(use_camera_wb=True, half_size=True,
                                gamma=(1, 1), no_auto_bright=True, output_bps=16)
    return img16.astype(np.float64) / 65535.0


def obtenir_taille(image, largeur_voulue=512):
    """Calcule une taille (largeur, hauteur) proportionnelle à l'image d'origine, pour une
    largeur cible donnée."""
    hauteur_img, largeur_img, _ = np.shape(image)
    hauteur_voulue = hauteur_img * largeur_voulue // largeur_img
    return largeur_voulue, hauteur_voulue


def separer_goutte_aiguille(image_rgb, afficher=True):
    """
    Isole la silhouette globale (aiguille + goutte) et analyse son profil de largeur
    ligne par ligne pour localiser la cassure (jonction goutte/aiguille) et en déduire
    la taille en pixels de la goutte et de l'aiguille.

    Retourne (y_cassure, y_equateur, diametre_goutte_px, diametre_aiguille_px).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if len(image_rgb.shape) == 3 else image_rgb

    # Masque du disque lumineux : isole la silhouette du fond de la pièce
    _, thresh_lum = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours_lum, _ = cv2.findContours(thresh_lum, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_lum:
        print("[ ! ] Disque lumineux introuvable.")
        return None

    contour_principal = max(contours_lum, key=cv2.contourArea)
    ((cx, cy), rayon) = cv2.minEnclosingCircle(contour_principal)

    masque_disque = np.zeros_like(gray)
    cv2.circle(masque_disque, (int(cx), int(cy)), int(rayon * 0.95), 255, thickness=cv2.FILLED)

    # Isolation de la silhouette totale (aiguille + goutte)
    gray_inv = cv2.bitwise_not(gray)
    zone_utile = cv2.bitwise_and(gray_inv, gray_inv, mask=masque_disque)
    _, thresh_obj = cv2.threshold(zone_utile, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_obj = cv2.erode(thresh_obj, None, iterations=1)
    thresh_obj = cv2.dilate(thresh_obj, None, iterations=1)

    # On garde tous les contours significatifs : un reflet spéculaire peut couper
    # l'aiguille en deux morceaux distincts à l'image.
    contours_obj, _ = cv2.findContours(thresh_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_obj:
        return None
    contours_valides = [c for c in contours_obj if cv2.contourArea(c) > 50]
    if not contours_valides:
        return None

    masque_propre = np.zeros_like(thresh_obj)
    cv2.drawContours(masque_propre, contours_valides, -1, 255, thickness=cv2.FILLED)

    # Profil de largeur : distance bord gauche/bord droit par ligne (insensible aux
    # trous ou reflets internes, contrairement à un simple comptage de pixels).
    h_img = masque_propre.shape[0]
    largeurs_par_ligne = np.zeros(h_img, dtype=int)
    for y in range(h_img):
        indices = np.where(masque_propre[y] > 0)[0]
        if len(indices) > 0:
            largeurs_par_ligne[y] = indices[-1] - indices[0] + 1

    lignes_actives = np.where(largeurs_par_ligne > 0)[0]
    if len(lignes_actives) == 0:
        return None
    y_haut, y_bas = lignes_actives[0], lignes_actives[-1]

    # Équateur de la goutte : point le plus large, en remontant depuis le bas.
    y_equateur = y_bas
    largeur_max = 0
    for y in range(y_bas, y_haut, -1):
        if largeurs_par_ligne[y] > largeur_max:
            largeur_max = largeurs_par_ligne[y]
            y_equateur = y
        elif largeurs_par_ligne[y] < largeur_max * 0.75:
            break  # chute nette de largeur = on a dépassé le ventre de la goutte

    # Cassure : point le plus fin juste au-dessus de l'équateur.
    y_cassure = y_equateur
    largeur_min = largeur_max
    for y in range(y_equateur, y_haut, -1):
        largeur_actuelle = largeurs_par_ligne[y]
        if largeur_actuelle == 0:
            continue
        if largeur_actuelle < largeur_min:
            largeur_min = largeur_actuelle
            y_cassure = y
        elif largeur_actuelle > largeur_min + 2:
            break  # la largeur remonte franchement : on est sur l'aiguille

    diametre_goutte_px = largeur_max
    limite_basse_aiguille = max(y_haut, y_cassure - 5)  # marge de sécurité anti-congé
    if limite_basse_aiguille > y_haut:
        diametre_aiguille_px = np.median(largeurs_par_ligne[y_haut:limite_basse_aiguille])
    else:
        diametre_aiguille_px = largeurs_par_ligne[y_haut]

    if afficher:
        img_visu = image_rgb.copy()
        cv2.drawContours(img_visu, contours_valides, -1, (0, 255, 255), 2)

        cv2.line(img_visu, (0, y_equateur), (img_visu.shape[1], y_equateur), (255, 0, 0), 2)
        cv2.putText(img_visu, f"Goutte : {diametre_goutte_px} px", (20, y_equateur - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.line(img_visu, (0, y_cassure), (img_visu.shape[1], y_cassure), (0, 0, 255), 2)
        cv2.putText(img_visu, "Cassure", (20, y_cassure - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        y_mesure_aig = (y_haut + limite_basse_aiguille) // 2
        cv2.line(img_visu, (0, y_mesure_aig), (img_visu.shape[1], y_mesure_aig), (0, 255, 0), 2)
        cv2.putText(img_visu, f"Aiguille : {diametre_aiguille_px:.1f} px", (20, y_mesure_aig - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(img_visu, cv2.COLOR_BGR2RGB))
        plt.title("Analyse de profil et détection des tailles")
        plt.axis("off")
        plt.show()

    return y_cassure, y_equateur, diametre_goutte_px, diametre_aiguille_px
