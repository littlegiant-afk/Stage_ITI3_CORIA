"""
Reconstruction 3D de la goutte pendante à partir d'une photo unique.

Pipeline : extraction du profil 2D (largeur par ligne) sur la silhouette rétroéclairée,
conversion en mm via la calibration caméra, puis régularisation par ajustement de
l'équation de Young-Laplace (forme d'équilibre physique tension de surface + gravité),
et enfin génération d'un maillage PLY axisymétrique pour le rendu Mitsuba.
"""

import os
import struct
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from core.outil import obtenir_image

# Valeur de gris (0-255) en dessous de laquelle un pixel est considéré comme faisant partie
# de la silhouette (aiguille ou goutte) plutôt que du fond.
#
# Seuil fixe plutôt que cv2.THRESH_OTSU : le disque lumineux n'est pas uniformément éclairé
# (vignetting). Un seuil Otsu calculé sur la fenêtre d'analyse coupe alors en plein milieu de
# ce dégradé de fond plutôt qu'entre fond et objet. L'aiguille et la goutte sont quasi noires
# (0-5 en niveaux de gris) alors que le fond, même le plus sombre dans le disque, ne descend
# jamais sous ~60 dans nos mesures : la marge de ce seuil fixe est large.
#
# À réajuster si l'exposition change significativement entre deux séances de prise de vue.
SEUIL_SILHOUETTE_GRIS = 45

# Masse volumique de l'eau moins celle de l'air (kg/m3) à 20-25°C, utilisée pour déduire une
# tension de surface de l'ajustement Young-Laplace (voir ajuster_young_laplace).
DELTA_RHO_EAU_AIR = 998.0


def _regression_isotonique_croissante(y):
    """
    Ajuste la séquence `y` à la séquence non-décroissante la plus proche au sens des
    moindres carrés (Pool Adjacent Violators Algorithm). Implémentation locale pour ne pas
    dépendre de scipy.optimize.isotonic_regression (scipy >= 1.12 uniquement) ni de sklearn.
    """
    y = np.asarray(y, dtype=float)
    blocs_valeur, blocs_poids, blocs_taille = [], [], []
    for v in y:
        blocs_valeur.append(v)
        blocs_poids.append(1.0)
        blocs_taille.append(1)
        while len(blocs_valeur) > 1 and blocs_valeur[-2] > blocs_valeur[-1]:
            v2, p2, t2 = blocs_valeur.pop(), blocs_poids.pop(), blocs_taille.pop()
            v1, p1, t1 = blocs_valeur.pop(), blocs_poids.pop(), blocs_taille.pop()
            blocs_valeur.append((v1 * p1 + v2 * p2) / (p1 + p2))
            blocs_poids.append(p1 + p2)
            blocs_taille.append(t1 + t2)

    resultat = np.empty(len(y))
    pos = 0
    for v, t in zip(blocs_valeur, blocs_taille):
        resultat[pos:pos + t] = v
        pos += t
    return resultat


def detecter_position_aiguille(image_rgb, seuil_gris=SEUIL_SILHOUETTE_GRIS, rayon_disque_facteur=0.92):
    """
    Mesure la position x réelle de l'aiguille directement dans l'image (composantes
    connexes, sans fenêtre de recherche restrictive), plutôt que de faire confiance à la
    projection de aiguille_3D via la calibration.

    Sur une photo réelle, la position triangulée peut diverger de plus de 150px de la
    position observée (aiguille repositionnée entre calibration et prise de vue). Combiné à
    la fenêtre de recherche de extraire_profil_goutte_2d_robuste, un tel écart tronque la
    silhouette d'un côté : le rayon mesuré est sous-estimé (goutte "trop petite") et le
    centre dérive ligne par ligne (symptôme qui peut faire penser à tort à un effet de
    caustique).

    Utilise le tiers supérieur de la boîte englobante de l'objet aiguille+goutte détecté
    (zone la plus sûrement "aiguille pure", sans renflement de la goutte).

    Retourne (cx_mesure, bbox), ou None si aucun objet n'est détecté.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if len(image_rgb.shape) == 3 else image_rgb

    _, thresh_lum = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours_lum, _ = cv2.findContours(thresh_lum, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_lum:
        return None
    c_lum = max(contours_lum, key=cv2.contourArea)
    (cx_lum, cy_lum), rayon_lum = cv2.minEnclosingCircle(c_lum)
    masque_disque = np.zeros_like(gray)
    cv2.circle(masque_disque, (int(cx_lum), int(cy_lum)), int(rayon_lum * rayon_disque_facteur),
               255, thickness=cv2.FILLED)

    gray_inv = cv2.bitwise_not(gray)
    zone = cv2.bitwise_and(gray_inv, gray_inv, mask=masque_disque)
    _, thresh_obj = cv2.threshold(zone, 255 - seuil_gris, 255, cv2.THRESH_BINARY)
    thresh_obj = cv2.morphologyEx(thresh_obj, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh_obj, connectivity=8)
    if n_labels <= 1:
        return None
    i_max = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, wc, hc, _ = stats[i_max]

    y_fin_tiers = y + hc // 3
    centres = []
    for yy in range(y, y_fin_tiers):
        indices = np.where(labels[yy] == i_max)[0]
        if len(indices) > 0:
            centres.append((indices[0] + indices[-1]) / 2.0)
    if not centres:
        return None
    return float(np.median(centres)), (int(x), int(y), int(wc), int(hc))


def corriger_position_aiguille_3D(image_rgb, P_A, aiguille_3D_mm):
    """
    Calcule une correction (dx, dy, dz) en mm, le long de l'axe X monde, à appliquer à
    aiguille_3D pour que sa projection colle à la position réellement observée dans CETTE
    image (voir detecter_position_aiguille). Sur les photos de test, la position triangulée
    divergeait de 90 à 150px (~1-1.6mm) de la position réelle, assez pour dégrader nettement
    l'alignement du rendu forward même quand la forme de la goutte est correcte.

    Limite assumée : ne corrige que le décalage latéral (X). Une seule vue ne permet pas de
    distinguer un décalage en profondeur (Z) d'un décalage latéral combiné à un changement
    d'angle ; cette correction reste une approximation au premier ordre mais capture
    l'essentiel de l'écart observé en pratique.

    Retourne (dx_mm, 0.0, 0.0), ou (0.0, 0.0, 0.0) si la détection directe échoue.
    """
    p4d = np.append(aiguille_3D_mm, 1.0)
    p2d = P_A @ p4d
    cx_projete = p2d[0] / p2d[2]

    p4d_1mm = np.append(aiguille_3D_mm + np.array([1.0, 0.0, 0.0]), 1.0)
    p2d_1mm = P_A @ p4d_1mm
    delta_px_par_mm_x = (p2d_1mm[0] / p2d_1mm[2]) - cx_projete  # signe conservé

    detection = detecter_position_aiguille(image_rgb)
    if detection is None or abs(delta_px_par_mm_x) < 1e-9:
        return (0.0, 0.0, 0.0)
    cx_mesure, _ = detection
    dx_mm = (cx_mesure - cx_projete) / delta_px_par_mm_x
    return (float(dx_mm), 0.0, 0.0)


def extraire_profil_goutte_2d_robuste(image_rgb, cx_pixel_aiguille, fenetre=200):
    """
    Extrait le profil radial (largeur par ligne) de la silhouette aiguille+goutte, isolée
    par intersection entre le masque du disque lumineux et une fenêtre verticale centrée
    sur l'aiguille.

    Retourne (profil_cx_px, profil_y_px, profil_r_px, y_cassure, rayon_aiguille_estime_px),
    ou None si la silhouette n'a pas pu être isolée. profil_* couvre uniquement la portion
    de la cassure (jonction aiguille/goutte) jusqu'à la pointe.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if len(image_rgb.shape) == 3 else image_rgb
    h, w = gray.shape

    # Masque du disque lumineux, pour ne pas attraper le noir de la pièce.
    _, thresh_lum = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours_lum, _ = cv2.findContours(thresh_lum, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_lum:
        return None
    contour_principal_lum = max(contours_lum, key=cv2.contourArea)
    ((cx_lum, cy_lum), rayon_lum) = cv2.minEnclosingCircle(contour_principal_lum)

    masque_disque = np.zeros_like(gray)
    cv2.circle(masque_disque, (int(cx_lum), int(cy_lum)), int(rayon_lum * 0.92), 255, thickness=cv2.FILLED)

    # Fenêtre verticale, pour ignorer le halo extérieur.
    x_min = int(max(0, cx_pixel_aiguille - fenetre))
    x_max = int(min(w, cx_pixel_aiguille + fenetre))
    masque_fenetre = np.zeros_like(gray)
    masque_fenetre[:, x_min:x_max] = 255

    masque_final = cv2.bitwise_and(masque_disque, masque_fenetre)

    # Seuil fixe (voir SEUIL_SILHOUETTE_GRIS) : gray_inv = 255 - gray, donc
    # "gray < SEUIL_SILHOUETTE_GRIS" équivaut à "gray_inv > 255 - SEUIL_SILHOUETTE_GRIS".
    gray_inv = cv2.bitwise_not(gray)
    zone_utile = cv2.bitwise_and(gray_inv, gray_inv, mask=masque_final)
    _, thresh_obj = cv2.threshold(zone_utile, 255 - SEUIL_SILHOUETTE_GRIS, 255, cv2.THRESH_BINARY)
    thresh_obj = cv2.morphologyEx(thresh_obj, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(thresh_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour_principal = max(contours, key=cv2.contourArea)
    masque_propre = np.zeros_like(thresh_obj)
    cv2.drawContours(masque_propre, [contour_principal], -1, 255, thickness=cv2.FILLED)

    # Garde-fou : un contour touchant le bord de la fenêtre de recherche est probablement
    # tronqué (voir detecter_position_aiguille), et le rayon mesuré silencieusement sous-estimé.
    x_box, _, w_box, _ = cv2.boundingRect(contour_principal)
    if x_box <= x_min + 2 or (x_box + w_box) >= x_max - 2:
        print(f"Le contour touche le bord de la fenêtre de recherche "
              f"(±{fenetre}px autour de x={cx_pixel_aiguille:.0f}) : le rayon mesuré est "
              f"probablement sous-estimé. Augmenter 'fenetre' ou vérifier cx_pixel_aiguille.")

    # Largeur et centre par ligne.
    largeurs = np.zeros(h, dtype=int)
    centres_x = np.zeros(h, dtype=float)
    for y in range(h):
        indices = np.where(masque_propre[y] > 0)[0]
        if len(indices) > 0:
            largeurs[y] = indices[-1] - indices[0] + 1
            centres_x[y] = (indices[-1] + indices[0]) / 2.0

    lignes_actives = np.where(largeurs > 0)[0]
    if len(lignes_actives) == 0:
        return None
    y_haut, y_bas = lignes_actives[0], lignes_actives[-1]

    largeurs_smooth = gaussian_filter1d(largeurs.astype(float), sigma=2.0)

    # Équateur : point le plus large, en remontant depuis le bas.
    y_equateur = y_bas
    for y in range(y_bas, y_haut, -1):
        if largeurs_smooth[y] >= largeurs_smooth[y_equateur]:
            y_equateur = y

    # Cassure (jonction aiguille/goutte) : on mesure le diamètre réel de l'aiguille en haut
    # de la fenêtre (zone forcément au-dessus de la goutte), puis on remonte depuis
    # l'équateur jusqu'à retrouver, sur au moins 5 lignes consécutives (pas une seule ligne
    # isolée sensible aux reflets), une largeur proche de ce diamètre d'aiguille.
    zone_haute = largeurs[y_haut: y_haut + max(20, (y_equateur - y_haut) // 2)]
    zone_haute = zone_haute[zone_haute > 0]
    largeur_aiguille_estimee = np.median(zone_haute) if len(zone_haute) >= 20 else largeurs_smooth[y_haut]
    marge = max(3.0, largeur_aiguille_estimee * 0.15)

    y_cassure = None
    lignes_stables_consecutives = 0
    candidat_y = None
    for y in range(y_equateur, y_haut, -1):
        if largeurs_smooth[y] <= largeur_aiguille_estimee + marge:
            if lignes_stables_consecutives == 0:
                candidat_y = y
            lignes_stables_consecutives += 1
            if lignes_stables_consecutives >= 5:
                y_cassure = candidat_y
                break
        else:
            lignes_stables_consecutives = 0
    if y_cassure is None:
        y_cassure = y_haut

    profil_y_px = np.arange(y_cassure, y_bas + 1)
    profil_cx_px = centres_x[y_cassure:y_bas + 1]
    profil_r_px = largeurs[y_cassure:y_bas + 1] / 2.0

    # Contrainte physique cassure -> équateur : le rayon d'une goutte pendante ne peut pas
    # rétrécir puis regrossir avant son point le plus large (l'artefact observé vient d'un
    # léger biais de réfraction en contre-jour d'un objet transparent). On force donc la
    # monotonie croissante sur ce seul segment.
    idx_equateur_local = y_equateur - y_cassure
    if idx_equateur_local > 1:
        profil_r_px[:idx_equateur_local + 1] = _regression_isotonique_croissante(
            profil_r_px[:idx_equateur_local + 1]
        )

    rayon_aiguille_estime_px = largeur_aiguille_estimee / 2.0
    return profil_cx_px, profil_y_px, profil_r_px, y_cassure, rayon_aiguille_estime_px


def _lisser(profil_r_px, profil_y_px, y_cassure, facteur_mm_par_pixel):
    """
    Conversion px -> mm et lissage sub-pixel du profil (sans fermeture en dôme : c'est
    l'ajustement Young-Laplace qui ferme la pointe proprement, voir ajuster_young_laplace).
    """
    n = len(profil_r_px)
    if n > 7:
        window = min(31, n if n % 2 != 0 else n - 1)
        profil_r_px_smooth = savgol_filter(profil_r_px, window_length=window, polyorder=3)
    else:
        profil_r_px_smooth = profil_r_px
    profil_r_px_smooth = np.clip(profil_r_px_smooth, 0.05, None)

    rayons_mm = [float(r * facteur_mm_par_pixel) for r in profil_r_px_smooth]
    hauteurs_mm = [float(-(y - y_cassure) * facteur_mm_par_pixel) for y in profil_y_px]
    return hauteurs_mm, rayons_mm


def calculer_profil_3D_goutte(img_A, P_A, aiguille_3D_mm, afficher_debug=True):
    """
    Reconstruit le profil 3D de la goutte à partir d'une photo (vue A) et de la calibration.

    La position de l'aiguille utilisée pour centrer l'analyse est mesurée directement dans
    l'image (voir detecter_position_aiguille) plutôt que projetée depuis aiguille_3D, dont
    la position peut avoir dérivé depuis la calibration. Le facteur d'échelle (px/mm), lui,
    reste calculé par projection : c'est une mesure différentielle, valable même si la
    position absolue de aiguille_3D a un peu dérivé.

    Retourne le résultat de ajuster_young_laplace (voir cette fonction), ou None si
    l'extraction du profil échoue.
    """
    p4d = np.append(aiguille_3D_mm, 1.0)
    p2d = P_A @ p4d
    cx_pixel_A_projete = p2d[0] / p2d[2]

    p4d_1mm = np.append(aiguille_3D_mm + np.array([1.0, 0.0, 0.0]), 1.0)
    p2d_1mm = P_A @ p4d_1mm
    facteur_mm_par_pixel = 1.0 / abs((p2d_1mm[0] / p2d_1mm[2]) - cx_pixel_A_projete)

    detection = detecter_position_aiguille(img_A)
    if detection is not None:
        cx_pixel_A, _ = detection
        ecart = abs(cx_pixel_A - cx_pixel_A_projete)
        if ecart > 30:
            print(f"Position aiguille : \nprojection calibration x={cx_pixel_A_projete:.0f} "
                  f"vs mesure directe x={cx_pixel_A:.0f} (écart {ecart:.0f}px = "
                  f"{ecart * facteur_mm_par_pixel:.2f}mm). \nUtilisation de la mesure directe "
                  f"- vérifier si aiguille_3D est encore à jour.")
    else:
        cx_pixel_A = cx_pixel_A_projete
        print("Détection directe de l'aiguille échouée, repli sur la projection de calibration.")

    res = extraire_profil_goutte_2d_robuste(img_A, cx_pixel_A)
    if res is None:
        return None
    profil_cx_px, profil_y_px, profil_r_px, y_cassure, rayon_aiguille_estime_px = res

    if afficher_debug:
        afficher_superposition_rayons(img_A, profil_cx_px, profil_y_px, profil_r_px, y_cassure)

    hauteurs_mm, rayons_mm = _lisser(profil_r_px, profil_y_px, y_cassure, facteur_mm_par_pixel)
    rayon_aiguille_mm = rayon_aiguille_estime_px * facteur_mm_par_pixel
    return ajuster_young_laplace(hauteurs_mm, rayons_mm, rayon_aiguille_mm)


def _calculer_statistiques(rayons_3d_mm, hauteurs_3d_mm):
    """Calcule diamètre max, hauteur totale et volume (méthode des troncs de cône
    successifs) d'un profil de révolution (hauteurs_3d_mm[-1] = pointe)."""
    diametre_max_mm = max(rayons_3d_mm) * 2.0
    hauteur_totale_mm = abs(hauteurs_3d_mm[-1])
    volume_mm3 = 0.0
    for i in range(len(hauteurs_3d_mm) - 1):
        h = abs(hauteurs_3d_mm[i + 1] - hauteurs_3d_mm[i])
        r1, r2 = rayons_3d_mm[i], rayons_3d_mm[i + 1]
        volume_mm3 += (np.pi / 3.0) * h * (r1 ** 2 + r2 ** 2 + r1 * r2)
    return hauteurs_3d_mm, rayons_3d_mm, diametre_max_mm, hauteur_totale_mm, volume_mm3


# --------------------------------------------------------------------------------------------
# Ajustement physique par l'équation de Young-Laplace
# --------------------------------------------------------------------------------------------
# Le comptage de pixels ligne par ligne fait confiance à la silhouette telle qu'observée, y
# compris ses artefacts (réfraction en contre-jour d'un objet transparent, qui biaise
# légèrement mais systématiquement la largeur apparente près du col). Vérifié sur une vraie
# photo : le nombre de Bond calculé à partir du rayon équatorial mesuré (~0.065, << 1)
# prédisait une forme bien plus proche d'une sphère que ce que le comptage de pixels donnait
# (ratio hauteur/diamètre 2.62) - signe d'un biais systématique.
#
# L'équation de Young-Laplace décrit la forme d'équilibre exacte d'une interface liquide/air
# axisymétrique sous tension de surface + gravité, avec seulement deux paramètres :
#   b  : rayon de courbure à l'apex (mm)
#   Bo : nombre de Bond = delta_rho * g * b^2 / gamma (adimensionné)
# Les ajuster par moindres carrés régularise la forme mesurée (moins de sur-confiance en un
# pixel isolé) tout en restant fidèle à la mesure dans son ensemble. La tension de surface
# déduite, comparée à la valeur connue de l'eau (~72 mN/m), sert de test de cohérence.
#
# Limite connue : très près du col, la vraie forme est contrainte par l'ancrage sur
# l'aiguille (ligne de contact), pas uniquement par Young-Laplace en milieu libre. On tronque
# donc la courbe théorique au rayon réel mesuré de l'aiguille plutôt que de la prolonger
# jusqu'à un rayon nul à cet endroit.

def _equations_young_laplace(s, y, Bo):
    """Système différentiel de Young-Laplace adimensionné (unités = rayon de courbure à
    l'apex b), intégré le long de l'abscisse curviligne s."""
    X, Z, phi = y
    X_securise = max(X, 1e-9)
    return [np.cos(phi), np.sin(phi), 2.0 - Bo * Z - np.sin(phi) / X_securise]


def _integrer_young_laplace(Bo, s_max=8.0, n_points=6000):
    """
    Intègre la forme adimensionnée depuis l'apex (X=Z=phi=0) vers le haut de la goutte. On
    démarre à s0 (proche de 0, non nul) avec le développement limité standard au voisinage
    de l'apex (X~s, Z~s²/2, phi~s) pour éviter la singularité sin(phi)/X en s=0.

    Retourne (X, Z), les coordonnées adimensionnées (unités de b) le long de la courbe.
    """
    s0 = 1e-3
    y0 = [s0, s0 ** 2 / 2.0, s0]
    sol = solve_ivp(_equations_young_laplace, [s0, s_max], y0, args=(Bo,),
                     t_eval=np.linspace(s0, s_max, n_points), method='RK45', rtol=1e-9, atol=1e-11)
    return sol.y[0], sol.y[1]


def _distance_au_profil_theorique(params, z_mesure, r_mesure):
    """
    Distance (point le plus proche sur la courbe théorique) entre chaque point mesuré et la
    courbe Young-Laplace pour des paramètres (b, Bo) donnés. Une distance point-courbe plutôt
    qu'une simple interpolation r(z) est nécessaire car la courbe théorique peut légitimement
    surplomber (ne plus être une fonction univoque de z) pour certaines valeurs de Bo -
    physiquement normal près du détachement d'une goutte.
    """
    b, Bo = params
    if b <= 0.02 or b > 5 or Bo < 0 or Bo > 4:
        return np.full(len(z_mesure), 10.0)
    X, Z = _integrer_young_laplace(Bo, n_points=3000)
    X_mm, Z_mm = X * b, Z * b
    residus = np.empty(len(z_mesure))
    for i, (zi, ri) in enumerate(zip(z_mesure, r_mesure)):
        residus[i] = np.sqrt(((X_mm - ri) ** 2 + (Z_mm - zi) ** 2).min())
    return residus


def ajuster_young_laplace(hauteurs_mm, rayons_mm, rayon_aiguille_mm,
                           delta_rho=DELTA_RHO_EAU_AIR, nb_points=300):
    """
    Remplace le profil mesuré pixel par pixel par la forme théorique de Young-Laplace la
    plus proche au sens des moindres carrés. Méthode utilisée par défaut par
    calculer_profil_3D_goutte.

    hauteurs_mm, rayons_mm : profil mesuré, hauteurs_mm[0]=0 à la cassure, décroissant vers
    la pointe (convention utilisée dans tout le fichier).
    rayon_aiguille_mm : rayon réel de l'aiguille (mm), utilisé pour savoir où arrêter la
    courbe théorique (point où la goutte s'accroche à l'aiguille) - la courbe Young-Laplace
    se refermant déjà naturellement à l'apex, aucune fermeture artificielle n'est nécessaire.

    Retourne (hauteurs_mm, rayons_mm, diametre_max_mm, hauteur_totale_mm, volume_mm3,
    parametres_physiques). parametres_physiques est un dict avec le rayon de courbure à
    l'apex, le nombre de Bond, la tension de surface déduite (à comparer à ~72 mN/m pour de
    l'eau : un écart important signale un ajustement mal résolu) et le résidu RMS en mm.
    """
    hauteurs_mm = np.asarray(hauteurs_mm, dtype=float)
    rayons_mm = np.asarray(rayons_mm, dtype=float)

    # Young-Laplace s'intègre depuis l'apex : on repasse en z croissant depuis la pointe
    # (z=0 à la pointe, z=hauteur_totale à la cassure).
    z_mesure = hauteurs_mm - hauteurs_mm.min()
    ordre = np.argsort(z_mesure)
    z_mesure, r_mesure = z_mesure[ordre], rayons_mm[ordre]

    # Plusieurs Bo initiaux : avec une seule initialisation, l'optimiseur peut converger
    # vers un minimum local dégénéré (Bo quasi nul = sphère parfaite, tension de surface
    # alors non physique) plutôt que le véritable optimum global.
    b_init = rayons_mm.max() / 1.3
    meilleur_resultat, meilleur_cout = None, np.inf
    for Bo_init in (0.05, 0.3, 1.0):
        resultat_essai = least_squares(
            _distance_au_profil_theorique, x0=[b_init, Bo_init], args=(z_mesure, r_mesure),
            bounds=([0.02, 0.0], [5.0, 4.0]), xtol=1e-10, ftol=1e-10, diff_step=1e-4
        )
        cout = float(np.sum(resultat_essai.fun ** 2))
        if cout < meilleur_cout:
            meilleur_cout, meilleur_resultat = cout, resultat_essai
    resultat = meilleur_resultat
    b_fit, Bo_fit = resultat.x

    X, Z = _integrer_young_laplace(Bo_fit, n_points=6000)
    X_mm, Z_mm = X * b_fit, Z * b_fit

    # Équateur = PREMIER maximum local depuis l'apex, pas le maximum global : pour être sûr
    # d'atteindre le rayon de l'aiguille, on intègre assez loin (s_max=8) pour que la courbe
    # devienne oscillante (plusieurs bulbes reliés par des cols fins - un chapelet de
    # gouttes, mathématiquement valide mais correspondant à plusieurs gouttes, pas une
    # seule). np.argmax() attrapait parfois un 2e bulbe, donnant un maillage en double
    # sphère.
    i_equateur = None
    for i in range(1, len(X_mm) - 1):
        if X_mm[i] >= X_mm[i - 1] and X_mm[i] > X_mm[i + 1]:
            i_equateur = i
            break
    if i_equateur is None:
        i_equateur = int(np.argmax(X_mm))

    # Troncature au rayon réel de l'aiguille, après l'équateur.
    idx_coupe = None
    for i in range(i_equateur, len(X_mm)):
        if X_mm[i] <= rayon_aiguille_mm:
            idx_coupe = i
            break
    if idx_coupe is None:
        # Rayon aiguille jamais réatteint sur la portion intégrée : on coupe à la hauteur
        # totale mesurée plutôt que d'échouer.
        idx_coupe = int(np.argmin(np.abs(Z_mm - z_mesure.max())))

    X_final, Z_final = X_mm[:idx_coupe + 1], Z_mm[:idx_coupe + 1]

    # Rééchantillonnage régulier, puis retour à la convention native du fichier
    # ("0 à la cassure, décroissant vers la pointe").
    z_regulier = np.linspace(0.0, Z_final[-1], nb_points)
    r_regulier = np.interp(z_regulier, Z_final, X_final)
    hauteurs_finales_mm = (z_regulier - z_regulier[-1])[::-1].tolist()
    rayons_finaux_mm = r_regulier[::-1].tolist()

    gamma_fit = delta_rho * 9.81 * (b_fit / 1000.0) ** 2 / Bo_fit if Bo_fit > 1e-6 else float('nan')
    parametres_physiques = {
        "rayon_courbure_apex_mm": float(b_fit),
        "nombre_de_bond": float(Bo_fit),
        "tension_surface_estimee_N_m": float(gamma_fit),
        "residu_rms_mm": float(np.sqrt(np.mean(resultat.fun ** 2))),
    }

    stats = _calculer_statistiques(rayons_finaux_mm, hauteurs_finales_mm)
    return stats + (parametres_physiques,)


def generer_mesh_goutte_ply(hauteurs_y, rayons_r, chemin_sortie="goutte.ply", nb_segments=64):
    """
    Génère un maillage de révolution (PLY binaire) à partir d'un profil hauteur/rayon.

    La hauteur est mappée sur l'axe Y (vertical dans Mitsuba) ; le cercle de chaque anneau
    se dessine dans le plan X-Z. Deux sommets supplémentaires (pôles nord/sud) ferment le
    maillage aux extrémités.
    """
    nb_anneaux = len(hauteurs_y)
    vertices = [(0.0, hauteurs_y[0], 0.0)]  # pôle nord
    for i in range(nb_anneaux):
        y, r = hauteurs_y[i], rayons_r[i]
        for j in range(nb_segments):
            theta = j * (2.0 * np.pi / nb_segments)
            vertices.append((r * np.cos(theta), y, r * np.sin(theta)))
    vertices.append((0.0, hauteurs_y[-1], 0.0))  # pôle sud

    index_pole_nord = 0
    index_pole_sud = len(vertices) - 1
    faces = []

    for j in range(nb_segments):
        v1 = 1 + j
        v2 = 1 + (j + 1) % nb_segments
        faces.append((index_pole_nord, v1, v2))

    for i in range(nb_anneaux - 1):
        for j in range(nb_segments):
            v_haut_gauche = 1 + i * nb_segments + j
            v_haut_droit = 1 + i * nb_segments + (j + 1) % nb_segments
            v_bas_gauche = 1 + (i + 1) * nb_segments + j
            v_bas_droit = 1 + (i + 1) * nb_segments + (j + 1) % nb_segments
            faces.append((v_haut_gauche, v_bas_gauche, v_haut_droit))
            faces.append((v_haut_droit, v_bas_gauche, v_bas_droit))

    for j in range(nb_segments):
        v1 = 1 + (nb_anneaux - 1) * nb_segments + j
        v2 = 1 + (nb_anneaux - 1) * nb_segments + (j + 1) % nb_segments
        faces.append((index_pole_sud, v2, v1))

    os.makedirs(os.path.dirname(chemin_sortie) or '.', exist_ok=True)
    with open(chemin_sortie, 'wb') as f:
        f.write(b"ply\n")
        f.write(b"format binary_little_endian 1.0\n")
        f.write(f"element vertex {len(vertices)}\n".encode('ascii'))
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(faces)}\n".encode('ascii'))
        f.write(b"property list uchar int vertex_index\n")
        f.write(b"end_header\n")

        for v in vertices:
            f.write(struct.pack('<fff', float(v[0]), float(v[1]), float(v[2])))
        for face in faces:
            f.write(struct.pack('<Biii', 3, int(face[0]), int(face[1]), int(face[2])))


def afficher_superposition_rayons(image_rgb, profil_cx_px, profil_y_px, profil_r_px, y_cassure=None):
    """
    Superpose visuellement les rayons mesurés (lignes horizontales) sur l'image, pour
    contrôler la qualité de l'extraction. Bloque l'exécution jusqu'à la fermeture de la
    fenêtre (utile en session interactive ; désactiver via afficher_debug=False en batch).
    """
    img_visu = image_rgb.copy()
    if len(img_visu.shape) == 2:
        img_visu = cv2.cvtColor(img_visu, cv2.COLOR_GRAY2RGB)

    for cx, y, r in zip(profil_cx_px, profil_y_px, profil_r_px):
        cv2.line(img_visu, (int(cx - r), int(y)), (int(cx + r), int(y)), (0, 255, 0), 1)
        cv2.circle(img_visu, (int(cx), int(y)), 1, (255, 0, 0), -1)

    if y_cassure is not None:
        w = img_visu.shape[1]
        cv2.line(img_visu, (0, int(y_cassure)), (w, int(y_cassure)), (255, 0, 0), 2)
        cv2.putText(img_visu, "Cassure (col)", (20, int(y_cassure) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    plt.figure(figsize=(10, 8))
    plt.imshow(img_visu)
    plt.title("Superposition des rayons extraits (fermer la fenêtre pour continuer)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

def pipeline_goutte(source, destination, chemin_json):
    """
    Lance le pipeline de génération du maillage de la goutte.
    """

    print("\n--- GÉNÉRATION DU MAILLAGE DE LA GOUTTE ---")
    with open(chemin_json, "r", encoding="utf-8") as f:
        calib = json.load(f)

    if "aiguille_3D" not in calib:
        print("L'aiguille doit être triangulée avant la goutte, pour servir d'ancrage.")
        return None
    img_A = obtenir_image(os.path.join(source, f"DB0A{input("Numéro de l'image : ").strip()}.CR2"))
    P_A = np.array(calib["A"]["matrice_projection_P"], dtype=np.float32)

    aiguille_3D = np.array(calib["aiguille_3D"])
    res_goutte = calculer_profil_3D_goutte(img_A, P_A, aiguille_3D)

    if res_goutte is not None:
        hauteurs, rayons, diam_g, haut_g, vol_g, params = res_goutte
        generer_mesh_goutte_ply(hauteurs, rayons, chemin_sortie=destination, nb_segments=64)

        # with open(chemin_json, "r", encoding="utf-8") as f:
        #     calib = json.load(f)
        calib["diametre_goutte_mm"] = float(diam_g)
        calib["hauteur_goutte_mm"] = float(haut_g)
        calib["tension_surface_estimee_N_m"] = float(params["tension_surface_estimee_N_m"])
        with open(chemin_json, "w", encoding="utf-8") as f:
            json.dump(calib, f, indent=4, ensure_ascii=False)

        print("\nGoutte générée :")
        print(f"   Diamètre max  : {diam_g:.2f} mm")
        print(f"   Hauteur       : {haut_g:.2f} mm")
        print(f"   Volume estimé : {vol_g:.4f} mm³")
        print(f"   Tension de surface déduite : {params['tension_surface_estimee_N_m'] * 1000:.1f} mN/m "
                f"(eau ≈ 72 mN/m)")
    else:
        print("Échec de la génération du maillage.")

# faire une ellipse au lieu de disque pour la goutte