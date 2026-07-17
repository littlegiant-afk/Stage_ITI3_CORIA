"""Triangulation 3D : localisation du disque lumineux et de la pointe d'aiguille par
stéréovision."""

import os
import json
import cv2
import numpy as np
from matplotlib import pyplot as plt
from core.outil import obtenir_image
from core.logger import Log

def _fit_cercle_algebrique(points):
    """
    Ajuste un cercle (cx, cy, r) aux points d'un contour par moindres carrés (méthode de
    Kåsa). Contrairement au centroïde, cette méthode reste fiable même si le disque est
    partiellement occulté (aiguille ou goutte devant), car elle s'appuie sur la courbure
    du bord visible et non sur l'aire pleine.
    """
    pts = points.reshape(-1, 2).astype(np.float64)
    x, y = pts[:, 0], pts[:, 1]

    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x ** 2 + y ** 2

    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r = np.sqrt(c + cx ** 2 + cy ** 2)
    return cx, cy, r


def _detecter_disque(image_rgb, rejeter_bord=True, circularite_min=0.6):
    """
    Détecte le disque lumineux et retourne (cx, cy, r, contour_principal, circularite),
    ou None si rien d'exploitable n'est détecté. Factorise la logique commune à
    trouver_centre_lumineux (position 2D) et à l'affichage du disque pris en compte
    (voir afficher_disques_triangules), pour n'avoir qu'une seule implémentation du
    seuillage et de l'ajustement de cercle.
    """
    if image_rgb.dtype != np.uint8:
        image_rgb = (np.clip(image_rgb, 0, 1) * 255).astype(np.uint8)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if len(image_rgb.shape) == 3 else image_rgb
    h, w = gray.shape[:2]

    blurred = cv2.GaussianBlur(gray, (21, 21), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        print("Aucune zone lumineuse détectée.")
        return None

    contours = [c for c in contours if cv2.contourArea(c) > 50]
    if not contours:
        print("Aucun contour significatif détecté.")
        return None

    contour_principal = max(contours, key=cv2.contourArea)

    x_box, y_box, w_box, h_box = cv2.boundingRect(contour_principal)
    touche_bord = x_box <= 1 or y_box <= 1 or (x_box + w_box) >= w - 1 or (y_box + h_box) >= h - 1
    if touche_bord and rejeter_bord:
        print("Le contour touche le bord de l'image, rejeté.")
        return None

    cx, cy, r_f = _fit_cercle_algebrique(contour_principal)

    aire_cercle = np.pi * r_f ** 2
    circularite = cv2.contourArea(contour_principal) / aire_cercle if aire_cercle > 0 else 0
    if circularite < circularite_min:
        print(f"Circularité faible ({circularite:.2f}).")

    return cx, cy, r_f, contour_principal, circularite


def trouver_centre_lumineux(image_rgb, afficher=False, rejeter_bord=True, circularite_min=0.6):
    """
    Détecte la source lumineuse (disque) et retourne les coordonnées (cx, cy) de son
    centre, estimées par ajustement de cercle sur le contour plutôt que par centroïde,
    pour rester robuste à une occlusion partielle du disque par l'aiguille ou la goutte.
    """
    resultat = _detecter_disque(image_rgb, rejeter_bord, circularite_min)
    if resultat is None:
        return None
    cx, cy, r_f, contour_principal, circularite = resultat

    if afficher:
        img_visu = image_rgb.copy()
        cv2.circle(img_visu, (int(round(cx)), int(round(cy))), 15, (255, 0, 0), -1)
        cv2.circle(img_visu, (int(round(cx)), int(round(cy))), int(round(r_f)), (0, 0, 255), 3)
        cv2.drawContours(img_visu, [contour_principal], -1, (0, 255, 0), 3)
        plt.imshow(img_visu)
        plt.title(f"Centre trouvé : X={cx:.1f}, Y={cy:.1f} (r={r_f:.1f}, circ={circularite:.2f})")
        plt.axis("off")
        plt.show()

    return np.array([[cx], [cy]], dtype=np.float32)


def trouver_pointe_aiguille_fond_lumineux(image_rgb, afficher=False):
    """
    Trouve la pointe de l'aiguille en l'isolant exclusivement à l'intérieur du disque
    lumineux, pour éviter toute fusion avec le fond sombre de la pièce.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2GRAY)

    _, thresh_lum = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours_lum, _ = cv2.findContours(thresh_lum, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_lum:
        print("Disque lumineux introuvable.")
        return None

    contour_principal = max(contours_lum, key=cv2.contourArea)

    # Masque circulaire géométriquement parfait (bouche l'encoche que l'aiguille crée sur
    # le bord du disque détecté) ; rayon réduit à 95% pour éviter la pénombre du bord.
    ((cx, cy), rayon) = cv2.minEnclosingCircle(contour_principal)
    masque_disque = np.zeros_like(gray)
    cv2.circle(masque_disque, (int(cx), int(cy)), int(rayon * 0.95), 255, thickness=cv2.FILLED)

    # L'aiguille est noire : on inverse l'image et on applique le masque en emporte-pièce
    # pour ne garder que l'aiguille sur fond noir.
    gray_inv = cv2.bitwise_not(gray)
    zone_utile = cv2.bitwise_and(gray_inv, gray_inv, mask=masque_disque)

    _, thresh_aiguille = cv2.threshold(zone_utile, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_aiguille = cv2.erode(thresh_aiguille, None, iterations=1)
    thresh_aiguille = cv2.dilate(thresh_aiguille, None, iterations=1)

    contours_aig, _ = cv2.findContours(thresh_aiguille, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_aig:
        print("Aiguille introuvable dans le disque.")
        return None

    c_aig = max(contours_aig, key=cv2.contourArea)

    # Pointe = point le plus bas de l'aiguille (y croît vers le bas en repère image).
    pointe = tuple(c_aig[c_aig[:, :, 1].argmax()][0])

    if afficher:
        img_show = image_rgb.copy()
        cv2.circle(img_show, pointe, 5, (0, 0, 255), -1)
        cv2.drawContours(img_show, [c_aig], -1, (0, 255, 0), 2)
        plt.imshow(cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB))
        plt.title("Pointe de l'aiguille détectée")
        plt.show()

    return pointe


def extraire_cercle_lumineux_avec_rayon(image_rgb):
    """Détecte la source lumineuse et retourne son centre (x, y) ainsi que son rayon en
    pixels, ou (None, None) si rien n'est détecté."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2GRAY) if len(image_rgb.shape) == 3 else image_rgb
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = thresh.shape
    cv2.rectangle(thresh, (0, 0), (w - 1, h - 1), 0, thickness=5)  # coupe la liaison au bord

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    meilleur_contour = max(contours, key=cv2.contourArea)
    return cv2.minEnclosingCircle(meilleur_contour)


def calculer_diametre_triangulation(img_A, img_B, P_A, P_B):
    """Calcule le diamètre physique (mm) du disque lumineux en triangulant son centre et
    un point sur sa circonférence."""
    centre_A, rayon_A = extraire_cercle_lumineux_avec_rayon(img_A)
    centre_B, rayon_B = extraire_cercle_lumineux_avec_rayon(img_B)

    if centre_A is None or centre_B is None:
        print("Impossible de mesurer le disque sur l'une des vues.")
        return None

    bord_A = (centre_A[0] + rayon_A, centre_A[1])
    bord_B = (centre_B[0] + rayon_B, centre_B[1])

    centre_3D = trianguler_point(centre_A, centre_B, P_A, P_B)
    bord_3D = trianguler_point(bord_A, bord_B, P_A, P_B)

    rayon_3D_mm = np.linalg.norm(bord_3D - centre_3D)
    return 2.0 * rayon_3D_mm, (rayon_A, rayon_B)


def afficher_disques_triangules(img_A, img_B, disque_A, disque_B):
    """
    Affiche, pour chaque vue, la photo réelle avec le cercle détecté superposé — un aperçu
    pour vérifier visuellement que le cercle pris en compte pour la triangulation colle bien
    au disque sur la photo. Affichage à l'écran uniquement (plt.show), jamais enregistré sur
    le disque.

    disque_A, disque_B : tuples (cx, cy, r) tels que retournés par _detecter_disque.
    """
    def _avec_cercle(image_rgb, cx, cy, r):
        img_visu = image_rgb.copy()
        if img_visu.dtype != np.uint8:
            img_visu = (np.clip(img_visu, 0, 1) * 255).astype(np.uint8)
        epaisseur = max(2, int(round(min(image_rgb.shape[:2]) * 0.004)))
        cv2.circle(img_visu, (int(round(cx)), int(round(cy))), int(round(r)), (255, 255, 255), epaisseur)
        return img_visu

    cx_A, cy_A, r_A = disque_A
    cx_B, cy_B, r_B = disque_B

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(_avec_cercle(img_A, cx_A, cy_A, r_A))
    axes[0].set_title("Cercle détecté — Vue A")
    axes[0].axis("off")
    axes[1].imshow(_avec_cercle(img_B, cx_B, cy_B, r_B))
    axes[1].set_title("Cercle détecté — Vue B")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()


def afficher_aiguilles_triangulees(img_A, img_B, pt_A, pt_B, diametre_mm=None):
    """
    Affiche, pour chaque vue, la photo réelle avec superposés le point de pointe RETENU
    pour la triangulation (croix + cercle) et la largeur d'aiguille mesurée, matérialisée
    par de petits traits : deux ticks verticaux aux bords gauche/droit de l'aiguille,
    reliés par un segment horizontal à la hauteur de mesure (celle utilisée par
    extraire_largeur_aiguille, offset_y au-dessus de la pointe).

    Pendant de afficher_disques_triangules pour l'aiguille : aperçu visuel uniquement
    (plt.show), jamais enregistré sur le disque.

    pt_A, pt_B : pointes 2D (x, y) telles que retournées par
    trouver_pointe_aiguille_fond_lumineux. diametre_mm : diamètre physique triangulé,
    affiché dans le titre s'il est fourni.
    """
    def _annoter(image_rgb, pointe):
        img_visu = image_rgb.copy()
        if img_visu.dtype != np.uint8:
            img_visu = (np.clip(img_visu, 0, 1) * 255).astype(np.uint8)

        ep = max(2, int(round(min(image_rgb.shape[:2]) * 0.003)))
        tick = max(8, int(round(min(image_rgb.shape[:2]) * 0.012)))  # demi-hauteur des ticks

        # --- Pointe retenue : croix + cercle ---
        px, py = int(round(pointe[0])), int(round(pointe[1]))
        cv2.drawMarker(img_visu, (px, py), (255, 0, 0), cv2.MARKER_CROSS,
                       markerSize=4 * tick, thickness=ep)
        cv2.circle(img_visu, (px, py), 2 * tick, (255, 0, 0), ep)

        # --- Largeur mesurée : re-mesure locale pour retrouver la ligne exacte utilisée
        # par la triangulation du diamètre (même fonction, mêmes paramètres). ---
        centre, rayon_px = extraire_largeur_aiguille(image_rgb)
        rayon_px_txt = None
        if centre is not None:
            cx_m, y_ref = int(round(centre[0])), int(round(centre[1]))
            xg, xd = int(round(centre[0] - rayon_px)), int(round(centre[0] + rayon_px))
            # petits traits verticaux aux deux bords
            cv2.line(img_visu, (xg, y_ref - tick), (xg, y_ref + tick), (0, 255, 0), ep)
            cv2.line(img_visu, (xd, y_ref - tick), (xd, y_ref + tick), (0, 255, 0), ep)
            # segment horizontal reliant les deux bords (la cote)
            cv2.line(img_visu, (xg, y_ref), (xd, y_ref), (0, 255, 0), ep)
            rayon_px_txt = 2.0 * rayon_px
            cv2.putText(img_visu, f"{rayon_px_txt:.0f} px", (xd + tick, y_ref + tick),
                        cv2.FONT_HERSHEY_SIMPLEX, tick / 12.0, (0, 255, 0), ep)

        return img_visu, rayon_px_txt

    visu_A, largeur_px_A = _annoter(img_A, pt_A)
    visu_B, largeur_px_B = _annoter(img_B, pt_B)

    suffixe = f"  |  diametre triangule : {diametre_mm:.3f} mm" if diametre_mm else ""

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(visu_A)
    axes[0].set_title(f"Aiguille — Vue A"
                      + (f" (largeur {largeur_px_A:.0f} px)" if largeur_px_A else ""))
    axes[0].axis("off")
    axes[1].imshow(visu_B)
    axes[1].set_title(f"Aiguille — Vue B"
                      + (f" (largeur {largeur_px_B:.0f} px)" if largeur_px_B else ""))
    axes[1].axis("off")
    fig.suptitle(f"Pointe retenue (croix rouge) et largeur mesurée (traits verts){suffixe}")
    plt.tight_layout()
    plt.show()


def trianguler_point(pt_A, pt_B, P_A, P_B):
    """
    Triangule un point 3D à partir de ses projections 2D sur deux caméras. Accepte
    indifféremment tuple, liste ou tableau numpy (1D ou 2D) pour les points 2D.
    """
    matrice_P_A = np.array(P_A, dtype=np.float64)
    matrice_P_B = np.array(P_B, dtype=np.float64)

    pt_2D_A = np.array(pt_A, dtype=np.float64).flatten().reshape(2, 1)
    pt_2D_B = np.array(pt_B, dtype=np.float64).flatten().reshape(2, 1)

    point_4D = cv2.triangulatePoints(matrice_P_A, matrice_P_B, pt_2D_A, pt_2D_B)
    point_3D = point_4D[:3] / point_4D[3]
    return point_3D.flatten()


def trianguler_pointe_aiguille(num_A, num_B, chemin_images, chemin_calib_json):
    """Calcule la position 3D de la pointe de l'aiguille par triangulation, à partir des
    numéros d'image des deux vues."""
    with open(chemin_calib_json, "r") as f:
        calib = json.load(f)
    P_A = np.array(calib["A"]["matrice_projection_P"])
    P_B = np.array(calib["B"]["matrice_projection_P"])

    img_A = obtenir_image(os.path.join(chemin_images, f"DB0A{num_A}.CR2"))
    img_B = obtenir_image(os.path.join(chemin_images, f"DB0A{num_B}.CR2"))

    pt_A = trouver_pointe_aiguille_fond_lumineux(img_A)
    pt_B = trouver_pointe_aiguille_fond_lumineux(img_B)

    if pt_A is None or pt_B is None:
        print("Détection de la pointe échouée sur l'une des vues.")
        return None

    point_3D = trianguler_point(pt_A, pt_B, P_A, P_B)
    print(f"[ → ] Pointe calculée : {point_3D}")
    return point_3D


def extraire_largeur_aiguille(image_rgb, offset_y=100):
    """
    Isole l'aiguille sur le fond lumineux, remonte de `offset_y` pixels par rapport à la
    pointe (pour éviter une éventuelle conicité près du bout) et mesure sa largeur
    horizontale en pixels à cette hauteur.

    Retourne ((centre_x, y_ref), rayon_px), ou (None, None) en cas d'échec.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2GRAY)

    _, thresh_lum = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours_lum, _ = cv2.findContours(thresh_lum, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_lum:
        return None, None
    contour_principal = max(contours_lum, key=cv2.contourArea)
    ((cx, cy), rayon) = cv2.minEnclosingCircle(contour_principal)

    masque_disque = np.zeros_like(gray)
    cv2.circle(masque_disque, (int(cx), int(cy)), int(rayon * 0.95), 255, thickness=cv2.FILLED)

    gray_inv = cv2.bitwise_not(gray)
    zone_utile = cv2.bitwise_and(gray_inv, gray_inv, mask=masque_disque)
    _, thresh_aiguille = cv2.threshold(zone_utile, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_aiguille = cv2.erode(thresh_aiguille, None, iterations=1)
    thresh_aiguille = cv2.dilate(thresh_aiguille, None, iterations=1)

    contours_aig, _ = cv2.findContours(thresh_aiguille, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_aig:
        return None, None
    c_aig = max(contours_aig, key=cv2.contourArea)

    y_tip = tuple(c_aig[c_aig[:, :, 1].argmax()][0])[1]
    y_ref = max(0, y_tip - offset_y)

    ligne = thresh_aiguille[y_ref, :]
    indices_blancs = np.where(ligne > 0)[0]
    if len(indices_blancs) == 0:
        print(f"Aiguille non mesurable à la ligne Y={y_ref}.")
        return None, None

    x_gauche, x_droite = indices_blancs[0], indices_blancs[-1]
    centre_x = (x_gauche + x_droite) / 2.0
    rayon_px = (x_droite - x_gauche) / 2.0

    return (centre_x, y_ref), rayon_px


def calculer_diametre_aiguille_triangulation(img_A, img_B, P_A, P_B):
    """Calcule le diamètre physique (mm) de l'aiguille en triangulant sa largeur mesurée
    au-dessus de la pointe, sur les deux vues."""
    centre_A, rayon_A = extraire_largeur_aiguille(img_A)
    centre_B, rayon_B = extraire_largeur_aiguille(img_B)

    if centre_A is None or centre_B is None:
        print("Impossible de mesurer l'aiguille sur l'une des vues.")
        return None

    bord_A = (centre_A[0] + rayon_A, centre_A[1])
    bord_B = (centre_B[0] + rayon_B, centre_B[1])

    centre_3D = trianguler_point(centre_A, centre_B, P_A, P_B)
    bord_3D = trianguler_point(bord_A, bord_B, P_A, P_B)

    rayon_3D_mm = np.linalg.norm(bord_3D - centre_3D)
    return 2.0 * rayon_3D_mm, (rayon_A, rayon_B)


def _afficher_resultat_3D(nom, point_3D, rayon_pixel=None, diametre_mm=None):
    """Affiche un résumé formaté d'un résultat de triangulation (position, rayon en
    pixels sur chaque vue, diamètre physique)."""
    x, y, z = point_3D[0], point_3D[1], point_3D[2]
    print(f"\n=========== RÉSULTAT 3D : {nom.upper()} ============")
    print(f"  X (décalage latéral) : {x:.2f} mm")
    print(f"  Y (hauteur)          : {y:.2f} mm")
    print(f"  Z (profondeur)       : {z:.2f} mm")
    if rayon_pixel is not None:
        print(f"  Rayon (pixels)       : {rayon_pixel[0]:.1f} px (vue A) / {rayon_pixel[1]:.1f} px (vue B)")
    if diametre_mm is not None:
        print(f"  Diamètre (mm)        : {diametre_mm:.3f} mm")
    print("============================================================")


def pipeline_triangulation(chemin_images, chemin_json):
    """
    Orchestre la triangulation : menu interactif permettant de localiser la source
    lumineuse (disque) ou la pointe de l'aiguille.
    """
    if not os.path.exists(chemin_json):
        Log.error(f"JSON de calibration absent : {chemin_json}")
        return

    with open(chemin_json, "r", encoding="utf-8") as f:
        calib = json.load(f)

    P_A = np.array(calib["A"]["matrice_projection_P"], dtype=np.float32)
    P_B = np.array(calib["B"]["matrice_projection_P"], dtype=np.float32)

    choix = Log.ask(
        "Que voulez-vous trianguler ?\n"
        "   1: SOURCE LUMINEUSE\n"
        "   2: POINTE DE L'AIGUILLE\n"
        "Choix (1/2) :"
    ).strip()

    trianguler_lumiere = (choix == '1')
    trianguler_aiguille = (choix == '2')

    if not trianguler_lumiere and not trianguler_aiguille:
        Log.warning("Aucune cible sélectionnée, arrêt.")
        return

    num_A = Log.ask("Numéro de l'image pour la vue A :").strip()
    num_B = Log.ask("Numéro de l'image pour la vue B :").strip()

    img_A = obtenir_image(os.path.join(chemin_images, f"DB0A{num_A}.CR2"))
    img_B = obtenir_image(os.path.join(chemin_images, f"DB0A{num_B}.CR2"))

    diametre_estime = None
    diametre_aig_estime = None
    resultats = {}

    if trianguler_lumiere:
        Log.info("Recherche du centre lumineux (vue A)...")
        pt_A = trouver_centre_lumineux(img_A, afficher=False)
        Log.info("Recherche du centre lumineux (vue B)...")
        pt_B = trouver_centre_lumineux(img_B, afficher=False)

        if pt_A is None or pt_B is None:
            Log.error("Détection de la lumière échouée sur l'une des vues.")
        else:
            point_3D = trianguler_point(pt_A, pt_B, P_A, P_B)
            resultats["lumiere_3D"] = point_3D
            diametre_estime, (rayon_A, rayon_B) = calculer_diametre_triangulation(img_A, img_B, P_A, P_B)
            _afficher_resultat_3D("source lumineuse", point_3D, (rayon_A, rayon_B), diametre_estime)

            disque_A = _detecter_disque(img_A)
            disque_B = _detecter_disque(img_B)
            if disque_A is not None and disque_B is not None:
                afficher_disques_triangules(img_A, img_B, disque_A[:3], disque_B[:3])

    if trianguler_aiguille:
        Log.info("Recherche de la pointe de l'aiguille (vue A)...")
        pt_A = trouver_pointe_aiguille_fond_lumineux(img_A, afficher=False)
        Log.info("Recherche de la pointe de l'aiguille (vue B)...")
        pt_B = trouver_pointe_aiguille_fond_lumineux(img_B, afficher=False)

        if pt_A is None or pt_B is None:
            Log.error("Détection de la pointe échouée sur l'une des vues, triangulation annulée.")
        else:
            point_3D = trianguler_point(pt_A, pt_B, P_A, P_B)
            resultats["aiguille_3D"] = point_3D
            diametre_aig_estime, (rayon_A, rayon_B) = calculer_diametre_aiguille_triangulation(img_A, img_B, P_A, P_B)
            resultats["rayon_aiguille_px_A"] = float(rayon_A)
            resultats["rayon_aiguille_px_B"] = float(rayon_B)
            _afficher_resultat_3D("pointe de l'aiguille", point_3D, (rayon_A, rayon_B), diametre_aig_estime)
            afficher_aiguilles_triangulees(img_A, img_B, pt_A, pt_B,
                                           diametre_mm=diametre_aig_estime)

    if not resultats:
        Log.warning("Aucune triangulation n'a abouti, rien à sauvegarder.")
        return None

    try:
        for cle, point_3D in resultats.items():
            calib[cle] = [float(point_3D[0]), float(point_3D[1]), float(point_3D[2])] \
                if isinstance(point_3D, np.ndarray) else point_3D

        if diametre_estime is not None:
            calib["diametre_disque_mm"] = float(diametre_estime)
        if diametre_aig_estime is not None:
            calib["diametre_aiguille_mm"] = float(diametre_aig_estime)

        with open(chemin_json, "w", encoding="utf-8") as f:
            json.dump(calib, f, indent=4, ensure_ascii=False)

        cles_sauvees = ", ".join(f"'{c}'" for c in resultats)
        Log.success(f"Résultat(s) enregistré(s) automatiquement dans {chemin_json} sous {cles_sauvees}.")
    except Exception as e:
        Log.error(f"Erreur lors de l'écriture du JSON : {e}")

    return resultats
