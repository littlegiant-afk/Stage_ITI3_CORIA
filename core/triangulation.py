import cv2
import numpy as np
import json
import os
from matplotlib import pyplot as plt
from core.outil import obtenir_image

def _fit_cercle_algebrique(points):
    """
    Ajuste un cercle (cx, cy, r) aux points d'un contour par moindres carrés
    (méthode de Kåsa). Contrairement au centroïde, cette méthode reste fiable
    même si le disque est partiellement occulté (aiguille / goutte devant),
    car elle s'appuie sur la courbure du bord visible et non sur l'aire pleine.
    """
    pts = points.reshape(-1, 2).astype(np.float64)
    x = pts[:, 0]
    y = pts[:, 1]

    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x**2 + y**2

    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r = np.sqrt(c + cx**2 + cy**2)
    return cx, cy, r


def trouver_centre_lumineux(image_rgb, afficher=False, rejeter_bord=True,
                              circularite_min=0.6):
    """
    Détecte la source lumineuse (disque) et retourne les coordonnées (cx, cy)
    de son centre, estimées par ajustement de cercle sur le contour plutôt
    que par centroïde, pour rester robuste à une occlusion partielle du
    disque par l'aiguille ou la goutte.
    """
    if image_rgb.dtype != np.uint8:
        image_rgb = (np.clip(image_rgb, 0, 1) * 255).astype(np.uint8)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if len(image_rgb.shape) == 3 else image_rgb
    h, w = gray.shape[:2]

    # Flou puissant pour lisser la texture et le bruit
    blurred = cv2.GaussianBlur(gray, (21, 21), 0)

    # Binarisation pour isoler le faisceau lumineux
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        print("Erreur : Aucune zone lumineuse trouvée.")
        return None

    # On écarte les contours trop petits (bruit) avant de choisir le plus grand
    contours = [c for c in contours if cv2.contourArea(c) > 50]
    if not contours:
        print("Erreur : Aucun contour significatif trouvé.")
        return None

    contour_principal = max(contours, key=cv2.contourArea)

    x_box, y_box, w_box, h_box = cv2.boundingRect(contour_principal)
    touche_bord = x_box <= 1 or y_box <= 1 or (x_box + w_box) >= w - 1 or (y_box + h_box) >= h - 1
    if touche_bord and rejeter_bord:
        print("Attention : le contour détecté touche le bord de l'image "
              "(disque potentiellement rogné). Résultat rejeté.")
        return None

    cx_f, cy_f, r_f = _fit_cercle_algebrique(contour_principal)

    aire_contour = cv2.contourArea(contour_principal)
    aire_cercle = np.pi * r_f**2
    circularite = aire_contour / aire_cercle if aire_cercle > 0 else 0
    if circularite < circularite_min:
        print(f"Attention : circularité faible ({circularite:.2f}), "
              f"le contour ne ressemble pas à un disque. Résultat suspect.")

    cx, cy = cx_f, cy_f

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
    trouve la pointe de l'aiguille de maniere robuste en l'isolant
    exclusivement a l'interieur du disque lumineux pour eviter la fusion 
    avec le fond sombre de la piece.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2GRAY)
    
    # 1. isoler le fond lumineux (le disque)
    _, thresh_lum = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    contours_lum, _ = cv2.findContours(thresh_lum, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_lum:
        print("erreur : disque lumineux introuvable.")
        return None
        
    contour_principal = max(contours_lum, key=cv2.contourArea)
    
    # 2. creer un masque circulaire geometriquement parfait
    # cela permet de boucher l'encoche creee par l'aiguille sur le bord
    ((cx, cy), rayon) = cv2.minEnclosingCircle(contour_principal)
    masque_disque = np.zeros_like(gray)
    
    # on reduit le rayon a 95% pour ne pas capter la penombre du bord physique
    cv2.circle(masque_disque, (int(cx), int(cy)), int(rayon * 0.95), 255, thickness=cv2.FILLED)
    
    # 3. extraire l'aiguille
    # l'aiguille est noire. on inverse l'image pour qu'elle devienne blanche.
    gray_inv = cv2.bitwise_not(gray)
    
    # on applique notre masque "emporte-piece" : on efface tout ce qui est hors du disque !
    # la piece sombre disparait, il ne reste que le blanc de l'aiguille.
    zone_utile = cv2.bitwise_and(gray_inv, gray_inv, mask=masque_disque)
    
    # 4. binariser la zone restreinte
    _, thresh_aiguille = cv2.threshold(zone_utile, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # petit nettoyage pour enlever le bruit eventuel du capteur
    thresh_aiguille = cv2.erode(thresh_aiguille, None, iterations=1)
    thresh_aiguille = cv2.dilate(thresh_aiguille, None, iterations=1)
    
    contours_aig, _ = cv2.findContours(thresh_aiguille, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_aig:
        print("erreur : aiguille introuvable dans le disque.")
        return None
        
    c_aig = max(contours_aig, key=cv2.contourArea)
    
    # 5. detecter la pointe (le point le plus bas de la forme de l'aiguille)
    # argmax sur l'axe y car dans opencv, y=0 est en haut et y descend vers le bas de l'image.
    extBot = tuple(c_aig[c_aig[:, :, 1].argmax()][0])
    pointe = extBot
    
    if afficher:
        img_show = image_rgb.copy()
        cv2.circle(img_show, pointe, 5, (0, 0, 255), -1)
        cv2.drawContours(img_show, [c_aig], -1, (0, 255, 0), 2)
        plt.imshow(cv2.cvtColor(img_show, cv2.COLOR_BGR2RGB))
        plt.title("pointe de l'aiguille detectee (masque actif)")
        plt.show()
        
    return pointe

def trianguler_point(pt_A, pt_B, P_A, P_B):
    """
    Triangule un point 3D à partir de ses projections 2D sur deux caméras.
    Applique un formatage mathématique strict (float64, dimension 2x1) 
    pour éviter les crashs de surcharge d'OpenCV.
    """
    # 1. Formatage des matrices de projection en tableaux numpy (float64)
    matrice_P_A = np.array(P_A, dtype=np.float64)
    matrice_P_B = np.array(P_B, dtype=np.float64)

    # 2. Formatage des points 2D en vecteurs colonnes (2 lignes, 1 colonne)
    # On force le type float64 car cv2.triangulatePoints le requiert
    pt_2D_A = np.array([[float(pt_A[0])], 
                        [float(pt_A[1])]], dtype=np.float64)
                        
    pt_2D_B = np.array([[float(pt_B[0])], 
                        [float(pt_B[1])]], dtype=np.float64)

    # 3. Triangulation mathématique
    # point_4D est renvoyé en coordonnées homogènes (X, Y, Z, W)
    point_4D = cv2.triangulatePoints(matrice_P_A, matrice_P_B, pt_2D_A, pt_2D_B)

    # 4. Conversion des coordonnées homogènes vers cartésiennes (3D)
    # On divise X, Y et Z par W (point_4D[3])
    point_3D = point_4D[:3] / point_4D[3]

    # Retourne un tableau plat [x, y, z] pour être facilement utilisable
    return point_3D.flatten()

def trianguler_pointe_aiguille(num_A, num_B, chemin_images, chemin_calib_json):
    """Calcule la position 3D de la pointe par triangulation."""
    
    # 1. Charger les matrices de projection P depuis votre JSON de calibration
    with open(chemin_calib_json, "r") as f:
        calib = json.load(f)
    P_A = np.array(calib["A"]["matrice_projection_P"])
    P_B = np.array(calib["B"]["matrice_projection_P"])

    # 2. Extraire les coordonnées 2D de la pointe dans les deux vues
    img_A = obtenir_image(os.path.join(chemin_images, f"DB0A{num_A}.CR2"))
    img_B = obtenir_image(os.path.join(chemin_images, f"DB0A{num_B}.CR2"))
    
    pt_A = trouver_pointe_aiguille_fond_lumineux(img_A)
    pt_B = trouver_pointe_aiguille_fond_lumineux(img_B)

    if pt_A is None or pt_B is None:
        print("Échec de la détection de la pointe sur l'une des vues. Triangulation annulée.")
        return None

    # 3. Trianguler (DLT)
    # P_A * [X, Y, Z, 1]^T = lambda * [u, v, 1]^T
    # On résout ce système pour obtenir X, Y, Z
    point_3D = trianguler_point(pt_A, pt_B, P_A, P_B)
    
    print(f"-> Pointe triangulée en : {point_3D}")
    return point_3D

def _afficher_resultat_3D(nom, point_3D):
    x, y, z = point_3D[0], point_3D[1], point_3D[2]
    print(f"\n================ RÉSULTAT 3D : {nom.upper()} ================")
    print(f"-> X (Décalage Latéral) : {x:.2f} mm")
    print(f"-> Y (Hauteur)          : {y:.2f} mm")
    print(f"-> Z (PROFONDEUR)       : {z:.2f} mm")
    print("=" * (26 + len(nom)))


def pipeline_triangulation(chemin_images, chemin_json):
    """
    Orchestre la lecture, la détection et le calcul de la position 3D.
    Menu interactif : permet de trianguler la source lumineuse (disque
    seul, sans aiguille), la pointe de l'aiguille (rétroéclairée par le
    disque), ou les deux à la suite. Chaque résultat est sauvegardé sous
    sa propre clé dans le JSON de calibration ('lumiere_3D' / 'aiguille_3D').
    """
    print("\n--- DÉBUT DE LA TRIANGULATION ---")

    if not os.path.exists(chemin_json):
        print(f"Erreur : {chemin_json} introuvable.")
        return

    with open(chemin_json, "r", encoding="utf-8") as f:
        calib = json.load(f)

    P_A = np.array(calib["A"]["matrice_projection_P"], dtype=np.float32)
    P_B = np.array(calib["B"]["matrice_projection_P"], dtype=np.float32)

    if input("Voulez-vous trianguler la SOURCE LUMINEUSE ou la POINTE DE L'AIGUILLE ? (1/2) : ").strip().lower() != '1':
        trianguler_lumiere = False
        trianguler_aiguille = True
    else:
        trianguler_lumiere = True
        trianguler_aiguille = False

    if not trianguler_lumiere and not trianguler_aiguille:
        print("Aucune cible sélectionnée. Fin du processus.")
        return
    print(chemin_images)

    num_A = input("Numéro de l'image pour la vue A : ").strip()
    num_B = input("Numéro de l'image pour la vue B : ").strip()
    img_A = obtenir_image(os.path.join(chemin_images, f"DB0A{num_A}.CR2"))
    img_B = obtenir_image(os.path.join(chemin_images, f"DB0A{num_B}.CR2"))

    resultats = {}

    if trianguler_lumiere:
        print("\nRecherche du centre lumineux sur la vue A...")
        pt_A = trouver_centre_lumineux(img_A, afficher=False)
        print("Recherche du centre lumineux sur la vue B...")
        pt_B = trouver_centre_lumineux(img_B, afficher=False)

        if pt_A is None or pt_B is None:
            print("Échec de la détection de la lumière sur l'une des vues. Triangulation de la lumière annulée.")
        else:
            point_3D = trianguler_point(pt_A, pt_B, P_A, P_B)
            resultats["lumiere_3D"] = point_3D
            _afficher_resultat_3D("source lumineuse", point_3D)

    if trianguler_aiguille:
        print("\nRecherche de la pointe de l'aiguille sur la vue A...")
        pt_A = trouver_pointe_aiguille_fond_lumineux(img_A, afficher=False)
        print("Recherche de la pointe de l'aiguille sur la vue B...")
        pt_B = trouver_pointe_aiguille_fond_lumineux(img_B, afficher=False)

        if pt_A is None or pt_B is None:
            print("Échec de la détection de la pointe sur l'une des vues. Triangulation de l'aiguille annulée.")
        else:
            point_3D = trianguler_point(pt_A, pt_B, P_A, P_B)
            resultats["aiguille_3D"] = point_3D
            _afficher_resultat_3D("pointe de l'aiguille", point_3D)

    if not resultats:
        print("\nAucune triangulation n'a abouti. Rien à sauvegarder.")
        return None

    # Sauvegarde automatique de chaque résultat obtenu, sous sa propre clé
    try:
        for cle, point_3D in resultats.items():
            calib[cle] = [float(point_3D[0]), float(point_3D[1]), float(point_3D[2])]
        with open(chemin_json, "w", encoding="utf-8") as f:
            json.dump(calib, f, indent=4, ensure_ascii=False)
        cles_sauvees = ", ".join(f"'{c}'" for c in resultats)
        print(f"\n-> [Succès] Position(s) enregistrée(s) automatiquement dans {chemin_json} sous {cles_sauvees}.")
    except Exception as e:
        print(f"Erreur lors de l'écriture automatique dans le JSON : {e}")

    return resultats
