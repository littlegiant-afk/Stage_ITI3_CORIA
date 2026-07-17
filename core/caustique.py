"""
Rétro-tracé des rayons de caustique : depuis le centre de projection de la caméra,
à travers la goutte (réfraction aux deux dioptres), jusqu'au plan du fond diffus.

C'est le cœur du sujet de stage : chaque pixel de caustique définit un rayon caméra
qui, une fois réfracté par la goutte reconstruite, atterrit en un point du disque
lumineux avec une direction d'incidence donnée. L'ensemble (point d'impact, direction,
radiance apparente) échantillonne le champ lumineux du fond diffus, analysé ensuite
dans core.champ_lumineux.

Choix d'implémentation : les intersections rayon/goutte sont déléguées à Mitsuba
(scene.ray_intersect) sur une scène contenant UNIQUEMENT le maillage PLY, placé
exactement comme dans core.scene.scene_final_config. La géométrie tracée est donc
strictement identique à celle rendue — aucune divergence possible entre deux
implémentations d'intersection.
"""

import os
import json
import cv2
import numpy as np
import mitsuba as mi
import matplotlib.pyplot as plt

from constantes.constantes import VARIANT, IOR_EAU, IOR_AIR
mi.set_variant(VARIANT)

from core.outil import obtenir_image, obtenir_image_lineaire
from core.goutte import corriger_position_aiguille_3D, SEUIL_SILHOUETTE_GRIS
from core.logger import Log

# Fraction de la radiance du fond au-delà de laquelle un pixel INTÉRIEUR à la
# silhouette est considéré comme appartenant à la caustique (l'intérieur de la
# goutte est quasi noir hors caustique).
SEUIL_CAUSTIQUE_RELATIF = 0.30


# ----------------------------------------------------------------------------------
# 1. Détection des pixels de caustique
# ----------------------------------------------------------------------------------

def detecter_pixels_caustique(image_gamma_gray, image_lineaire_gray,
                              seuil_silhouette=SEUIL_SILHOUETTE_GRIS,
                              seuil_relatif=SEUIL_CAUSTIQUE_RELATIF):
    """
    Localise les pixels de caustique : pixels lumineux STRICTEMENT à l'intérieur de la
    silhouette de la goutte (la caustique est un trou clair dans une silhouette sombre).

    Séparation des rôles, ESSENTIELLE :
      - image_gamma_gray (uint8, issue de obtenir_image) : sert à la DÉTECTION
        (silhouette, disque, caustique). Le seuil SEUIL_SILHOUETTE_GRIS a été calibré
        dans cet espace (cf. core.goutte) ; en espace linéaire, le fond du disque
        lui-même passerait sous le seuil et la "silhouette" engloutirait le disque.
      - image_lineaire_gray (float, issue de obtenir_image_lineaire) : sert à la
        MESURE des radiances. Les deux images proviennent du même RAW à la même
        résolution : les coordonnées de pixels se transfèrent directement.

    Méthode : masque silhouette (seuil fixe), remplissage du contour principal, puis
    caustique = (contour rempli) - (masque sombre), filtré par un seuil de radiance
    LINÉAIRE relatif au fond lumineux local.

    Retourne (pixels_uv, radiances, radiance_fond) :
      - pixels_uv : (N, 2) coordonnées (u, v) des pixels de caustique
      - radiances : (N,) radiance linéaire de chaque pixel
      - radiance_fond : radiance linéaire médiane du disque hors silhouette
        (référence de normalisation)
    Ou None si aucune caustique n'est détectée.
    """
    if image_gamma_gray.shape != image_lineaire_gray.shape:
        Log.error("Images gamma et linéaire de tailles différentes : "
                  f"{image_gamma_gray.shape} vs {image_lineaire_gray.shape}.")
        return None
    img = image_lineaire_gray
    img_8u = image_gamma_gray if image_gamma_gray.dtype == np.uint8 \
        else np.clip(image_gamma_gray, 0, 255).astype(np.uint8)

    # Masque du disque lumineux (référence du fond).
    _, thresh_lum = cv2.threshold(img_8u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours_lum, _ = cv2.findContours(thresh_lum, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_lum:
        Log.error("Disque lumineux introuvable.")
        return None
    c_lum = max(contours_lum, key=cv2.contourArea)
    ((cx_l, cy_l), r_l) = cv2.minEnclosingCircle(c_lum)
    masque_disque = np.zeros_like(img_8u)
    cv2.circle(masque_disque, (int(cx_l), int(cy_l)), int(r_l * 0.92), 255, cv2.FILLED)

    # Silhouette sombre (aiguille + goutte) dans le disque.
    sombre = ((img_8u < seuil_silhouette) & (masque_disque > 0)).astype(np.uint8) * 255
    sombre = cv2.morphologyEx(sombre, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours_s, _ = cv2.findContours(sombre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_s:
        Log.error("Silhouette introuvable dans le disque lumineux.")
        return None
    c_obj = max(contours_s, key=cv2.contourArea)

    rempli = np.zeros_like(img_8u)
    cv2.drawContours(rempli, [c_obj], -1, 255, cv2.FILLED)

    # Radiance de référence du fond : disque lumineux hors silhouette (dilatée par marge).
    hors_obj = (masque_disque > 0) & (cv2.dilate(rempli, np.ones((9, 9), np.uint8)) == 0)
    if hors_obj.sum() < 100:
        Log.error("Trop peu de fond visible pour établir une référence de radiance.")
        return None
    radiance_fond = float(np.median(img[hors_obj]))

    # Caustique = intérieur rempli, non sombre, radiance suffisante.
    interieur_clair = (rempli > 0) & (sombre == 0)
    caustique = interieur_clair & (img > seuil_relatif * radiance_fond)

    vs, us = np.nonzero(caustique)
    if len(us) == 0:
        Log.warning("Aucun pixel de caustique au-dessus du seuil.")
        return None

    pixels_uv = np.stack([us, vs], axis=1).astype(np.float64)
    radiances = img[vs, us].astype(np.float64)
    return pixels_uv, radiances, radiance_fond


# ----------------------------------------------------------------------------------
# 2. Génération des rayons caméra et réfraction
# ----------------------------------------------------------------------------------

def generer_rayons_camera(pixels_uv, K, rvec, tvec):
    """
    Convertit des pixels (u, v) en rayons monde (origine = centre de projection,
    direction unitaire), dans le repère de calibration (celui des matrices P, aiguille_3D,
    lumiere_3D — le même que celui des positions d'objets dans la scène Mitsuba).

    Retourne (origines (N,3), directions (N,3)).
    """
    K = np.asarray(K, dtype=np.float64)
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1)

    C = (-R.T @ t).flatten()                      # centre de projection, repère monde
    uv1 = np.column_stack([pixels_uv, np.ones(len(pixels_uv))])
    dirs_cam = (np.linalg.inv(K) @ uv1.T).T       # directions en repère caméra
    dirs_monde = (R.T @ dirs_cam.T).T
    dirs_monde /= np.linalg.norm(dirs_monde, axis=1, keepdims=True)

    origines = np.tile(C, (len(pixels_uv), 1))
    return origines, dirs_monde


def _refracter(d, n, eta):
    """
    Réfraction vectorielle (loi de Snell), vectorisée. d : directions incidentes
    unitaires (N,3) ; n : normales unitaires ORIENTÉES CONTRE d (N,3) ; eta = n1/n2.

    Retourne (directions réfractées (N,3), masque_tir (N,) True si réflexion totale
    interne — direction alors invalide).
    """
    cos_i = -np.einsum('ij,ij->i', d, n)
    sin2_t = eta ** 2 * (1.0 - cos_i ** 2)
    tir = sin2_t > 1.0
    cos_t = np.sqrt(np.clip(1.0 - sin2_t, 0.0, None))
    t = eta * d + (eta * cos_i - cos_t)[:, None] * n
    norme = np.linalg.norm(t, axis=1, keepdims=True)
    t = t / np.clip(norme, 1e-12, None)
    return t, tir


def _scene_goutte_seule(chemin_calib_json, chemin_ply, correction_aiguille_xyz=None,
                        chemin_opti_json="./resultats/optimisation/opti.json"):
    """
    Construit une scène Mitsuba minimale contenant UNIQUEMENT le maillage de la goutte,
    positionné exactement comme dans scene_final_config (aiguille_3D + corrections
    opti.json + correction ponctuelle). Sert de moteur d'intersection rayon/goutte.
    """
    with open(chemin_calib_json, "r", encoding="utf-8") as f:
        calib = json.load(f)
    pos = np.array(calib["aiguille_3D"], dtype=np.float64)

    corr_a = np.zeros(3)
    corr_g = np.zeros(3)
    if chemin_opti_json and os.path.exists(chemin_opti_json):
        try:
            with open(chemin_opti_json, "r", encoding="utf-8") as f:
                opti = json.load(f)
            if "aiguille" in opti:
                corr_a = np.array(opti["aiguille"]["correction_XYZ"], dtype=np.float64)
            if "goutte" in opti:
                corr_g = np.array(opti["goutte"]["correction_XYZ"], dtype=np.float64)
        except Exception:
            pass

    if correction_aiguille_xyz is not None:
        corr_a = corr_a + np.asarray(correction_aiguille_xyz, dtype=np.float64)

    pos_finale = pos + corr_a + corr_g
    from mitsuba import ScalarTransform4f as T
    scene_dict = {
        'type': 'scene',
        'goutte': {
            'type': 'ply',
            'filename': chemin_ply,
            'face_normals': False,
            'to_world': T.translate(pos_finale.tolist()),
            'bsdf': {'type': 'dielectric', 'int_ior': IOR_EAU, 'ext_ior': IOR_AIR}
        }
    }
    return mi.load_dict(scene_dict), pos_finale


def _intersecter(scene, origines, directions):
    """
    Intersecte un paquet de rayons avec la scène (vectorisé DrJIT).
    Retourne (valides (N,), points (N,3), normales géométriques unitaires (N,3)).
    """
    o = mi.Point3f(origines[:, 0], origines[:, 1], origines[:, 2])
    d = mi.Vector3f(directions[:, 0], directions[:, 1], directions[:, 2])
    ray = mi.Ray3f(o, d)
    si = scene.ray_intersect(ray)

    valides = np.array(si.is_valid())
    pts = np.stack([np.array(si.p.x), np.array(si.p.y), np.array(si.p.z)], axis=1)
    ns = np.stack([np.array(si.n.x), np.array(si.n.y), np.array(si.n.z)], axis=1)
    norme = np.linalg.norm(ns, axis=1, keepdims=True)
    ns = ns / np.clip(norme, 1e-12, None)
    return valides.astype(bool), pts, ns


def retracer_rayons_caustique(pixels_uv, radiances, K, rvec, tvec, scene_goutte,
                              centre_disque, normale_disque, epsilon=1e-4):
    """
    Rétro-trace chaque rayon de caustique : caméra -> entrée goutte (réfraction
    air->eau) -> sortie goutte (réfraction eau->air) -> plan du disque lumineux.

    Les rayons subissant une réflexion totale interne à la sortie sont écartés
    (comptés, non propagés — un seul ordre de réfraction est considéré, cohérent avec
    la caustique primaire qui domine l'intensification centrale).

    Retourne un dict de tableaux numpy alignés :
      impacts (M,3), directions_incidentes (M,3) [orientées disque -> goutte, i.e.
      sens de propagation physique de la lumière inversé du tracé], radiances (M,),
      angles_incidence_deg (M,), et les compteurs de pertes.
    """
    n_total = len(pixels_uv)
    origines, dirs = generer_rayons_camera(pixels_uv, K, rvec, tvec)

    # --- Dioptre 1 : entrée dans la goutte (air -> eau) ---
    v1, p1, n1 = _intersecter(scene_goutte, origines, dirs)
    idx = np.nonzero(v1)[0]
    if len(idx) == 0:
        Log.warning("Aucun rayon de caustique n'intersecte le maillage : vérifier "
                     "l'alignement goutte/photo (corriger_position_aiguille_3D).")
        return None
    p1, nrm1, d0, rad = p1[idx], n1[idx], dirs[idx], radiances[idx]
    # Normale orientée contre le rayon incident.
    nrm1 = np.where(np.einsum('ij,ij->i', d0, nrm1)[:, None] > 0, -nrm1, nrm1)

    d1, tir1 = _refracter(d0, nrm1, IOR_AIR / IOR_EAU)  # TIR impossible ici (eta < 1)

    # --- Dioptre 2 : sortie de la goutte (eau -> air) ---
    o2 = p1 + epsilon * d1
    v2, p2, n2 = _intersecter(scene_goutte, o2, d1)
    ok2 = v2
    p2, nrm2, d1v, rad2 = p2[ok2], n2[ok2], d1[ok2], rad[ok2]
    nrm2 = np.where(np.einsum('ij,ij->i', d1v, nrm2)[:, None] > 0, -nrm2, nrm2)

    d2, tir2 = _refracter(d1v, nrm2, IOR_EAU / IOR_AIR)
    garder = ~tir2
    p2, d2, rad3 = p2[garder], d2[garder], rad2[garder]

    # --- Propagation jusqu'au plan du disque lumineux ---
    o3 = p2 + epsilon * d2
    nd = np.asarray(normale_disque, dtype=np.float64)
    nd = nd / np.linalg.norm(nd)
    cd = np.asarray(centre_disque, dtype=np.float64)

    denom = d2 @ nd
    devant = np.abs(denom) > 1e-9
    t_plan = np.where(devant, ((cd - o3) @ nd) / np.where(devant, denom, 1.0), -1.0)
    atteint = devant & (t_plan > 0)

    impacts = o3[atteint] + t_plan[atteint, None] * d2[atteint]
    dirs_sortie = d2[atteint]
    radiances_finales = rad3[atteint]

    # Angle d'incidence par rapport à la normale du disque. La direction physique de
    # la lumière est -d2 (elle va du disque VERS la goutte) ; l'angle est le même.
    cos_inc = np.abs(dirs_sortie @ nd)
    angles_deg = np.degrees(np.arccos(np.clip(cos_inc, 0, 1)))

    n_entree = len(idx)
    n_sortie = int(ok2.sum())
    n_tir = int(tir2.sum())
    n_final = len(impacts)
    Log.info(f"Rayons : {n_total} caustique -> {n_entree} entrés -> {n_sortie} ressortis "
             f"({n_tir} TIR écartés) -> {n_final} impacts sur le plan du fond.")

    return {
        "impacts": impacts,
        "directions_incidentes": -dirs_sortie,   # sens physique : disque -> goutte
        "radiances": radiances_finales,
        "angles_incidence_deg": angles_deg,
        "n_pixels_caustique": n_total,
        "n_impacts": n_final,
        "n_tir": n_tir,
    }


# ----------------------------------------------------------------------------------
# 3. Pipeline
# ----------------------------------------------------------------------------------

def pipeline_caustique(chemin_images, chemin_destination, chemin_calib_json,
                       chemin_ply="./resultats/ply/goutte.ply",
                       chemin_opti_json="./resultats/optimisation/opti.json"):
    """
    Rétro-trace la caustique d'UNE photo (ou d'une liste de numéros séparés par des
    virgules) et sauvegarde les rayons obtenus en NPZ dans
    `chemin_destination/champ_lumineux/rayons_<numero>.npz`, avec une figure de contrôle
    (pixels caustique détectés + impacts sur le disque).

    L'agrégation multi-images et l'analyse du champ (hypothèse lambertienne, modèles de
    source) se font ensuite via core.champ_lumineux.pipeline_champ_lumineux.
    """
    Log.step("Rétro-tracé des rayons de caustique")

    with open(chemin_calib_json, "r", encoding="utf-8") as f:
        calib = json.load(f)
    for cle in ("aiguille_3D", "lumiere_3D"):
        if cle not in calib:
            Log.error(f"'{cle}' absent de la calibration : trianguler d'abord (option -t).")
            return None
    if not os.path.exists(chemin_ply):
        Log.error(f"Maillage absent : {chemin_ply} (générer la goutte d'abord, option -g).")
        return None

    K = np.array(calib["A"]["matrice_intrinseque_K"], dtype=np.float64)
    rvec = np.array(calib["A"]["rvec"], dtype=np.float64)
    tvec = np.array(calib["A"]["tvec"], dtype=np.float64)
    P_A = np.array(calib["A"]["matrice_projection_P"], dtype=np.float64)
    aiguille_3D = np.array(calib["aiguille_3D"], dtype=np.float64)
    centre_disque = np.array(calib["lumiere_3D"], dtype=np.float64)

    # Normale du disque : orientée vers la caméra, comme dans disque_config (look_at).
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec.reshape(3, 1)).flatten()
    normale_disque = (C - centre_disque)
    normale_disque /= np.linalg.norm(normale_disque)

    numeros = [n.strip() for n in
               Log.ask("Numéro(s) de photo avec goutte (ex: 0043 ou 0043,0044) :").split(",")]

    dossier_sortie = os.path.join(chemin_destination, "champ_lumineux")
    os.makedirs(dossier_sortie, exist_ok=True)

    for numero in numeros:
        chemin_photo = os.path.join(chemin_images, f"DB0A{numero}.CR2")
        if not os.path.exists(chemin_photo):
            Log.error(f"Photo absente : {chemin_photo}")
            continue

        Log.info(f"--- Photo {numero} ---")
        image_lin = obtenir_image_lineaire(chemin_photo)   # radiance linéaire (mesure)
        image_aff = obtenir_image(chemin_photo)            # gamma (détection + corr. pos.)

        gray_lin = image_lin.mean(axis=2) if image_lin.ndim == 3 else image_lin
        gray_gamma = cv2.cvtColor(image_aff, cv2.COLOR_RGB2GRAY) \
            if image_aff.ndim == 3 else image_aff

        detection = detecter_pixels_caustique(gray_gamma, gray_lin)
        if detection is None:
            continue
        pixels_uv, radiances, radiance_fond = detection
        Log.info(f"{len(pixels_uv)} pixels de caustique détectés "
                 f"(radiance fond de référence : {radiance_fond:.4g}).")

        # Recalage de la goutte sur CETTE photo (même logique que pipeline_alignement).
        correction = corriger_position_aiguille_3D(image_aff, P_A, aiguille_3D)
        scene_goutte, _ = _scene_goutte_seule(chemin_calib_json, chemin_ply,
                                              correction_aiguille_xyz=correction,
                                              chemin_opti_json=chemin_opti_json)

        res = retracer_rayons_caustique(pixels_uv, radiances / radiance_fond,
                                        K, rvec, tvec, scene_goutte,
                                        centre_disque, normale_disque)
        if res is None or res["n_impacts"] == 0:
            continue

        chemin_npz = os.path.join(dossier_sortie, f"rayons_{numero}.npz")
        np.savez(chemin_npz,
                 impacts=res["impacts"],
                 directions_incidentes=res["directions_incidentes"],
                 radiances=res["radiances"],
                 angles_incidence_deg=res["angles_incidence_deg"],
                 centre_disque=centre_disque,
                 normale_disque=normale_disque,
                 numero=numero)
        Log.success(f"{res['n_impacts']} rayons sauvegardés : {chemin_npz}")

        _figure_controle(gray_lin, pixels_uv, res, centre_disque, normale_disque,
                         calib.get("diametre_disque_mm", None),
                         os.path.join(dossier_sortie, f"controle_{numero}.png"))

    Log.success(f"Rétro-tracé terminé. Lancer l'analyse du champ : option -cl.")


def _figure_controle(gray_lin, pixels_uv, res, centre_disque, normale_disque,
                     diametre_disque_mm, chemin_sortie):
    """Figure de contrôle : pixels de caustique sur la photo + carte des impacts
    (coordonnées locales du plan du disque, colorées par radiance relative)."""
    nd = normale_disque / np.linalg.norm(normale_disque)
    ref = np.array([0.0, 1.0, 0.0])
    if abs(nd @ ref) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, nd); e1 /= np.linalg.norm(e1)
    e2 = np.cross(nd, e1)

    rel = res["impacts"] - centre_disque
    x_loc, y_loc = rel @ e1, rel @ e2

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(gray_lin, cmap='gray')
    axes[0].scatter(pixels_uv[:, 0], pixels_uv[:, 1], s=1, c='red')
    axes[0].set_title(f"Pixels de caustique ({len(pixels_uv)})")
    axes[0].axis("off")

    sc = axes[1].scatter(x_loc, y_loc, s=4, c=res["radiances"], cmap='inferno')
    if diametre_disque_mm:
        cercle = plt.Circle((0, 0), diametre_disque_mm / 2.0, fill=False,
                            color='cyan', linestyle='--', label='Bord du disque')
        axes[1].add_patch(cercle)
        axes[1].legend()
    axes[1].set_aspect('equal')
    axes[1].set_xlabel("x local disque (mm)")
    axes[1].set_ylabel("y local disque (mm)")
    axes[1].set_title(f"Impacts sur le plan du fond ({res['n_impacts']})")
    fig.colorbar(sc, ax=axes[1], label="Radiance relative (L / L_fond)")
    plt.tight_layout()
    plt.savefig(chemin_sortie, dpi=150)
    plt.show()
