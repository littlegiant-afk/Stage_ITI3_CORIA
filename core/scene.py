"""Construction de la scène Mitsuba (jumeau numérique) : caméra calibrée, disque lumineux,
aiguille et goutte, à partir des résultats de calibration/triangulation.

Nouveauté : l'émetteur du disque accepte une carte de radiance (texture bitmap, issue du
rétro-tracé core.champ_lumineux ou du rendu inverse core.optmisation) à la place de la
radiance uniforme — c'est le point d'entrée des « modèles de sources adéquats » du sujet."""

import os
import math
import json
import cv2
import matplotlib.pyplot as plt
import numpy as np
import mitsuba as mi

from constantes.constantes import VARIANT, INTENSITE_LUMIERE, IOR_AIR, IOR_EAU, \
                                  SPP, LONGUEUR_AIGUILLE, FOND, REBONDS
from core.logger import Log

mi.set_variant(VARIANT)
from mitsuba import ScalarTransform4f as T


def scene_config():
    """Configuration de base de la scène : intégrateur path-tracing et radiance ambiante
    (débusque les objets noirs dans l'ombre)."""
    return {
        'type': 'scene',
        'integrator': {'type': 'path', "max_depth": REBONDS},
        'ambient': {
            'type': 'constant',
            'radiance': {'type': 'rgb', 'value': [FOND, FOND, FOND]}
        }
    }


def sensor_config(taille_image, fov_y, transform_camera, spp=SPP):
    """Configuration de la caméra perspective et de son film de rendu."""
    return {
        "type": "perspective",
        "fov_axis": "y",
        "fov": fov_y,
        "near_clip": 0.001,
        "far_clip": 1000.0,
        "to_world": transform_camera,
        "film": {
            "type": "hdrfilm",
            "width": int(taille_image[0]),
            "height": int(taille_image[1]),
            "rfilter": {"type": "gaussian"},
            'sample_border': True
        },
        "sampler": {"type": "independent", "sample_count": spp}
    }


def disque_config(rayon_disque, pos_x, pos_y, pos_z, cam_pos,
                  intensite_lumiere=INTENSITE_LUMIERE, chemin_texture=None):
    """
    Disque lumineux (émetteur de surface), orienté automatiquement face à la caméra.

    chemin_texture : chemin optionnel vers une carte de radiance (EXR/PNG). Si fourni,
    la radiance uniforme est remplacée par cette texture (modèle de source mesuré ou
    optimisé) ; sinon, comportement historique (source uniforme lambertienne, hypothèse
    H0 du sujet).
    """
    matrice_position = T.look_at(origin=[pos_x, pos_y, pos_z], target=cam_pos, up=[0, 1, 0])
    matrice_echelle = T.scale([rayon_disque, rayon_disque, 1.0])

    if chemin_texture and os.path.exists(chemin_texture):
        radiance = {
            "type": "bitmap",
            "filename": chemin_texture,
            "raw": True,               # valeurs linéaires : pas de conversion sRGB
            "wrap_mode": "clamp"
        }
    else:
        if chemin_texture:
            Log.warning(f"Texture de radiance introuvable ({chemin_texture}) : "
                        f"retour à la radiance uniforme.")
        radiance = {"type": "rgb", "value": [intensite_lumiere] * 3}

    return {
        "type": "disk",
        "to_world": matrice_position @ matrice_echelle,
        "emitter": {
            "type": "area",
            "radiance": radiance
        }
    }


def aiguille_config(diametre_aiguille, pos_x, pos_y, pos_z, hauteur=LONGUEUR_AIGUILLE):
    """Aiguille : cylindre opaque noir, orienté verticalement (axe Y) depuis sa pointe."""
    return {
        "type": "cylinder",
        "radius": diametre_aiguille / 2.0,
        "p0": [pos_x, pos_y, pos_z],
        "p1": [pos_x, pos_y + hauteur, pos_z],
        "to_world": T(),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.0, 0.0, 0.0]}}
    }


def goutte_config(chemin_ply, pos_x, pos_y, pos_z, scale, ior_eau=IOR_EAU, ior_air=IOR_AIR):
    """
    Goutte d'eau : maillage PLY diélectrique. Le maillage est construit avec son origine à
    la cassure, descendant sur l'axe Z local ; une rotation de -90° sur X bascule cet axe
    vers le Y global (vertical) de la scène.
    """
    matrice_rotation = T.rotate([1, 0, 0], 0)
    matrice_position = T.translate([pos_x, pos_y, pos_z])
    matrice_echelle = T.scale([scale, scale, scale])
    return {
        "type": "ply",
        "filename": chemin_ply,
        "face_normals": False,  # force le smooth shading, nécessaire pour un rendu liquide correct
        "to_world": matrice_position @ matrice_rotation @ matrice_echelle,
        "bsdf": {"type": "dielectric", "int_ior": ior_eau, "ext_ior": ior_air}
    }


def scene_final_config(taille_image, chemin_calib_json, chemin_opti_json="./resultats/optimisation/opti.json",
                        inclure_aiguille=False, inclure_goutte=False,
                        chemin_ply="./resultats/ply/goutte.ply", correction_aiguille_xyz=None,
                        chemin_texture_disque=None):
    """
    Construit le dictionnaire de scène Mitsuba complet : caméra calibrée, disque lumineux,
    et optionnellement aiguille et goutte.

    correction_aiguille_xyz : décalage (dx, dy, dz) en mm à appliquer à la position de
    l'aiguille en plus de la correction issue de chemin_opti_json (voir
    core.goutte.corriger_position_aiguille_3D).

    chemin_texture_disque : carte de radiance à appliquer à l'émetteur (voir
    disque_config). Si None et qu'une texture optimisée est référencée dans
    chemin_opti_json (clé "radiance_disque"), celle-ci est utilisée automatiquement.
    """
    scene_dict = scene_config()
    fov_y = 45.0
    transform_cam = T.look_at(origin=[0, 0, 40], target=[0, 0, 0], up=[0, 1, 0])

    if os.path.exists(chemin_calib_json):
        try:
            with open(chemin_calib_json, "r", encoding="utf-8") as f:
                calib_data = json.load(f)
            mat_k = np.array(calib_data["A"]["matrice_intrinseque_K"])
            rvec = np.array(calib_data["A"]["rvec"])
            tvec = np.array(calib_data["A"]["tvec"])

            fov_y = 2.0 * math.degrees(math.atan(mat_k[1, 2] / mat_k[1, 1]))

            rot_mat, _ = cv2.Rodrigues(rvec)
            mat_pose_cv = np.eye(4)
            mat_pose_cv[:3, :3] = rot_mat.T
            mat_pose_cv[:3, 3] = -rot_mat.T @ tvec.flatten()
            # Inversion des axes horizontal et vertical (convention OpenCV -> Mitsuba),
            # profondeur conservée.
            correcteur = np.diag([-1, -1, 1, 1])
            transform_cam = T(mat_pose_cv @ correcteur)
        except Exception as e:
            print(f"Calibration caméra ignorée : {e}")

    scene_dict["sensor"] = sensor_config(taille_image, fov_y, transform_cam, spp=SPP)

    corr_disque = [0.0, 0.0, 0.0]
    scale_disque = 1.0
    corr_aiguille = [0.0, 0.0, 0.0]
    scale_aiguille = 1.0
    corr_goutte = [0.0, 0.0, 0.0]
    scale_goutte = 1

    if chemin_opti_json and os.path.exists(chemin_opti_json):
        try:
            with open(chemin_opti_json, "r", encoding="utf-8") as f:
                opti_data = json.load(f)
            if "disque" in opti_data:
                corr_disque = opti_data["disque"]["correction_XYZ"]
                scale_disque = opti_data["disque"]["scale"]
            if "aiguille" in opti_data:
                corr_aiguille = opti_data["aiguille"]["correction_XYZ"]
                scale_aiguille = opti_data["aiguille"]["scale"]
            if "goutte" in opti_data:
                corr_goutte = opti_data["goutte"]["correction_XYZ"]
                scale_goutte = opti_data["goutte"]["scale"]
            # Texture de radiance optimisée : appliquée si aucune n'est explicitement
            # fournie par l'appelant.
            if chemin_texture_disque is None and "radiance_disque" in opti_data:
                chemin_texture_disque = opti_data["radiance_disque"].get("texture")
        except Exception:
            pass

    pos_camera = np.array(transform_cam.translation()).flatten().tolist()

    pos_x_d, pos_y_d, pos_z_d, rayon_disque = 0.0, 0.0, 0.0, 1.0
    if os.path.exists(chemin_calib_json):
        try:
            with open(chemin_calib_json, "r", encoding="utf-8") as f:
                calib_data = json.load(f)
            if "lumiere_3D" in calib_data:
                pos_x_d, pos_y_d, pos_z_d = calib_data["lumiere_3D"]
                rayon_disque = calib_data["diametre_disque_mm"] * 1 / 2  # marge pour le halo
        except Exception:
            pass

    scene_dict["disque"] = disque_config(
        rayon_disque=rayon_disque * scale_disque,
        pos_x=pos_x_d + corr_disque[0],
        pos_y=pos_y_d + corr_disque[1],
        pos_z=pos_z_d + corr_disque[2],
        cam_pos=pos_camera,
        chemin_texture=chemin_texture_disque
    )

    if inclure_aiguille:
        pos_x_a, pos_y_a, pos_z_a, diametre_aiguille = 0.0, 0.0, 0.0, 1.0
        if os.path.exists(chemin_calib_json):
            try:
                with open(chemin_calib_json, "r", encoding="utf-8") as f:
                    calib_data = json.load(f)
                if "aiguille_3D" in calib_data:
                    pos_x_a, pos_y_a, pos_z_a = calib_data["aiguille_3D"]
                    diametre_aiguille = calib_data["diametre_aiguille_mm"]
            except Exception:
                pass

        final_x_a = pos_x_a + corr_aiguille[0]
        final_y_a = pos_y_a + corr_aiguille[1]
        final_z_a = pos_z_a + corr_aiguille[2]

        if correction_aiguille_xyz is not None:
            final_x_a += correction_aiguille_xyz[0]
            final_y_a += correction_aiguille_xyz[1]
            final_z_a += correction_aiguille_xyz[2]

        scene_dict["aiguille"] = aiguille_config(
            diametre_aiguille=diametre_aiguille,
            hauteur=10.0 * scale_aiguille,
            pos_x=final_x_a, pos_y=final_y_a, pos_z=final_z_a
        )

        if inclure_goutte:

            if os.path.exists(chemin_ply):
                scene_dict['goutte'] = goutte_config(
                    chemin_ply=chemin_ply,
                    scale=scale_goutte,
                    pos_x=final_x_a + corr_goutte[0],
                    pos_y=final_y_a + corr_goutte[1],
                    pos_z=final_z_a + corr_goutte[2]
                )
            else:
                print(f"Fichier '{chemin_ply}' introuvable : la goutte ne sera pas incluse.")

    return scene_dict

def afficher_modelisation_forward(taille_image, path_to_results, chemin_calib_json, chemin_ply):
    """
    Menu interactif : construit la scène, effectue le rendu forward et l'affiche.
    """
    Log.info("Configuration de la scène jumelle :")
    inclure_a = Log.ask("Voulez-vous inclure l'AIGUILLE ? (o/n) :").strip().lower() == 'o'
    inclure_g = False

    if inclure_a:
        inclure_g = Log.ask("Voulez-vous inclure la GOUTTE suspendue ? (o/n) :").strip().lower() == 'o'
    else:
        Log.warning("Aiguille absente -> goutte non incluse.")

    scene_dict = scene_final_config(
        taille_image,
        inclure_aiguille=inclure_a,
        inclure_goutte=inclure_g,
        chemin_calib_json=chemin_calib_json,
        chemin_ply=chemin_ply
    )

    Log.info("Rendu en cours...")
    img = mi.render(mi.load_dict(scene_dict), spp=SPP)

    os.makedirs(path_to_results, exist_ok=True)
    nom_sortie = os.path.join(path_to_results, "goutte_rendu_forward.png")
    mi.util.write_bitmap(nom_sortie, img, write_async=False)

    plt.figure(figsize=(8, 6))
    plt.imshow(img ** (1.0 / 2.2))
    plt.title("Jumeau numérique - rendu forward")
    plt.axis("off")
    plt.show()

    Log.success(f"Image enregistrée : {nom_sortie}")
