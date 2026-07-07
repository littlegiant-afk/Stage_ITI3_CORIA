import mitsuba as mi
import json
import os
import math
import cv2
import numpy as np
from matplotlib import pyplot as plt

from constantes.constantes import VARIANT, INTENSITE_LUMIERE, IOR_AIR, IOR_EAU, \
                                  RAYON_GOUTTE, RAYON_DISQUE, DIAMETRE_AIGUILLE, SPP

mi.set_variant(VARIANT)
from mitsuba import ScalarTransform4f as T

def scene_config():
    return {
        'type': 'scene',
        'integrator': {'type': 'path', "max_depth": 5}
    }

def sensor_config(taille_image, fov_y, transform_camera, spp=SPP):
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
        "sampler": {
            "type": "independent",
            "sample_count": spp
        }
    }

def disque_config(rayon_disque, pos_x, pos_y, pos_z, cam_pos, intensite_lumiere=INTENSITE_LUMIERE):
    # orientation du disque pour qu'il "regarde" vers la camera
    matrice_position = T.look_at(
        origin=[pos_x, pos_y, pos_z],
        target=cam_pos,
        up=[0, 1, 0]
    ) @ T.rotate([0, 1, 0], 180)
    
    # mise a l'echelle du disque
    matrice_echelle = T.scale([rayon_disque, rayon_disque, 1.0])
    
    return {
        "type": "disk",
        "to_world": matrice_position @ matrice_echelle,
        "emitter": {
            "type": "area",
            "radiance": {
                "type": "rgb",
                "value": [intensite_lumiere, intensite_lumiere, intensite_lumiere]
            }
        }
    }

def aiguille_config(diametre_aiguille, pos_x, pos_y, pos_z, hauteur=100):
    return {
        "type": "cylinder",
        "radius": diametre_aiguille / 2.0,
        "p0": [pos_x, pos_y, pos_z],
        "p1": [pos_x, pos_y + hauteur, pos_z],
        "to_world": T(),
        "bsdf": {
            "type": "diffuse",
            "reflectance": {"type": "rgb", "value": [0.0, 0.0, 0.0]}
        }
    }

def goutte_config(rayon_goutte, pos_x, pos_y, pos_z, ior_eau=IOR_EAU, ior_air=IOR_AIR):
    centre_goutte_y = pos_y - rayon_goutte 
    return {
        "type": "sphere",
        "radius": rayon_goutte,
        "to_world": T.translate([pos_x, centre_goutte_y, pos_z]),
        "bsdf": {
            "type": "dielectric",
            "int_ior": ior_eau,
            "ext_ior": ior_air
        }
    }

def scene_final_config(taille_image, chemin_opti_json=None, inclure_aiguille=False, inclure_goutte=False, integrateur=True):
    # initialisation de la configuration de base de la scene
    scene_dict = scene_config()
        
    # chargement des parametres de calibration depuis le fichier json
    chemin_calib = "./donnees_calibration/resultat/calibration_res.json"
    fov_y = 45.0
    transform_cam = T.look_at(origin=[0, 0, 40], target=[0, 0, 0], up=[0, 1, 0])
    
    if os.path.exists(chemin_calib):
        try:
            with open(chemin_calib, "r", encoding="utf-8") as f:
                calib_data = json.load(f)
            # extraction des donnees de la vue par defaut
            mat_k = np.array(calib_data["A"]["matrice_intrinseque_K"])
            rvec = np.array(calib_data["A"]["rvec"])
            tvec = np.array(calib_data["A"]["tvec"])
            
            # calcul du champ de vision correct a partir de la matrice intrinseque
            cy = mat_k[1, 2]
            fy = mat_k[1, 1]
            fov_y = 2.0 * math.degrees(math.atan(cy / fy))
            
            # conversion de la rotation opencv en matrice
            rot_mat, _ = cv2.Rodrigues(rvec)
            
            # construction de la matrice de pose de la camera opencv
            mat_pose_cv = np.eye(4)
            mat_pose_cv[:3, :3] = rot_mat.T
            mat_pose_cv[:3, 3] = -rot_mat.T @ tvec.flatten()
            
            # matrice de correction pour passer de opencv a mitsuba
            # repere source axe des abscisses a droite axe des ordonnees en bas axe de profondeur en avant
            # repere cible axe des abscisses a droite axe des ordonnees en haut axe de profondeur en arriere
            correcteur = np.diag([1, -1, -1, 1])
            mat_pose_mit = mat_pose_cv @ correcteur
            
            # utilisation de la classe de transformation scalaire statique pour eviter le bug de type lors du chargement du dictionnaire
            transform_cam = T(mat_pose_mit)
        except Exception as e:
            print(f"attention (calibration) : {e}")
            
    # initialisation des corrections et echelles par defaut
    corr_d = [0.0, 0.0, 0.0]
    scale_d = 1.0
    corr_a = [0.0, 0.0, 0.0]
    scale_a = 1.0
    corr_g = [0.0, 0.0, 0.0]
    scale_g = 1.0
    
    # lecture des corrections et echelles depuis le fichier json d'optimisation si disponible pour le disque, l'aiguille et la goutte

    if chemin_opti_json and os.path.exists(chemin_opti_json):
        try:
            with open(chemin_opti_json, "r", encoding="utf-8") as f:
                opti_data = json.load(f)
            if "disque" in opti_data:
                corr_d = opti_data["disque"]["correction_XYZ"]
                scale_d = opti_data["disque"]["scale"]
            if "aiguille" in opti_data:
                corr_a = opti_data["aiguille"]["correction_XYZ"]
                scale_a = opti_data["aiguille"]["scale"]
            if "goutte" in opti_data:
                corr_g = opti_data["goutte"]["correction_XYZ"]
                scale_g = opti_data["goutte"]["scale"]
        except Exception:
            pass
    else :
        print("Aucun JSON d'optimisation trouvé. Les valeurs par défaut seront utilisées.")

    # extraction de la position de la camera dans l espace
    vecteur_translation = transform_cam.translation()
    pos_camera = np.array(vecteur_translation).flatten().tolist()

    # chargement de la position triangulee de la source lumineuse
    pos_x_d, pos_y_d, pos_z_d = 0.0, 0.0, 0.0
    if os.path.exists(chemin_calib):
        try:
            with open(chemin_calib, "r", encoding="utf-8") as f:
                calib_data = json.load(f)
            if "lumiere_3D" in calib_data:
                pos_x_d = calib_data["lumiere_3D"][0]
                pos_y_d = calib_data["lumiere_3D"][1]
                pos_z_d = calib_data["lumiere_3D"][2]
        except Exception:
            pass

    # application des corrections de l optimiseur
    final_x_d = pos_x_d + corr_d[0]
    final_y_d = pos_y_d + corr_d[1]
    final_z_d = pos_z_d + corr_d[2]
    
    # correction de l orientation de la camera pour pointer vers le disque 
    cible_disque = [final_x_d, final_y_d, final_z_d]
    transform_cam_orientee = T.look_at(
        origin=pos_camera,
        target=cible_disque,
        up=[0, 1, 0]
    )
    
    # ajout du capteur oriente a la scene mitsuba
    scene_dict["sensor"] = sensor_config(taille_image, fov_y, transform_cam_orientee, spp=SPP)

    # filet de securite anti ecran noir par verification de la profondeur
    print(f"\nPosition Caméra : Z = {pos_camera[2]:.2f} mm")
    print(f"Position Disque : Z = {final_z_d:.2f} mm\n")

    # configuration et positionnement du disque
    scene_dict["disque"] = disque_config(
        rayon_disque=RAYON_DISQUE * scale_d,
        pos_x=final_x_d,
        pos_y=final_y_d,
        pos_z=final_z_d,
        cam_pos=pos_camera
    )
    
    # inclusion conditionnelle de l aiguille et de sa pointe triangulee
    if inclure_aiguille:
        pos_x_a, pos_y_a, pos_z_a = 0.0, 0.0, 0.0
        if os.path.exists(chemin_calib):
            try:
                with open(chemin_calib, "r", encoding="utf-8") as f:
                    calib_data = json.load(f)
                if "aiguille_3D" in calib_data:
                    pos_x_a = calib_data["aiguille_3D"][0]
                    pos_y_a = calib_data["aiguille_3D"][1]
                    pos_z_a = calib_data["aiguille_3D"][2]
            except Exception:
                pass
                
        final_x_a = pos_x_a + corr_a[0]
        final_y_a = pos_y_a + corr_a[1]
        final_z_a = pos_z_a + corr_a[2]

        scene_dict["aiguille"] = aiguille_config(
            diametre_aiguille=DIAMETRE_AIGUILLE,
            hauteur=10.0 * scale_a,
            pos_x=final_x_a,
            pos_y=final_y_a,
            pos_z=final_z_a
        )
        
        if inclure_goutte:
            scene_dict['goutte'] = goutte_config(
                rayon_goutte=RAYON_GOUTTE * scale_g,
                pos_x=final_x_a + corr_g[0], 
                pos_y=final_y_a + corr_g[1], 
                pos_z=final_z_a + corr_g[2] 
            )
        
    return scene_dict

def afficher_modelisation_forward(taille_image, path_to_results, chemin_opti_json=None):
    print("\n--- CONFIGURATION DE LA SCÈNE JUMELLE ---")
    
    inclure_a = input("Voulez-vous inclure l'AIGUILLE ? (o/n) : ").strip().lower() == 'o'
    inclure_g = False
    
    if inclure_a:
        inclure_g = input("Voulez-vous inclure la GOUTTE suspendue ? (o/n) : ").strip().lower() == 'o'
    else:
        print("-> Aiguille absente : la goutte ne peut pas être incluse.")

    scene_dict = scene_final_config(
        taille_image, 
        inclure_aiguille=inclure_a,
        inclure_goutte=inclure_g,
        chemin_opti_json=chemin_opti_json
    )
    
    print("Rendu en cours...")
    img = mi.render(mi.load_dict(scene_dict), spp=SPP)
    
    os.makedirs(path_to_results, exist_ok=True)
    nom_sortie = os.path.join(path_to_results, "goutte_rendu_forward.png")
    mi.util.write_bitmap(nom_sortie, img, write_async=False)

    plt.figure(figsize=(8, 6))
    plt.imshow(img ** (1.0/2.2))
    plt.title("Jumeau Numérique - Rendu Forward")
    plt.axis("off")
    plt.show()

    print(f"Image enregistrée : {nom_sortie}")
