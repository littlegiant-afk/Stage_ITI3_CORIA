import mitsuba as mi
from constantes.constantes import VARIANT
mi.set_variant(VARIANT)  # Variante de Mitsuba à utiliser
from mitsuba import ScalarTransform4f as T
import json
from constantes.constantes import HAUTEUR_IMAGE, INTENSITE_LUMIERE, IOR_AIR, IOR_EAU,\
                                  LARGEUR_IMAGE, POSITION_AIGUILLE_Y, POSITION_AIGUILLE_Z, SPP,\
                                  FOCAL, DISTANCE_FOCUS, RADIUS,\
                                  POSITION_CAMERA_Z, POSITION_AIGUILLE_Z,\
                                  POSITION_GOUTTE_Z, POSITION_DISQUE_Z,\
                                  RAYON_GOUTTE, RAYON_DISQUE, DIAMETRE_AIGUILLE, SPP


def scene_config():
    """
    Retourne la configuration de base de la scène (Intégrateur et Éclairage par défaut).
    """
    return {
        'type': 'scene',

        # Intégrateur de chemin (Path Tracer)
        'integrator': {
            'type': 'path'
        },

        # Fond de la scène
        'light_fond': {
            'type': 'constant',
            'radiance': {'type': 'rgb', 'value': [0, 0, 0]}
        }
    }

def sensor_config(focal, distance_focus, radius, position_camera, position_goutte,
                    spp=SPP, largeur_image=LARGEUR_IMAGE, hauteur_image=HAUTEUR_IMAGE):
    """
    Calcule la position de la caméra et retourne le dictionnaire de configuration du Sensor.
    """
    # Calcul de la position de la caméra (origine du rayon) à partir des angles

    return {
            "type": "thinlens",
            "focal_length": f"{focal}mm",
            "focus_distance": distance_focus,
            "aperture_radius" : radius,
            "to_world": T().look_at(
                origin=[0,0, position_camera],
                target=[0, 0, position_goutte],
                up=[0, 1, 0]
            ),
            "film": {
                "type": "hdrfilm",
                "width": largeur_image,
                "height": hauteur_image,
                "rfilter": {"type": "gaussian"},
            },
            "sampler": {
                "type": "multijitter",
                "sample_count": spp
            }
        }

def goutte_config(rayon_goutte, position_z, ior_eau=IOR_EAU, ior_air=IOR_AIR):
    """
    Retourne le dictionnaire de configuration de la goutte.
    """
    return {
            "type": "sphere",
            "radius": rayon_goutte,
            "to_world": mi.ScalarTransform4f.translate([0, 0, position_z]),
            #"emitter": {
            #"type": "area",
            #"radiance": {
            #    "type": "rgb",
            #    "value": [10.0, 10.0, 10.0]
            #}
            #}
            "bsdf": {
                "type": "dielectric",
                "int_ior": ior_eau,
                "ext_ior": ior_air
                }
        }

def disque_config(rayon_disque, position_z, intensite_lumiere=INTENSITE_LUMIERE):

    matrice_position = T().look_at(
            origin=[0, 0, position_z],
            target=[0, 0, 0],
            up=[0, 1, 0]
        )

    matrice_echelle = T().scale([rayon_disque, rayon_disque, 1.0])

    transform_totale = matrice_position @ matrice_echelle

    return {
        "type": "disk",
        "to_world": transform_totale,
        "emitter": {
            "type": "area",
            "radiance": {
                "type": "rgb",
                "value": [intensite_lumiere, intensite_lumiere, intensite_lumiere] # Puissance de la lumière
            }
        }
    }

def aiguille_config(diametre_aiguille, hauteur=100, position_aiguille_Y=POSITION_AIGUILLE_Y, position_aiguille_Z=POSITION_AIGUILLE_Z):
    """
    Retourne le dictionnaire de configuration de l'aiguille.
    """
    return {
        "type": "cylinder",
        "radius": diametre_aiguille / 2,
        "p0": [0, position_aiguille_Y, position_aiguille_Z],  
        "p1": [0, position_aiguille_Y + hauteur, position_aiguille_Z],
        "bsdf": {
            "type": "diffuse",
            "reflectance": {
                "type": "rgb",
                "value": [0.0, 0.0, 0.0] # Noir opaque pour bloquer le fond lumineux
            }
        }
    }

def scene_final_config(path_to_results):

    mi.set_variant(VARIANT)  # Variante de Mitsuba à utiliser

    from core.scene import scene_config, sensor_config,\
                                  goutte_config, disque_config, aiguille_config

    scene_dataframe = scene_config()

    scene_dataframe['camera'] = sensor_config(focal=FOCAL, distance_focus=DISTANCE_FOCUS,
                                              radius=RADIUS, position_camera=POSITION_CAMERA_Z,
                                              position_goutte=POSITION_GOUTTE_Z)
    scene_dataframe['goutte'] = goutte_config(RAYON_GOUTTE, POSITION_GOUTTE_Z)
    scene_dataframe['disque'] = disque_config(RAYON_DISQUE, POSITION_DISQUE_Z)
    scene_dataframe['aiguille'] = aiguille_config(DIAMETRE_AIGUILLE,
                                                  POSITION_AIGUILLE_Z, RAYON_GOUTTE)
    scene_dataframe.update()

    # A exécuter qu'une seule fois, car sinon cela créer plusieurs scènes différentes
    scene = mi.load_dict(scene_dataframe)

    img = mi.render(scene, spp=SPP)

    mi.util.write_bitmap(f"{path_to_results}/goutte_modelisee.png", img, write_async=False)
    
    return mi.render(scene, spp=SPP)
