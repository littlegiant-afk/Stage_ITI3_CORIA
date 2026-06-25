import mitsuba as mi

from constantes.constantes import VARIANT, INTENSITE_LUMIERE, IOR_AIR, IOR_EAU, \
                                  POSITION_AIGUILLE_Y, POSITION_AIGUILLE_Z, \
                                  FOCAL, DISTANCE_FOCUS, RADIUS, POSITION_CAMERA_Z, \
                                  POSITION_AIGUILLE_X, POSITION_GOUTTE_Z, POSITION_DISQUE_Z, \
                                  RAYON_GOUTTE, RAYON_DISQUE, DIAMETRE_AIGUILLE, SPP

mi.set_variant(VARIANT)

from mitsuba import ScalarTransform4f as T

mi.set_variant(VARIANT)

def scene_config():
    return {
        'type': 'scene',
        'integrator': {'type': 'path'},
        'light_fond': {
            'type': 'constant',
            'radiance': {'type': 'rgb', 'value': [1.0, 1.0, 1.0]}
        }
    }

def sensor_config(taille_image, focal, distance_focus, radius, position_camera, position_goutte,
                  spp=SPP):
    return {
        "type": "perspective",
        "fov_axis": "y",
        "fov": focal,
        "near_clip": 0.001,
        "far_clip": 10.0,
        "to_world": T().look_at(
            origin=[0, 0, position_camera],
            target=[0, 0, position_goutte],
            up=[0, 1, 0]
        ),
        "film": {
            "type": "hdrfilm",
            "width": taille_image[0],
            "height": taille_image[1],
            "rfilter": {"type": "gaussian"},
            'sample_border': True
        },
        "sampler": {
            "type": "independent",
            "sample_count": spp
        }
    }

def goutte_config(rayon_goutte, position_z, ior_eau=IOR_EAU, ior_air=IOR_AIR):
    return {
        "type": "sphere",
        "radius": rayon_goutte,
        "to_world": T().translate([0.0, 0.0, position_z]),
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
                "value": [intensite_lumiere, intensite_lumiere, intensite_lumiere]
            }
        }
    }

def aiguille_config(diametre_aiguille, position_aiguille_Y,
                    position_aiguille_Z, position_aiguille_X, hauteur=100):
    return {
        "type": "cylinder",
        "radius": diametre_aiguille / 2,
        "p0": [position_aiguille_X, position_aiguille_Y - 0.1, position_aiguille_Z],  
        "p1": [position_aiguille_X, position_aiguille_Y + hauteur, position_aiguille_Z],
        "to_world": T(),
        "bsdf": {
            "type": "diffuse",
            "reflectance": {"type": "rgb", "value": [0.0, 0.0, 0.0]}
        }
    }

def scene_final_config(taille_image, integrateur=False):
    scene_dataframe = scene_config()

    if integrateur:
        scene_dataframe['integrator'] = {
            'type': 'prb_projective',
            'sppi': 0
            }

    scene_dataframe['camera'] = sensor_config(
            taille_image,
            focal=FOCAL, distance_focus=DISTANCE_FOCUS,
            radius=RADIUS, position_camera=POSITION_CAMERA_Z,
            position_goutte=POSITION_GOUTTE_Z
            )
    
    # scene_dataframe['goutte'] = goutte_config(RAYON_GOUTTE, POSITION_GOUTTE_Z)
    # scene_dataframe['disque'] = disque_config(RAYON_DISQUE, POSITION_DISQUE_Z)
    
    scene_dataframe['aiguille'] = aiguille_config(
            diametre_aiguille=DIAMETRE_AIGUILLE,
            position_aiguille_Y=POSITION_AIGUILLE_Y,
            position_aiguille_Z=POSITION_AIGUILLE_Z,
            position_aiguille_X=POSITION_AIGUILLE_X
        )

    return scene_dataframe
