import mitsuba as mi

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

        # 'aiguille': { ... },
    }

def sensor_config(focal, distance_focus, radius, position_z):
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
                origin=[0,0, position_z],
                target=[0, 0, 1],
                up=[0, 1, 0]
            ),
            "film": {
                "type": "hdrfilm",
                "width": 200,
                "height": 200,
                "rfilter": {"type": "gaussian"},
            },
            "sampler": {
                "type": "multijitter",
                "sample_count": 128
            }
        }

def goutte_config(rayon_goutte, position_z):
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
            "bsdf": { "type": "dielectric", "int_ior": 1.5, "ext_ior": 1.0 }
        }

def disque_config(rayon_disque, position_z):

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
              "value": [10.0, 10.0, 10.0] # Puissance de la lumière
          }
      }
  }

def aiguille_config(diametre_aiguille):
    """
    Retourne le dictionnaire de configuration de l'aiguille.
    """
    return {
        "type": "cylinder",
        "radius": diametre_aiguille / 2,
        "length": "5mm",
        "to_world": T().translate([0, 0, 0])
    }