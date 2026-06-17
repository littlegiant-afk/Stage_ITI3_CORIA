#!/usr/bin/env python

# from affichage import afficher_calibration
import mitsuba as mi
from matplotlib import pyplot as plt

def main():
    """
    Point d'entrée du programme.
    Calibre la caméra à partir d'images de damier et affiche les résultats.
    """
    # afficher_calibration()

    mi.set_variant("scalar_rgb")
    
    from core.modelisation import scene_config, sensor_config, goutte_config, disque_config, aiguille_config

    scene_dataframe = scene_config()

    scene_dataframe['sensor'] = sensor_config(focal=50, distance_focus=450, radius=1.5, position_z=0)
    scene_dataframe['goutte'] = goutte_config(2, 30)
    scene_dataframe['disque'] = disque_config(50, 400)
    scene = mi.load_dict(scene_dataframe) # A exécuter qu'une seule fois, car sinon cela créer plusieurs scènes différentes

    img = mi.render(scene, spp=64)

    from matplotlib import pyplot as plt

    plt.imshow(img ** (1.0/2.2))
    plt.axis("off")
plt.show()
    



if __name__ == "__main__":
    main()