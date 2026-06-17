import time
from core.calibration import calibrer_camera
from constantes.constantes import CHESSBOARD_SIZE, TIME,\
                                  VARIANT, FOCAL, DISTANCE_FOCUS, RADIUS,\
                                  POSITION_CAMERA_Z, POSITION_AIGUILLE_Z, POSITION_GOUTTE_Z, POSITION_DISQUE_Z,\
                                  RAYON_GOUTTE, RAYON_DISQUE, DIAMETRE_AIGUILLE, SPP
import mitsuba as mi
from matplotlib import pyplot as plt

def afficher_calibration(path_to_images):
    """
    Affiche les résultats de la calibration de la caméra.
    """
    ret, matrice, distorsion, rvecs, tvecs = calibrer_camera(
        images_path=path_to_images,
        chessboard_size=CHESSBOARD_SIZE
    )

    print(f"\nCalibration terminée en {time.time() - TIME:.2f} secondes\n")


    print(f"Erreur RMS : {ret}")
    print("\nMatrice caméra :")
    print(matrice)

    print("\nCoefficients de distorsion :")
    print(distorsion)

    with open("calibration.txt", "w") as f:
        f.write(f"Erreur RMS : {ret}\n")
        f.write("\nMatrice caméra :\n")
        f.write(str(matrice))
        f.write("\n\nCoefficients de distorsion :\n")
        f.write(str(distorsion))

    print("\nCalibration sauvegardée dans 'calibration.txt'")
    print("\n######### FIN CALIBRATION #########\n")

def afficher_modelisation():
    """
    Affiche les résultats de la modélisation de la scène.
    """
    mi.set_variant(VARIANT)  # Variante de Mitsuba à utiliser
    
    from core.modelisation import scene_config, sensor_config, goutte_config, disque_config, aiguille_config

    scene_dataframe = scene_config()

    scene_dataframe['camera'] = sensor_config(focal=FOCAL, distance_focus=DISTANCE_FOCUS, radius=RADIUS, position_camera=POSITION_CAMERA_Z, position_goutte=POSITION_GOUTTE_Z)
    scene_dataframe['goutte'] = goutte_config(RAYON_GOUTTE, POSITION_GOUTTE_Z)
    scene_dataframe['disque'] = disque_config(RAYON_DISQUE, POSITION_DISQUE_Z)
    scene_dataframe['aiguille'] = aiguille_config(DIAMETRE_AIGUILLE, POSITION_AIGUILLE_Z, RAYON_GOUTTE)
    scene = mi.load_dict(scene_dataframe) # A exécuter qu'une seule fois, car sinon cela créer plusieurs scènes différentes

    img = mi.render(scene, spp=SPP)

    mi.util.write_bitmap("resultats/goutte_modelisee.png", img, write_async=False)

    plt.imshow(img ** (1.0/2.2))
    plt.axis("off")
    plt.show()
