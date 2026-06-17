import time
from core.calibration import calibrer_camera
from constantes.constantes import CHESSBOARD_SIZE, PATH_TO_IMAGES, TIME


def afficher_calibration():
    """
    Affiche les résultats de la calibration de la caméra.
    """
    ret, matrice, distorsion, rvecs, tvecs = calibrer_camera(
        images_path=PATH_TO_IMAGES,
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
