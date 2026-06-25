import rawpy
import cv2
import numpy as np

def redressement_image(image, matrice, distorsion):
    """
    Corrige la distorsion d'une image.
    Args:
        image (numpy.ndarray): Image à corriger.
        matrice (numpy.ndarray): Matrice de la caméra.
        distorsion (numpy.ndarray): Coefficients de distorsion.
    Returns:
        numpy.ndarray: Image corrigée.
    """
    new_matrice, _ = cv2.getOptimalNewCameraMatrix(
        matrice,
        distorsion,
        (image.shape[1], image.shape[0]),
        1,
        (image.shape[1], image.shape[0])
    )
    return cv2.undistort(image, matrice, distorsion, None, new_matrice)

def obtenir_image(fname):

    with rawpy.imread(fname) as raw:

            img_rgb = raw.postprocess(
                    use_camera_wb=True,
                    half_size=True
                )

    return img_rgb

def obtenir_taille(image, largeur_voulue = 512):
    
    hauteur_img, largeur_img, _ = np.shape(image)
    hauteur_voulue = hauteur_img * largeur_voulue // largeur_img

    return largeur_voulue, hauteur_voulue
