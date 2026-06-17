#!/usr/bin/env python3

"""
Ce module contient des fonctions pour calibrer une caméra à partir d'images de damier
et pour corriger la distorsion d'une image.
Il utilise OpenCV pour la détection des coins du damier et le calcul de la matrice de la caméra
et des coefficients de distorsion.
Fonctions : 
    - calibrer_camera : Calibre la caméra à partir d'images de damier.
    - redressement_image : Corrige la distorsion d'une image.
"""

import os
import glob
import time
import cv2
import numpy as np
import rawpy
from constantes.constantes import CRITERE

def calibrer_camera(images_path, chessboard_size, critere=CRITERE, verification=False):
    """
    Calibre la caméra à partir d'images de damier.
    Args:
        images_path (str): Chemin vers le dossier contenant les images CR2.
        chessboard_size (tuple): Nombre de coins intérieurs du damier (colonnes, lignes).
    """

    # Points 3D du damier
    objp = np.zeros(
        (chessboard_size[0] * chessboard_size[1], 3),
        np.float32
    )
    objp[:, :2] = np.mgrid[
        0:chessboard_size[0],
        0:chessboard_size[1]
    ].T.reshape(-1, 2)

    objpoints = []
    imgpoints = []
    taille_image = None

    # Recherche des CR2
    images = (
        glob.glob(os.path.join(images_path, "*.CR2"))
        + glob.glob(os.path.join(images_path, "*.cr2"))
    )
    if len(images) == 0:
        raise FileNotFoundError(
            f"Aucune image CR2 trouvée dans le dossier '{images_path}'"
        )

    print(f"\n{len(images)} image(s) trouvée(s)")

    numero_image = 1

    for fname in images:
        print("\n------------------------------------------")

        print(f"Traitement n°{numero_image} : {os.path.basename(fname)}")
        numero_image += 1

        t0 = time.time()

        print("\nCalibration en cours...")

        try:
            with rawpy.imread(fname) as raw:
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    half_size=True
                )

        except Exception as e:
            print(f"Erreur lecture : {e}")
            continue

        # Obtention du temps de traitement
        t1 = time.time()
        print(f" -> Temps de lecture : {t1 - t0:.2f} secondes")


        # rawpy renvoie du RGB
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Obligé sinon ça prend du temps pour détecter l'échiquier
        gray = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)

        if taille_image is None:
            taille_image = gray.shape[::-1]

        # Détection plus robuste
        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        ret, corners = cv2.findChessboardCorners(
            gray,
            chessboard_size,
            flags
        )

        # Temps de traitement pour la détection
        print(f" -> Temps de détection : {time.time() - t1:.2f} secondes")

        if not ret:
            print(" -> Échiquier non détecté")
            continue

        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            critere
        )

        objpoints.append(objp)
        imgpoints.append(corners)

        print(" -> Échiquier détecté")

    # Vérification du nombre d'images valides
    if len(objpoints) < 5 and verification:
        raise RuntimeError(
            f"Seulement {len(objpoints)} image(s) valide(s). "
            "Il en faut idéalement au moins 10."
        )

    ret, matrice, distorsion, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        taille_image,
        None,
        None
    )

    return ret, matrice, distorsion, rvecs, tvecs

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
