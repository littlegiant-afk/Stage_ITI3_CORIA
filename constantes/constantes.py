from time import time
import cv2

CHESSBOARD_SIZE = (5, 3)
PATH_TO_IMAGES = "./images"
CRITERE = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30, 
        0.001
    )   
TIME = time()
DIAMETRE_AIGUILLE = 1  # Diamètre de l'aiguille en mm
