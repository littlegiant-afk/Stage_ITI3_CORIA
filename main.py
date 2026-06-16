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
    
    from modelisation import load_sensor, load_scene

    sensor_count = 6
    radius = 12
    phis = [20.0 * i for i in range(sensor_count)]
    theta = 60.0

    scene = load_scene()

    sensors = [load_sensor(radius, phi, theta) for phi in phis]
    print("Variant active :", mi.variant())
    print("Variants disponibles :", mi.variants())
    images = [mi.render(scene, spp=16, sensor=s.sensors()[0]) for s in sensors]


    fig = plt.figure(figsize=(16, 16))
    fig.subplots_adjust(hspace=0.1, wspace=0.1)
    for i in range(sensor_count):
        ax = fig.add_subplot(2, 3, i + 1).imshow(images[i] ** (1.0 / 2.2))
        plt.axis("off")
    



if __name__ == "__main__":
    main()