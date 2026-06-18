import mitsuba as mi
import drjit as dr
import os
import glob
import numpy as np
from matplotlib import pyplot as plt
from core.scene import scene_final_config
from core.calibration import normalisation_image

def rendering_inversed(chemin):
    
    scene_dict = scene_final_config(integrateur=True)
    
    # Eviter la casse
    if "to_world" not in scene_dict["goutte"]:
        scene_dict["goutte"]["to_world"] = mi.Transform4f.translate([0.0, 0.0, 0.0])

    scene = mi.load_dict(scene_dict)

    image_ref = normalisation_image(chemin, 200)

    # Duplication canaux
    if len(image_ref.shape) == 2:
        image_ref = np.stack([image_ref, image_ref, image_ref], axis=-1)
        
    image_ref_tensor = mi.TensorXf(image_ref)
    params = mi.traverse(scene)

    cle = "goutte.to_world"

    opt = mi.ad.Adam(lr=0.01)
    
    translation = mi.Vector3f(0.0, 0.0, 0.0)
    
    opt["translation"] = translation

    nb_iterations = 50
    historique = []

    print(f"Début de la descente de gradient ({nb_iterations} itérations)...")

    for i in range(nb_iterations):
        
        # Recalcule la matrice à partir du vecteur mis à jour par l'optimiseur
        params[cle] = mi.Transform4f.translate(opt["translation"])
        
        params.update() 

        image_virtuelle = mi.render(scene, params, spp=64, seed=i)

        # Calcul erreur
        # print(image_virtuelle)
        # (200, 200, 3)
        loss = dr.mean(dr.sqr(image_virtuelle - image_ref_tensor))

        dr.backward(loss)

        opt.step()

        # print(type(dr.ravel(loss)))
        historique.append(dr.ravel(loss))

        # Suivi 5 itérations
        if i % 5 == 0:
            print(f"Iteration {i} | Loss: {loss} | Déplacement Z actuel: {opt['translation'][2][0]:.4f}")

    print("Optimisation terminée !")

    params[cle] = mi.Transform4f.translate(opt["translation"])
    params.update()
    
    image_finale = mi.render(scene, spp=128)

    # Affichage des résultats
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    # print(historique)
    plt.plot(historique)
    plt.title("Décroissance de la Loss")
    plt.xlabel("Itérations")
    
    plt.subplot(1, 2, 2)
    plt.imshow(image_finale ** (1.0 / 2.2)) # Application du gamma pour l'affichage
    plt.title("Rendu Virtuel Final Calibré")
    plt.axis("off")
    plt.show()
    
    print(f"Position finale optimisée (Translation) : {opt['translation']}")

    mi.util.write_bitmap("resultats/goutte_modelisee.png", image_finale, write_async=False)
