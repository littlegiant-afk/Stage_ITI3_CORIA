
import json
import mitsuba as mi
from constantes.constantes import VARIANT

def rendre_3d():

    with open("./resultats/scene.json", "r", encoding="utf-8") as file:
        scene_dict = json.load(file)

    mi.set_variant(VARIANT)

    scene = mi.load_dict(scene_dict)

    params = mi.traverse(scene)

    key = 'radius'

    image_ref = mi.render(scene, spp=512)

    # Preview the reference image
    mi.util.convert_to_bitmap(image_ref)
