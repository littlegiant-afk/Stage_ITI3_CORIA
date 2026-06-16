import mitsuba as mi

def load_scene():
    T = mi.Transform4f
    
    return mi.load_dict({
        'type': 'scene',

        'integrator': {'type': 'path'},

        'light': {'type': 'constant'},
        'teapot': {
            'type': 'ply',
            'filename': './teapot.ply',
            'to_world': T().translate([0, 0, -1.5]),
            'bsdf': {
                'type': 'diffuse',
                'reflectance': {'type': 'rgb', 'value': [0.1, 0.2, 0.3]},
            },
        },
    })

def load_sensor(r, phi, theta):

    T = mi.Transform4f

    origin = T().rotate([0, 0, 1], phi).rotate([0, 1, 0], theta) @ mi.ScalarPoint3f([0, 0, r])

    scene_dict = {
        'type': 'scene',

        'sensor': {
            'type': 'perspective',
            'fov': 35.0,

            'to_world': T().look_at(
                origin=origin,
                target=[0, 0, 0],
                up=[0, 0, 1]
            ),

            'sampler': {
                'type': 'independent',
                'sample_count': 16
            },

            'film': {
                'type': 'hdrfilm',
                'width': 256,
                'height': 256,
                'rfilter': {
                    'type': 'tent'
                },
                'pixel_format': 'rgb',
            },
        }
    }

    return mi.load_dict(scene_dict)