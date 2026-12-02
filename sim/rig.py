"""Tobinome sensor rig for CARLA 1.0, shared by the capture and test scripts.

Coordinates are CARLA/UE: x forward, y right, z up, meters, relative to the ego actor origin.
Fisheye cameras use an explicit Kannala-Brandt model so the pipeline knows the exact intrinsics:
r_px = f * theta_d, theta_d = theta * (1 + k0 th^2 + k1 th^4 + k2 th^6 + k3 th^8) (same as OpenCV fisheye k1..k4).
"""
import math

import carla

# carla defaults for kannala_brandt; kept explicit so calib.json matches the render
KB_COEFFS = [0.0831, 0.0111, 0.0086, 0.0009]

# two-wheelers shipped with carla 1.0 (vespa is the closest to hanoi scooters)
TWO_WHEELERS = ['vehicle.vespa.zx125', 'vehicle.yamaha.yzf', 'vehicle.kawasaki.ninja',
                'vehicle.harley-davidson.low_rider', 'vehicle.bh.crossbike',
                'vehicle.diamondback.century', 'vehicle.gazelle.omafiets']


# the chase view: meters behind the car's origin, meters up, pitch and horizontal field of view in degrees.
# CHASE frames the car like Tesla's Reality View (measured on Tesla's own footage, 29/11/2026: the car takes about
# 8% of the image width); NEAR is the view of the datasets recorded before that (the car takes 24%)
CHASE = (14.5, 6.3, -16.0, 85.0)
NEAR = (7.0, 4.5, -22.0, 75.0)
# the rig cameras, and the instance mask blueprint of each kind (rig_spec masks=True)
RIG = ['fish_front', 'fish_rear', 'fish_left', 'fish_right', 'stereo_l', 'front_main', 'side_left', 'side_right',
       'rear_wide']
INSTANCE = {'sensor.camera.rgb_fisheye': 'sensor.camera.instance_segmentation_fisheye',
            'sensor.camera.rgb': 'sensor.camera.instance_segmentation'}


def random_view(rng):
    # a chase view from the band the virtual camera may take (docs/progress/m4_objects.md 5.4): anywhere around
    # the car, 2-11 m up, 4-15 m away, looking at the road 0-10 m ahead of the car's origin; as (back, up, pitch,
    # fov, yaw) for orbit() in rig_spec
    back, up, ahead = rng.uniform(4.0, 15.0), rng.uniform(2.0, 11.0), rng.uniform(0.0, 10.0)
    return back, up, -math.degrees(math.atan2(up, back + ahead)), rng.uniform(75.0, 90.0), rng.uniform(0.0, 360.0)


def kb_focal_px(width, fov_deg, k=KB_COEFFS):
    # focal length that puts theta = fov/2 on the left/right image border
    th = math.radians(fov_deg / 2.0)
    th_d = th * (1 + k[0] * th ** 2 + k[1] * th ** 4 + k[2] * th ** 6 + k[3] * th ** 8)
    return (width / 2.0) / th_d


def pinhole_focal_px(width, fov_deg):
    return (width / 2.0) / math.tan(math.radians(fov_deg / 2.0))


def rig_spec(bbox, fisheye_res=(1280, 720), fisheye_fov=190.0, face_size=0, stereo_res=(1280, 720),
             baseline=0.12, drone_res=(1024, 576), topdown_res=(800, 800), ceiling=False, pinholes=False,
             chase_yaw=0.0, chase_reverse=False, chase=CHASE, near=False, views=(), masks=False, profile=None,
             profile_test=()):
    """Return {name: spec}; bbox = ego.bounding_box (its center is not at the actor origin).

    views: more chase views of the same scene (random_view), drone_v<k>_gt with drone_v<k>_inst. masks: the
    instance mask of every rig camera, <camera>_inst. profile: the post-process profile of the target views
    (carla's default is AutomotiveHDR, with lens flare, bloom and sensor noise); profile_test: the straight view
    once more with each of these profiles, drone_gt_<profile>, to compare them.

    pinholes: the sharp cameras of the 9-camera rig next to the fisheyes and stereo_l (front_main, side_left,
    side_right, rear_wide). chase_yaw: the chase/drone view orbited around the car by this many degrees, outwards of
    a turn (-20 for a left turn); chase_reverse: the view when reversing, still behind the car but higher and
    looking steeply down, the tail near the middle of the image. chase: the view itself, see CHASE; near: also
    record the NEAR view of the same scene (drone_near_gt and its instance mask).
    ceiling: add the sensors of the sensor ceiling test (pipeline/ceiling.py): 4 roofline fisheyes, the pinholes,
    the turning and reversing chase views and a ground-truth depth twin (<name>_depth) of every camera."""
    c, ext = bbox.location, bbox.extent
    fw, fh = fisheye_res
    f = kb_focal_px(fw, fisheye_fov)
    fisheye = {'type': 'sensor.camera.rgb_fisheye', 'w': fw, 'h': fh, 'model': 'kannala_brandt',
               'fx': f, 'fy': f, 'cx': fw / 2.0, 'cy': fh / 2.0, 'D': list(KB_COEFFS), 'fov': fisheye_fov,
               'attrs': {'camera_model': 'kannala_brandt', 'fov': str(fisheye_fov), 'face_size': str(face_size),
                         'fx': str(f / fw), 'fy': str(f / fh), 'cx': '0.5', 'cy': '0.5',
                         'k0': str(KB_COEFFS[0]), 'k1': str(KB_COEFFS[1]),
                         'k2': str(KB_COEFFS[2]), 'k3': str(KB_COEFFS[3])}}

    def pinhole(w, h, fov):
        fp = pinhole_focal_px(w, fov)
        return {'type': 'sensor.camera.rgb', 'w': w, 'h': h, 'model': 'pinhole', 'fov': fov,
                'fx': fp, 'fy': fp, 'cx': w / 2.0, 'cy': h / 2.0, 'D': [], 'attrs': {'fov': str(fov)}}

    sw, sh = stereo_res
    b = baseline / 2.0
    tf = carla.Transform
    loc = carla.Location
    rot = carla.Rotation
    def orbit(back, up, pitch, fov, yaw=chase_yaw):
        # a chase view behind and above the car, orbited around it by yaw
        a = math.radians(yaw)
        return dict(pinhole(*drone_res, fov), tf=tf(loc(x=-back * math.cos(a), y=-back * math.sin(a), z=up),
                                                    rot(pitch=pitch, yaw=yaw)))
    view, old = orbit(*chase), orbit(*NEAR)
    if chase_reverse:
        # reversing: 8 m behind, 7.5 m up, 50 degrees down, which shows the road from about 5 m behind the tail
        view = dict(pinhole(*drone_res, NEAR[3]), tf=tf(loc(x=-8.0, z=7.5), rot(pitch=-50)))
    spec = {
        'fish_front': dict(fisheye, tf=tf(loc(x=c.x + ext.x + 0.05, z=0.6), rot(pitch=-25))),
        'fish_rear': dict(fisheye, tf=tf(loc(x=c.x - ext.x - 0.05, z=0.9), rot(pitch=-25, yaw=180))),
        'fish_left': dict(fisheye, tf=tf(loc(x=c.x + ext.x * 0.45, y=c.y - ext.y - 0.1, z=1.05), rot(pitch=-50, yaw=-90))),
        'fish_right': dict(fisheye, tf=tf(loc(x=c.x + ext.x * 0.45, y=c.y + ext.y + 0.1, z=1.05), rot(pitch=-50, yaw=90))),
        'stereo_l': dict(pinhole(sw, sh, 90.0), tf=tf(loc(x=0.6, y=-b, z=1.35))),
        'stereo_r': dict(pinhole(sw, sh, 90.0), tf=tf(loc(x=0.6, y=b, z=1.35))),
        # ground-truth depth seen from the left stereo camera, to score the stereo matcher
        'stereo_depth': dict(pinhole(sw, sh, 90.0), type='sensor.camera.depth', tf=tf(loc(x=0.6, y=-b, z=1.35))),
        # ground-truth targets: the chase/drone view (+ its instance mask) and a straight-down view for bev checks
        'drone_gt': view,
        'drone_inst': dict(view, type='sensor.camera.instance_segmentation'),
        'topdown_gt': dict(pinhole(*topdown_res, 90.0), tf=tf(loc(z=12.0), rot(pitch=-90))),
    }
    if pinholes or ceiling:
        # a narrow camera behind the windshield, like the main front camera of production cars: sharp far ahead,
        # where the low fisheyes stretch the most; for turning and reversing, wide cameras on the b-pillars turned
        # 30 degrees forward (as on a tesla) and above the rear plate tilted 15 degrees down (stereo_l is the wide
        # one in front). Sensor ceiling of these aims against side-facing and level ones: docs/progress/m3.md
        rear = loc(x=c.x - ext.x - 0.05, z=1.0)
        spec['front_main'] = dict(pinhole(1920, 1080, 50.0), tf=tf(loc(x=0.6, z=1.35)))
        spec['side_left'] = dict(pinhole(1280, 720, 90.0), tf=tf(loc(x=c.x, y=c.y - ext.y - 0.05, z=1.2), rot(yaw=-60)))
        spec['side_right'] = dict(pinhole(1280, 720, 90.0), tf=tf(loc(x=c.x, y=c.y + ext.y + 0.05, z=1.2), rot(yaw=60)))
        spec['rear_wide'] = dict(pinhole(1280, 720, 90.0), tf=tf(rear, rot(pitch=-15, yaw=180)))
    if near or ceiling:
        spec['drone_near_gt'] = old
        spec['drone_near_inst'] = dict(old, type='sensor.camera.instance_segmentation')
    if ceiling:
        # 3 cm above the model 3 roof (heights measured with a depth camera looking straight down): windshield
        # header, the beam behind the glass roof (where a shark fin sits) and the roof rails over the b-pillars
        spec.update({
            'roof_front': dict(fisheye, tf=tf(loc(x=0.15, z=1.40), rot(pitch=-20))),
            'roof_rear': dict(fisheye, tf=tf(loc(x=-0.55, z=1.47), rot(pitch=-20, yaw=180))),
            'roof_left': dict(fisheye, tf=tf(loc(x=-0.2, y=-0.6, z=1.42), rot(pitch=-30, yaw=-90))),
            'roof_right': dict(fisheye, tf=tf(loc(x=-0.2, y=0.6, z=1.42), rot(pitch=-30, yaw=90))),
        })
        spec.update({n + '_depth': dict(s, type='sensor.camera.depth_fisheye')
                     for n, s in spec.items() if s['model'] == 'kannala_brandt'})
        # a narrow rear camera, tried against rear_wide (it added little)
        spec['rear_main'] = dict(pinhole(1920, 1080, 50.0), tf=tf(rear, rot(yaw=180)))
        # the near chase views of the 9-camera dataset besides the straight one: a left turn and reversing
        spec['drone_l20_gt'] = orbit(*NEAR, yaw=-20)
        spec['drone_rev_gt'] = dict(old, tf=tf(loc(x=-8.0, z=7.5), rot(pitch=-50)))
        spec.update({n.replace('_gt', '') + '_depth': dict(spec[n], type='sensor.camera.depth')
                     for n in ('drone_gt', 'drone_near_gt', 'drone_l20_gt', 'drone_rev_gt')})
        spec.update({n + '_depth': dict(spec[n], type='sensor.camera.depth')
                     for n in ('front_main', 'rear_main', 'rear_wide', 'side_left', 'side_right')})
    for k, v in enumerate(views):
        spec['drone_v%d_gt' % k] = orbit(*v)
        spec['drone_v%d_inst' % k] = dict(spec['drone_v%d_gt' % k], type='sensor.camera.instance_segmentation')
    if masks:
        spec.update({n + '_inst': dict(spec[n], type=INSTANCE[spec[n]['type']]) for n in RIG if n in spec})
    targets = [n for n in spec if n.startswith('drone') and n.endswith('_gt')]
    for p in profile_test:
        spec['drone_gt_' + p] = dict(spec['drone_gt'], attrs={**spec['drone_gt']['attrs'], 'post_process_profile': p})
    if profile:
        # a copy of the attributes: the instance mask twins share the dict and have no such attribute
        for n in targets:
            spec[n] = dict(spec[n], attrs={**spec[n]['attrs'], 'post_process_profile': profile})
    return spec


def make_blueprint(lib, name, spec):
    bp = lib.find(spec['type'])
    bp.set_attribute('image_size_x', str(spec['w']))
    bp.set_attribute('image_size_y', str(spec['h']))
    bp.set_attribute('role_name', name)
    for k, v in spec['attrs'].items():
        bp.set_attribute(k, v)
    return bp


def calib_entry(spec):
    # json-friendly intrinsics and extrinsics (ue matrix: ego <- camera)
    t = spec['tf']
    return {'type': spec['type'], 'model': spec['model'], 'width': spec['w'], 'height': spec['h'],
            'fov': spec['fov'], 'fx': spec['fx'], 'fy': spec['fy'], 'cx': spec['cx'], 'cy': spec['cy'],
            'D': spec['D'],
            'location': [t.location.x, t.location.y, t.location.z],
            'rotation_pyr': [t.rotation.pitch, t.rotation.yaw, t.rotation.roll],
            'ego_from_cam': [list(r) for r in t.get_matrix()]}
