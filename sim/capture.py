"""Record a synchronized Tobinome rig sequence from CARLA 1.0.

Output: <out>/<camera>/<frame>.jpg (instance masks as .png), calib.json (intrinsics + ego_from_cam),
poses.csv (ego pose per frame), actors.csv (other vehicles/walkers per frame, for 3D proxies) and
static_vehicles.csv (vehicles parked as part of the map, which are not actors; written once).

Static objects (poles, signs, trees...) that come between the drone camera and the ego are hidden for the
rest of the sequence, so the ground-truth view is not blocked; poses.csv column `occluded` marks frames
whose ground truth still had such an object (or a building) in front of the camera.
"""
import argparse
import csv
import json
import os
import queue
import random
import re
from concurrent.futures import ThreadPoolExecutor

import carla
import cv2
import numpy as np

from rig import CHASE, TWO_WHEELERS, calib_entry, make_blueprint, random_view, rig_spec

# static labels that may be hidden, and labels that can only be reported
HIDEABLE = ['Poles', 'TrafficSigns', 'TrafficLight', 'Vegetation', 'Static', 'Dynamic', 'Fences', 'Walls', 'Other']
BLOCKING = ['Buildings']
# parked vehicles baked into the map
PARKED = ['Car', 'Truck', 'Bus', 'Motorcycle', 'Bicycle']
# weathers besides carla's presets: a carla preset and the fields changed on it. Fog, and a low morning sun from the
# east (the sunset presets have it at 15 degrees in the west); no night (the fisheyes' exposure is fixed)
CUSTOM_WEATHER = {
    'FogNoon': ('CloudyNoon', dict(fog_density=40.0, fog_distance=25.0, fog_falloff=0.4, wetness=20.0)),
    'DenseFogNoon': ('CloudyNoon', dict(fog_density=75.0, fog_distance=8.0, fog_falloff=1.0, wetness=30.0)),
    'FogMorning': ('CloudySunset', dict(fog_density=30.0, fog_distance=30.0, fog_falloff=0.4, sun_azimuth_angle=90.0,
                                        sun_altitude_angle=10.0)),
    'Morning': ('ClearSunset', dict(sun_azimuth_angle=90.0, sun_altitude_angle=10.0)),
    'WetMorning': ('WetSunset', dict(sun_azimuth_angle=90.0, sun_altitude_angle=10.0)),
}


def weather_of(name):
    # a carla.WeatherParameters preset by name, or one of CUSTOM_WEATHER
    if name not in CUSTOM_WEATHER:
        return getattr(carla.WeatherParameters, name)
    base, change = CUSTOM_WEATHER[name]
    b, w = getattr(carla.WeatherParameters, base), carla.WeatherParameters()
    for k in dir(b):
        if not k.startswith('_') and isinstance(getattr(b, k), float):
            setattr(w, k, getattr(b, k))
    for k, v in change.items():
        setattr(w, k, v)
    return w


def spawn_walkers(client, world, lib, rng, centre, n, radius, cross):
    # n pedestrians on the navigation mesh within radius of centre, each walked by an AI controller to random points
    # of the mesh (it picks a new one on arrival); cross: the share of them that crosses roads. Spawned 1.5 m above
    # the mesh (at its height carla reports a collision). Returns the walkers and their controllers
    world.set_pedestrians_cross_factor(cross)
    points = []
    for _ in range(60 * n):
        loc = world.get_random_location_from_navigation()
        if loc is not None and loc.distance(centre) < radius:
            points.append(loc)
            if len(points) == n:
                break
    bps = list(lib.filter('walker.pedestrian.*'))
    batch = []
    for loc in points:
        bp = rng.choice(bps)
        if bp.has_attribute('is_invincible'):
            bp.set_attribute('is_invincible', 'false')
        batch.append(carla.command.SpawnActor(bp, carla.Transform(loc + carla.Location(z=1.5))))
    ids = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
    ctrl = lib.find('controller.ai.walker')
    cids = [r.actor_id for r in client.apply_batch_sync(
        [carla.command.SpawnActor(ctrl, carla.Transform(), i) for i in ids], True) if not r.error]
    for _ in range(5):  # a start() right after the controllers spawn can be dropped
        world.tick()
    controllers = list(world.get_actors(cids))
    for c in controllers:
        c.start()
        c.go_to_location(world.get_random_location_from_navigation())
        c.set_max_speed(rng.uniform(2.5, 3.5) if rng.random() < 0.15 else rng.uniform(0.9, 1.8))  # some run
    return list(world.get_actors(ids)), controllers


def road_edge(carla_map, loc, side, limit=20.0):
    # meters from loc, along the unit vector side, to where there is no driving lane any more
    for k in range(1, int(2 * limit)):
        p = loc + side * (0.5 * k)
        wp = carla_map.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Driving)
        if wp is None:
            return 0.5 * k
    return None


def place_jaywalkers(world, lib, carla_map, rng, ego_tf, n):
    # pedestrians that cross the road anywhere, not at a crossing, straight or at a slant: placed beside the road
    # 15-70 m along the lanes ahead of the ego, each set off once the ego is within its trigger distance, and stopped
    # on the other side. Returns [walker, direction, speed, trigger distance, length of the walk]
    out = []
    bps = list(lib.filter('walker.pedestrian.*'))
    start = carla_map.get_waypoint(ego_tf.location)
    for _ in range(4 * n):
        if len(out) == n:
            break
        ahead = start.next(rng.uniform(15.0, 70.0))
        if not ahead:
            continue
        wp = rng.choice(ahead)
        right = wp.transform.get_right_vector()
        right = carla.Vector3D(right.x, right.y, 0.0)
        s = rng.choice([-1.0, 1.0])
        near, far = road_edge(carla_map, wp.transform.location, right * s), road_edge(carla_map, wp.transform.location, right * -s)
        if near is None or far is None:
            continue
        loc = wp.transform.location + right * (s * (near + 1.0)) + carla.Location(z=1.5)
        slant = np.radians(rng.uniform(-25.0, 25.0))
        fwd = wp.transform.get_forward_vector()
        d = right * (-s * np.cos(slant)) + carla.Vector3D(fwd.x, fwd.y, 0.0) * np.sin(slant)
        bp = rng.choice(bps)
        if bp.has_attribute('is_invincible'):
            bp.set_attribute('is_invincible', 'false')
        w = world.try_spawn_actor(bp, carla.Transform(loc, carla.Rotation(yaw=float(np.degrees(np.arctan2(d.y, d.x))))))
        if w is not None:
            out.append(dict(walker=w, direction=d, speed=rng.uniform(1.0, 2.8), trigger=rng.uniform(12.0, 35.0),
                            length=(near + far + 2.0) / max(np.cos(slant), 0.5), origin=None))
    return out


def move_jaywalkers(jay, ego_loc):
    # set off the jaywalkers the ego has come near, stop those that are across
    for j in jay:
        loc = j['walker'].get_location()
        if j['origin'] is None and loc.distance(ego_loc) < j['trigger']:
            j['origin'] = loc
            j['walker'].apply_control(carla.WalkerControl(direction=j['direction'], speed=j['speed']))
        elif j['origin'] is not None and j['length'] and loc.distance(j['origin']) >= j['length']:
            j['length'] = 0.0
            j['walker'].apply_control(carla.WalkerControl(direction=j['direction'], speed=0.0))


def env_boxes(world, labels):
    objs = [o for n in labels if hasattr(carla.CityObjectLabel, n)
            for o in world.get_environment_objects(getattr(carla.CityObjectLabel, n))]
    bb = [o.bounding_box for o in objs]
    c = np.array([[b.location.x, b.location.y, b.location.z] for b in bb]).reshape(-1, 3)
    e = np.array([[b.extent.x, b.extent.y, b.extent.z] for b in bb]).reshape(-1, 3)
    r = np.array([np.array(carla.Transform(carla.Location(), b.rotation).get_matrix())[:3, :3] for b in bb])
    return np.array([o.id for o in objs], dtype=np.uint64), c, e, r.reshape(-1, 3, 3)


def boxes_hit(boxes, origin, ends, margin):
    # ids of oriented boxes crossed by any segment origin -> ends[i] (slab test in box coordinates)
    ids, c, e, r = boxes
    near = np.linalg.norm(c - origin, axis=1) - np.linalg.norm(e, axis=1) < np.linalg.norm(ends - origin, axis=1).max()
    ids, c, e, r = ids[near], c[near], e[near] + margin, r[near]
    o = np.einsum('nji,nj->ni', r, origin - c)[:, None]
    d = np.einsum('nji,mj->nmi', r, ends - origin)
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (-e[:, None] - o) / d, (e[:, None] - o) / d
    tmin = np.nan_to_num(np.minimum(t1, t2), nan=-np.inf).max(-1)
    tmax = np.nan_to_num(np.maximum(t1, t2), nan=np.inf).min(-1)
    return ids[((tmax >= np.maximum(tmin, 0)) & (tmin <= 1)).any(1)]


def save_static_vehicles(world, out, keep=1.0, rng=None):
    # one box per parked vehicle: its meshes (body, glass...) come as separate objects named <vehicle>_SM_<k>,
    # merged here in the frame of the largest one; columns follow actors.csv without the frame. keep < 1: only that
    # share of them (drawn with rng) stays, the others are to be hidden. Returns the count kept and the object ids
    # to hide
    groups = {}
    for n in PARKED:
        for o in world.get_environment_objects(getattr(carla.CityObjectLabel, n)):
            groups.setdefault((n, re.sub(r'_SM_\d+$', '', o.name)), []).append((o.bounding_box, o.id))
    items, drop = sorted(groups.items()), set()
    if keep < 1.0:
        gone = [g for g in items if rng.random() >= keep]
        drop = {i for _, parts in gone for _, i in parts}
        items = [g for g in items if g not in gone]
    with open(os.path.join(out, 'static_vehicles.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'type', 'x', 'y', 'z', 'pitch', 'yaw', 'roll', 'bb_x', 'bb_y', 'bb_z', 'ext_x', 'ext_y', 'ext_z'])
        for i, ((label, name), parts) in enumerate(items):
            boxes = [b for b, _ in parts]
            ref = max(boxes, key=lambda b: b.extent.x * b.extent.y * b.extent.z)
            m = np.array(carla.Transform(ref.location, ref.rotation).get_matrix())
            corners = np.array([[v.x, v.y, v.z, 1.0] for b in boxes for v in b.get_world_vertices(carla.Transform())])
            local = (np.linalg.inv(m) @ corners.T)[:3].T
            lo, hi = local.min(0), local.max(0)
            c = m @ np.append((lo + hi) / 2, 1.0)
            w.writerow([i, 'static.%s.%s' % (label.lower(), name), c[0], c[1], c[2], ref.rotation.pitch,
                        ref.rotation.yaw, ref.rotation.roll, 0, 0, 0, *((hi - lo) / 2)])
    return len(items), drop


def clean_world(client, world):
    # leftovers of a run that was killed before its cleanup: vehicles, walkers, sensors, hidden map objects,
    # synchronous mode (the actor list is only fresh once the server ticks on its own again)
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = False, None
    world.apply_settings(s)
    world.wait_for_tick()
    left = [a for a in world.get_actors() if a.type_id.startswith(('vehicle.', 'walker.', 'sensor.', 'controller.'))]
    client.apply_batch_sync([carla.command.DestroyActor(a) for a in left])
    world.enable_environment_objects({o.id for o in world.get_environment_objects(carla.CityObjectLabel.Any)}, True)
    return len(left)


def drone_segments(spec, ego_tf, bbox, ground_z, n=(9, 6), reach=None):
    # rays through a pixel grid of the drone camera, from the camera to the depth of the ego center,
    # stopped 0.2 m above the road so road decals are not taken as occluders. reach: only the middle of the image,
    # out to this many meters beside the optical axis at that depth
    world_from_cam = np.array(ego_tf.get_matrix()) @ np.array(spec['tf'].get_matrix())
    cam_from_ego = np.linalg.inv(np.array(spec['tf'].get_matrix()))
    depth = (cam_from_ego @ [bbox.location.x, bbox.location.y, bbox.location.z, 1.0])[0]
    u, v = np.meshgrid(np.linspace(0, spec['w'], n[0]), np.linspace(0, spec['h'], n[1]))
    d = np.stack([np.ones_like(u), (u - spec['cx']) / spec['fx'], -(v - spec['cy']) / spec['fy']], -1).reshape(-1, 3)
    if reach:
        d[:, 1:] *= min(1.0, reach / (depth * spec['cx'] / spec['fx']))
    origin = world_from_cam[:3, 3]
    dw = d * depth @ world_from_cam[:3, :3].T
    t = np.ones(len(dw))
    down = dw[:, 2] < 0
    t[down] = np.minimum(1.0, (ground_z + 0.2 - origin[2]) / dw[down, 2])
    return origin, origin + dw * t.clip(0, 1)[:, None]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--tm-port', type=int, default=8000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--warmup', type=int, default=30, help='ticks before recording so the ego has settled and moves')
    ap.add_argument('--every', type=int, default=1, help='keep every n-th tick')
    ap.add_argument('--dt', type=float, default=0.05)
    ap.add_argument('--traffic', type=int, default=30)
    ap.add_argument('--two-wheel-ratio', type=float, default=0.4)
    ap.add_argument('--spawn-index', type=int, default=0)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--quality', type=int, default=95, help='jpeg quality')
    ap.add_argument('--skip', nargs='*', default=[], help='rig cameras not to spawn, e.g. stereo_l stereo_r')
    ap.add_argument('--topdown-res', type=int, default=512, help='size of the square top-down check camera')
    ap.add_argument('--fisheye-res', type=int, nargs=2, default=[1280, 720], metavar=('W', 'H'),
                    help='fisheye resolution (sharper sensors in the sensor ceiling test)')
    ap.add_argument('--nine', action='store_true',
                    help='the 9-camera rig: also front_main, side_left, side_right and rear_wide (see rig.py)')
    ap.add_argument('--chase-yaw', type=float, default=0.0,
                    help='orbit the chase view around the car by this many degrees, outwards of a turn (-20 left turn)')
    ap.add_argument('--chase', type=float, nargs=4, default=list(CHASE), metavar=('BACK', 'UP', 'PITCH', 'FOV'),
                    help='the chase view: meters behind and above the car, pitch, horizontal field of view '
                         '(7 4.5 -22 75: the view of the datasets before 29/11/2026)')
    ap.add_argument('--near-view', action='store_true',
                    help='also record that earlier, nearer view of the same scene (drone_near_gt, drone_near_inst)')
    ap.add_argument('--chase-reverse', action='store_true',
                    help='the chase view when reversing: behind the car, higher, looking steeply down')
    ap.add_argument('--views', type=int, default=0,
                    help='this many more chase views of the scene, drawn from the band of rig.random_view (seeded)')
    ap.add_argument('--masks', action='store_true', help='the instance mask of every rig camera too (<camera>_inst)')
    ap.add_argument('--profile', default=None,
                    help='post-process profile of the chase views, e.g. AutomotiveHDRClean (carla default: AutomotiveHDR)')
    ap.add_argument('--profile-test', nargs='*', default=[],
                    help='the straight chase view once more with each of these profiles (drone_gt_<profile>)')
    ap.add_argument('--actor-radius', type=float, default=150.0,
                    help='log other actors within this distance (surround.py builds proxies to 150 m)')
    ap.add_argument('--weather', default=None,
                    help='carla.WeatherParameters preset, e.g. WetSunset or ClearNight, or one of CUSTOM_WEATHER')
    ap.add_argument('--walkers', type=int, default=0,
                    help='pedestrians walking about (AI controllers) within --walker-radius of the start')
    ap.add_argument('--walker-radius', type=float, default=80.0)
    ap.add_argument('--cross', type=float, default=0.1, help='share of the walkers that cross roads')
    ap.add_argument('--jaywalkers', type=int, default=0,
                    help='pedestrians that cross the road ahead of the ego anywhere, straight or at a slant')
    ap.add_argument('--unruly', type=float, default=0.0,
                    help='share of the two-wheelers (a third of it of the cars) that run lights and signs, change '
                         'lanes at random, follow closely and speed; two-wheelers also ride off the lane centre')
    ap.add_argument('--parked-keep', type=float, default=1.0,
                    help='share of the parked vehicles of the map that stay (the others are hidden), drawn per seed')
    ap.add_argument('--ceiling', action='store_true',
                    help='add the sensor ceiling test sensors: roofline fisheyes and ground-truth depth (see rig.py)')
    ap.add_argument('--clean-world', action='store_true',
                    help='first remove every vehicle, walker and sensor and show all map objects again')
    ap.add_argument('--static-only', action='store_true',
                    help='only (re)write static_vehicles.csv into --out, e.g. for a sequence recorded before it existed')
    args = ap.parse_args()
    random.seed(args.seed)
    views_rng = random.Random(args.seed + 1)  # its own stream: the traffic of a seed stays as before

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    os.makedirs(args.out, exist_ok=True)
    if args.clean_world:
        print('removed %d leftover actors' % clean_world(client, world))
    kept, parked_off = save_static_vehicles(world, args.out, args.parked_keep, random.Random(args.seed + 2))
    print('parked vehicles: %d%s' % (kept, ' (%d objects hidden)' % len(parked_off) if parked_off else ''))
    if args.static_only:
        return
    carla_map = world.get_map()
    tm = client.get_trafficmanager(args.tm_port)
    original, original_weather = world.get_settings(), world.get_weather()
    if args.weather:
        world.set_weather(weather_of(args.weather))
    actors, sensors, hidden, controllers = [], [], set(parked_off), []
    if parked_off:
        world.enable_environment_objects(parked_off, False)
    try:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = args.dt
        world.apply_settings(s)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.seed)

        lib = world.get_blueprint_library()
        points = carla_map.get_spawn_points()
        ego_bp = lib.find('vehicle.tesla.model3')
        ego_bp.set_attribute('role_name', 'hero')
        ego = world.try_spawn_actor(ego_bp, points[args.spawn_index % len(points)])
        if ego is None:
            raise SystemExit('ego spawn failed at index %d' % args.spawn_index)
        actors.append(ego)
        spec = {n: sp for n, sp in rig_spec(ego.bounding_box, fisheye_res=tuple(args.fisheye_res),
                                            topdown_res=(args.topdown_res, args.topdown_res), ceiling=args.ceiling,
                                            pinholes=args.nine, chase_yaw=args.chase_yaw,
                                            chase_reverse=args.chase_reverse, chase=tuple(args.chase),
                                            near=args.near_view, masks=args.masks, profile=args.profile,
                                            profile_test=args.profile_test,
                                            views=[random_view(views_rng) for _ in range(args.views)]).items()
                if n not in args.skip}
        ego.set_autopilot(True, tm.get_port())

        start = points[args.spawn_index % len(points)].location
        others = [p for i, p in enumerate(points) if i != args.spawn_index % len(points)]
        # traffic from the spawn points nearest the ego: on a large map (Town12, Town15) random ones are km away
        others = sorted(others, key=lambda p: p.location.distance(start))[:2 * args.traffic]
        random.shuffle(others)
        cars = [b for b in lib.filter('vehicle.*') if b.id not in TWO_WHEELERS]
        bikes = [lib.find(i) for i in TWO_WHEELERS]
        for sp in others[:args.traffic]:
            v = world.try_spawn_actor(random.choice(bikes if random.random() < args.two_wheel_ratio else cars), sp)
            if v:
                v.set_autopilot(True, tm.get_port())
                actors.append(v)
        # the behaviour of the new kinds of scene has its own random stream: the traffic of a seed stays as before
        rng = random.Random(args.seed + 3)
        unruly = 0
        for v in actors[1:] if args.unruly > 0 else []:
            bike = v.type_id in TWO_WHEELERS
            if rng.random() < args.unruly * (1.0 if bike else 1 / 3):
                tm.ignore_lights_percentage(v, rng.uniform(30.0, 100.0))
                tm.ignore_signs_percentage(v, rng.uniform(30.0, 100.0))
                tm.random_left_lanechange_percentage(v, rng.uniform(5.0, 30.0))
                tm.random_right_lanechange_percentage(v, rng.uniform(5.0, 30.0))
                tm.distance_to_leading_vehicle(v, rng.uniform(0.5, 2.0))
                tm.vehicle_percentage_speed_difference(v, rng.uniform(-40.0, 10.0))
                if bike:
                    tm.vehicle_lane_offset(v, rng.uniform(-1.2, 1.2))
                unruly += 1
        jay = []
        if args.walkers or args.jaywalkers:
            world.set_pedestrians_seed(args.seed)
            walkers, controllers = spawn_walkers(client, world, lib, rng, start, args.walkers, args.walker_radius,
                                                 args.cross) if args.walkers else ([], [])
            jay = place_jaywalkers(world, lib, carla_map, rng, ego.get_transform(), args.jaywalkers)
            actors += walkers + [j['walker'] for j in jay]
            print('walkers %d (crossing roads %.0f%%), jaywalkers %d, unruly vehicles %d' % (
                len(walkers), 100 * args.cross, len(jay), unruly), flush=True)
        elif unruly:
            print('unruly vehicles %d' % unruly, flush=True)

        queues = {}
        for name, sp in spec.items():
            cam = world.spawn_actor(make_blueprint(lib, name, sp), sp['tf'], attach_to=ego)
            q = queue.Queue()
            cam.listen(q.put)
            sensors.append(cam)
            queues[name] = q
            os.makedirs(os.path.join(args.out, name), exist_ok=True)

        bb = ego.bounding_box
        # the traffic spawned above (in synchronous mode world.get_actors() only lists it after a tick); poses
        # come from each tick's snapshot, with no call per actor
        others = [(a.id, a.type_id, a.bounding_box) for a in actors[1:]]
        pool = ThreadPoolExecutor(4)  # jpeg/png encoding overlaps the next render
        calib = {'carla_version': client.get_server_version(), 'map': carla_map.name, 'dt': args.dt,
                 'weather': args.weather or 'map default',
                 'ego': {'type': 'vehicle.tesla.model3',
                         'bbox_center': [bb.location.x, bb.location.y, bb.location.z],
                         'bbox_extent': [bb.extent.x, bb.extent.y, bb.extent.z]},
                 'cameras': {n: calib_entry(sp) for n, sp in spec.items()}}
        with open(os.path.join(args.out, 'calib.json'), 'w') as f:
            json.dump(calib, f, indent=1)

        hideable, blocking = env_boxes(world, HIDEABLE), env_boxes(world, BLOCKING)
        pose_f = open(os.path.join(args.out, 'poses.csv'), 'w', newline='')
        actor_f = open(os.path.join(args.out, 'actors.csv'), 'w', newline='')
        writer, actor_writer = csv.writer(pose_f), csv.writer(actor_f)
        extra = [n for n in spec if n.startswith('drone_v') and n.endswith('_gt')]
        writer.writerow(['frame', 'sim_time', 'x', 'y', 'z', 'pitch', 'yaw', 'roll', 'speed_mps', 'ground_z',
                         'occluded'] + ['occluded_' + n[:-3] for n in extra])
        actor_writer.writerow(['frame', 'id', 'type', 'x', 'y', 'z', 'pitch', 'yaw', 'roll',
                               'bb_x', 'bb_y', 'bb_z', 'ext_x', 'ext_y', 'ext_z'])
        saved, tick = 0, 0
        while saved < args.frames:
            frame = world.tick()
            images = {}
            for name, q in queues.items():
                while True:
                    img = q.get(timeout=60.0)
                    if img.frame == frame:
                        break
                images[name] = img
            tick += 1
            t = ego.get_transform()
            move_jaywalkers(jay, t.location)
            wp = carla_map.get_waypoint(t.location, project_to_road=True)
            ground_z = wp.transform.location.z if wp else t.location.z
            occluded = {}
            for n in (['drone_gt'] if 'drone_gt' in spec else []) + extra:
                # hide occluders found at this tick; they disappear from the next rendered frame on
                origin, ends = drone_segments(spec[n], t, bb, ground_z)
                new = set(boxes_hit(hideable, origin, ends, margin=0.3).tolist()) - hidden
                # a building counts as in the way between the camera and the car's surroundings, 8 m to each side
                # (all of the image in the near and reversing views): the wide view always has some at its edges
                origin, ends = drone_segments(spec[n], t, bb, ground_z, reach=8.0)
                occluded[n] = bool(new) or len(boxes_hit(blocking, origin, ends, margin=0.0)) > 0
                if new:
                    world.enable_environment_objects(new, False)
                    hidden |= new
            if tick <= args.warmup or (tick - args.warmup) % args.every:
                continue
            snap = world.get_snapshot()
            v = ego.get_velocity()
            writer.writerow([saved, '%.3f' % snap.timestamp.elapsed_seconds, t.location.x, t.location.y, t.location.z,
                             t.rotation.pitch, t.rotation.yaw, t.rotation.roll,
                             '%.3f' % np.linalg.norm([v.x, v.y, v.z]), ground_z, int(occluded.get('drone_gt', False))]
                            + [int(occluded[n]) for n in extra])
            for aid, type_id, b in others:
                a = snap.find(aid)
                if a is None:
                    continue
                at = a.get_transform()
                if at.location.distance(t.location) > args.actor_radius:
                    continue
                actor_writer.writerow([saved, aid, type_id, at.location.x, at.location.y, at.location.z,
                                       at.rotation.pitch, at.rotation.yaw, at.rotation.roll,
                                       b.location.x, b.location.y, b.location.z, b.extent.x, b.extent.y, b.extent.z])
            for name, img in images.items():
                arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
                if 'segmentation' in spec[name]['type'] or 'depth' in spec[name]['type']:
                    # lossless: instance masks (r = semantic tag, g/b = instance id) and depth
                    # (carla encoding, meters = (r + g*256 + b*65536) / (256^3 - 1) * 1000)
                    pool.submit(cv2.imwrite, os.path.join(args.out, name, '%06d.png' % saved), arr)
                else:
                    pool.submit(cv2.imwrite, os.path.join(args.out, name, '%06d.jpg' % saved), arr,
                                [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            # flushed every frame, so a crashed run still leaves usable csv files for the frames already saved
            pose_f.flush()
            actor_f.flush()
            saved += 1
            if saved % 10 == 0:
                print('saved %d/%d, hidden occluders %d' % (saved, args.frames, len(hidden)), flush=True)
        pool.shutdown(wait=True)
        pose_f.close()
        actor_f.close()
        print('done: %s' % os.path.abspath(args.out))
    finally:
        for c in sensors:
            c.stop()
            c.destroy()
        if hidden:
            world.enable_environment_objects(hidden, True)
        tm.set_synchronous_mode(False)
        world.set_weather(original_weather)
        world.apply_settings(original)
        for c in controllers:  # walker controllers before their walkers
            c.stop()
        client.apply_batch_sync([carla.command.DestroyActor(c) for c in controllers])
        client.apply_batch([carla.command.DestroyActor(a) for a in actors if a])


if __name__ == '__main__':
    main()
