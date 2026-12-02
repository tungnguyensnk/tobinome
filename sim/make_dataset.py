"""Build refiner training data: record many short sequences (varied spawn point, weather, traffic) with
capture.py, then render their M2 g-buffers with pipeline/surround.py.

Output: <root>/seq/<name>/ (raw cameras, poses, boxes) and <root>/m3/<name>/gbuffer/ (refiner input).
Resumable: sequences whose g-buffer is complete are skipped. The CARLA server must be running.
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys

import carla

# no night: carla 1.0's fisheye has a fixed manual exposure (ignores the exposure attributes), so night frames
# come out black (mean 1.4/255) while the drone camera still sees the street
WEATHERS = ['ClearNoon', 'CloudyNoon', 'WetNoon', 'WetCloudyNoon', 'SoftRainNoon', 'ClearSunset', 'CloudySunset',
            'WetSunset']
# --busy: also heavier rain and a low morning sun (capture.CUSTOM_WEATHER). No fog: carla 1.0 at -quality-level=Low
# hardly draws it (fog_density 75 at 8 m looked like clear weather, 01/12/2026)
BUSY_WEATHERS = WEATHERS + ['HardRainNoon', 'MidRainyNoon', 'HardRainSunset', 'MidRainSunset', 'SoftRainSunset',
                            'WetCloudySunset', 'Morning', 'WetMorning']
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rig import CHASE, NEAR, random_view  # noqa: E402


def moved(seq):
    # meters the ego drove in a recorded sequence
    with open(os.path.join(seq, 'poses.csv')) as f:
        p = [(float(r['x']), float(r['y'])) for r in csv.DictReader(f)]
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(p, p[1:]))


def busy_scene(rng):
    # a crowded scene (--busy): many pedestrians, some crossing anywhere, dense traffic with many two-wheelers that
    # do not keep to the rules, a random share of the parked vehicles, and the chase view: the view of the earlier
    # datasets (as with --nine), Tesla's framing, or anywhere in the band of rig.random_view
    s = dict(traffic=rng.choice([40, 60, 80]), two_wheel=rng.choice([0.4, 0.5, 0.6, 0.7]),
             walkers=rng.choice([40, 80, 120, 160]), cross=rng.choice([0.2, 0.4, 0.6, 0.8]),
             jaywalkers=rng.randint(2, 8), unruly=rng.choice([0.3, 0.5, 0.7, 0.9]),
             parked_keep=rng.choice([0.3, 0.5, 0.7, 0.9]))
    kind = rng.choice(['near', 'near', 'tesla', 'tesla', 'random', 'random', 'random'])
    if kind == 'random':
        back, up, pitch, fov, yaw = random_view(rng)
    else:
        (back, up, pitch, fov), yaw = NEAR if kind == 'near' else CHASE, rng.choice([0.0, 0.0, -20.0, 20.0])
    s['view'] = dict(kind=kind, back=round(back, 2), up=round(up, 2), pitch=round(pitch, 2), fov=round(fov, 2),
                     yaw=round(yaw, 1))
    return s


def busy_args(s):
    v = s['view']
    return ['--walkers', str(s['walkers']), '--cross', str(s['cross']), '--jaywalkers', str(s['jaywalkers']),
            '--unruly', str(s['unruly']), '--parked-keep', str(s['parked_keep']),
            '--chase', *(str(v[k]) for k in ('back', 'up', 'pitch', 'fov')), '--chase-yaw', str(v['yaw'])]


def run(cmd, log, timeout=None):
    with open(log, 'a') as f:
        try:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:  # a stuck capture must not stall an unattended run
            f.write('timed out after %d s\n' % timeout)
            return -1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='data')
    ap.add_argument('--count', type=int, default=40, help='number of sequences')
    ap.add_argument('--frames', type=int, default=150, help='frames per sequence (every 2nd tick, 10 Hz)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--tm-port', type=int, default=8000, help='traffic manager port (move it if 8000 is taken)')
    ap.add_argument('--port', type=int, default=2000, help='carla server port')
    ap.add_argument('--shard', default='0/1', help='k/n: only sequences with index %% n == k, to run n servers at once '
                                                   '(k may be a list: 0,3,4/10)')
    ap.add_argument('--map', default=None, help='load this map first, e.g. Town12 or Town15 (default: the loaded one)')
    ap.add_argument('--offset', type=int, default=0, help='number of the first sequence, to extend a dataset')
    ap.add_argument('--max-new', type=int, default=0, help='stop after this many sequences were attempted (0: all), '
                                                             'so a wrapper can restart the server in between')
    ap.add_argument('--nine', action='store_true',
                    help='the 9-camera rig (capture.py --nine), with the chase view of each sequence set at random as '
                         'when driving on (2 in 5), turning left or right, or reversing')
    ap.add_argument('--busy', action='store_true',
                    help='crowded scenes (busy_scene), the weathers of BUSY_WEATHERS; with --nine')
    ap.add_argument('--min-move', type=float, default=0.0,
                    help='a sequence in which the ego drives less than this (m) is recorded again from another spawn '
                         'point, up to twice')
    args = ap.parse_args()
    client = carla.Client('127.0.0.1', args.port)
    client.set_timeout(600.0)  # loading a large map takes minutes
    world = client.get_world()
    if args.map and not world.get_map().name.endswith('/' + args.map):
        world = client.load_world(args.map)
    town = world.get_map().name.split('/')[-1]
    rng = random.Random(args.seed)
    n_points = len(world.get_map().get_spawn_points())
    spawns = rng.sample(range(n_points), args.count)
    weathers = BUSY_WEATHERS if args.busy else WEATHERS
    k, n = args.shard.split('/')
    k, n = {int(x) for x in k.split(',')}, int(n)
    tried = 0
    for i, spawn in enumerate(spawns):
        j = args.offset + i
        name = 'ds_%03d' % j
        # shift by one each round, so every 8th sequence (the held-out split) still cycles through the weathers
        weather = weathers[(j + j // len(weathers)) % len(weathers)]
        traffic, two_wheel = rng.choice([20, 40, 60]), rng.choice([0.3, 0.5, 0.7])
        # chase view: driving on (2 in 5), turning left or right (orbited 20 degrees outwards), reversing
        view = rng.choice(['0', '0', '-20', '20', 'reverse']) if args.nine else '0'
        chase = ['--chase-reverse'] if view == 'reverse' else ['--chase-yaw', view]
        scene = None
        if args.busy:  # its own stream per sequence, drawn after the others so they stay as before
            scene = busy_scene(random.Random(args.seed * 1000 + j))
            traffic, two_wheel, view, chase = scene['traffic'], scene['two_wheel'], scene['view']['kind'], busy_args(scene)
        rig = ['--nine'] + chase + ['--skip', 'stereo_r', 'stereo_depth', 'topdown_gt'] if args.nine \
            else ['--skip', 'stereo_l', 'stereo_r', 'stereo_depth', 'topdown_gt']
        seq, out = os.path.join(args.root, 'seq', name), os.path.join(args.root, 'm3', name)
        flags = os.path.join(out, 'gbuffer', 'flags')
        if j % n not in k or os.path.isdir(flags) and len(os.listdir(flags)) >= args.frames:
            continue
        if args.max_new and tried == args.max_new:
            break
        tried += 1
        for attempt in range(3 if args.min_move else 1):
            if attempt:  # the ego hardly moved: another spawn point
                shutil.rmtree(seq, ignore_errors=True)
                spawn = random.Random(args.seed * 7919 + 31 * j + attempt).randrange(n_points)
            os.makedirs(seq, exist_ok=True)
            log = os.path.join(seq, 'make_dataset.log')
            print('%s: %s spawn %d, %s, traffic %d, two-wheelers %.0f%%, chase view %s%s' % (
                name, town, spawn, weather, traffic, 100 * two_wheel, view,
                ', %s' % json.dumps({k: v for k, v in scene.items() if k not in ('traffic', 'two_wheel')}) if scene
                else ''), flush=True)
            code = run([sys.executable, os.path.join(HERE, 'capture.py'), '--out', seq, '--frames', str(args.frames),
                        '--warmup', '30', '--every', '2', '--traffic', str(traffic), '--two-wheel-ratio', str(two_wheel),
                        '--spawn-index', str(spawn), '--seed', str(args.seed * 1000 + j), '--weather', weather,
                        '--port', str(args.port), '--tm-port', str(args.tm_port), '--clean-world'] + rig, log,
                       timeout=1200)
            if code or not args.min_move or moved(seq) >= args.min_move:
                break
            print('  the ego drove %.1f m only' % moved(seq), flush=True)
        if code:
            print('  capture failed, see %s' % log, flush=True)
            continue
        if run([sys.executable, os.path.join(HERE, '..', 'pipeline', 'surround.py'), '--seq', seq, '--pose', 'odom',
                '--gbuffer', '--no-save', '--out', out], log):
            print('  g-buffer failed, see %s' % log, flush=True)
            continue
        with open(os.path.join(out, 'info.json'), 'w') as f:
            json.dump(dict({'map': town, 'spawn': spawn, 'weather': weather, 'traffic': traffic,
                            'two_wheel_ratio': two_wheel, 'chase_view': view}, **({'busy': scene} if scene else {})), f)


if __name__ == '__main__':
    main()
