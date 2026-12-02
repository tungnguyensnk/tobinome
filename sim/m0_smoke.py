"""M0 smoke test: spawn the Tobinome rig in CARLA 1.0 and measure sync capture speed and VRAM.

Uses the shared rig (sim/rig.py): 4 fisheye (kannala_brandt) + stereo pair + ground-truth drone camera
(the top-down check camera, the instance mask and the stereo depth are skipped by default), ego on autopilot, optional background traffic with
two-wheelers. Runs in synchronous mode.
"""
import argparse
import os
import queue
import random
import subprocess
import time

import carla
import cv2
import numpy as np

from rig import TWO_WHEELERS, make_blueprint, rig_spec


def vram_mib():
    # read used gpu memory from nvidia-smi (whole gpu, includes the server)
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0]) if out else -1


def server_gpu_mib():
    # dedicated and shared (spilled to system ram) gpu memory of the carla server process
    ps = ("$s=(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage').CounterSamples;"
          "$p=(Get-Process CarlaUnreal-Win64-Shipping).Id;"
          "$d=($s|?{$_.InstanceName -like \"pid_${p}_*\" -and $_.Path -like '*dedicated*'}|Measure-Object CookedValue -Sum).Sum;"
          "$h=($s|?{$_.InstanceName -like \"pid_${p}_*\" -and $_.Path -like '*shared*'}|Measure-Object CookedValue -Sum).Sum;"
          "Write-Output ([int]($d/1MB)) ([int]($h/1MB))")
    out = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True).stdout.split()
    return (int(out[0]), int(out[1])) if len(out) == 2 else (-1, -1)


def spawn_traffic(world, tm, n, two_wheel_ratio):
    lib = world.get_blueprint_library()
    points = world.get_map().get_spawn_points()
    random.shuffle(points)
    cars = [b for b in lib.filter('vehicle.*') if b.id not in TWO_WHEELERS]
    bikes = [lib.find(i) for i in TWO_WHEELERS]
    actors = []
    for sp in points[:n]:
        bp = random.choice(bikes if random.random() < two_wheel_ratio else cars)
        v = world.try_spawn_actor(bp, sp)
        if v:
            v.set_autopilot(True, tm.get_port())
            actors.append(v)
    return actors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--tm-port', type=int, default=8000)
    ap.add_argument('--fisheye-res', type=int, nargs=2, default=[1280, 720])
    ap.add_argument('--fisheye-fov', type=float, default=190.0)
    ap.add_argument('--face-size', type=int, default=0, help='cube face size, 0 = server default')
    ap.add_argument('--stereo-res', type=int, nargs=2, default=[1280, 720])
    ap.add_argument('--baseline', type=float, default=0.12, help='stereo baseline in meters')
    ap.add_argument('--drone-res', type=int, nargs=2, default=[1024, 576])
    ap.add_argument('--traffic', type=int, default=40)
    ap.add_argument('--two-wheel-ratio', type=float, default=0.4)
    ap.add_argument('--ticks', type=int, default=100)
    ap.add_argument('--dt', type=float, default=0.05)
    ap.add_argument('--save-tick', type=int, default=60, help='tick whose frames are written to --out')
    ap.add_argument('--out', default='data/m0')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--only', nargs='*', default=None, help='subset of rig sensor names to spawn')
    ap.add_argument('--skip', nargs='*', default=['topdown_gt', 'drone_inst', 'stereo_depth'],
                    help='rig sensor names not to spawn')
    ap.add_argument('--static', action='store_true',
                    help='ego parked at the first spawn point, no autopilot: frames are comparable across runs')
    ap.add_argument('--hybrid-radius', type=float, default=0.0,
                    help='enable traffic manager hybrid physics with this radius in meters, 0 = off')
    args = ap.parse_args()
    random.seed(args.seed)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    tm = client.get_trafficmanager(args.tm_port)
    original = world.get_settings()
    actors, sensors = [], []
    vram0 = vram_mib()
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = args.dt
        world.apply_settings(settings)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.seed)
        # far vehicles skip physics and are teleported along their path; nearby ones are unchanged
        tm.set_hybrid_physics_mode(args.hybrid_radius > 0)
        if args.hybrid_radius > 0:
            tm.set_hybrid_physics_radius(args.hybrid_radius)

        lib = world.get_blueprint_library()
        ego_bp = lib.find('vehicle.tesla.model3')
        ego_bp.set_attribute('role_name', 'hero')
        ego = None
        for sp in world.get_map().get_spawn_points():
            ego = world.try_spawn_actor(ego_bp, sp)
            if ego:
                break
        actors.append(ego)
        if not args.static:
            ego.set_autopilot(True, tm.get_port())
        actors += spawn_traffic(world, tm, args.traffic, args.two_wheel_ratio)

        queues = {}
        spec = rig_spec(ego.bounding_box, fisheye_res=tuple(args.fisheye_res), fisheye_fov=args.fisheye_fov,
                        face_size=args.face_size, stereo_res=tuple(args.stereo_res), baseline=args.baseline,
                        drone_res=tuple(args.drone_res))
        for name, s in spec.items():
            if (args.only and name not in args.only) or name in args.skip:
                continue
            cam = world.spawn_actor(make_blueprint(lib, name, s), s['tf'], attach_to=ego)
            q = queue.Queue()
            cam.listen(q.put)
            sensors.append(cam)
            queues[name] = q
        print('spawned: ego + %d traffic, %d sensors' % (len(actors) - 1, len(sensors)))

        os.makedirs(args.out, exist_ok=True)
        times = []
        for i in range(args.ticks):
            t0 = time.perf_counter()
            frame = world.tick()
            for name, q in queues.items():
                while True:
                    img = q.get(timeout=30.0)
                    if img.frame == frame:
                        break
                # the first frame after listen() is black, so only save later ticks
                if i == args.save_tick:
                    arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
                    cv2.imwrite(os.path.join(args.out, '%s.png' % name), arr[:, :, :3])
            times.append(time.perf_counter() - t0)
            if i == args.save_tick:
                vram_peak = vram_mib()
                gpu_ded, gpu_shared = server_gpu_mib()
        t = np.array(times[5:]) * 1000.0
        print('ticks %d | per tick: mean %.1f ms, median %.1f ms, p95 %.1f ms -> %.1f fps (all %d cameras delivered)'
              % (len(t), t.mean(), np.median(t), np.percentile(t, 95), 1000.0 / t.mean(), len(sensors)))
        print('vram before %d MiB, during capture %d MiB | server gpu memory: dedicated %d MiB, shared (spilled) %d MiB'
              % (vram0, vram_peak, gpu_ded, gpu_shared))
        print('frames saved to %s' % os.path.abspath(args.out))
    finally:
        for s in sensors:
            s.stop()
            s.destroy()
        tm.set_synchronous_mode(False)
        world.apply_settings(original)
        client.apply_batch([carla.command.DestroyActor(a) for a in actors if a])


if __name__ == '__main__':
    main()
