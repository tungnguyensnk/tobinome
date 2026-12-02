"""Check our Kannala-Brandt model against CARLA: put a pinhole camera at the same pose as a fisheye,
warp the fisheye image into the pinhole view with our model and compare with the real pinhole render.
Several pinhole yaw/pitch offsets probe different off-axis angles."""
import json
import os
import queue
import sys

import carla
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
from rig import calib_entry, make_blueprint, rig_spec  # noqa: E402
from surround import Camera  # noqa: E402

OFFSETS = [(0, 0), (0, 45), (0, -45), (40, 0), (-40, 0), (0, 70)]  # (pitch, yaw) of the probe relative to the fisheye


def main(out='data/m1/fisheye_check'):
    os.makedirs(out, exist_ok=True)
    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    original = world.get_settings()
    actors = []
    try:
        s = world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
        world.apply_settings(s)
        lib = world.get_blueprint_library()
        ego = world.try_spawn_actor(lib.find('vehicle.tesla.model3'), world.get_map().get_spawn_points()[0])
        actors.append(ego)
        spec = rig_spec(ego.bounding_box)
        name = sys.argv[1] if len(sys.argv) > 1 else 'fish_left'
        fs = spec[name]
        cams, queues, probes = {}, {}, {}
        fish = world.spawn_actor(make_blueprint(lib, name, fs), fs['tf'], attach_to=ego)
        cams[name], queues[name] = fish, queue.Queue()
        for k, (dp, dy) in enumerate(OFFSETS):
            rot = carla.Rotation(pitch=fs['tf'].rotation.pitch, yaw=fs['tf'].rotation.yaw, roll=fs['tf'].rotation.roll)
            # rotate the probe around the fisheye's own axes: compose relative rotation in the camera frame
            m_cam = np.array(carla.Transform(carla.Location(), rot).get_matrix())[:3, :3]
            m_off = np.array(carla.Transform(carla.Location(), carla.Rotation(pitch=dp, yaw=dy)).get_matrix())[:3, :3]
            m = m_cam @ m_off
            pitch = np.degrees(np.arcsin(np.clip(m[2, 0], -1, 1)))
            yaw = np.degrees(np.arctan2(m[1, 0], m[0, 0]))
            roll = np.degrees(np.arctan2(-m[2, 1], m[2, 2]))
            tf = carla.Transform(fs['tf'].location, carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
            pspec = {'type': 'sensor.camera.rgb', 'w': 480, 'h': 480, 'model': 'pinhole', 'fov': 60.0,
                     'fx': 240 / np.tan(np.radians(30)), 'fy': 240 / np.tan(np.radians(30)), 'cx': 240.0, 'cy': 240.0,
                     'D': [], 'attrs': {'fov': '60'}, 'tf': tf}
            pname = 'probe_%d' % k
            cams[pname] = world.spawn_actor(make_blueprint(lib, pname, pspec), tf, attach_to=ego)
            queues[pname] = queue.Queue()
            probes[pname] = (pspec, (dp, dy))
        for n, c in cams.items():
            c.listen(queues[n].put)
        actors += list(cams.values())
        for _ in range(8):
            frame = world.tick()
        imgs = {}
        for n, q in queues.items():
            while True:
                im = q.get(timeout=60)
                if im.frame == frame:
                    break
            imgs[n] = np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)[:, :, :3].copy()
        fcam = Camera(calib_entry(fs))
        rows = []
        for pname, (pspec, off) in probes.items():
            pcam = Camera(calib_entry(pspec))
            p = pcam.t + pcam.pixel_rays() * 10.0
            u, v, th, ok = [x.cpu().numpy() for x in fcam.project(p)]
            u, v = u - 0.5, v - 0.5  # continuous coords -> opencv pixel-center coords
            warped = cv2.remap(imgs[name], u.reshape(480, 480).astype(np.float32), v.reshape(480, 480).astype(np.float32),
                               cv2.INTER_LINEAR)
            real = imgs[pname]
            diff = np.abs(warped.astype(int) - real.astype(int)).mean()
            th_deg = np.degrees(th.reshape(480, 480)[240, 240])
            print('%s offset pitch/yaw %s: center at %.0f deg off-axis, mean abs diff %.1f' % (pname, off, th_deg, diff))
            tile = np.hstack([warped, real])
            cv2.putText(tile, 'ours %s th=%.0f' % (off, th_deg), (5, 20), 0, 0.55, (0, 255, 255), 2)
            cv2.putText(tile, 'carla pinhole', (485, 20), 0, 0.55, (0, 255, 255), 2)
            rows.append(tile)
        cv2.imwrite(os.path.join(out, '%s.jpg' % name), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(os.path.join(out, '%s_raw.jpg' % name), imgs[name])
    finally:
        for a in actors:
            if a.type_id.startswith('sensor'):
                a.stop()
        world.apply_settings(original)
        client.apply_batch([carla.command.DestroyActor(a) for a in actors if a])


if __name__ == '__main__':
    main()
