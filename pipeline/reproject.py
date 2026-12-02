"""Carry an earlier image of the chase view into the view of the current frame.

The g-buffer of depthview.py --gbuffer has the depth along the ray and the flags of every pixel of the chase view, so
where the surface a pixel shows was in the view of an earlier frame is known: still scenery by the ego motion
(odometry), a road user by its box (the same place in its box then), our own car where it is now. An earlier image
(an output of the generative model, or the ground truth in training) is fetched from there, and a pixel counts as
valid if the earlier frame showed the same surface (its depth there agrees), not something in front of it or
another part of the scene.

The generative model gets its earlier outputs this way (cloud/harmonizer_data.py, cloud/harmonizer_infer.py): given
as they were, what they show lies where it was on the screen, and the model learnt to keep detail on the screen
instead of on the scene (docs/progress/m4.md, 01/12/2026). Numpy and OpenCV only: it runs in the data loader.
"""
import csv
import functools
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from odometry import estimate_poses

UE_FROM_CV = np.array([[0., 0., 1.], [1., 0., 0.], [0., -1., 0.]])  # camera axes, as in surround.py
OBJECT, EGO = 8 | 16, 64  # g-buffer flags (surround.GB_FLAGS): the object layer (fallback, proxy), our own car
POSE = ('x', 'y', 'z', 'pitch', 'yaw', 'roll')


def world_from_pose(x, y, z, pitch, yaw, roll):
    # as surround.world_from_pose (carla.Transform.get_matrix; degrees)
    p, yw, r = np.radians([pitch, yaw, roll])
    cp, sp, cy, sy, cr, sr = np.cos(p), np.sin(p), np.cos(yw), np.sin(yw), np.cos(r), np.sin(r)
    return np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
                     [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
                     [sp, -cp * sr, cp * cr, z], [0., 0., 0., 1.]])


class Reprojector:
    def __init__(self, seq, view='drone_gt', pose='odom', reach=80.0):
        """seq: a sequence folder (calib.json, poses.csv, actors.csv, static_vehicles.csv); pose: the ego motion
        between frames from the odometry ('odom', as depthview.py) or the true poses ('gt'). Boxes further than
        reach (m) from our car are not looked at."""
        c = json.load(open(os.path.join(seq, 'calib.json')))['cameras'][view]
        self.w, self.h, self.reach = c['width'], c['height'], reach
        self.fx, self.fy, self.cx, self.cy = c['fx'], c['fy'], c['cx'], c['cy']
        m = np.array(c['ego_from_cam'])
        self.M, self.t = (m[:3, :3] @ UE_FROM_CV).astype(np.float32), m[:3, 3].astype(np.float32)
        v, u = np.mgrid[0:self.h, 0:self.w] + 0.5  # pixel centers
        d = np.stack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones_like(u)], -1).reshape(-1, 3)
        d = d @ self.M.T
        self.rays = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)  # ego frame
        rows = list(csv.DictReader(open(os.path.join(seq, 'poses.csv'))))
        mats = lambda rr: np.stack([world_from_pose(*[float(p[k]) for k in POSE]) for p in rr])  # noqa: E731
        self.true = mats(rows)
        self.est = self.true if pose == 'gt' else mats(estimate_poses(rows)[0])

        def box(a, key):  # (id, center, rotation, half size) in the world, as surround.actor_boxes
            m = world_from_pose(*[float(a[k]) for k in POSE])
            return (key, m[:3] @ [float(a['bb_x']), float(a['bb_y']), float(a['bb_z']), 1.0], m[:3, :3],
                    [float(a[k]) for k in ('ext_x', 'ext_y', 'ext_z')])

        def rows_of(name):
            path = os.path.join(seq, name)
            return list(csv.DictReader(open(path))) if os.path.exists(path) else []
        self.parked = [box(a, -1 - int(a['id'])) for a in rows_of('static_vehicles.csv')]
        self.moving = {}
        for a in rows_of('actors.csv'):
            self.moving.setdefault(int(a['frame']), []).append(box(a, int(a['id'])))

    def boxes(self, f, reach=None):
        # the road users of frame f in its ego frame: ids, centers (k,3), rotations (k,3,3), half sizes (k,3)
        items = self.moving.get(f, []) + self.parked
        if not items:
            return [], np.zeros((0, 3), np.float32), np.zeros((0, 3, 3), np.float32), np.zeros((0, 3), np.float32)
        e = np.linalg.inv(self.true[f])
        c = np.array([b[1] for b in items]) @ e[:3, :3].T + e[:3, 3]
        keep = np.linalg.norm(c[:, :2], axis=1) <= (reach or np.inf)
        r = e[:3, :3] @ np.array([b[2] for b in items])
        f32 = lambda x: x[keep].astype(np.float32)  # noqa: E731
        return [b[0] for b, k in zip(items, keep) if k], f32(c), f32(r), f32(np.array([b[3] for b in items]))

    def warp(self, f, depth, flags, earlier, tol=0.1, workers=1):
        """depth (h,w; meters along the ray), flags (h,w) of frame f; earlier: [(frame, its image (h,w,3) uint8, its
        depth, its flags)]. For each: the image as the view of frame f shows its content, and the valid pixels
        (h,w). workers: earlier frames worked on at once (threads)."""
        h, w = self.h, self.w
        fl = flags.reshape(-1)
        p = self.t + self.rays * depth.reshape(-1, 1).astype(np.float32)
        ego = (fl & EGO) > 0
        kind = np.where(ego, 2, (fl & OBJECT) > 0)  # scenery 0, a road user 1, our car 2
        # pixels on a road user: which box, and where in it
        on = np.nonzero((fl & OBJECT) > 0)[0]
        ids, c, r, hs = self.boxes(f, self.reach)
        if len(on) and len(ids):
            loc = np.einsum('nki,kij->nkj', p[on][:, None] - c[None], r)
            far = np.linalg.norm(np.clip(np.abs(loc) - hs[None], 0, None), axis=-1)  # 0 inside the box
            k = far.argmin(1)
            hit = far[np.arange(len(on)), k] < 0.3
            on, k, loc = on[hit], k[hit], loc[np.nonzero(hit)[0], k[hit]]
        else:
            on = on[:0]

        def one(e):
            f0, image0, depth0, flags0 = e
            T = (np.linalg.inv(self.est[f0]) @ self.est[f]).astype(np.float32)
            q = p @ T[:3, :3].T + T[:3, 3]  # still scenery, in the ego frame of the earlier frame
            if len(on):
                ids0, c0, r0, _ = self.boxes(f0)
                at = {key: i for i, key in enumerate(ids0)}
                idx = np.array([at.get(key, -1) for key in ids])[k]
                has = idx >= 0  # a road user that was not there then stays scenery: its depth will not agree
                q[on[has]] = c0[idx[has]] + np.einsum('nij,nj->ni', r0[idx[has]], loc[has])
            q[ego] = p[ego]
            pc = (q - self.t) @ self.M
            z = np.maximum(pc[:, 2], 1e-6)
            u, v = self.fx * pc[:, 0] / z + self.cx, self.fy * pc[:, 1] / z + self.cy
            ok = (pc[:, 2] > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            vi, ui = np.clip(v.astype(np.int32), 0, h - 1), np.clip(u.astype(np.int32), 0, w - 1)
            was = np.linalg.norm(q - self.t, axis=1)
            # the same surface then: the same kind of thing (the road that comes out from under a car is as far
            # away as the car was) at the same distance
            f0l = flags0[vi, ui]
            ok &= np.where((f0l & EGO) > 0, 2, (f0l & OBJECT) > 0) == kind
            ok &= (np.abs(depth0[vi, ui] - was) < tol * was) | ego
            image = cv2.remap(image0, (u - 0.5).reshape(h, w).astype(np.float32),
                              (v - 0.5).reshape(h, w).astype(np.float32), cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
            return image, ok.reshape(h, w)
        if workers > 1 and len(earlier) > 1:
            with ThreadPoolExecutor(workers) as pool:
                return list(pool.map(one, earlier))
        return [one(e) for e in earlier]


@functools.lru_cache(maxsize=16)
def reprojector(seq, view='drone_gt', pose='odom'):
    return Reprojector(seq, view, pose)


def load_gbuffer(render):
    # of a g-buffer render <dir>/render/<frame>.jpg: its depth (meters along the ray) and its flags
    d, name = os.path.dirname(os.path.dirname(render)), os.path.basename(render)[:-4] + '.png'
    return (cv2.imread(os.path.join(d, 'depth', name), cv2.IMREAD_UNCHANGED).astype(np.float32) / 100,
            cv2.imread(os.path.join(d, 'flags', name), cv2.IMREAD_UNCHANGED))
