"""M1: classic 360 surround view from the 4 fisheye cameras, on the GPU (PyTorch).

For every pixel of a virtual pinhole camera (chase/drone or top-down) a ray is intersected with a bowl
(flat ground near the car, rising wall further out). The hit point is projected into each fisheye with
its Kannala-Brandt model; rays that pass through the ego body are rejected. Cameras are blended with
weights that favour the optical axis and short distances, after per-camera gain compensation.

Everything that depends only on geometry (sampling grids, weights, hole and seam masks) is built once per
sequence (the TI SRV GPU-LUT pattern); each frame is jpeg decode + one grid_sample + gain solve + blend.

M2 additions: a world-anchored road texture from past frames fills ground no camera sees right now (under
the body and its overhangs), and a pre-rendered ego car is drawn on top.
"""
import argparse
import csv
import json
import os
import time
from math import cos, radians, sin

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.io as tio

from metrics import psnr, ssim
from odometry import estimate_poses

# camera axes: opencv (x right, y down, z forward) <-> carla/ue (x forward, y right, z up)
UE_FROM_CV = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., -1., 0.]])
CV_FROM_UE = UE_FROM_CV.T
FISHEYES = ['fish_front', 'fish_rear', 'fish_left', 'fish_right']
# g-buffer flag bits (gbuffer/flags/*.png): where each pixel's color comes from
GB_FLAGS = {'hole': 1,       # no data at all (black)
            'seam': 2,       # two or more cameras blended
            'history': 4,    # road texture from past frames
            'fallback': 8,   # proxy surface or ground behind it that no camera sees: plain bowl color, smeared
            'proxy': 16,     # seen surface of a 3d proxy
            'wall': 32,      # bowl wall: geometry is a guess, depth not trustworthy
            'ego': 64,       # pre-rendered ego car
            'depth': 128}    # geometry from per-camera depth instead of the bowl (pipeline/depthview.py --gbuffer)


class Camera:
    def __init__(self, c, device='cpu'):
        self.dev = torch.device(device)
        self.w, self.h = c['width'], c['height']
        self.fx, self.fy, self.cx, self.cy = c['fx'], c['fy'], c['cx'], c['cy']
        self.D = torch.tensor(c['D'] or [0., 0., 0., 0.], device=self.dev)
        m = torch.tensor(c['ego_from_cam'], dtype=torch.float32, device=self.dev)
        self.R, self.t = m[:3, :3], m[:3, 3]
        self.fisheye = c['model'] == 'kannala_brandt'
        self.theta_max = float(np.radians(c['fov'] / 2.0))
        self.ue_from_cv = UE_FROM_CV.to(self.dev)

    def pixel_rays(self):
        # unit ray directions in the ego frame for every pixel; pixel centers at +0.5
        v, u = torch.meshgrid(torch.arange(self.h, device=self.dev) + 0.5,
                              torch.arange(self.w, device=self.dev) + 0.5, indexing='ij')
        x, y = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        if self.fisheye:
            # invert theta_d(theta) with newton steps
            th_d, k = torch.hypot(x, y), self.D
            th = th_d.clone()
            for _ in range(10):
                t2 = th * th
                f = th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - th_d
                th = th - f / (1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3]))))
            s = torch.sin(th) / th_d.clamp_min(1e-9)
            d_cv = torch.stack([x * s, y * s, torch.cos(th)], -1).reshape(-1, 3)
        else:
            d_cv = torch.stack([x, y, torch.ones_like(u)], -1).reshape(-1, 3)
        d = d_cv @ self.ue_from_cv.T @ self.R.T
        return d / d.norm(dim=1, keepdim=True)

    def project(self, p):
        # ego-frame points (n,3) -> continuous pixel coords (u, v), off-axis angle, validity
        pc = (p - self.t) @ self.R @ self.ue_from_cv
        x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
        r = torch.hypot(x, y)
        theta = torch.atan2(r, z)
        if self.fisheye:
            k = self.D
            th2 = theta * theta
            th_d = theta * (1 + th2 * (k[0] + th2 * (k[1] + th2 * (k[2] + th2 * k[3]))))
            s = torch.where(r > 1e-9, th_d / r.clamp_min(1e-9), torch.zeros_like(r))
            u, v = self.fx * x * s + self.cx, self.fy * y * s + self.cy
            ok = theta < self.theta_max
        else:
            zz = z.clamp_min(1e-6)
            u, v = self.fx * x / zz + self.cx, self.fy * y / zz + self.cy
            ok = z > 0
        ok = ok & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        return u, v, theta, ok


def world_from_pose(x, y, z, pitch, yaw, roll):
    # same matrix as carla.Transform.get_matrix() (ue: x forward, y right, z up; degrees)
    p, yw, r = radians(pitch), radians(yaw), radians(roll)
    cp, sp, cy, sy, cr, sr = cos(p), sin(p), cos(yw), sin(yw), cos(r), sin(r)
    return torch.tensor([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
                         [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
                         [sp, -cp * sr, cp * cr, z], [0., 0., 0., 1.]], dtype=torch.float64)


def bowl_z(p, ground_z, flat_radius, curvature):
    # flat ground up to flat_radius, then a parabolic wall
    return ground_z + curvature * (torch.hypot(p[:, 0], p[:, 1]) - flat_radius).clamp_min(0.0) ** 2


def intersect_bowl(origin, dirs, ground_z, flat_radius, curvature, t_max=300.0, steps=96, iters=25):
    # first crossing of the ray below the bowl surface: coarse log-spaced march, then bisection
    ts = torch.cat([torch.zeros(1), torch.from_numpy(np.geomspace(0.05, t_max, steps)).float()]).to(dirs.device)

    def f(t):
        p = origin + dirs * t[:, None]
        return p[:, 2] - bowl_z(p, ground_z, flat_radius, curvature)

    n = len(dirs)
    lo = torch.zeros(n, device=dirs.device)
    hi = torch.full((n,), float('nan'), device=dirs.device)
    prev = f(lo)
    for t in ts[1:]:
        cur = f(torch.full((n,), float(t), device=dirs.device))
        open_ = torch.isnan(hi)
        hi = torch.where(open_ & (prev > 0) & (cur <= 0), t, hi)
        lo = torch.where(torch.isnan(hi), t, lo)
        prev = cur
    found = ~torch.isnan(hi)
    hi = torch.where(found, hi, lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        p = origin + dirs * mid[:, None]
        above = p[:, 2] > bowl_z(p, ground_z, flat_radius, curvature)
        lo, hi = torch.where(above, mid, lo), torch.where(above, hi, mid)
    return origin + dirs * hi[:, None], found


def segment_hits_box(a, b, center, half, margin=0.03, skip=0.15):
    # does segment a->b (n,3) cross the axis-aligned box? slab test.
    # the first `skip` meters are ignored: cameras sit on the body surface, sometimes just inside the box
    lo, hi = center - half - margin, center + half + margin
    seg = b - a
    a = a + seg * (skip / seg.norm(dim=1, keepdim=True).clamp_min(1e-9))
    d = b - a
    t1, t2 = (lo - a) / d, (hi - a) / d
    tmin = torch.nan_to_num(torch.minimum(t1, t2), nan=-1e9).amax(dim=1)
    tmax = torch.nan_to_num(torch.maximum(t1, t2), nan=1e9).amin(dim=1)
    return (tmax >= tmin.clamp_min(0.0)) & (tmin <= 1.0)


def _slabs(o, d, c, h, r, s=None):
    # entry/exit parameters (p,) of the lines o + t d (o (3,), d (p,3)) in oriented boxes (center c, half size h,
    # world_from_box r: (p,3), (p,3), (p,3,3)), one box per line. With s (p,3) the front (+x), the rear and the two
    # sides of a box lean inwards by that many meters per meter of height (car_shapes); its base keeps the size h
    lo = torch.einsum('pj,pji->pi', o - c, r)
    ld = torch.einsum('pj,pji->pi', d, r)
    if s is None:
        t1, t2 = (-h - lo) / ld, (h - lo) / ld
        tmin = torch.nan_to_num(torch.minimum(t1, t2), nan=-1e9).amax(dim=-1)
        tmax = torch.nan_to_num(torch.maximum(t1, t2), nan=1e9).amin(dim=-1)
        return tmin, tmax
    one, zero = torch.ones_like(s[:, 0]), torch.zeros_like(s[:, 0])
    # the six faces as half spaces n . x <= lim in the frame of the box
    n = torch.stack([torch.stack(v, -1) for v in ((one, zero, s[:, 0]), (-one, zero, s[:, 1]), (zero, one, s[:, 2]),
                                                  (zero, -one, s[:, 2]), (zero, zero, one), (zero, zero, -one))], 1)
    lim = torch.stack([h[:, 0] - s[:, 0] * h[:, 2], h[:, 0] - s[:, 1] * h[:, 2], h[:, 1] - s[:, 2] * h[:, 2],
                       h[:, 1] - s[:, 2] * h[:, 2], h[:, 2], h[:, 2]], 1)
    den, gap = torch.einsum('pkj,pj->pk', n, ld), lim - torch.einsum('pkj,pj->pk', n, lo)
    t = gap / den
    tmin = torch.where(den < 0, t, torch.full_like(t, -1e9)).amax(dim=1)
    tmax = torch.where(den > 0, t, torch.full_like(t, 1e9)).amin(dim=1)
    # a line along a face and outside it never enters
    return tmin, torch.where(((den == 0) & (gap < 0)).any(dim=1), torch.full_like(tmax, -2e9), tmax)


def _candidates(o, dirs, boxes):
    # (ray, box) index pairs whose ray from o (3,) along the unit dirs (n,3) can meet the box: inside the cone
    # around the box's bounding sphere (every ray if o is inside the sphere). Each far box covers a small patch of
    # the view, so this one matrix product leaves a small share of the n x k slab tests.
    c, h = boxes[:2]
    v = c - o
    dist, rad = v.norm(dim=1), h.norm(dim=1)
    cos_a = torch.where(dist > rad, (1 - (rad / dist.clamp_min(1e-6)) ** 2).clamp_min(0).sqrt(),
                        torch.full_like(dist, -2.0))
    return ((dirs @ (v / dist.clamp_min(1e-6)[:, None]).T) >= cos_a).nonzero(as_tuple=True)


def ray_boxes_hit(o, d, boxes):
    # distance along unit rays from the origin o (3,) to the nearest box in front of it (inf where none) and the
    # index of that box (-1)
    t = torch.full(d.shape[:1], float('inf'), device=d.device)
    idx = torch.full(d.shape[:1], -1, dtype=torch.long, device=d.device)
    ri, bi = _candidates(o, d, boxes)
    if len(ri):
        tmin, tmax = _slabs(o, d[ri], *(x[bi] for x in boxes))
        tm = torch.where((tmax >= tmin) & (tmin > 0), tmin, float('inf'))
        t.scatter_reduce_(0, ri, tm, reduce='amin')
        first = torch.isfinite(tm) & (tm == t[ri])
        idx[ri[first]] = bi[first]
    return t, idx


def ray_boxes_t(o, d, boxes):
    return ray_boxes_hit(o, d, boxes)[0]


def segment_hits_boxes(a, b, boxes, pull=0.02):
    # does the segment from the camera a (3,) to each point b (n,3) cross any oriented box? the end is pulled
    # `pull` m towards a, so a point lying on a face turned towards a is not blocked by its own box
    seg = b - a
    n = seg.norm(dim=1, keepdim=True).clamp_min(1e-6)
    hit = torch.zeros(len(b), dtype=torch.bool, device=b.device)
    ri, bi = _candidates(a, seg / n, boxes)
    if len(ri):
        tmin, tmax = _slabs(a, (seg * (1 - pull / n))[ri], *(x[bi] for x in boxes))
        hit[ri[(tmax >= tmin.clamp_min(0.0)) & (tmin <= 1.0)]] = True
    return hit


def actor_boxes(seq):
    """Boxes (center, world_from_box, half size, id) in world coordinates (float64): {frame: [...]} from actors.csv
    and the list of parked vehicles from static_vehicles.csv, which belong to every frame. An object keeps its id
    through the sequence (parked ones below zero: each file counts from its own zero)."""
    def rows(name):
        path = os.path.join(seq, name)
        return csv.DictReader(open(path)) if os.path.exists(path) else []

    def box(a, key):
        m = world_from_pose(*[float(a[k]) for k in ('x', 'y', 'z', 'pitch', 'yaw', 'roll')])
        c = m @ torch.tensor([float(a['bb_x']), float(a['bb_y']), float(a['bb_z']), 1.0], dtype=torch.float64)
        return c[:3], m[:3, :3], [float(a[k]) for k in ('ext_x', 'ext_y', 'ext_z')], key

    out = {}
    for a in rows('actors.csv'):
        out.setdefault(int(a['frame']), []).append(box(a, int(a['id'])))
    return out, [box(a, -1 - int(a['id'])) for a in rows('static_vehicles.csv')]


def boxes_in_ego(items, world_from_ego, device, max_dist=40.0, ids=False):
    # world boxes -> ego-frame tensors (centers (k,3), half sizes (k,3), rotations (k,3,3)) within max_dist; with
    # ids, the id of each of them too (actor_boxes)
    ego_from_world = torch.linalg.inv(world_from_ego)
    cs, hs, rs, keys = [], [], [], []
    for c, r, h, key in items:
        ce = ego_from_world[:3, :3] @ c + ego_from_world[:3, 3]
        if float(ce[:2].norm()) <= max_dist:
            cs.append(ce)
            rs.append(ego_from_world[:3, :3] @ r)
            hs.append(torch.tensor(h, dtype=torch.float64))
            keys.append(key)
    out = tuple(torch.stack(x).float().to(device) for x in (cs, hs, rs)) if cs else None
    return (out, keys) if ids else out


def car_shapes(boxes):
    """Boxes (centers (k,3), half sizes (k,3), rotations (k,3,3); x forward, z up) as generic shapes: what has the
    size of a car becomes a body up to the belt line and a cabin on it whose glass leans inwards up to a roof a
    third of the car long (hood a third, trunk a tenth: between a sedan and a hatchback); two-wheelers, vans,
    trucks and buses stay boxes. Returns the shapes (centers, half sizes, rotations, lean: see _slabs), the kind of
    each (0 box or body, 1 cabin) and the index of the box it is cut from. Only the size of the box decides, as it
    will with the boxes of a detector."""
    c, h, r = boxes
    car = (h[:, 1] >= 0.6) & (h[:, 2] <= 0.95) & (h[:, 0] <= 2.8)
    own, n = torch.arange(len(c), device=c.device), int(car.sum())

    def part(sel, offset, scale, lean=(0.0, 0.0, 0.0)):
        hs = h[sel]
        s = torch.stack([lean[0] * hs[:, 0], lean[1] * hs[:, 0], lean[2] * hs[:, 1]], 1) / (0.9 * hs[:, 2:])
        return (c[sel] + torch.einsum('kij,kj->ki', r[sel], hs * torch.tensor(offset, device=c.device)),
                hs * torch.tensor(scale, device=c.device), r[sel], s)
    # the cabin: from 0.80 of the half length behind the centre to 0.36 before it at the belt line, 0.58 to 0.05
    # at the roof; 0.90 of the width below, 0.78 above
    # two-wheelers: a slab along the bike, a quarter of the box wide; pedestrians (about as long as wide) stay boxes
    thin = (h[:, 1] < 0.6) & (h[:, 0] > 1.5 * h[:, 1])
    big = ~car & ~thin
    parts = [part(big, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), part(thin, (0.0, 0.0, 0.0), (1.0, 0.25, 1.0)),
             part(car, (0.0, 0.0, -0.45), (1.0, 1.0, 0.55)),
             part(car, (-0.22, 0.0, 0.55), (0.58, 0.90, 0.45), (0.31, 0.22, 0.12))]
    kind = torch.tensor([0] * len(c) + [1] * n, device=c.device)
    return tuple(torch.cat(x) for x in zip(*parts)), kind, torch.cat([own[big], own[thin], own[car], own[car]])


class SurroundRenderer:
    """Geometry built once; render() turns 4 fisheye images into the virtual view.

    With boxes of other road users (3D proxies), rays that reach a box first take the box surface instead of the
    bowl, and fisheye samples whose line of sight is blocked by a box are dropped; that part is rebuilt per frame.

    The default bowl is flat out to 40 m: most of a chase view is road, and on Town10 this beat an 8 m bowl by
    1-2 dB. Pulling the wall in per azimuth to obstacles seen by stereo did not help, even with exact depth.
    """

    def __init__(self, calib, view, ego_height, flat_radius=40.0, curvature=0.05, sharpness=2.0, device='cuda',
                 cams=FISHEYES, body=None):
        dev = torch.device(device)
        self.dev, self.sharpness, self.body = dev, sharpness, body
        vcam = Camera(calib['cameras'][view], dev)
        self.h, self.w = vcam.h, vcam.w
        self.origin, self.rays = vcam.t, vcam.pixel_rays()
        pts, found = intersect_bowl(self.origin, self.rays, -ego_height, flat_radius, curvature)
        self.pts, self.found = pts, found
        self.depth = torch.where(found, (pts - self.origin).norm(dim=1), torch.zeros_like(pts[:, 0]))
        self.on_ground = (found & (torch.hypot(pts[:, 0], pts[:, 1]) <= flat_radius)).reshape(self.h, self.w)
        self.box_c = torch.tensor(calib['ego']['bbox_center'], device=dev)
        self.box_h = torch.tensor(calib['ego']['bbox_extent'], device=dev)
        self.cams = [Camera(calib['cameras'][name], dev) for name in cams]
        self.grid, self.weight = self._lut(pts, found)  # (n,h,w,2), (n,h,w)
        self.hole = self.weight.sum(0) <= 0
        self.seam = self._seam(self.weight)

    @staticmethod
    def _seam(weight):
        ws = weight.sort(dim=0).values
        return (ws[-1] > 0) & (ws[-2] > 0.25 * ws[-1])

    def _lut(self, pts, valid, boxes=None):
        grids, weights = [], []
        for i, cam in enumerate(self.cams):
            u, v, theta, ok = cam.project(pts)
            # grid_sample with align_corners=False: -1/+1 are the outer edges of the image
            grids.append(torch.stack([2 * u / cam.w - 1, 2 * v / cam.h - 1], -1).reshape(self.h, self.w, 2))
            ok = ok & valid & ~own_body(cam, pts, grids[-1], self.box_c, self.box_h,
                                        None if self.body is None else self.body[i])
            if boxes is not None:
                ok = ok & ~segment_hits_boxes(cam.t, pts, boxes)
            dist = (pts - cam.t).norm(dim=1)
            w = torch.where(ok, ((cam.theta_max - theta) / cam.theta_max).clamp_min(0) ** self.sharpness
                            / dist.clamp_min(0.5), torch.zeros_like(dist))
            weights.append(w.reshape(self.h, self.w))
        return torch.stack(grids), torch.stack(weights)

    def gains(self, samples, weight, sigma_n=10.0, sigma_g=0.1):
        # opencv-style per-camera, per-channel gains from mean intensities in pairwise overlaps (1/4 resolution)
        s = samples[:, :, ::4, ::4]
        valid = (weight[:, ::4, ::4] > 0).float()
        cnt = torch.einsum('ihw,jhw->ij', valid, valid)                       # overlap pixel counts
        sums = torch.einsum('ichw,jhw->ijc', s * valid[:, None], valid)       # sum of cam i inside overlap(i,j)
        mean = (sums / cnt.clamp_min(1)[..., None]).cpu().double().numpy()
        cnt = cnt.cpu().double().numpy()
        n = len(self.cams)
        out = np.ones((n, 3))
        for ch in range(3):
            a, b = np.zeros((n, n)), np.zeros(n)
            for i in range(n):
                for j in range(n):
                    if i == j or cnt[i, j] < 100:
                        continue
                    mi, mj = mean[i, j, ch], mean[j, i, ch]
                    a[i, i] += cnt[i, j] * (mi * mi / sigma_n ** 2 + 1 / sigma_g ** 2)
                    a[i, j] -= cnt[i, j] * mi * mj / sigma_n ** 2
                    b[i] += cnt[i, j] / sigma_g ** 2
            for i in range(n):
                if a[i, i] == 0:
                    a[i, i], b[i] = 1.0, 1.0
            out[:, ch] = np.linalg.solve(a, b)
        return torch.tensor(out, dtype=torch.float32, device=self.dev)

    @torch.no_grad()
    def render(self, images, compensate=True, boxes=None):
        """images: (n,3,H,W) float 0..255 on the device, in camera order; boxes: ego-frame proxies or None.

        Returns the (3,h,w) image and a g-buffer dict: gains (4,3); (h,w) masks hole, seam, ground (flat ground
        plane), proxy (on a proxy box), base_hole (hole of the fixed bowl); depth (h,w) in meters, 0 = no
        geometry; pts (h*w,3) the ego-frame point each pixel shows.
        With boxes, pixels no camera sees on the proxy geometry (box tops, ground behind a vehicle) keep the plain
        bowl result but stay marked as holes, so the road history can still replace them.
        """
        def blend(grid, weight):
            s = F.grid_sample(images, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
            return (s * g[:, :, None, None] * weight[:, None]).sum(0) / weight.sum(0).clamp_min(1e-9)[None]

        g = torch.ones(len(self.cams), 3, device=self.dev)
        if compensate:
            g = self.gains(F.grid_sample(images, self.grid, mode='bilinear', padding_mode='zeros',
                                         align_corners=False), self.weight)
        out = blend(self.grid, self.weight)
        gb = {'gains': g, 'hole': self.hole, 'seam': self.seam, 'ground': self.on_ground, 'base_hole': self.hole,
              'proxy': torch.zeros_like(self.hole), 'depth': self.depth.reshape(self.h, self.w), 'pts': self.pts}
        if boxes is None:
            return out.clamp(0, 255), gb
        t_box = ray_boxes_t(self.origin, self.rays, boxes)
        # a proxy is a known object, the bowl wall only a guess: behind the wall (vehicles past ~42 m) the box wins
        on_box = (t_box < (self.pts - self.origin).norm(dim=1)) | (torch.isfinite(t_box) & ~self.on_ground.reshape(-1))
        pts = torch.where(on_box[:, None], self.origin + self.rays * t_box[:, None], self.pts)
        grid, weight = self._lut(pts, self.found | on_box, boxes)
        hole = weight.sum(0) <= 0
        out = torch.where(hole[None], out, blend(grid, weight))
        depth = torch.where(on_box, t_box, self.depth).reshape(self.h, self.w)
        on_box = on_box.reshape(self.h, self.w)
        gb.update(hole=hole, seam=self._seam(weight), ground=self.on_ground & ~on_box, proxy=on_box, depth=depth,
                  pts=pts)
        return out.clamp(0, 255), gb


class GroundHistory:
    """Road texture in world coordinates, kept from past frames.

    Texels sit on a fixed world grid and the window around the ego scrolls by whole texels, so stored colors are
    never resampled. Each texel keeps its best recent observation: a new one replaces it when its quality (same
    angle/distance weight as the blend) beats the stored quality, which fades every frame.
    """

    def __init__(self, calib, size_m=16.0, res=0.02, fade=0.97, device='cuda', cams=FISHEYES, body=None):
        self.dev, self.res, self.fade, self.body = torch.device(device), res, fade, body
        self.n = int(round(size_m / res))
        self.cams = [Camera(calib['cameras'][c], self.dev) for c in cams]
        self.box_c = torch.tensor(calib['ego']['bbox_center'], device=self.dev)
        self.box_h = torch.tensor(calib['ego']['bbox_extent'], device=self.dev)
        self.color = torch.zeros(3, self.n, self.n, device=self.dev)
        self.q = torch.zeros(self.n, self.n, device=self.dev)
        self.corner = None  # world texel index (ix, iy) of texel (0, 0); rows follow world y, columns world x
        r = (torch.arange(self.n, device=self.dev, dtype=torch.float32) + 0.5) * res
        self.ty, self.tx = torch.meshgrid(r, r, indexing='ij')  # texel centers in meters from the window corner

    def _scroll(self, corner):
        if self.corner is not None:
            dx, dy = corner[0] - self.corner[0], corner[1] - self.corner[1]
            for t in (self.color, self.q):
                t.copy_(torch.roll(t, shifts=(-dy, -dx), dims=(-2, -1)))
                # clear what wrapped around
                if dy:
                    t[..., (slice(-dy, None) if dy > 0 else slice(None, -dy)), :] = 0
                if dx:
                    t[..., (slice(-dx, None) if dx > 0 else slice(None, -dx))] = 0
        self.corner = corner

    @torch.no_grad()
    def update(self, images, gains, world_from_ego, ground_z, boxes=None):
        """images (4,3,H,W) of this frame, gains (4,3) from the renderer, world_from_ego (4,4) float64,
        boxes: ego-frame proxies; ground hidden behind them (and their own pixels) is not stored."""
        ex, ey = float(world_from_ego[0, 3]), float(world_from_ego[1, 3])
        self._scroll((int(np.floor(ex / self.res)) - self.n // 2, int(np.floor(ey / self.res)) - self.n // 2))
        # texel centers -> ego frame; the large world offset is removed in float64 before going to float32
        m = world_from_ego.numpy()
        off = [self.corner[0] * self.res - m[0, 3], self.corner[1] * self.res - m[1, 3], ground_z - m[2, 3]]
        rel = torch.stack([self.tx + off[0], self.ty + off[1], torch.full_like(self.tx, off[2])], -1).reshape(-1, 3)
        p = rel @ torch.from_numpy(m[:3, :3]).float().to(self.dev)
        if boxes is not None:
            near = boxes[0][:, :2].norm(dim=1) <= self.n * self.res
            boxes = tuple(x[near] for x in boxes) if near.any() else None
        grids, weights = [], []
        for i, cam in enumerate(self.cams):
            u, v, theta, ok = cam.project(p)
            grids.append(torch.stack([2 * u / cam.w - 1, 2 * v / cam.h - 1], -1).reshape(self.n, self.n, 2))
            ok = ok & ~own_body(cam, p, grids[-1], self.box_c, self.box_h, None if self.body is None else self.body[i])
            if boxes is not None:
                ok = ok & ~segment_hits_boxes(cam.t, p, boxes)
            dist = (p - cam.t).norm(dim=1)
            w = torch.where(ok, ((cam.theta_max - theta) / cam.theta_max).clamp_min(0) ** 2 / dist.clamp_min(0.5),
                            torch.zeros_like(dist))
            weights.append(w.reshape(self.n, self.n))
        w = torch.stack(weights)
        s = F.grid_sample(images, torch.stack(grids), mode='bilinear', padding_mode='zeros', align_corners=False)
        obs = (s * gains[:, :, None, None] * w[:, None]).sum(0) / w.sum(0).clamp_min(1e-9)
        q_obs = w.max(0).values
        self.q *= self.fade
        better = q_obs > self.q
        self.color[:, better] = obs[:, better]
        self.q[better] = q_obs[better]

    @torch.no_grad()
    def fill(self, img, gb, world_from_ego):
        """Fill g-buffer holes that lie on the flat ground with stored texels. Returns image and filled mask."""
        h, w = gb['hole'].shape
        m = world_from_ego.numpy()
        off = torch.tensor([m[0, 3] - self.corner[0] * self.res, m[1, 3] - self.corner[1] * self.res],
                           dtype=torch.float32, device=self.dev)
        xy = gb['pts'] @ torch.from_numpy(m[:2, :3]).float().to(self.dev).T + off  # meters from the corner
        grid = (2 * xy / (self.n * self.res) - 1).reshape(1, h, w, 2)
        # colors are zero where nothing is stored, so normalizing by the sampled validity avoids dark fringes
        valid = (self.q > 0).float()
        tex = F.grid_sample(torch.cat([self.color, valid[None]])[None], grid, mode='bilinear',
                            padding_mode='zeros', align_corners=False)[0]
        filled = gb['hole'] & gb['ground'] & (tex[3] > 0.5)
        return torch.where(filled[None], tex[:3] / tex[3].clamp_min(1e-6), img), filled


def own_body(cam, pts, grid, box_c, box_h, mask):
    # is the ego car in the way between the camera and each point? with a body mask of the camera: the pixel
    # shows the car; without: the line of sight crosses the ego bounding box
    if mask is None:
        return segment_hits_box(cam.t.expand_as(pts), pts, box_c, box_h)
    return F.grid_sample(mask[None, None], grid[None], mode='nearest', padding_mode='zeros',
                         align_corners=False).reshape(-1) > 0.5


def load_depth(path, device):
    # carla depth png (bgr on disk): meters = (r + g*256 + b*65536) / (256^3 - 1) * 1000
    a = torch.from_numpy(cv2.imread(path)).to(device).float()
    return (a[..., 2] + a[..., 1] * 256 + a[..., 0] * 65536) / (256 ** 3 - 1) * 1000


DEPTH_TWIN = {'stereo_l': 'stereo_depth'}  # depth cameras not named <camera>_depth (sim/rig.py)


def gt_depth(seq, n, frame, cam, device):
    """ground-truth meters along the ray of every pixel of camera n, (h,w); a pinhole depth camera stores the
    distance along the optical axis"""
    d = load_depth(os.path.join(seq, DEPTH_TWIN.get(n, n + '_depth'), '%06d.png' % frame), device)
    if cam.fisheye:
        return d
    v, u = torch.meshgrid(torch.arange(cam.h, device=device) + 0.5, torch.arange(cam.w, device=device) + 0.5,
                          indexing='ij')
    return d * torch.sqrt(((u - cam.cx) / cam.fx) ** 2 + ((v - cam.cy) / cam.fy) ** 2 + 1)


def body_masks(seq, frame, calib, cams, device):
    """Pixels of each camera that show the ego car, as (n,H,W) 0/1: points of one ground-truth depth frame that
    lie inside the ego bounding box, above the road, grown by 2 px. Stands in for the mask a real rig gets once at
    calibration; cameras on the roof need it, because they sit inside the bounding box."""
    c = torch.tensor(calib['ego']['bbox_center'], device=device)
    half = torch.tensor(calib['ego']['bbox_extent'], device=device) + 0.05
    out = []
    for n in cams:
        cam = Camera(calib['cameras'][n], device)
        d = gt_depth(seq, n, frame, cam, device)
        p = cam.t + cam.pixel_rays() * d.reshape(-1, 1)
        inside = ((p - c).abs() <= half).all(1) & (p[:, 2] > 0.15)
        out.append(F.max_pool2d(inside.reshape(1, 1, cam.h, cam.w).float(), 5, 1, 2)[0, 0])
    return torch.stack(out)


def load_fisheyes(seq, frame, device, cams=FISHEYES):
    # jpeg decode on the gpu (nvjpeg) when available
    data = [tio.read_file(os.path.join(seq, n, '%06d.jpg' % frame)) for n in cams]
    imgs = tio.decode_jpeg(data, device=device)
    return torch.stack(imgs).float()[:, [2, 1, 0]]  # rgb -> bgr to match opencv outputs


def ego_sprite(seq, frame, view, calib, device):
    """Look of the ego car from the virtual camera, standing in for the fixed car model of a real system.

    Cut from one ground-truth frame with its instance mask (the instance under the projected bbox center) and
    reused for every frame. Returns bgr (3,h,w) float and alpha (h,w), or None if the view has no instance mask.
    If something stands between the camera and the ego car at that frame (an orbited chase view next to a truck),
    the instance under the center is not the ego: it is the one found there in most frames, and the sprite is cut
    from the frame that shows most of it.
    """
    folder = os.path.join(seq, view.replace('_gt', '_inst'))
    if not os.path.exists(os.path.join(folder, '%06d.png' % frame)):
        return None

    def key_of(f):  # g/b channels hold the instance id
        inst = cv2.imread(os.path.join(folder, '%06d.png' % f)).astype(np.int32)
        return inst[..., 1] * 256 + inst[..., 0]

    u, v, _, _ = Camera(calib['cameras'][view]).project(torch.tensor([calib['ego']['bbox_center']]))
    keys = {f: key_of(f) for f in sorted({frame, *range(0, len(os.listdir(folder)), 10)})}
    ids = [int(k[int(v), int(u)]) for k in keys.values()]
    ego = max(set(ids), key=ids.count)
    if keys[frame][int(v), int(u)] != ego:
        frame = max(keys, key=lambda f: int((keys[f] == ego).sum()))
        print('ego car hidden at the sprite frame: sprite cut from frame %d instead' % frame)
    mask = (keys[frame] == ego).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)
    bgr = cv2.imread(os.path.join(seq, view, '%06d.jpg' % frame))
    return (torch.from_numpy(bgr).permute(2, 0, 1).float().to(device), torch.from_numpy(alpha).to(device))


def to_bgr_u8(t):
    return t.round().byte().permute(1, 2, 0).contiguous().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--view', default='drone_gt', help='virtual camera from calib.json, e.g. drone_gt or topdown_gt')
    ap.add_argument('--frames', type=int, nargs='*', default=None,
                    help='frame ids, default all (the road history only sees the frames given)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--flat-radius', type=float, default=40.0)
    ap.add_argument('--curvature', type=float, default=0.05)
    ap.add_argument('--no-gain', action='store_true')
    ap.add_argument('--no-save', action='store_true', help='only time the gpu path, write nothing per frame')
    ap.add_argument('--video', action='store_true', help='write an mp4 of [render | ground truth]')
    ap.add_argument('--sprite-frame', type=int, default=0,
                    help='frame the ego car sprite is cut from (excluded from scores), -1 = no ego car')
    ap.add_argument('--no-history', action='store_true', help='do not fill holes from the road texture history')
    ap.add_argument('--no-proxies', action='store_true',
                    help='no 3d proxies at all: ignore actors.csv and static_vehicles.csv')
    ap.add_argument('--no-parked', action='store_true', help='ignore static_vehicles.csv (parked map vehicles)')
    ap.add_argument('--proxy-dist', type=float, default=150.0,
                    help='3d proxies for road users within this distance (at 40 m, vehicles past the flat ground had '
                         'no proxy and the refiner blurred them away); capture.py logs moving actors to 150 m')
    ap.add_argument('--pose', choices=['gt', 'odom'], default='gt',
                    help='ego pose for the road history: simulator ground truth, or wheel+gyro odometry with '
                         'simulated sensor errors (pipeline/odometry.py)')
    ap.add_argument('--gbuffer', action='store_true', help='write render, depth and flags per frame to <out>/gbuffer')
    ap.add_argument('--cams', nargs='+', default=FISHEYES, help='fisheye cameras to stitch')
    ap.add_argument('--body-frame', type=int, default=-1,
                    help='reject the ego car with per-camera body masks cut from the ground-truth depth of this '
                         'frame (sequences of capture.py --ceiling) instead of the bounding box test')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    dev = torch.device(args.device)
    sync = torch.cuda.synchronize if dev.type == 'cuda' else (lambda: None)

    calib = json.load(open(os.path.join(args.seq, 'calib.json')))
    poses = list(csv.DictReader(open(os.path.join(args.seq, 'poses.csv'))))
    heights = [float(p['z']) - float(p['ground_z']) for p in poses if p['ground_z']]
    ego_height = float(np.median(heights)) if heights else 0.0
    frames = args.frames if args.frames else list(range(len(poses)))
    out_dir = args.out or os.path.join('data', 'm1', os.path.basename(os.path.normpath(args.seq)), args.view)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.perf_counter()
    body = body_masks(args.seq, args.body_frame, calib, args.cams, dev) if args.body_frame >= 0 else None
    r = SurroundRenderer(calib, args.view, ego_height, args.flat_radius, args.curvature, device=dev, cams=args.cams,
                         body=body)
    sync()
    print('device %s | lut %dx%d built in %.2f s (ego origin %.2f m above road); holes %.1f%%, seams %.1f%%'
          % (dev, r.w, r.h, time.perf_counter() - t0, ego_height, 100 * float(r.hole.float().mean()),
             100 * float(r.seam.float().mean())))
    cv2.imwrite(os.path.join(out_dir, 'hole.png'), r.hole.byte().cpu().numpy() * 255)
    cv2.imwrite(os.path.join(out_dir, 'seam.png'), r.seam.byte().cpu().numpy() * 255)

    sprite = ego_sprite(args.seq, args.sprite_frame, args.view, calib, dev) if args.sprite_frame >= 0 else None
    ego = sprite[1] > 0.5 if sprite else torch.zeros_like(r.hole)
    covered = ~r.hole & ~ego
    full = torch.ones_like(r.hole)
    print('ego car sprite: %s | covered %.1f%%, ego %.1f%%, hole %.1f%% of the view'
          % ('frame %d' % args.sprite_frame if sprite else 'none', 100 * float(covered.float().mean()),
             100 * float(ego.float().mean()), 100 * float((r.hole & ~ego).float().mean())))

    hist = None if args.no_history else GroundHistory(calib, device=dev, cams=args.cams, body=body)
    hist_poses = poses if args.pose == 'gt' else estimate_poses(poses)[0]
    if args.gbuffer:
        for d in ('render', 'depth', 'flags'):
            os.makedirs(os.path.join(out_dir, 'gbuffer', d), exist_ok=True)
        with open(os.path.join(out_dir, 'gbuffer', 'meta.json'), 'w') as fh:
            json.dump({'view': args.view, 'flags': GB_FLAGS, 'depth': 'uint16 png, centimeters along the ray, 0 = none',
                       'render': 'jpeg q95, bgr', 'pose': args.pose}, fh, indent=1)
    actors, parked = ({}, []) if args.no_proxies else actor_boxes(args.seq)
    if args.no_parked:
        parked = []
    proxies = bool(actors or parked)
    label = 'render (M2)' if hist or sprite or proxies else 'render (M1)'
    print('road history: %s (pose %s) | 3d proxies: %s'
          % ('on' if hist else 'off', args.pose, '%s (%d parked vehicles)' % ('on' if proxies else 'off', len(parked))))
    writer, rows, filled_frac = None, [], []
    timing = {'load+decode': [], 'render': [], 'save': []}
    for f in frames:
        sync(); a = time.perf_counter()
        imgs = load_fisheyes(args.seq, f, dev, args.cams)
        sync(); b = time.perf_counter()
        p = poses[f]
        m_world = world_from_pose(*[float(p[k]) for k in ('x', 'y', 'z', 'pitch', 'yaw', 'roll')])
        boxes = boxes_in_ego(actors.get(f, []) + parked, m_world, dev, args.proxy_dist) if proxies else None
        img, gb = r.render(imgs, compensate=not args.no_gain, boxes=boxes)
        g, filled = gb['gains'], torch.zeros_like(gb['hole'])
        if hist:
            # boxes stay in the ego frame (as a detector sees them); only the texture uses the pose
            hp = hist_poses[f]
            m_hist = world_from_pose(*[float(hp[k]) for k in ('x', 'y', 'z', 'pitch', 'yaw', 'roll')])
            hist.update(imgs, g, m_hist, float(p['ground_z'] or p['z']), boxes)
            img, filled = hist.fill(img, gb, m_hist)
            filled_frac.append(float(filled.float().mean()))
        if sprite:
            img = img * (1 - sprite[1]) + sprite[0] * sprite[1]
        if args.gbuffer:
            flags = {'hole': gb['hole'] & gb['base_hole'] & ~filled & ~ego, 'seam': gb['seam'], 'history': filled,
                     'fallback': gb['hole'] & ~gb['base_hole'] & ~filled, 'proxy': gb['proxy'] & ~gb['hole'],
                     'wall': (gb['depth'] > 0) & ~gb['ground'] & ~gb['proxy'], 'ego': ego}
            code = sum(m.to(torch.uint8) * GB_FLAGS[k] for k, m in flags.items())
            name = '%06d' % f
            cv2.imwrite(os.path.join(out_dir, 'gbuffer', 'render', name + '.jpg'), to_bgr_u8(img),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            depth_cm = (gb['depth'] * 100).round().clamp(0, 65535).to(torch.int32).cpu().numpy().astype(np.uint16)
            cv2.imwrite(os.path.join(out_dir, 'gbuffer', 'depth', name + '.png'), depth_cm)
            cv2.imwrite(os.path.join(out_dir, 'gbuffer', 'flags', name + '.png'), code.cpu().numpy())
        sync(); c = time.perf_counter()
        gt_t = tio.decode_jpeg(tio.read_file(os.path.join(args.seq, args.view, '%06d.jpg' % f)), device=dev)
        gt_t = gt_t.float()[[2, 1, 0]]
        # frames whose ground truth was blocked by a static object, and the sprite source frame, are not scored
        if poses[f].get('occluded') != '1' and not (sprite and f == args.sprite_frame):
            rows.append([f, psnr(img, gt_t, covered), ssim(img, gt_t, covered), psnr(img, gt_t, full),
                         ssim(img, gt_t, full)])
        if not args.no_save or args.video:
            side = np.hstack([to_bgr_u8(img), to_bgr_u8(gt_t)])
            cv2.putText(side, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(side, 'ground truth', (r.w + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            if not args.no_save:
                cv2.imwrite(os.path.join(out_dir, '%06d_compare.jpg' % f), side, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if args.video:
                if writer is None:
                    writer = cv2.VideoWriter(os.path.join(out_dir, 'compare.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                             10, (side.shape[1], side.shape[0]))
                writer.write(side)
        d = time.perf_counter()
        timing['load+decode'].append(b - a)
        timing['render'].append(c - b)
        timing['save'].append(d - c)
    if writer:
        writer.release()
    skip = 1 if len(frames) > 1 else 0  # first frame includes cuda warm-up
    print('%d frames | per frame (ms, median): load+decode %.1f, render%s%s %.1f, psnr+save %.1f'
          % (len(frames), 1000 * np.median(timing['load+decode'][skip:]), ' + road history' if hist else '',
             ' + proxies' if proxies else '', 1000 * np.median(timing['render'][skip:]),
             1000 * np.median(timing['save'][skip:])))
    if hist:
        print('road history filled %.2f%% of the view on average (%.2f%% on the last frame)'
              % (100 * np.mean(filled_frac), 100 * filled_frac[-1]))
    cols = ['frame', 'psnr_covered', 'ssim_covered', 'psnr_full', 'ssim_full']
    with open(os.path.join(out_dir, 'metrics.csv'), 'w', newline='') as fh:
        csv.writer(fh).writerows([cols] + [[x[0]] + ['%.4f' % v for v in x[1:]] for x in rows])
    m = np.array([x[1:] for x in rows])
    print('vs ground truth over %d scored frames (mean): covered psnr %.2f dB, ssim %.3f | full view psnr %.2f dB, '
          'ssim %.3f' % (len(rows), *m.mean(0)))
    print('gains (last frame): ' + ', '.join('%s=%s' % (n, np.round(x.astype(float), 3).tolist())
                                               for n, x in zip(args.cams, g.cpu().numpy())))
    print('output: %s' % os.path.abspath(out_dir))


if __name__ == '__main__':
    main()
