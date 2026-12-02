"""Chase view from the fisheyes and one depth map per fisheye (ground truth or estimated), no bowl.

Unlike ceiling.py nothing of the target view is known. Every pixel ray of the virtual camera is marched through
space; it stops where it passes from in front of a surface of some fisheye depth map to behind it, and the
crossing is refined by bisection. A crossing only counts on a continuous surface (the ray is just in front of it
right before): where a ray merely slips behind the silhouette of an object it goes on. Colours are then sampled
as in ceiling.py. Rays that cross more than --unknown meters no camera can vouch for (space hidden from all of
them) and the ego car keep the M2 render.

--memory: a world-anchored memory. Rays the cameras leave open now are marched once more with the cameras of a
few earlier frames (keyframes, picked by the distance driven since) standing where they stood then, so what is
hidden now but was seen before, and stood still, gets its surface and its colour from them. A surface that only
keyframes saw needs two views that agree; pixels on moving road users are left out of the keyframes, and no ray
through a road user that is there now is given to them.

--objects: an object layer for the road users, from their 3d boxes. Estimated depth is poor on them and the
free-space check lets a camera that looks through an object take its surface away: a third of the road-user pixels
went that way, and what the generative model then gets is a smear it paints over with clean road. With the layer,
camera pixels on a box stay out of the scene's depth field and its colours, and rays of the virtual camera that
reach a box take its surface, coloured from the one camera that shows the point best; faces no camera sees (roofs)
get the colour of the nearest shown pixel. In the g-buffer such pixels carry the proxy flag (shown) or the fallback
flag (filled). --objects shape: what has the size of a car is a generic car, a body and a cabin on it (car_shapes),
not its box, and its faces no camera sees get the colour of its body where a camera shows it, glass on the sides of
the cabin: from above, most of a car beside ours is roof and windows, which no camera on our car sees.

--object-memory: a memory per road user. The scene's memory above leaves out what moves; a road user that goes
behind another one stays in the view of the virtual camera, which looks over both, while no camera shows it any
more. Its points no camera shows now are looked up in a few earlier frames at the same place on the road user (in
the frame of its box then, so it may have moved and turned in between), with the same test of which camera shows
a point. In the g-buffer such pixels carry the proxy and the history flags.

--clean-fill: what no camera shows of the ground (behind a road user, whose camera pixels are left out of the scene)
keeps M2's bowl colour, which is a camera's picture of the road user stretched over the ground: a dark smear tens of
metres long behind a car, which the generative model took for part of the car. With the flag it is filled from the
scene around it (a normalized average at growing scales) and keeps M2's fallback flag.

Writes <out>/render/<frame>.jpg; score it with ceiling.py --render name=<out>.
"""
import argparse
import copy
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ceiling import load_bgr
from march import march
from odometry import estimate_poses
from surround import (FISHEYES, GB_FLAGS, Camera, actor_boxes, body_masks, boxes_in_ego, car_shapes, gt_depth,
                      ray_boxes_hit, ray_boxes_t,
                      segment_hits_boxes, to_bgr_u8, world_from_pose)


def source_depth(seq, depth, n, f, cam, dev):
    # meters along the ray, (H,W): ground truth of the sequence, or <depth>/<camera>/<frame>.npy
    if depth == 'gt':
        return gt_depth(seq, n, f, cam, dev)
    return torch.from_numpy(np.load(os.path.join(depth, n, '%06d.npy' % f)).astype(np.float32)).to(dev)


@torch.compile(dynamic=True)
def _fisheye_grid(p, T, M, k, f, theta_max, pin, row0, w: int, h: int, rows: int):
    # one fused kernel: ego points -> grid_sample coords in the stacked depth image, distance to the camera, validity
    pc = ((p - T)[..., None] * M).sum(-2)
    x, y, z = pc[..., 0], pc[..., 1], pc[..., 2]
    r = torch.hypot(x, y)
    theta = torch.atan2(r, z)
    th2 = theta * theta
    s = theta * (1 + th2 * (k[..., 0] + th2 * (k[..., 1] + th2 * (k[..., 2] + th2 * k[..., 3])))) / r.clamp_min(1e-9)
    s = torch.where(pin > 0.5, 1.0 / z.clamp_min(1e-6), s)  # pinhole
    u, v = f[..., 0] * x * s + f[..., 2], f[..., 1] * y * s + f[..., 3]
    ok = torch.where(pin > 0.5, z > 1e-6, theta < theta_max) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return torch.stack([2 * u / w - 1, 2 * (v + row0) / rows - 1], -1), torch.hypot(r, z), ok


@torch.compile(dynamic=True)
def _march_chunk(fc, ok, f_prev, ok_prev, t, pz, ego, dt, unk, hidden_height: float):
    # fc, ok: (cams, steps, rays); f_prev, ok_prev: (cams, rays), the step before the chunk
    # vouched: some camera sees the point in front of its surface or on it; a ray at a grazing angle runs close
    # above the road for meters, which must not count as hidden space
    free = (ok & (fc < 0.05 + 0.02 * t)).any(0)
    # only low space counts as hidden: the air in front of the high virtual camera is out of reach of the low
    # fisheyes, but empty; so is the column over the ego car (ego: points inside its footprint)
    unk_at = unk + ((~free & ~ego & (pz < hidden_height)).float() * dt).cumsum(0)
    fp = torch.cat([f_prev[:, None], fc[:, :-1]], 1)
    okp = torch.cat([ok_prev[:, None], ok[:, :-1]], 1)
    return free, unk_at, ok & okp & (fp < 0) & (fc >= 0)


class Field:
    """the depth maps (fisheye or pinhole, all of one size) as one field: signed distance of points behind (+) or in
    front of (-) the surface a camera sees. The maps are stacked into one image (a zero row below each, so bilinear
    sampling never mixes two cameras) and all cameras are sampled at once; c is a camera index, one index per
    point, or None for all. The cameras are padded to a power of two (march.py) with ones that never see anything.
    copies > 1: room for the same cameras once more per past keyframe (--memory), placed by set()."""

    def __init__(self, cams, dev, copies=1):
        assert all((c.w, c.h) == (cams[0].w, cams[0].h) for c in cams)
        self.n0 = len(cams)
        self.n = 1 << (self.n0 * copies - 1).bit_length()

        def tile(x):  # the constants of the cameras, repeated over every slot
            return x.repeat(-(-self.n // self.n0), *[1] * (x.dim() - 1))[:self.n].contiguous()

        self.M0, self.T0 = torch.stack([c.R @ c.ue_from_cv for c in cams]), torch.stack([c.t for c in cams])
        self.M, self.T = tile(self.M0), tile(self.T0)
        self.k = tile(torch.stack([c.D for c in cams]))
        self.f = tile(torch.tensor([[c.fx, c.fy, c.cx, c.cy] for c in cams], device=dev))
        self.theta0 = tile(torch.tensor([c.theta_max for c in cams], device=dev))
        self.pin0 = tile(torch.tensor([0.0 if c.fisheye else 1.0 for c in cams], device=dev))
        self.w, self.h = cams[0].w, cams[0].h
        self.row0 = torch.arange(self.n, device=dev).float() * (self.h + 1)

    def set(self, disp, invalid, poses=()):
        # (m,H,W) inverse depth and invalid mask of the cameras now, then of the cameras of each keyframe in
        # poses: (R, t) that takes a point of the keyframe's ego frame to the current one
        assert len(disp) == self.n0 * (1 + len(poses))
        for j, (R, t) in enumerate(poses, 1):
            self.M[j * self.n0:(j + 1) * self.n0] = R @ self.M0
            self.T[j * self.n0:(j + 1) * self.n0] = self.T0 @ R.T + t
        live = torch.arange(self.n, device=disp.device) < len(disp)
        self.theta_max = torch.where(live, self.theta0, -torch.ones_like(self.theta0))
        self.pin = torch.where(live, self.pin0, torch.zeros_like(self.pin0))
        pad = self.n - len(disp)
        disp, invalid = F.pad(disp, (0, 0, 0, 0, 0, pad)), F.pad(invalid, (0, 0, 0, 0, 0, pad), value=1.0)
        img = F.pad(torch.stack([disp, invalid], 1), (0, 0, 0, 1))
        self.img = img.permute(1, 0, 2, 3).reshape(1, 2, -1, self.w)

    def __call__(self, p, c=None):
        par = (self.T, self.M, self.k, self.f, self.theta_max, self.pin, self.row0)
        if c is None:  # every camera: results get a leading camera axis
            sh = (self.n,) + (1,) * (p.dim() - 1)
            par = [x.view(sh + x.shape[1:]) for x in par]
        else:
            par = [x[c] for x in par]
        grid, dist, ok = _fisheye_grid(p, *par, self.w, self.h, self.img.shape[2])
        s = F.grid_sample(self.img, grid.reshape(1, 1, -1, 2), mode='bilinear', padding_mode='zeros',
                          align_corners=False).reshape((2,) + dist.shape)
        return dist - 1.0 / s[0].clamp_min(1e-3), ok & (s[1] < 0.01)


def march_torch(field, origin, rays, ts, args):
    # the march of march.py in plain torch ops, args.chunk samples at a time: note every front-to-behind sign
    # change and how much unvouched space each ray has crossed, then refine and check the crossings all at once
    dev, n = rays.device, field.n
    dts = torch.cat([ts[:1] * 0, ts[1:] - ts[:-1]])
    unk = torch.zeros(len(rays), device=dev)
    f_prev = torch.full((n, len(rays)), float('inf'), device=dev)  # no crossing into the first step
    ok_prev = torch.zeros((n, len(rays)), dtype=torch.bool, device=dev)
    cand = []
    for s0 in range(0, len(ts), args.chunk):
        t = ts[s0:s0 + args.chunk, None]
        p = origin + rays[None] * t[..., None]  # (s,N,3)
        fc, ok = field(p)  # (cams,s,N)
        x0, x1, y0, y1 = args.ego_box
        ego = (p[..., 0] > x0) & (p[..., 0] < x1) & (p[..., 1] > y0) & (p[..., 1] < y1)
        free, unk_at, cross = _march_chunk(fc, ok, f_prev, ok_prev, t, p[..., 2], ego,
                                           dts[s0:s0 + args.chunk, None], unk, args.hidden_height)
        c, si, r = cross.nonzero(as_tuple=True)
        fp = torch.where(si > 0, fc[c, (si - 1).clamp_min(0), r], f_prev[c, r])
        cand.append((c, r, s0 + si, fp, unk_at[si, r]))
        f_prev, ok_prev, unk = fc[:, -1], ok[:, -1], unk_at[-1]
    cc, cr, ci, flo, cu = [torch.cat(x) for x in zip(*cand)]
    lo, hi = ts[ci - 1], ts[ci]
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        fm, ok = field(origin + rays[cr] * mid[:, None], cc)
        front = ok & (fm < 0)
        lo, hi, flo = torch.where(front, mid, lo), torch.where(front, hi, mid), torch.where(front, fm, flo)
    # a real surface: right in front of it the ray is at (almost) no distance from it
    good = (flo.abs() < 0.05 + 0.02 * lo) & (cu <= args.unknown)
    if args.carve > 0:
        # free-space check: a surface that another camera sees straight through (its own surface lies well behind)
        # is a phantom of a wrong depth map, typically an object estimated too close
        p = origin + rays[cr] * hi[:, None]
        for c in range(n):
            fc, ok = field(p, c)
            d = (p - field.T[c]).norm(dim=1)
            # keyframe cameras do not overrule the current ones (march.py)
            good &= (cc == c) | ~ok | (fc > -(0.3 + args.carve * d)) | ((cc < field.n0) & (c >= field.n0))
    t_hit = torch.full((len(rays),), float('inf'), device=dev)
    t_hit.scatter_reduce_(0, cr[good], hi[good], reduce='amin')
    return t_hit, free[-1], unk


def posed(cam, R, t):
    # the camera where it stood at a keyframe, in the current ego frame (R, t: ego now <- ego then)
    c = copy.copy(cam)
    c.R, c.t = R @ cam.R, R @ cam.t + t
    return c


LOOKS = (1, 2, 3, 5, 8, 12, 18, 27)  # --object-memory: the frames back that are looked at, the latest first


def quality(cam, theta, dist):
    # how well a camera shows a point: the M2 blend weight times the pixels per radian squared
    return ((cam.theta_max - theta) / cam.theta_max).clamp_min(0) ** 2 / dist.clamp_min(0.5) * (cam.fx / 250.0) ** 2


def imwrite(path, img, *params):
    # cv2.imwrite returns False rather than raising, e.g. on a full disk (02/12/2026: g-buffers went out a frame short)
    if not cv2.imwrite(path, img, *params):
        raise IOError('could not write %s' % path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--m2', required=True, help='g-buffer directory of the M2 run on this sequence')
    ap.add_argument('--depth', default='gt', help="'gt' or a directory with <camera>/<frame>.npy (meters along the ray)")
    ap.add_argument('--out', required=True)
    ap.add_argument('--view', default='drone_gt')
    ap.add_argument('--cams', nargs='+', default=FISHEYES)
    ap.add_argument('--pinholes', nargs='*', default=[],
                    help='pinhole cameras next to the fisheyes, e.g. stereo_l front_main: their depth joins the field '
                         '(resized to the fisheye size) and their colour outweighs the fisheyes where they are sharper')
    ap.add_argument('--colour-only', nargs='*', default=[],
                    help='of --pinholes, the ones that lend only colour, not depth (the field pads its cameras to a '
                         'power of two: 9 would cost as much as 16)')
    ap.add_argument('--steps', type=int, default=256, help='samples per ray, log-spaced from 2 m to --far')
    ap.add_argument('--engine', default='triton', choices=['triton', 'torch'],
                    help='ray march: one triton kernel (march.py) or chunked torch ops')
    ap.add_argument('--chunk', type=int, default=16, help='torch engine: samples marched at once (memory vs speed)')
    ap.add_argument('--far', type=float, default=200.0)
    ap.add_argument('--tol', type=float, default=0.03, help='relative depth tolerance of the visibility test')
    ap.add_argument('--unknown', type=float, default=1.0,
                    help='meters of hidden space a ray may cross before its hit is not trusted')
    ap.add_argument('--carve', type=float, default=0.15,
                    help='drop surfaces another camera sees through by more than 0.3 m + this share of its distance '
                         '(0 = off)')
    ap.add_argument('--clean-fill', action='store_true',
                    help="fill what no camera shows (M2's fallback flag) from the scene around it, not with the "
                         "bowl's stretched picture of the road user that hides it")
    ap.add_argument('--road-fallback', type=float, default=0.0,
                    help='rays without a trusted surface take the road plane up to this many meters (0 = off)')
    ap.add_argument('--hidden-height', type=float, default=2.0,
                    help='space above this height (ego frame) that no camera sees is taken as empty air')
    ap.add_argument('--body-frame', type=int, default=0, help='frame the per-camera ego body masks are cut from')
    ap.add_argument('--body-seq', default=None,
                    help='sequence recorded with capture.py --ceiling to cut the body masks from (same rig and car), '
                         'for sequences without fisheye depth')
    ap.add_argument('--gbuffer', action='store_true',
                    help='write a refiner g-buffer to <out>/gbuffer: render, the M2 flags plus "depth" where the depth '
                         'render is used, and depth (hit distance there, M2 depth elsewhere)')
    ap.add_argument('--memory', type=float, nargs='*', default=[],
                    help='meters driven back at which to take a keyframe, e.g. 5 12 25 (cameras x (1 + keyframes) is '
                         'padded to a power of two: 3 or 7 keyframes fill it for 8 cameras)')
    ap.add_argument('--memory-votes', type=int, default=2,
                    help='views (keyframes, or a camera now) that have to see a surface found with the keyframes')
    ap.add_argument('--memory-range', type=float, default=15.0,
                    help='off the road a keyframe gives colour only from this close (m): from farther its depth '
                         'error puts the point too far off')
    ap.add_argument('--pose', choices=['gt', 'odom'], default='odom',
                    help='ego motion between a keyframe and now: simulator ground truth, or wheel + gyro odometry')
    ap.add_argument('--objects', nargs='?', const='box', choices=['box', 'shape'],
                    help='draw road users as an object layer from their 3d boxes (actors.csv and static_vehicles.csv of '
                         'the sequence; on a car, the boxes of a detector) instead of from the depth maps: as the '
                         'boxes, or cars as a generic car shape')
    ap.add_argument('--object-memory', type=int, default=0,
                    help='with --objects: frames back in which what no camera shows of a road user now is looked up '
                         'on that road user (30: 3 s)')
    ap.add_argument('--frames', type=int, nargs='*', default=None, help='frame ids, default all')
    ap.add_argument('--objects-only', action='store_true',
                    help='keep the M2 render on the road, use the depth render only above it')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    dev = torch.device(args.device)
    root = os.path.join(args.out, 'gbuffer') if args.gbuffer else args.out
    for d in ('render', 'flags', 'depth') + ('age',) * bool(args.memory) if args.gbuffer else ('render',):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    if args.gbuffer:
        meta = json.load(open(os.path.join(args.m2, 'meta.json')))
        meta.update(flags=GB_FLAGS, source='pipeline/depthview.py, depth ' + args.depth)
        json.dump(meta, open(os.path.join(root, 'meta.json'), 'w'), indent=1)

    calib = json.load(open(os.path.join(args.seq, 'calib.json')))
    poses = list(csv.DictReader(open(os.path.join(args.seq, 'poses.csv'))))
    road_z = -float(np.median([float(p['z']) - float(p['ground_z']) for p in poses]))  # road height, ego frame
    cams = [Camera(calib['cameras'][n], dev) for n in args.cams]
    extra = [Camera(calib['cameras'][n], dev) for n in args.pinholes]
    w0, h0 = cams[0].w, cams[0].h

    def resized(n):
        # the pinhole at the fisheye size, for the depth field
        c = dict(calib['cameras'][n])
        s = w0 / c['width']
        assert round(c['height'] * s) == h0, 'pinholes need the aspect ratio of the fisheyes'
        c.update(width=w0, height=h0, fx=c['fx'] * s, fy=c['fy'] * s, cx=c['cx'] * s, cy=c['cy'] * s)
        return Camera(c, dev)

    geo_idx = [i for i, n in enumerate(args.pinholes) if n not in args.colour_only]
    geo = [resized(args.pinholes[i]) for i in geo_idx]
    geo_rays = [c.pixel_rays().reshape(h0, w0, 3) for c in geo]
    ego_c, ego_e = (torch.tensor(calib['ego'][k], device=dev) for k in ('bbox_center', 'bbox_extent'))
    view = Camera(calib['cameras'][args.view], dev)
    # footprint of the ego car with a 0.3 m margin: the space above it is empty though no camera sees it
    (cx, cy, _), (ex, ey, _) = ego_c.tolist(), ego_e.tolist()
    args.ego_box = (cx - ex - 0.3, cx + ex + 0.3, cy - ey - 0.3, cy + ey + 0.3)
    h, w = view.h, view.w
    rays, origin = view.pixel_rays(), view.t
    body = body_masks(args.body_seq or args.seq, args.body_frame, calib, args.cams, dev)
    ts = torch.from_numpy(np.geomspace(2.0, args.far, args.steps)).float().to(dev)
    mem = sorted(args.memory)
    field = Field(cams + geo, dev)

    def world(rows):
        return [world_from_pose(*[float(p[k]) for k in ('x', 'y', 'z', 'pitch', 'yaw', 'roll')]) for p in rows]
    if mem or args.objects:
        true = world(poses)
        moving, parked = actor_boxes(args.seq)
    if mem:
        mfield = Field(cams + geo, dev, 1 + len(mem))
        est = world(poses if args.pose == 'gt' else estimate_poses(poses)[0])
        xy = np.array([m[:2, 3].numpy() for m in est])
        odo = np.concatenate([[0.0], np.hypot(*np.diff(xy, axis=0).T).cumsum()])  # meters driven up to each frame
        src_rays = [c.pixel_rays() for c in cams + extra]
    if args.objects:
        field_rays = [c.pixel_rays() for c in cams] + [r.reshape(-1, 3) for r in geo_rays]
    keys = {}  # frame -> (inverse depth, invalid mask, [(image, depth) of every colour camera]), on the cpu
    past = {}  # frame -> (boxes, {id: index}, shapes, images of every colour camera) of the road users then
    frames = args.frames if args.frames else list(range(len(poses)))

    files = ThreadPoolExecutor(8)  # decoding on the cpu takes longer than rendering: one thread per file

    def load(f):
        name = '%06d' % f
        depth = [files.submit(source_depth, args.seq, args.depth, n, f, c, dev) for n, c in zip(args.cams, cams)]
        imgs = [files.submit(load_bgr, os.path.join(args.seq, n, name + '.jpg'), dev) for n in args.cams]
        m2 = files.submit(load_bgr, os.path.join(args.m2, 'render', name + '.jpg'), dev)
        flags = files.submit(cv2.imread, os.path.join(args.m2, 'flags', name + '.png'), cv2.IMREAD_UNCHANGED)
        m2_depth = files.submit(cv2.imread, os.path.join(args.m2, 'depth', name + '.png'), cv2.IMREAD_UNCHANGED) \
            if args.gbuffer else None
        x_depth = [files.submit(source_depth, args.seq, args.depth, n, f, c, dev) for n, c in zip(args.pinholes, extra)]
        x_imgs = [files.submit(load_bgr, os.path.join(args.seq, n, name + '.jpg'), dev) for n in args.pinholes]
        return (torch.stack([x.result() for x in depth]), [x.result().float() for x in imgs], m2.result().float(),
                torch.from_numpy(flags.result()).to(dev), m2_depth.result() if m2_depth else None,
                [x.result() for x in x_depth], [x.result().float() for x in x_imgs])

    seen_frac, mem_frac = [], []
    io, writes = ThreadPoolExecutor(1), []
    nxt = io.submit(load, frames[0])
    for j, f in enumerate(frames):
        name = '%06d' % f
        depth, imgs, m2, flags, m2_depth, x_depth, x_imgs = nxt.result()
        if j + 1 < len(frames):
            nxt = io.submit(load, frames[j + 1])  # read the next frame while this one renders
        depth = depth.clamp(0.05, 1000.0)
        far_depth = F.max_pool2d(depth[:, None], 3, 1, 1)
        hidden = body > 0.5
        if geo:
            gd = torch.stack([F.interpolate(x_depth[i][None, None], size=(h0, w0), mode='nearest')[0, 0]
                              for i in geo_idx]).clamp(0.05, 1000.0)
            # pixels showing the ego car (the hood, below a windshield camera) are not part of the scene
            gb = torch.stack([((c.t + r * d[..., None] - ego_c).abs() < ego_e + 0.1).all(-1)
                              for c, r, d in zip(geo, geo_rays, gd)])
            depth, hidden = torch.cat([depth, gd]), torch.cat([hidden, gb])
        disp = 1.0 / depth[:, None]
        # depth edges, where interpolating between foreground and background would invent a surface: the inverse
        # depth of a plane changes slowly from pixel to pixel even at a grazing angle, an occlusion edge jumps
        edge = (F.max_pool2d(disp, 3, 1, 1) + F.max_pool2d(-disp, 3, 1, 1)) > 0.03 + 0.05 * disp
        invalid = (edge[:, 0] | hidden).float()
        users, ids = boxes_in_ego(moving.get(f, []) + parked, true[f], dev, 150.0, ids=True) if args.objects \
            else (None, [])
        if users is not None:
            # camera pixels on a road user (its box, grown by 2 px) are no part of the scene: the object layer
            # below draws them
            on = torch.stack([torch.isfinite(ray_boxes_t(c.t, r, users)).reshape(1, h0, w0).float()
                              for c, r in zip(cams + geo, field_rays)])
            invalid = torch.maximum(invalid, F.max_pool2d(on, 5, 1, 2)[:, 0])
        field.set(disp[:, 0], invalid)

        def run(fld, r):
            if args.engine == 'triton':
                return march(fld, origin, r, ts, args.hidden_height, args.unknown, args.carve, args.ego_box)
            return march_torch(fld, origin, r, ts, args)

        t_hit, free, unk = run(field, rays)
        # rays that end in free space show the far background (sky, skyline)
        t_hit = torch.where(torch.isinf(t_hit) & free & (unk <= args.unknown), ts[-1], t_hit)
        back = []  # the latest keyframe at least each --memory distance back
        for d in mem:
            g = max((g for g in keys if odo[f] - odo[g] >= d), default=None)
            if g is not None and g not in back:
                back.append(g)
        boxes = boxes_in_ego(moving.get(f, []), true[f], dev, 150.0) if mem else None  # road users moving about now
        if back:
            rel = [torch.linalg.inv(est[f]) @ est[g] for g in back]
            rel = [(m[:3, :3].float().to(dev), m[:3, 3].float().to(dev)) for m in rel]
            k_src = [[(i.to(dev).float(), v.to(dev).float()) for i, v in keys[g][2]] for g in back]

            def recall(p):
                # the best single view of each point among the keyframes (not blended: every keyframe is off by
                # its own depth and odometry errors) -> colour (3,n), its quality (0: none), frames back, and how
                # many keyframes saw a surface right at the point
                best, votes = torch.zeros(len(p), device=dev), torch.zeros(len(p), dtype=torch.int32, device=dev)
                col, old = torch.zeros(3, len(p), device=dev), torch.zeros(len(p), dtype=torch.uint8, device=dev)
                if not len(p):
                    return col, best, old, votes
                ground = p[:, 2] < road_z + 0.2
                for g, (R, t), src in zip(back, rel, k_src):
                    saw = torch.zeros(len(p), dtype=torch.bool, device=dev)
                    for cam, (img, vis) in zip(cams + extra, src):
                        cam = posed(cam, R, t)
                        u, v, theta, ok = cam.project(p)
                        grid = torch.stack([2 * u / cam.w - 1, 2 * v / cam.h - 1], -1).reshape(1, 1, -1, 2)
                        dist = (p - cam.t).norm(dim=1)
                        d = F.grid_sample(vis[None, None], grid, mode='nearest', padding_mode='zeros',
                                          align_corners=False).reshape(-1)
                        ok = ok & ((d - dist).abs() <= dist * args.tol + 0.03)
                        saw |= ok
                        wgt = torch.where(ok & (ground | (dist <= args.memory_range)), quality(cam, theta, dist),
                                          torch.zeros_like(dist))
                        new = wgt > best
                        c = F.grid_sample(img[None], grid, mode='bilinear', padding_mode='zeros',
                                          align_corners=False)[0, :, 0]
                        col, best = torch.where(new, c, col), torch.where(new, wgt, best)
                        old = torch.where(new, torch.full_like(old, min(f - g, 255)), old)
                    votes += saw
                return col, best, old, votes

            # the keyframes only get the rays the cameras leave open now, and none through a road user that is
            # there now: they saw that space empty
            clear = torch.ones(len(rays), dtype=torch.bool, device=dev) if boxes is None else \
                torch.isinf(ray_boxes_t(origin, rays, boxes))
            idx = (torch.isinf(t_hit) & clear).nonzero()[:, 0]
            mfield.set(torch.cat([disp[:, 0]] + [keys[g][0].to(dev).float() for g in back]),
                       torch.cat([invalid] + [keys[g][1].to(dev).float() for g in back]), rel)
            t_mem = run(mfield, rays[idx])[0] if len(idx) else t_hit[idx]
            idx, t_mem = idx[torch.isfinite(t_mem)], t_mem[torch.isfinite(t_mem)]
            if len(idx):
                # a surface only a keyframe saw is placed by that keyframe's depth alone: a second view has to
                # agree, another keyframe or a camera now
                p = origin + rays[idx] * t_mem[:, None]
                fc, ok = field(p)
                got = recall(p)[3] + (ok & (fc.abs() <= 0.03 + args.tol * t_mem)).sum(0) >= args.memory_votes
                t_hit[idx[got]] = t_mem[got]
        if args.road_fallback:
            # no trusted surface (estimated depth is noisiest on the road, seen at a grazing angle): the road plane,
            # whose colour still has to pass every camera's visibility test below
            t_road = (road_z - origin[2]) / rays[:, 2].clamp(max=-1e-6)
            t_hit = torch.where(torch.isinf(t_hit) & (rays[:, 2] < 0) & (t_road < args.road_fallback), t_road, t_hit)
        hit = ~torch.isinf(t_hit)
        pts = origin + rays * torch.where(hit, t_hit, ts[-1])[:, None]

        colour = torch.zeros(3, h, w, device=dev)
        wsum = torch.zeros(h, w, device=dev)
        sources = [(cams[c], imgs[c], far_depth[c:c + 1], body[c][None, None]) for c in range(len(cams))]
        sources += [(cam, img, F.max_pool2d(d.clamp(0.05, 1000.0)[None, None], 3, 1, 1), None)
                    for cam, img, d in zip(extra, x_imgs, x_depth)]
        for cam, img, cam_depth, cam_body in sources:
            u, v, theta, ok = cam.project(pts)
            grid = torch.stack([2 * u / cam.w - 1, 2 * v / cam.h - 1], -1).reshape(1, h, w, 2)
            dist = (pts - cam.t).norm(dim=1)
            d = F.grid_sample(cam_depth, grid, mode='nearest', padding_mode='zeros', align_corners=False)
            ok = ok & hit & (d.reshape(-1) >= dist * (1 - args.tol) - 0.03)
            if users is not None:
                # a camera that looks at the point through a road user shows the road user (its depth there is
                # often too far, so the test above lets it pass)
                ok = ok & ~segment_hits_boxes(cam.t, pts, users)
            if cam_body is not None:
                b = F.grid_sample(cam_body, grid, mode='nearest', padding_mode='zeros', align_corners=False)
                ok = ok & (b.reshape(-1) < 0.5)
            wgt = torch.where(ok, quality(cam, theta, dist), torch.zeros_like(dist)).reshape(h, w)
            colour += F.grid_sample(img[None], grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0] * wgt
            wsum += wgt
        age = torch.zeros(h * w, dtype=torch.uint8, device=dev)  # frames since the keyframe a pixel is taken from
        if back:
            # what no camera shows now, from the keyframes
            need = (hit & clear & (wsum.reshape(-1) <= 0)).nonzero()[:, 0]
            col, best, old, _ = recall(pts[need])
            need, col, old = need[best > 0], col[:, best > 0], old[best > 0]
            colour.view(3, -1)[:, need], wsum.view(-1)[need], age[need] = col, 1.0, old
        ego = (flags & GB_FLAGS['ego']) > 0
        seen = (wsum > 0) & ~ego
        if args.objects_only:
            # the flat bowl of M2 is exact on a flat road: take only what stands out of the road from the depth
            seen &= (pts[:, 2] > road_z + 0.3).reshape(h, w)
        out = torch.where(seen[None], colour / wsum.clamp_min(1e-9), m2)
        if args.clean_fill:
            # where no camera shows the ground, M2's bowl has a camera's picture of whatever stood there stretched
            # over it: a road user becomes a dark smear behind it. A fill from the scene around it instead
            guess = ~seen & ((flags & GB_FLAGS['fallback']) > 0) & ~ego
            if guess.any():
                valid, fill, done = seen.float(), torch.zeros_like(out), torch.zeros_like(seen)
                for k in (31, 91, 241):  # the nearest scale at which the neighbourhood has enough scene
                    den = F.avg_pool2d(valid[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
                    num = F.avg_pool2d((out * valid)[None], k, 1, k // 2, count_include_pad=False)[0]
                    take = (den > 0.1) & ~done
                    fill, done = torch.where(take[None], num / den.clamp_min(1e-6), fill), done | take
                out = torch.where((guess & done)[None], fill, out)
        fl = torch.where(seen, flags | GB_FLAGS['depth'], flags)
        if users is not None:
            # the object layer: a ray that reaches a box takes its surface, unless the scene has a surface clearly
            # in front of it
            shapes, kind, owner = car_shapes(users) if args.objects == 'shape' else (users, None, None)
            t_box, part = ray_boxes_hit(origin, rays, shapes)
            obj = torch.isfinite(t_box) & ~ego.reshape(-1) & (~seen.reshape(-1) | (t_box <= t_hit + 0.15 * t_box + 1.0))
            po = origin + rays[obj] * t_box[obj, None]
            p = part[obj]
            own = p if kind is None else owner[p]  # the road user each point is on
            if kind is not None:
                c_s, h_s, r_s = (x[p] for x in shapes[:3])
                up =torch.einsum('nj,nj->n', po - c_s, r_s[:, :, 2]) > h_s[:, 2] - 0.03  # on a top face

            def shown_by(pts, images, shapes, users, own):
                # the colour of points on road users from the one camera that shows each best (3,n), and how well it
                # does (0: none shows it)
                best, col = torch.zeros(len(pts), device=dev), torch.zeros(3, len(pts), device=dev)
                for (cam, _, _, cam_body), img in zip(sources, images):
                    u, v, theta, ok = cam.project(pts)
                    grid = torch.stack([2 * u / cam.w - 1, 2 * v / cam.h - 1], -1).reshape(1, 1, -1, 2)
                    dist = (pts - cam.t).norm(dim=1)
                    i = ok.nonzero()[:, 0]  # the points in the camera's view: the tests below only for them
                    dirs = (pts[i] - cam.t) / dist[i, None]
                    # the camera shows the point if its own ray enters a box right there. One camera per point, not
                    # a blend: on a box, which is not the shape of the object, two cameras do not line up
                    good = (ray_boxes_t(cam.t, dirs, shapes) - dist[i]).abs() < 0.05 + 0.02 * dist[i]
                    if kind is not None:
                        # and not through the box of another road user: a generic shape leaves parts of its box
                        # free that the real car may fill
                        good = good & (ray_boxes_hit(cam.t, dirs, users)[1] == own[i])
                    ok = torch.zeros_like(ok).index_put_((i,), good)
                    if cam_body is not None:
                        b = F.grid_sample(cam_body, grid, mode='nearest', padding_mode='zeros', align_corners=False)
                        ok = ok & (b.reshape(-1) < 0.5)
                    wgt = torch.where(ok, quality(cam, theta, dist), torch.zeros_like(dist))
                    c = F.grid_sample(img[None].float(), grid, mode='bilinear', padding_mode='zeros',
                                      align_corners=False)[0, :, 0]
                    col, best = torch.where(wgt > best, c, col), torch.maximum(wgt, best)
                return col, best

            col, best = shown_by(po, [s[1] for s in sources], shapes, users, own)
            recalled = torch.zeros(len(po), dtype=torch.bool, device=dev)
            for g in [f - k for k in LOOKS if k <= args.object_memory and f - k in past]:
                # what no camera shows now, from an earlier frame: each point at the same place on its road user,
                # which stood elsewhere then (the cameras stand where they do now: all of this is in the ego frame)
                users_g, index, shapes_g, images = past[g]
                then = torch.tensor([index.get(i, -1) for i in ids], device=dev)[own]
                sel = ((best <= 0) & (then >= 0)).nonzero()[:, 0]
                if not len(sel):
                    continue
                local = torch.einsum('nj,nji->ni', po[sel] - users[0][own[sel]], users[2][own[sel]])
                was = users_g[0][then[sel]] + torch.einsum('nij,nj->ni', users_g[2][then[sel]], local)
                c, b = shown_by(was, images, shapes_g, users_g, then[sel])
                sel, c, b = sel[b > 0], c[:, b > 0], b[b > 0]
                col[:, sel], best[sel], recalled[sel] = c, b, True
            if args.object_memory:
                past[f] = (users, {k: i for i, k in enumerate(ids)}, shapes, [s[1].to(torch.uint8) for s in sources])
                for g in [g for g in past if g < f - args.object_memory]:
                    del past[g]
            shown = torch.zeros(h * w, dtype=torch.bool, device=dev)
            shown[obj.nonzero()[:, 0][best > 0]] = True
            if shown.any():
                out = out.reshape(3, -1).clone()
                out[:, shown] = col[:, best > 0]
                filled = obj & ~shown
                if filled.any():
                    # faces no camera sees (roofs, the far side): the colour of the nearest shown object pixel
                    lab = cv2.distanceTransformWithLabels((~shown).reshape(h, w).byte().cpu().numpy(), cv2.DIST_L2, 3,
                                                          labelType=cv2.DIST_LABEL_PIXEL)[1]
                    at = np.zeros(lab.max() + 1, dtype=np.int64)  # label -> the shown pixel it stands for
                    idx = shown.nonzero()[:, 0].cpu().numpy()
                    at[lab.reshape(-1)[idx]] = idx
                    src = torch.from_numpy(at[lab.reshape(-1)]).to(dev)
                    out[:, filled] = out[:, src[filled]]
                    if kind is not None:
                        # a car's faces no camera sees: the colour of its body where a camera shows it (the median
                        # over the sides of the body; with too little shown to tell, what the lines above put
                        # there), dark glass on the leaning faces of the cabin
                        at = obj.nonzero()[:, 0]
                        side = (best > 0) & (kind[p] == 0) & ~up
                        for o in owner[kind == 1].tolist():
                            mine = owner[p] == o
                            if int((mine & side).sum()) >= 50:
                                out[:, at[mine & (best <= 0)]] = col[:, mine & side].median(dim=1).values[:, None]
                            out[:, at[mine & (best <= 0) & (kind[p] == 1) & ~up]] = 40.0
                out = out.reshape(3, h, w)
                t_hit = torch.where(obj, t_box, t_hit)
                seen = seen | obj.reshape(h, w)
                fl = torch.where(shown.reshape(h, w), GB_FLAGS['proxy'],
                                 torch.where(filled.reshape(h, w), GB_FLAGS['fallback'], fl))
                fl.view(-1)[obj.nonzero()[:, 0][recalled]] |= GB_FLAGS['history']
        writes.append(io.submit(imwrite, os.path.join(root, 'render', name + '.jpg'), to_bgr_u8(out),
                                [cv2.IMWRITE_JPEG_QUALITY, 95]))
        if args.gbuffer:
            fl = fl.to(torch.uint8).cpu().numpy()
            cm = (t_hit.reshape(h, w) * 100).round().clamp(0, 65535).to(torch.int32).cpu().numpy().astype(np.uint16)
            writes.append(io.submit(imwrite, os.path.join(root, 'flags', name + '.png'), fl))
            writes.append(io.submit(imwrite, os.path.join(root, 'depth', name + '.png'),
                                    np.where(seen.cpu().numpy(), cm, m2_depth)))
            if mem:
                writes.append(io.submit(imwrite, os.path.join(root, 'age', name + '.png'),
                                        age.reshape(h, w).cpu().numpy()))
        if mem and (not keys or odo[f] - odo[max(keys)] >= 1.0):
            # a keyframe every meter driven. Pixels on moving road users (their boxes, grown by 4 px) are left out
            # of it: they will not be there later
            vis = [far_depth[c, 0] * (body[c] < 0.5) for c in range(len(cams))]
            vis += [F.max_pool2d(d.clamp(0.05, 1000.0)[None, None], 3, 1, 1)[0, 0] for d in x_depth]
            mov = [torch.zeros(c.h, c.w, device=dev) if boxes is None else
                   F.max_pool2d(torch.isfinite(ray_boxes_t(c.t, r, boxes)).reshape(1, 1, c.h, c.w).float(), 9, 1, 4)[0, 0]
                   for c, r in zip(cams + extra, src_rays)]
            gmov = torch.stack(mov[:len(cams)] + [F.interpolate(mov[len(cams) + i][None, None], size=(h0, w0),
                                                                mode='bilinear')[0, 0] for i in geo_idx])
            keys[f] = (disp[:, 0].half().cpu(), ((invalid > 0) | (gmov > 0)).to(torch.uint8).cpu(),
                       [(i.byte().cpu(), (v * (m < 0.5)).half().cpu()) for i, v, m in zip(imgs + x_imgs, vis, mov)])
            for g in [g for g in keys if odo[f] - odo[g] >= mem[-1]][:-1]:
                del keys[g]  # older than any keyframe a later frame can ask for
        mem_frac.append(float(((age.reshape(h, w) > 0) & ~ego).sum() / (~ego).sum()))
        seen_frac.append(float(seen.sum() / (~ego).sum()))
        if j == 0:
            t0 = time.perf_counter()  # the first frame warms up
        if f % 10 == 0:
            print('frame %d/%d, sees %.1f%%' % (f, len(poses), 100 * seen_frac[-1]), flush=True)
    io.shutdown()
    for w in writes:
        w.result()  # a failed write fails the sequence (regen_depth.sh then writes no info.json)
    if len(frames) > 1:
        print('%.3f s per frame' % ((time.perf_counter() - t0) / (len(frames) - 1)))
    print('sees %.1f%% of the view outside the ego car on average' % (100 * np.mean(seen_frac)))
    if mem:
        print('of that from memory: %.1f%% of the view' % (100 * np.mean(mem_frac)))
    print('output: %s' % os.path.abspath(args.out))


if __name__ == '__main__':
    main()
