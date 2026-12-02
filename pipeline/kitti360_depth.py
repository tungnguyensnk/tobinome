"""Fisheye depth on real images: UniK3D (original, or fine-tuned in CARLA with models/finetune_depth.py) on the two
side fisheyes of KITTI-360, scored against the velodyne scan of the same instant. KITTI-360 is CC BY-NC-SA 3.0:
evaluation only, never training data.

Expects <root>/calibration and <root>/data_2d_raw/<seq>/image_0{2,3}/data_rgb + data_3d_raw/<seq>/velodyne_points
(any subset of frames). The fisheyes use the MEI model (unified sphere, xi > 1); UniK3D gets the exact ray of every
pixel. The velodyne sits about a meter from the cameras, so it sees some surfaces the camera does not (behind the
edge of a closer object): a point clearly farther than another one projected within a few pixels is dropped.

  python pipeline/kitti360_depth.py --root data/real/kitti360/KITTI-360 [--ckpt models/runs/depth_ft/unik3d_vits_3000.pt]
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from mono_depth import errors, load_unik3d, road_curve, road_scale, road_snap
from motion_stereo import best, checks, guide, sweep


class Mei:
    """KITTI-360 fisheye: unified sphere model with radial distortion (k1, k2), as in kitti360Scripts."""

    def __init__(self, path):
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        g = lambda a, b: fs.getNode(a).getNode(b).real()  # noqa: E731
        self.xi = g('mirror_parameters', 'xi')
        self.k1, self.k2 = g('distortion_parameters', 'k1'), g('distortion_parameters', 'k2')
        self.g1, self.g2 = g('projection_parameters', 'gamma1'), g('projection_parameters', 'gamma2')
        self.u0, self.v0 = g('projection_parameters', 'u0'), g('projection_parameters', 'v0')
        self.w, self.h = int(fs.getNode('image_width').real()), int(fs.getNode('image_height').real())

    def inside(self, u, v):
        # the image circle (outside it the sensor is black)
        return (u - self.w / 2) ** 2 + (v - self.h / 2) ** 2 < (self.h / 2) ** 2

    def project(self, p):
        # camera-frame points (n,3) -> pixel coords (integer = pixel center), distance, validity
        d = p.norm(dim=1)
        x, y, z = (p / d[:, None]).unbind(1)
        den = z + self.xi
        x, y = x / den, y / den
        r2 = x * x + y * y
        f = 1 + self.k1 * r2 + self.k2 * r2 * r2
        u, v = self.g1 * x * f + self.u0, self.g2 * y * f + self.v0
        return u, v, d, (den > 0.1) & self.inside(u, v)

    def rays(self, dev):
        # unit ray of every pixel, opencv camera frame (3,h,w), and validity (h,w)
        v, u = torch.meshgrid(torch.arange(self.h, device=dev).float(), torch.arange(self.w, device=dev).float(),
                              indexing='ij')
        mx, my = (u - self.u0) / self.g1, (v - self.v0) / self.g2
        rd = torch.hypot(mx, my)
        r = rd.clone()
        for _ in range(20):  # undo the radial distortion: rd = r (1 + k1 r^2 + k2 r^4)
            r2 = r * r
            r = r - (r * (1 + self.k1 * r2 + self.k2 * r2 * r2) - rd) / (1 + 3 * self.k1 * r2 + 5 * self.k2 * r2 * r2)
        s = r / rd.clamp_min(1e-12)
        mx, my = mx * s, my * s
        r2 = mx * mx + my * my
        disc = 1 + (1 - self.xi ** 2) * r2
        lam = (self.xi + disc.clamp_min(0).sqrt()) / (1 + r2)
        ray = torch.stack([lam * mx, lam * my, lam - self.xi])
        return ray / ray.norm(dim=0, keepdim=True), (disc > 0) & self.inside(u, v)


def rigid(path):
    # name -> 4x4 from lines 'name: 12 numbers'; a file with one unnamed line gives {None: 4x4}
    out = {}
    for line in open(path):
        if not line.strip():
            continue
        name, _, vals = line.rpartition(':') if ':' in line else (None, None, line)
        m = np.eye(4)
        m[:3] = np.array(vals.split(), dtype=np.float64).reshape(3, 4)
        out[name.strip() if name else None] = m
    return out


def lidar_depth(pts, cam, h, w, occl=0.1):
    # sparse ground truth: nearest velodyne point per pixel, dropping points hidden from the camera
    u, v, d, ok = cam.project(pts)
    ui, vi = u.round().long(), v.round().long()
    ok &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    gt = torch.full((h * w,), float('inf'), device=pts.device)
    gt.scatter_reduce_(0, (vi * w + ui)[ok], d[ok], reduce='amin')
    gt = gt.reshape(h, w)
    near = -F.max_pool2d(-gt[None, None], 9, 1, 4)[0, 0]  # closest point within 4 px
    return torch.where(torch.isfinite(gt) & (gt <= near * (1 + occl) + 0.3), gt, torch.zeros_like(gt))


def ground_plane(velo_dir, frames, velo_to_cam):
    # road plane in the camera frame from the velodyne (mounted about 1.7 m up): unit up vector and camera height.
    # Stands in for the mounting height that a real rig knows, so the road anchor of mono_depth.py can be scored.
    pts = np.concatenate([np.fromfile(os.path.join(velo_dir, f + '.bin'), np.float32).reshape(-1, 4)[:, :3]
                          for f in frames[::10]])
    g = pts[(np.abs(pts[:, 0]) < 15) & (np.abs(pts[:, 1]) < 10) & (pts[:, 2] < -1.3)]
    for _ in range(5):  # z = a x + b y + c, refit on inliers
        a, b, c = np.linalg.lstsq(np.c_[g[:, :2], np.ones(len(g))], g[:, 2], rcond=None)[0]
        res = np.abs(g[:, 2] - (a * g[:, 0] + b * g[:, 1] + c))
        g = g[res < max(0.05, np.percentile(res, 50))]
    n = np.array([-a, -b, 1.0]) / np.linalg.norm([-a, -b, 1.0])  # up, velodyne frame
    up = velo_to_cam[:3, :3] @ n
    cam_v = np.linalg.inv(velo_to_cam)[:3, 3]  # camera center in the velodyne frame
    return up, float(n @ cam_v - c / np.linalg.norm([-a, -b, 1.0]))


GATES = (1.5, 2.0, 3.0)  # stereo kept in the fusion only within this factor of the network


class MeiView:
    """a Mei camera as motion_stereo.sweep sees one: rays from the origin of the camera frame, pixel centers at +0.5"""

    def __init__(self, cam, dev):
        self.cam, self.t, self.w, self.h = cam, torch.zeros(3, device=dev), cam.w, cam.h

    def project(self, p):
        u, v, d, ok = self.cam.project(p)
        return u + 0.5, v + 0.5, d, ok


def noisy(rel, k, frac, deg):
    # odometry error on a relative pose k frames apart: travelled distance off by frac (relative, gaussian) and a
    # rotation of deg * k degrees (gaussian, random axis), as wheel ticks and a drifting gyro would give
    if not frac and not deg:
        return rel
    axis = np.random.randn(3)
    a = np.radians(np.random.randn() * deg * k) * axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.linalg.norm(a)
    R = np.eye(3) + (np.sin(th) / max(th, 1e-12)) * K + ((1 - np.cos(th)) / max(th * th, 1e-12)) * K @ K
    out = rel.copy()
    out[:3, :3] = R @ rel[:3, :3]
    out[:3, 3] = rel[:3, 3] * (1 + np.random.randn() * frac)
    return out


def stereo_depth(cam, rays, valid, gray_at, frame, sources, cam_pose, up, hgt, args, dev, prior=None):
    # motion stereo of the current frame against earlier ones (motion_stereo.py), at full resolution with a mask
    view = MeiView(cam, dev)
    r = F.avg_pool2d(rays[None], args.scale)[0].permute(1, 2, 0)
    r = r / r.norm(dim=-1, keepdim=True)
    vref = F.avg_pool2d(valid[None, None].float(), args.scale) > 0.99
    rels = [noisy(np.linalg.inv(cam_pose(frame - k)) @ cam_pose(frame), k, *args.pose_noise) for k in sources]
    rels = [torch.tensor(r, dtype=torch.float32, device=dev) for r in rels]
    dists = 1 / torch.linspace(1 / args.near, 1 / args.far, args.planes, device=dev)
    ref = F.avg_pool2d(gray_at(frame), args.scale)
    cost, var, count = sweep(view, r, ref, [gray_at(frame - k) for k in sources], rels, vref,
                             [valid[None, None].float()] * len(sources), dists, args.win)
    ok = vref[0, 0] & (count.amax(0) > 0) & (var > 1e-4)
    if args.guide:
        p = F.avg_pool2d(prior[None, None], args.scale)[0, 0]
        cost, room = guide(cost, dists, p, args.guide)
        ok &= room
    dist, _, margin = best(cost, dists)
    ok &= margin > args.margin
    if args.guide:
        # a winner on the edge of the allowed range means no real match inside it
        ok &= (dist > p / args.guide * 1.1) & (dist < p * args.guide / 1.1)
    ok &= checks(view, r, dist, dists, rels[sources.index(max(sources))], up, hgt, args.min_shift)
    up2 = lambda x: F.interpolate(x[None, None].float(), scale_factor=args.scale, mode='nearest')[0, 0]  # noqa: E731
    return up2(dist), up2(ok) > 0.5


def warp_depth(dist, mask, rays, cam, rel):
    # a depth map of an earlier frame carried into the current one: each pixel becomes a 3D point, moved with the
    # ego motion (rel: earlier camera -> current camera) and splatted; the nearest point wins a pixel
    p = (rays.reshape(3, -1).T * dist.reshape(-1, 1))[mask.reshape(-1)]
    p = p @ rel[:3, :3].T + rel[:3, 3]
    u, v, d, ok = cam.project(p)
    ui, vi = u.round().long(), v.round().long()
    ok &= (ui >= 0) & (ui < cam.w) & (vi >= 0) & (vi < cam.h)
    out = torch.full((cam.h * cam.w,), float('inf'), device=dist.device)
    out.scatter_reduce_(0, (vi * cam.w + ui)[ok], d[ok], reduce='amin')
    return out.reshape(cam.h, cam.w)


def colourize(d, vmax=40.0):
    x = (255 * (1 - (d / vmax).clamp(0, 1))).byte().cpu().numpy()
    return np.where((d > 0).cpu().numpy()[..., None], cv2.applyColorMap(x, cv2.COLORMAP_TURBO), 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    ap.add_argument('--seq', default='2013_05_28_drive_0000_sync')
    ap.add_argument('--model', default='vits', choices=['vits', 'vitb', 'vitl'])
    ap.add_argument('--level', type=int, default=9)
    ap.add_argument('--repo', default=os.path.join(os.path.dirname(__file__), '..', '.tools', 'unik3d'))
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--max-eval', type=float, nargs='+', default=[40.0, 80.0])
    ap.add_argument('--every', type=int, default=1, help='score every n-th frame')
    ap.add_argument('--vis', default=None, help='write image | lidar | prediction strips here')
    ap.add_argument('--vis-every', type=int, default=50)
    ap.add_argument('--stereo', action='store_true',
                    help='also motion stereo (motion_stereo.py) on frames whose 3 previous images are there; '
                         'scored with the network on the same pixels')
    ap.add_argument('--sources', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--planes', type=int, default=96)
    ap.add_argument('--near', type=float, default=1.0)
    ap.add_argument('--far', type=float, default=100.0)
    ap.add_argument('--scale', type=int, default=2)
    ap.add_argument('--win', type=int, default=11)
    ap.add_argument('--margin', type=float, default=0.1)
    ap.add_argument('--accumulate', type=int, default=1,
                    help='also carry the stereo of this many frames (this one included) into the current one')
    ap.add_argument('--guide', type=float, default=0.0,
                    help='stereo only searches within this factor of the network depth (0 = everywhere)')
    ap.add_argument('--min-shift', type=float, default=2.0)
    ap.add_argument('--pose-noise', type=float, nargs=2, default=[0.0, 0.0], metavar=('FRAC', 'DEG'),
                    help='odometry error for the stereo poses: relative distance error, rotation degrees per frame')
    args = ap.parse_args()
    np.random.seed(0)
    dev = torch.device('cuda')
    model = load_unik3d(os.path.abspath(args.repo), args.model, args.level, args.ckpt)

    cal = os.path.join(args.root, 'calibration')
    to_pose = rigid(os.path.join(cal, 'calib_cam_to_pose.txt'))
    cam0_to_velo = rigid(os.path.join(cal, 'calib_cam_to_velo.txt'))[None]
    cams = {}
    for k in ('image_02', 'image_03'):
        cam = Mei(os.path.join(cal, k + '.yaml'))
        # velo -> cam_k = (cam_k -> pose)^-1 (cam_0 -> pose) (cam_0 -> velo)^-1
        velo_to_cam = np.linalg.inv(to_pose[k]) @ to_pose['image_00'] @ np.linalg.inv(cam0_to_velo)
        rays, valid = cam.rays(dev)
        cams[k] = (cam, torch.tensor(velo_to_cam, dtype=torch.float32, device=dev), rays, valid)
    velo_dir = os.path.join(args.root, 'data_3d_raw', args.seq, 'velodyne_points', 'data')
    frames = sorted(os.path.basename(p)[:10] for p in glob.glob(os.path.join(velo_dir, '*.bin')))[::args.every]
    img_path = lambda k, f: os.path.join(args.root, 'data_2d_raw', args.seq, k, 'data_rgb', '%010d.png' % f)  # noqa: E731
    if args.stereo:
        poses = {}
        for line in open(os.path.join(args.root, 'data_poses', args.seq, 'poses.txt')):
            v = line.split()
            poses[int(v[0])] = np.vstack([np.array(v[1:], dtype=np.float64).reshape(3, 4), [0, 0, 0, 1]])
        need = {j + s for j in range(args.accumulate) for s in [0] + args.sources}
        frames = [f for f in frames if all(os.path.exists(img_path(k, int(f) - s)) and int(f) - s in poses
                                           for k in cams for s in need)]
        print('%d frames with %s previous images and poses' % (len(frames), args.sources))
        stereo_err = {(g, k): [] for g in ('all', 'ground', 'objects')
                      for k in ('stereo', 'raw', 'snap', 'cover', 'net') + GATES}
    up = {}
    for k, (cam, tr, rays, valid) in cams.items():
        u, hgt = ground_plane(velo_dir, frames, tr.cpu().double().numpy())
        print('%s: %.2f m above the road' % (k, hgt))
        # mono_depth's road anchor reads the up component of each ray from column 2
        u = torch.tensor(u, dtype=torch.float32, device=dev)
        rz = (rays * u[:, None, None]).sum(0).reshape(-1)
        up[k] = (torch.stack([torch.zeros_like(rz), torch.zeros_like(rz), rz], 1), hgt, u)
    keys, regions = ('raw', 'median', 'road', 'roadfit', 'snap'), ('all', 'ground', 'objects')
    err = {(m, k, g): [] for m in args.max_eval for k in keys for g in regions}
    scales, npts = [], []
    for i, fr in enumerate(frames):
        velo = torch.from_numpy(np.fromfile(os.path.join(velo_dir, fr + '.bin'), np.float32).reshape(-1, 4)).to(dev)
        for k, (cam, tr, rays, valid) in cams.items():
            path = os.path.join(args.root, 'data_2d_raw', args.seq, k, 'data_rgb', fr + '.png')
            img = torch.from_numpy(cv2.imread(path)[..., ::-1].copy()).permute(2, 0, 1).to(dev)
            pts = velo[:, :3] @ tr[:3, :3].T + tr[:3, 3]
            gt = lidar_depth(pts, cam, cam.h, cam.w)
            dist = model.infer(img, rays=rays)['distance'][0, 0].float()
            m = valid & (gt > 0)
            s = float((gt[m] / dist[m]).median())  # oracle: the best single scale of this image
            scales.append(s)
            npts.append(int(m.sum()))
            # road anchor (mono_depth.py), with the camera height a real rig knows from its mounting
            re, hgt, upv = up[k]
            sr, _ = road_scale(dist.reshape(-1), re, hgt, 0.0, valid.reshape(-1))
            a, b = road_curve(dist.reshape(-1), re, hgt, 0.0, valid.reshape(-1), sr)
            outs = {'raw': dist, 'median': dist * s, 'road': dist * sr, 'roadfit': a * dist ** b,
                    'snap': road_snap(a * dist ** b, re, hgt, 0.0)}
            # ground and what stands out of it, by the height of the lidar point: a network fine-tuned at another
            # camera height gets the road scale wrong (the anchor fixes that), objects tell more about the network
            z = hgt + gt * re[:, 2].reshape(gt.shape)
            for mx in args.max_eval:
                mm = m & (gt < mx)
                for g, mg in (('all', mm), ('ground', mm & (z < 0.2)), ('objects', mm & (z > 0.5))):
                    if mg.sum() >= 100:
                        for key, d in outs.items():
                            err[(mx, key, g)].append(errors(d, gt, mg))
            if args.stereo:
                gray_at = lambda f: torch.from_numpy(cv2.imread(img_path(k, f), cv2.IMREAD_GRAYSCALE)).to(dev).float()[None, None] / 255  # noqa: E731,E501
                cam_pose = lambda f: poses[f] @ to_pose[k]  # noqa: E731
                sd, sm = stereo_depth(cam, rays, valid, gray_at, int(fr), args.sources, cam_pose, upv, hgt, args, dev,
                                      outs['raw'])
                if args.accumulate > 1:
                    # stereo of the previous frames carried into this one; per pixel the median of what is there
                    stack = [torch.where(sm, sd, torch.full_like(sd, float('nan')))]
                    for j in range(1, args.accumulate):
                        prior = None
                        if args.guide:
                            im = torch.from_numpy(cv2.imread(img_path(k, int(fr) - j))[..., ::-1].copy()).permute(2, 0, 1).to(dev)
                            prior = model.infer(im, rays=rays)['distance'][0, 0].float()
                        dj, mj = stereo_depth(cam, rays, valid, gray_at, int(fr) - j, args.sources, cam_pose, upv, hgt,
                                              args, dev, prior)
                        rel = torch.tensor(np.linalg.inv(cam_pose(int(fr))) @ cam_pose(int(fr) - j), dtype=torch.float32,
                                           device=dev)
                        w = warp_depth(dj, mj & valid, rays, cam, rel)
                        stack.append(torch.where(torch.isfinite(w), w, torch.full_like(w, float('nan'))))
                    sd = torch.nanmedian(torch.stack(stack), 0).values
                    sm = torch.isfinite(sd)
                    sd = torch.where(sm, sd, outs['raw'])
                mm = m & (gt < args.max_eval[0])
                # fused: stereo where it is confident and within a factor `gate` of the network, else the network
                fused = {gate: torch.where(sm & ((sd / outs['raw']).log().abs() < np.log(gate)), sd, outs['raw'])
                         for gate in GATES}
                for g, mg in (('all', mm), ('ground', mm & (z < 0.2)), ('objects', mm & (z > 0.5))):
                    stereo_err[(g, 'cover')].append(float((mg & sm).sum() / mg.sum().clamp_min(1)))
                    if (mg & sm).sum() >= 50:
                        for key, d in (('stereo', sd), ('raw', outs['raw']), ('snap', outs['snap'])):
                            stereo_err[(g, key)].append(errors(d, gt, mg & sm))
                    if mg.sum() >= 100:
                        stereo_err[(g, 'net')].append(errors(outs['raw'], gt, mg))
                        for gate, d in fused.items():
                            stereo_err[(g, gate)].append(errors(d, gt, mg))
            if args.vis and i % args.vis_every == 0:
                os.makedirs(args.vis, exist_ok=True)
                rgb = img.permute(1, 2, 0).cpu().numpy()[..., ::-1]
                over = np.where(colourize(gt)[..., :1] > 0, colourize(gt), rgb // 2)
                strip = np.concatenate([rgb, over, colourize(torch.where(valid, dist, torch.zeros_like(dist)))], 1)
                cv2.imwrite(os.path.join(args.vis, '%s_%s.jpg' % (fr, k)), cv2.resize(strip, None, fx=0.4, fy=0.4))
        if i % 50 == 0:
            print('frame %d/%d, %d lidar pixels, image scale %.3f' % (i, len(frames), npts[-1], s), flush=True)
    print('%d images, %d lidar pixels per image on average; best scale per image: median %.3f, 10-90%% %.3f-%.3f'
          % (len(scales), np.mean(npts), np.median(scales), *np.percentile(scales, [10, 90])))
    if args.stereo:
        print('motion stereo (< %.0f m): share of lidar pixels it keeps; absrel / delta1 there of stereo | network raw '
              '| network anchored' % args.max_eval[0])
        for g in ('all', 'ground', 'objects'):
            print('  %-7s %5.1f%% | %s' % (g, 100 * np.mean(stereo_err[(g, 'cover')]), ' | '.join(
                '%.3f / %.3f' % tuple(np.mean(stereo_err[(g, key)], 0)) for key in ('stereo', 'raw', 'snap'))))
        print('all lidar pixels (< %.0f m), absrel / delta1: network raw | fused with stereo, gate %s'
              % (args.max_eval[0], ', '.join('%g' % x for x in GATES)))
        for g in ('all', 'ground', 'objects'):
            print('  %-7s %s' % (g, ' | '.join('%.3f / %.3f' % tuple(np.mean(stereo_err[(g, key)], 0))
                                               for key in ('net',) + GATES)))
    print('absrel / delta1 on all lidar pixels | ground (< 0.2 m) | objects (> 0.5 m above the road)')
    for mx in args.max_eval:
        for k in keys:
            print('< %3.0f m, %-7s: ' % (mx, k) + ' | '.join('%.3f / %.3f' % tuple(np.mean(err[(mx, k, g)], 0))
                                                         for g in regions))


if __name__ == '__main__':
    main()
