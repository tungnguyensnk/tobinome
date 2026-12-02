"""Depth per fisheye from one image (UniK3D), with the metric scale anchored on the road.

UniK3D (CVPR 2025, CC BY-NC 4.0, https://github.com/lpiccinelli-eth/UniK3D) handles any lens; it gets the exact ray
of every pixel from calib.json, since its own fisheye model cannot hold rays more than 90 degrees off the axis.
The road anchor rescales each image so that the pixels that look like road land on the road plane, whose height
under the camera is known from the mounting. Writes <out>/{raw,road}/<camera>/<frame>.npy (meters along the ray,
float16) for depthview.py --depth, and prints the error against the ground-truth depth of --ceiling sequences.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.io as tio

from surround import DEPTH_TWIN, FISHEYES, Camera, body_masks, gt_depth


class _Stub(types.ModuleType):
    # stands in for training/plotting packages unik3d imports at module level but inference never uses
    def __getattr__(self, k):
        if k.startswith('__'):  # module metadata (__file__, __path__): absent, as inspect and importlib expect
            raise AttributeError(k)
        return _Stub(k)

    def __call__(self, *a, **kw):
        return self


def load_unik3d(repo, name, level, ckpt=None):
    for m in ('wandb', 'h5py', 'tables', 'matplotlib'):
        if importlib.util.find_spec(m) is None:
            sys.modules[m] = _Stub(m)
    sys.modules.setdefault('matplotlib.pyplot', _Stub('pyplot'))
    sys.path.insert(0, repo)
    from unik3d.models import UniK3D
    model = UniK3D.from_pretrained('lpiccinelli/unik3d-' + name)
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    model = model.cuda().eval()
    model.resolution_level = level
    return model


def road_scale(dist, rays, cam_z, road_z, valid, iters=3):
    # scale s so that s * dist * ray hits the road plane for the pixels that look like road (iterated inliers)
    down = valid & (rays[:, 2] < -0.05) & (dist < 20)
    s_i = (road_z - cam_z) / (dist[down] * rays[down, 2])
    s = s_i.median()
    for _ in range(iters):
        z = cam_z + s * dist[down] * rays[down, 2]
        inl = (z - road_z).abs() < 0.1 + 0.02 * s * dist[down]
        if inl.sum() < 500:
            break
        s = s_i[inl].median()
    return float(s), float(inl.float().mean())


def fit_power(pred, target, iters=4, thr=0.15):
    # log target = b * log pred + log a, refit on inliers (|log error| < thr); returns a, b
    x, y = pred.clamp_min(1e-3).log(), target.clamp_min(1e-3).log()
    keep = torch.ones_like(x, dtype=torch.bool)
    a, b = 0.0, 1.0
    for _ in range(iters):
        if keep.sum() < 500:
            break
        xm, ym = x[keep].mean(), y[keep].mean()
        b = float(((x[keep] - xm) * (y[keep] - ym)).sum() / ((x[keep] - xm) ** 2).sum().clamp_min(1e-9))
        a = float(ym - b * xm)
        keep = (y - (a + b * x)).abs() < thr
    return np.exp(a), b


def road_curve(dist, rays, cam_z, road_z, valid, s):
    # power-law correction learnt from the road: below the horizon each ray meets the road at a known distance;
    # pixels that are not road (cars, kerbs) fall out as outliers once the plain road scale s has placed them
    down = valid & (rays[:, 2] < -0.02)
    road = (road_z - cam_z) / rays[down, 2]
    near = (road < 40) & ((s * dist[down] - road).abs() < 0.3 * road)
    return fit_power(dist[down][near], road[near])


def road_snap(dist, rays, cam_z, road_z, above=0.25):
    # points estimated near or under the road go onto the road plane, which is exact on a flat road; only what
    # stands out of it (vehicles, poles, buildings) keeps the network depth
    rz = rays[:, 2].reshape(dist.shape)
    road = torch.where(rz < -1e-3, (road_z - cam_z) / rz.clamp(max=-1e-3), torch.full_like(dist, 1e4))
    z = cam_z + dist * rz
    return torch.where((rz < -1e-3) & (z < road_z + above), road, dist)


def errors(pred, gt, m):
    # absrel and delta1 (share of pixels within 25%) on mask m
    p, g = pred[m], gt[m]
    return float(((p - g).abs() / g).mean()), float((torch.maximum(p / g, g / p) < 1.25).float().mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='vits', choices=['vits', 'vitb', 'vitl'])
    ap.add_argument('--level', type=int, default=9, help='unik3d resolution level 0-9 (9 = most pixels)')
    ap.add_argument('--repo', default=os.path.join(os.path.dirname(__file__), '..', '.tools', 'unik3d'))
    ap.add_argument('--ckpt', default=None, help='fine-tuned weights (models/finetune_depth.py)')
    ap.add_argument('--cams', nargs='+', default=FISHEYES)
    ap.add_argument('--max-eval', type=float, default=40.0, help='score ground-truth depth up to this distance')
    ap.add_argument('--body-seq', default=None, help='--ceiling sequence to cut the ego body masks from (same rig)')
    ap.add_argument('--save', nargs='+', default=['raw', 'road', 'roadfit', 'snap', 'oracle'],
                    help='which outputs to write')
    args = ap.parse_args()
    dev = torch.device('cuda')
    model = load_unik3d(os.path.abspath(args.repo), args.model, args.level, args.ckpt)

    calib = json.load(open(os.path.join(args.seq, 'calib.json')))
    poses = list(csv.DictReader(open(os.path.join(args.seq, 'poses.csv'))))
    road_z = -float(np.median([float(p['z']) - float(p['ground_z']) for p in poses]))  # road height, ego frame
    # one camera at a time: fisheyes and pinholes differ in size
    body = {n: body_masks(args.body_seq or args.seq, 0, calib, [n], dev)[0] for n in args.cams}
    cams = {n: Camera(calib['cameras'][n], dev) for n in args.cams}
    rays = {n: c.pixel_rays() for n, c in cams.items()}  # ego frame, (h*w,3)
    # unik3d wants rays in the opencv camera frame: x right, y down, z forward
    rays_cv = {n: (rays[n] @ c.R @ c.ue_from_cv).T.reshape(3, c.h, c.w) for n, c in cams.items()}
    gt_ok = any(os.path.isdir(os.path.join(args.seq, DEPTH_TWIN.get(n, n + '_depth'))) for n in args.cams)
    err = {k: [] for k in ('raw', 'road', 'roadfit', 'snap', 'oracle')}
    scales, powers = [], []
    for f in range(len(poses)):
        for n, c in cams.items():
            # cpu decode: nvjpeg on the gpu was seen corrupting other gpu tensors (models/finetune_depth.py)
            img = tio.decode_jpeg(tio.read_file(os.path.join(args.seq, n, '%06d.jpg' % f))).to(dev)
            dist = model.infer(img, rays=rays_cv[n])['distance'][0, 0].float()
            valid = (body[n] < 0.5).reshape(-1)
            s, inl = road_scale(dist.reshape(-1), rays[n], float(c.t[2]), road_z, valid)
            a, b = road_curve(dist.reshape(-1), rays[n], float(c.t[2]), road_z, valid, s)
            scales.append(s)
            powers.append(b)
            outs = [('raw', dist), ('road', dist * s), ('roadfit', a * dist ** b),
                    ('snap', road_snap(a * dist ** b, rays[n], float(c.t[2]), road_z))]
            if gt_ok:
                gt = gt_depth(args.seq, n, f, c, dev)
                m = (body[n] < 0.5) & (gt < args.max_eval)
                # best power-law correction of this image, fitted on the ground truth: the ceiling of any anchor
                ao, bo = fit_power(dist[m], gt[m], thr=10.0)
                outs.append(('oracle', ao * dist ** bo))
            for k, d in outs:
                if k in args.save:
                    os.makedirs(os.path.join(args.out, k, n), exist_ok=True)
                    np.save(os.path.join(args.out, k, n, '%06d.npy' % f), d.cpu().numpy().astype(np.float16))
                if gt_ok:
                    err[k].append(errors(d, gt, m))
        if f % 10 == 0:
            print('frame %d/%d, road scale (last camera) %.3f' % (f, len(poses), s), flush=True)
    print('road scale over all images: median %.3f, 10-90%% %.3f-%.3f; road curve exponent median %.2f'
          % (np.median(scales), *np.percentile(scales, [10, 90]), np.median(powers)))
    if gt_ok:
        for k, v in err.items():
            v = np.array(v)
            print('%-4s depth vs ground truth (< %.0f m, ego car excluded): absrel %.3f, delta1 %.3f'
                  % (k, args.max_eval, *v.mean(0)))
    print('output: %s' % os.path.abspath(args.out))


if __name__ == '__main__':
    main()
