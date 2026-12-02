"""Sensor ceiling test: what a camera rig could show in the chase view if its geometry were perfect.

Every pixel of the drone view is put at its true 3D point (ground-truth depth of that view). A fisheye contributes
there only if its own ground-truth depth says it sees the point (a shadow-map test), so the pixels left over are
physically hidden from the rig: no depth sensor or depth network can recover them. Those pixels and the ego car keep
the M2 render, which gives a full image to score against the M2 baseline of the same frames.

With --memory, pixels hidden now are also looked up in earlier frames (rig name + '+mem'): the point is moved into
the ego frame of that time with the ground-truth pose and must lie on the surface the camera saw there, so only
things that stood still are remembered. This is the ceiling of a world-anchored memory of past frames.

Needs a sequence recorded with `capture.py --ceiling` and its M2 g-buffer (`surround.py --gbuffer`).
"""
import argparse
import csv
import json
import os

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.io as tio

from metrics import psnr, ssim
from surround import GB_FLAGS, Camera, gt_depth, load_depth, to_bgr_u8, world_from_pose

# each pixel goes to the first flag it has, else to plain ground (same order as models/train_refiner.py)
REGIONS = ('hole', 'fallback', 'history', 'proxy', 'wall', 'seam', 'ground')
# horizontal distance from the ego car (m) of the point each pixel shows; beyond the last edge is the sky
BANDS = (0, 10, 20, 40, 500)


def load_bgr(path, dev):
    # cpu decode: nvjpeg on the gpu runs on its own stream and was seen corrupting other gpu tensors
    return tio.decode_jpeg(tio.read_file(path)).to(dev)[[2, 1, 0]]


def colour_fit(img, gt, mask):
    # per-channel gain and offset that best map img to gt inside mask: takes the exposure gap between the
    # fisheyes and the pinhole target out of the comparison
    x, y = img[:, mask], gt[:, mask]
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    a = ((x - mx) * (y - my)).mean(1) / ((x - mx) ** 2).mean(1).clamp_min(1e-6)
    return (img * a[:, None, None] + (my[:, 0] - a * mx[:, 0])[:, None, None]).clamp(0, 255)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--m2', required=True, help='g-buffer directory of the M2 run on this sequence')
    ap.add_argument('--rig', nargs='+', required=True, help='name=cam1,cam2,... one per rig to score')
    ap.add_argument('--render', nargs='*', default=[],
                    help='name=dir: g-buffer directories of other renders to score on the same regions')
    ap.add_argument('--out', required=True)
    ap.add_argument('--view', default='drone_gt')
    ap.add_argument('--tol', type=float, default=0.03, help='relative depth tolerance of the visibility test')
    ap.add_argument('--memory', type=int, default=0, help='also look hidden pixels up in this many earlier frames')
    ap.add_argument('--sprite-frame', type=int, default=0, help='frame the M2 ego sprite came from (not scored)')
    ap.add_argument('--save-every', type=int, default=20, help='write a comparison image every n-th frame')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)

    calib = json.load(open(os.path.join(args.seq, 'calib.json')))
    poses = list(csv.DictReader(open(os.path.join(args.seq, 'poses.csv'))))
    world = [world_from_pose(*[float(p[k]) for k in ('x', 'y', 'z', 'pitch', 'yaw', 'roll')]) for p in poses]
    rigs = {r.split('=')[0]: r.split('=')[1].split(',') for r in args.rig}
    renders = dict(r.split('=') for r in args.render)
    cams ={n: Camera(calib['cameras'][n], dev) for n in sorted({c for rc in rigs.values() for c in rc})}
    view = Camera(calib['cameras'][args.view], dev)
    ego_c, ego_e = (torch.tensor(calib['ego'][k], device=dev) for k in ('bbox_center', 'bbox_extent'))
    h, w = view.h, view.w
    rays = view.pixel_rays()
    # the depth camera stores the distance along the optical axis, the fisheye depth the distance along the ray
    per_z = 1.0 / (rays @ (view.R @ view.ue_from_cv[:, 2]))
    perc = lpips.LPIPS(net='alex', verbose=False).to(dev).eval()
    cache = {}  # (camera, frame) -> image (uint8), depth: reused by the memory lookups of later frames

    def lp(a, b):
        with torch.no_grad():
            return float(perc(a[[2, 1, 0]][None] / 127.5 - 1, b[[2, 1, 0]][None] / 127.5 - 1))

    def observe(n, g, pts, strict):
        # colour (3,h,w) and blend weight (h,w), 0 = not seen, of points in the ego frame of frame g for camera n
        cam = cams[n]
        if (n, g) not in cache:
            cache[(n, g)] = (load_bgr(os.path.join(args.seq, n, '%06d.jpg' % g), dev),
                             gt_depth(args.seq, n, g, cam, dev)[None, None])
        img, depth = cache[(n, g)]
        u, v, theta, ok = cam.project(pts)
        grid = torch.stack([2 * u / cam.w - 1, 2 * v / cam.h - 1], -1).reshape(1, h, w, 2)

        def near(d):
            return F.grid_sample(d, grid, mode='nearest', padding_mode='zeros', align_corners=False).reshape(-1)

        dist = (pts - cam.t).norm(dim=1)
        # largest depth of the 3x3 neighbourhood: on surfaces seen at a grazing angle the depth changes by more
        # than the tolerance from one pixel to the next
        ok = ok & (near(F.max_pool2d(depth, 3, 1, 1)) >= dist * (1 - args.tol) - 0.03)
        if strict:
            # a remembered point must lie on the surface seen back then, not in front of it (it moved, or is new)
            ok = ok & (near(-F.max_pool2d(-depth, 3, 1, 1)) <= dist * (1 + args.tol) + 0.03)
        colour = F.grid_sample(img[None].float(), grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0]
        # the blend weight of the M2 renderer, times the pixels per radian squared: where a sharper camera (a pinhole
        # front camera next to the fisheyes) sees a point, it dominates
        weight = torch.where(ok, ((cam.theta_max - theta) / cam.theta_max).clamp_min(0) ** 2 / dist.clamp_min(0.5)
                             * (cam.fx / 250.0) ** 2, torch.zeros_like(dist)).reshape(h, w)
        return colour, weight

    scored = list(rigs) + ([k + '+mem' for k in rigs] if args.memory else [])
    keys = ['m2'] + list(renders) + scored
    full = {k: [] for k in keys}  # per frame: psnr, ssim, lpips, psnr after colour fit
    sse = {k: {r: 0.0 for r in REGIONS} for k in keys}
    count = {r: 0 for r in REGIONS}
    seen_n = {k: {r: 0 for r in REGIONS} for k in scored}
    edges = torch.tensor(BANDS[1:], device=dev, dtype=torch.float32)
    sse_b, count_b = {k: np.zeros(len(BANDS)) for k in keys}, np.zeros(len(BANDS))
    seen_b = {k: np.zeros(len(BANDS)) for k in scored}
    for f in range(len(poses)):
        name = '%06d' % f
        gt = load_bgr(os.path.join(args.seq, args.view, name + '.jpg'), dev).float()
        m2 = load_bgr(os.path.join(args.m2, 'render', name + '.jpg'), dev).float()
        flags = torch.from_numpy(cv2.imread(os.path.join(args.m2, 'flags', name + '.png'), cv2.IMREAD_UNCHANGED)).to(dev)
        ego = (flags & GB_FLAGS['ego']) > 0
        z = load_depth(os.path.join(args.seq, args.view.replace('_gt', '_depth'), name + '.png'), dev).reshape(-1)
        pts = view.t + rays * (z * per_z)[:, None]
        # the ego car from the true depth too: sequences recorded without drone_inst have no M2 ego sprite
        ego = ego | ((pts - ego_c).abs() < ego_e + 0.1).all(1).reshape(h, w)
        band = torch.bucketize(pts[:, :2].norm(dim=1), edges).reshape(h, w)
        now ={n: observe(n, f, pts, False) for n in cams}
        # best single observation of each camera over the earlier frames (not a blend: poses differ, blur adds up)
        past = {n: [torch.zeros(3, h, w, device=dev), torch.zeros(h, w, device=dev)] for n in cams}
        for g in range(max(0, f - args.memory), f):
            rel = (torch.linalg.inv(world[g]) @ world[f]).float().to(dev)
            pts_g = pts @ rel[:3, :3].T + rel[:3, 3]
            for n in cams:
                c, wg = observe(n, g, pts_g, True)
                better = wg > past[n][1]
                past[n] = [torch.where(better[None], c, past[n][0]), torch.where(better, wg, past[n][1])]
        for k in [k for k in cache if k[1] <= f - args.memory]:
            del cache[k]
        out, seen = {'m2': m2}, {}
        for k, d in renders.items():
            out[k] = load_bgr(os.path.join(d, 'render', name + '.jpg'), dev).float()
        for k, rc in rigs.items():
            ws = torch.stack([now[n][1] for n in rc])
            img = (torch.stack([now[n][0] for n in rc]) * ws[:, None]).sum(0) / ws.sum(0).clamp_min(1e-9)
            seen[k] = (ws.sum(0) > 0) & ~ego
            out[k] = torch.where(seen[k][None], img, m2)
            if args.memory:
                wp, best = torch.stack([past[n][1] for n in rc]).max(0)
                img = torch.stack([past[n][0] for n in rc]).gather(0, best.expand(1, 3, h, w))[0]
                seen[k + '+mem'] = seen[k] | ((wp > 0) & ~ego)
                out[k + '+mem'] = torch.where((seen[k + '+mem'] & ~seen[k])[None], img, out[k])
        if f % args.save_every == 0:
            row = [to_bgr_u8(out[k]) for k in keys] + [to_bgr_u8(gt)]
            for im, k in zip(row, keys + ['ground truth']):
                cv2.putText(im, k, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            # second row: pixels the rig does not see, in red over the ground truth
            red = torch.tensor([0., 0., 178.], device=dev)[:, None, None]
            miss = [to_bgr_u8(torch.where((~seen[k] & ~ego)[None], gt * 0.3 + red, gt)) for k in scored]
            blank = np.zeros_like(row[0])
            grid_img = np.vstack([np.hstack(row), np.hstack([blank] * (1 + len(renders)) + miss + [blank])])
            cv2.imwrite(os.path.join(args.out, name + '.jpg'), grid_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if poses[f].get('occluded') == '1' or f == args.sprite_frame:
            continue
        everything, left = torch.ones_like(ego), ~ego
        region = {}
        for r in REGIONS:
            region[r] = left & ((flags & GB_FLAGS[r]) > 0) if r != 'ground' else left
            left = left & ~region[r]
            count[r] += int(region[r].sum())
        for k in keys:
            full[k].append([psnr(out[k], gt, everything), ssim(out[k], gt, everything), lp(out[k], gt),
                            psnr(colour_fit(out[k], gt, ~ego), gt, everything)])
            err = ((out[k] - gt) ** 2).mean(0)
            for r in REGIONS:
                sse[k][r] += float(err[region[r]].sum())
                if k in scored:
                    seen_n[k][r] += int((seen[k] & region[r]).sum())
            for b in range(len(BANDS)):
                m = (band == b) & ~ego
                sse_b[k][b] += float(err[m].sum())
                if k in scored:
                    seen_b[k][b] += int((seen[k] & m).sum())
        for b in range(len(BANDS)):
            count_b[b] += int(((band == b) & ~ego).sum())
        if f % 20 == 0:
            print('frame %d/%d' % (f, len(poses)), flush=True)

    total = sum(count.values())
    res = {'frames': len(full['m2']), 'regions': {r: count[r] / total for r in REGIONS}, 'rigs': {}}
    print('%d scored frames. full frame (unseen pixels and the ego car keep the M2 render):' % res['frames'])
    for k in keys:
        m = np.mean(full[k], 0)
        res['rigs'][k] = {'cameras': rigs.get(k.replace('+mem', '')), 'psnr': m[0], 'ssim': m[1], 'lpips': m[2],
                          'psnr_colour_fit': m[3],
                          'region_psnr': {r: 10 * np.log10(255 ** 2 / (sse[k][r] / count[r])) if count[r] else np.nan
                                          for r in REGIONS}}
        if k in scored:
            res['rigs'][k]['seen'] = sum(seen_n[k].values()) / total
            res['rigs'][k]['region_seen'] = {r: seen_n[k][r] / max(count[r], 1) for r in REGIONS}
        print('  %-10s psnr %.2f ssim %.3f lpips %.3f | psnr after colour fit %.2f%s'
              % (k, *m, ' | sees %.1f%% of the view outside the ego car' % (100 * res['rigs'][k]['seen'])
                 if k in scored else ''))
    print('per region: area | psnr (and share of the region the rig sees)')
    for r in REGIONS:
        print('  %-9s %4.1f%% | ' % (r, 100 * res['regions'][r]) + ', '.join(
            '%s %.2f' % (k, res['rigs'][k]['region_psnr'][r])
            + (' (%.0f%%)' % (100 * res['rigs'][k]['region_seen'][r]) if k in scored else '') for k in keys))
    print('per distance from the ego car: area | psnr (and share the rig sees)')
    names = ['%d-%d m' % (a, b) for a, b in zip(BANDS[:-1], BANDS[1:])] + ['sky']
    res['bands'] = {}
    for b, nb in enumerate(names):
        if not count_b[b]:
            continue
        res['bands'][nb] = {'area': count_b[b] / count_b.sum(), **{
            k: 10 * np.log10(255 ** 2 / (sse_b[k][b] / count_b[b])) for k in keys}}
        print('  %-9s %4.1f%% | ' % (nb, 100 * res['bands'][nb]['area']) + ', '.join(
            '%s %.2f' % (k, res['bands'][nb][k]) + (' (%.0f%%)' % (100 * seen_b[k][b] / count_b[b])
                                                    if k in scored else '') for k in keys))
    with open(os.path.join(args.out, 'summary.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print('output: %s' % os.path.abspath(args.out))


if __name__ == '__main__':
    main()
