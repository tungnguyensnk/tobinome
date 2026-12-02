"""Depth per fisheye from its own previous frames (motion stereo), with no learning: as the car drives, a camera sees
the same static scene from places up to a meter apart, and the ego motion is known (poses or odometry). Plane sweep:
for each pixel of the current frame, try distances along its ray, carry the 3D point into each earlier frame, and
compare a small window there with ZNCC (zero-mean normalized cross-correlation, blind to exposure changes); keep the
best distance and how clearly it beats the others. Only right for things that stand still, and blind near the
direction of travel, where nothing moves in the image.

Scores against the ground-truth depth of sequences recorded with `capture.py --ceiling`, next to UniK3D on the same
pixels when --mono gives a mono_depth.py output directory.

  python pipeline/motion_stereo.py --seq data/seq/dt_08 [--mono <mono_depth out>/raw]
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.io as tio

from mono_depth import errors
from surround import FISHEYES, Camera, actor_boxes, body_masks, boxes_in_ego, gt_depth, ray_boxes_t, world_from_pose


# cameras of the 9-camera rig (sim/rig.py) that see the same space from elsewhere at the same instant: a baseline of
# a meter or more across the direction of view, where motion stereo has none (along the direction of travel)
PARTNERS = {'fish_front': ['stereo_l'], 'stereo_l': ['fish_front', 'front_main'], 'front_main': ['stereo_l'],
            'fish_left': ['side_left'], 'side_left': ['fish_left'], 'fish_right': ['side_right'],
            'side_right': ['fish_right'], 'fish_rear': ['rear_wide'], 'rear_wide': ['fish_rear']}


def gray(path, dev):
    img = tio.decode_jpeg(tio.read_file(path)).to(dev).float()
    return (0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2])[None, None] / 255


def box(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def sweep(cam, rays, ref, srcs, rels, valid_ref, valid_src, dists, win, chunk=8, src_cams=None):
    """cost (D,h,w) of each distance hypothesis, averaged over the sources where the point is visible: earlier
    frames of the camera, or other cameras at the same instant (src_cams, one per source; images at any resolution).
    rays (h,w,3) ego frame at the sweep resolution; ref (1,1,h,w)."""
    h, w = ref.shape[2:]
    mr, vr = box(ref, win), box(ref * ref, win) - box(ref, win) ** 2
    cost = torch.zeros(len(dists), h, w, device=ref.device)
    count = torch.zeros_like(cost)
    for i, (src, rel, vs) in enumerate(zip(srcs, rels, valid_src)):
        sc = src_cams[i] if src_cams else cam
        for d0 in range(0, len(dists), chunk):
            d = dists[d0:d0 + chunk]
            p = cam.t + rays[None] * d[:, None, None, None]  # (k,h,w,3), current ego frame
            p = p.reshape(-1, 3) @ rel[:3, :3].T + rel[:3, 3]  # source ego frame
            u, v, _, ok = sc.project(p)
            grid = torch.stack([2 * u / sc.w - 1, 2 * v / sc.h - 1], -1).reshape(len(d), h, w, 2)
            warped = F.grid_sample(src.expand(len(d), -1, -1, -1), grid, align_corners=False)
            seen = F.grid_sample(vs.expand(len(d), -1, -1, -1), grid, mode='nearest', align_corners=False)
            ok = ok.reshape(len(d), 1, h, w) & (seen > 0.5) & valid_ref
            mw = box(warped, win)
            vw = box(warped * warped, win) - mw ** 2
            cov = box(warped * ref, win) - mw * mr
            zncc = cov / (vr * vw).clamp_min(1e-8).sqrt()
            ok = ok & (box(ok.float(), win) > 0.99)
            cost[d0:d0 + len(d)] += torch.where(ok, 1 - zncc, torch.zeros_like(zncc))[:, 0]
            count[d0:d0 + len(d)] += ok[:, 0].float()
    cost = torch.where(count > 0, cost / count.clamp_min(1), torch.full_like(cost, 2.0))
    return cost, vr[0, 0], count


def guide(cost, dists, prior, gate):
    """only distances within a factor `gate` of a prior (the network's depth, (h,w)) compete: keeps stereo from
    jumping to absurd matches (a car driving along at our speed looks infinitely far). Returns the cost and a mask
    of pixels whose prior range holds at least 3 planes."""
    out = (dists[:, None, None] < prior / gate) | (dists[:, None, None] > prior * gate)
    return torch.where(out, torch.full_like(cost, 2.0), cost), (~out).sum(0) >= 3


def best(cost, dists):
    # winner, refined on a parabola in inverse distance; confidence = how much the runner-up (2+ planes away) loses
    i = cost.argmin(0)
    c0 = cost.gather(0, i[None])[0]
    lo, hi = (i - 1).clamp_min(0), (i + 1).clamp_max(len(dists) - 1)
    cl, ch = cost.gather(0, lo[None])[0], cost.gather(0, hi[None])[0]
    den = (cl - 2 * c0 + ch)
    off = torch.where(den > 1e-6, 0.5 * (cl - ch) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    inv = 1 / dists
    step = inv[1] - inv[0]
    dist = 1 / (inv[i] + off * step).clamp_min(1e-4)
    far = (torch.arange(len(dists), device=cost.device)[:, None, None] - i[None]).abs() >= 2
    second = torch.where(far, cost, torch.full_like(cost, 9.0)).amin(0)
    return dist, c0, second - c0


def checks(cam, rays, dist, dists, views, up, height, min_shift):
    """geometric sanity of each winner: not under the road (only mirror images of a wet road land there; up is the
    road normal in the frame of the rays, height the camera's height above the road), and the image of the point
    must move at least min_shift pixels between the neighbouring distance planes in one of the views (camera, rel,
    size of its pixels in full-resolution pixels), else the distance cannot be told apart (near the direction of
    travel, or very far)"""
    inv = 1 / dists
    step = (inv[0] - inv[1]).abs()
    moves = torch.zeros_like(dist)
    for vc, rel, px in views:
        shift = []
        for k in (-1, 1):
            d = 1 / (1 / dist + k * step).clamp_min(1e-4)
            p = (cam.t + rays * d[..., None]).reshape(-1, 3) @ rel[:3, :3].T + rel[:3, 3]
            u, v, _, _ = vc.project(p)
            shift.append(torch.stack([u, v], -1))
        moves = torch.maximum(moves, (shift[0] - shift[1]).norm(dim=-1).reshape(dist.shape) / 2 / px)
    above = height + (rays @ up) * dist > -0.2
    return above & (moves >= min_shift)


def warp_ego(dist, mask, rays, cam, rel):
    # distances of an earlier frame (sweep resolution) carried into the current one with the ego motion rel and
    # splatted at the same resolution; the nearest point wins a pixel
    h, w = dist.shape
    p = (cam.t + rays * dist[..., None])[mask] @ rel[:3, :3].T + rel[:3, 3]
    u, v, _, ok = cam.project(p)
    s = cam.w / w
    ui, vi = (u / s).floor().long(), (v / s).floor().long()
    ok &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out = torch.full((h * w,), float('nan'), device=dist.device)
    out.scatter_reduce_(0, (vi * w + ui)[ok], (p[ok] - cam.t).norm(dim=1), reduce='amin', include_self=False)
    return out.reshape(h, w)


def prev_ratio(dist, prev, rays, cam, rel):
    # an earlier frame's distances looked up at the current frame's 3D points (rel: current -> earlier ego frame),
    # as a ratio to the distance the point should have there; nan where it falls outside the earlier image
    p = (cam.t + rays * dist[..., None]).reshape(-1, 3) @ rel[:3, :3].T + rel[:3, 3]
    u, v, _, ok = cam.project(p)
    grid = torch.stack([2 * u / cam.w - 1, 2 * v / cam.h - 1], -1).reshape(1, *dist.shape, 2)
    seen = F.grid_sample(prev[None, None], grid, mode='nearest', align_corners=False)[0, 0]
    r = seen / (p - cam.t).norm(dim=1).reshape(dist.shape)
    return torch.where(ok.reshape(dist.shape) & (seen > 0), r, torch.full_like(r, float('nan')))


def write_fused(args, rows, cams, rays, body, rel, dists, up, road_z, dev):
    """network depth (--mono) refined by motion stereo: the sweep only searches within --guide of the network,
    the stereo of the last --accumulate frames is carried into the current one (median per pixel), and the result
    replaces the network wherever it lies within --gate of it. With --smooth below 1, the result is blended with the
    previous frame's output carried along with the ego motion, where the two agree within --smooth-tol (a running
    average that keeps the depth, and so the rendered view, from flickering). Writes <out>/<camera>/<frame>.npy for
    depthview.py."""
    hist = {n: [] for n in cams}
    prev = {n: None for n in cams}
    full = {n: c.pixel_rays().reshape(c.h, c.w, 3) for n, c in cams.items()} if args.smooth < 1 else None
    calib = json.load(open(os.path.join(args.seq, 'calib.json')))
    partners = {n: [m for m in PARTNERS.get(n, []) if m in calib['cameras']] for n in cams} if args.cross else {}
    eye = torch.eye(4, device=dev)
    found = {}

    def partner(m):
        # camera m and its free-of-ego-body mask (1,1,H,W), loaded once
        if m not in found:
            body_m = body_masks(args.body_seq or args.seq, 0, calib, [m], dev)[0]
            found[m] = (Camera(calib['cameras'][m], dev), (body_m < 0.5).float()[None, None])
        return found[m]
    moving, parked = actor_boxes(args.seq)
    for f in range(len(rows)):
        # road users keep the network depth: stereo assumes a still scene, and a car driving along at our speed
        # looks far away to it (in the car, the boxes come from the detector)
        users = None
        if not args.no_user_mask:
            r = rows[f]
            users = boxes_in_ego(moving.get(f, []) + parked, world_from_pose(
                *(float(r[k]) for k in ('x', 'y', 'z', 'pitch', 'yaw', 'roll'))), dev, args.far)
        for ci, (n, c) in enumerate(cams.items()):
            mono = torch.from_numpy(np.load(os.path.join(args.mono, n, '%06d.npy' % f)).astype(np.float32)).to(dev)
            fused = mono
            if f >= max(args.sources) and not args.no_sweep:
                path = lambda m, k: os.path.join(args.seq, m, '%06d.jpg' % k)  # noqa: E731
                vb = (body[ci] < 0.5).float()[None, None]
                vref = F.avg_pool2d(vb, args.scale) > 0.99
                srcs = [gray(path(n, f - k), dev) for k in args.sources]
                rels = [rel(f, f - k) for k in args.sources]
                valid, scams = [vb] * len(args.sources), [c] * len(args.sources)
                views = [(c, rel(f, f - max(args.sources)), 1.0)]
                for m in partners.get(n, []):
                    # another camera at the same instant, its image pooled to the sharpness of this sweep
                    pc, pvb = partner(m)
                    k = max(1, int(pc.fx / (c.fx / args.scale)))
                    srcs.append(F.avg_pool2d(gray(path(m, f), dev), k))
                    rels.append(eye)
                    valid.append(F.avg_pool2d(pvb, k))
                    scams.append(pc)
                    views.append((pc, eye, float(k)))
                cost, var, count = sweep(c, rays[n], F.avg_pool2d(gray(path(n, f), dev), args.scale), srcs, rels,
                                         vref, valid, dists, args.win, src_cams=scams)
                prior = F.avg_pool2d(mono[None, None], args.scale)[0, 0]
                cost, room = guide(cost, dists, prior, args.guide)
                dist, _, margin = best(cost, dists)
                ok = vref[0, 0] & room & (count.amax(0) > 0) & (var > 1e-4) & (margin > args.margin)
                ok &= (dist > prior / args.guide * 1.1) & (dist < prior * args.guide / 1.1)
                ok &= checks(c, rays[n], dist, dists, views, up, float(c.t[2]) - road_z, args.min_shift)
                stack = [torch.where(ok, dist, torch.full_like(dist, float('nan')))]
                stack += [warp_ego(d, m, rays[n], c, rel(j, f)) for j, d, m in hist[n]]
                hist[n] = (hist[n] + [(f, dist, ok)])[-(args.accumulate - 1):] if args.accumulate > 1 else []
                acc = torch.nanmedian(torch.stack(stack), 0).values
                agree = torch.isfinite(acc) & ((acc / prior).log().abs() < np.log(args.gate))
                if users is not None:
                    hit = torch.isfinite(ray_boxes_t(c.t, rays[n].reshape(-1, 3), users)).reshape(agree.shape)
                    agree &= F.max_pool2d(hit[None, None].float(), 5, 1, 2)[0, 0] < 0.5  # a margin around each box
                up2 = lambda x: F.interpolate(x[None, None].float(), size=mono.shape, mode='nearest')[0, 0]  # noqa: E731
                fused = torch.where(up2(agree) > 0.5, up2(torch.where(agree, acc, prior)), mono)
            if full is not None:
                if prev[n] is not None:
                    r = prev_ratio(fused, prev[n][1], full[n], c, rel(f, prev[n][0]))
                    keep = torch.isfinite(r) & (r.log().abs() < np.log(1 + args.smooth_tol))
                    fused = torch.where(keep, fused * r ** (1 - args.smooth), fused)
                prev[n] = (f, fused)
            os.makedirs(os.path.join(args.out, n), exist_ok=True)
            np.save(os.path.join(args.out, n, '%06d.npy' % f), fused.cpu().numpy().astype(np.float16))
        if f % 10 == 0:
            print('frame %d/%d' % (f, len(rows)), flush=True)
    print('output: %s' % os.path.abspath(args.out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--cams', nargs='+', default=FISHEYES)
    ap.add_argument('--sources', type=int, nargs='+', default=[1, 2, 3], help='earlier frames to compare with')
    ap.add_argument('--planes', type=int, default=96)
    ap.add_argument('--near', type=float, default=1.0)
    ap.add_argument('--far', type=float, default=100.0)
    ap.add_argument('--scale', type=int, default=2, help='sweep at 1/scale resolution')
    ap.add_argument('--win', type=int, default=11, help='zncc window (11 beat 7 on kitti-360)')
    ap.add_argument('--mono', default=None, help='mono_depth.py output (<dir>/<camera>/<frame>.npy) to compare on '
                                                 'the same pixels')
    ap.add_argument('--max-eval', type=float, default=40.0)
    ap.add_argument('--min-shift', type=float, default=2.0,
                    help='pixels the point must move between neighbouring distance planes')
    ap.add_argument('--no-checks', action='store_true', help='keep winners under the road or without parallax')
    ap.add_argument('--out', default=None, help='write network depth fused with stereo here (needs --mono) instead '
                                                'of scoring')
    ap.add_argument('--guide', type=float, default=2.0, help='--out: search within this factor of the network')
    ap.add_argument('--accumulate', type=int, default=4, help='--out: frames of stereo carried into the current one')
    ap.add_argument('--gate', type=float, default=2.0, help='--out: stereo replaces the network within this factor')
    ap.add_argument('--margin', type=float, default=0.05, help='--out: confidence threshold')
    ap.add_argument('--cross', action='store_true',
                    help='--out: also match each camera against its partners of the 9-camera rig at the same instant '
                         '(PARTNERS), not only against its own earlier frames')
    ap.add_argument('--no-sweep', action='store_true',
                    help='--out: no stereo, only the temporal smoothing of the network depth (for cameras looking '
                         'along the driving direction, which see almost no parallax)')
    ap.add_argument('--smooth', type=float, default=1.0,
                    help='--out: weight of the current frame against the previous output (1 = no smoothing)')
    ap.add_argument('--smooth-tol', type=float, default=0.15,
                    help='--out: blend only where the previous output agrees within this fraction')
    ap.add_argument('--body-seq', default=None, help='--ceiling sequence to cut the ego body masks from (same rig)')
    ap.add_argument('--no-user-mask', action='store_true',
                    help='--out: let stereo replace the network on road users too (actors.csv boxes)')
    args = ap.parse_args()
    dev = torch.device('cuda')
    calib = json.load(open(os.path.join(args.seq, 'calib.json')))
    rows = list(csv.DictReader(open(os.path.join(args.seq, 'poses.csv'))))
    poses = [world_from_pose(*(float(r[k]) for k in ('x', 'y', 'z', 'pitch', 'yaw', 'roll'))).numpy() for r in rows]
    road_z = -float(np.median([float(r['z']) - float(r['ground_z']) for r in rows]))  # road height, ego frame
    up = torch.tensor([0.0, 0.0, 1.0], device=dev)
    # one camera at a time: fisheyes and pinholes differ in size
    body = [body_masks(args.body_seq or args.seq, 0, calib, [n], dev)[0] for n in args.cams]
    dists = 1 / torch.linspace(1 / args.near, 1 / args.far, args.planes, device=dev)
    rel = lambda i, j: torch.from_numpy(np.linalg.inv(poses[j]) @ poses[i]).float().to(dev)  # noqa: E731
    cams = {n: Camera(calib['cameras'][n], dev) for n in args.cams}
    rays = {}
    for n, c in cams.items():
        r = c.pixel_rays().reshape(c.h, c.w, 3).permute(2, 0, 1)[None]
        r = F.avg_pool2d(r, args.scale)[0].permute(1, 2, 0)
        rays[n] = r / r.norm(dim=-1, keepdim=True)
    if args.out:
        return write_fused(args, rows, cams, rays, body, rel, dists, up, road_z, dev)
    thresholds, regions = (0.0, 0.05, 0.1, 0.2), ('all', 'objects')
    err = {(t, g): [] for t in thresholds for g in regions}
    mono_err = {(t, g): [] for t in thresholds for g in regions}
    cover = {(t, g): [] for t in thresholds for g in regions}
    for f in range(max(args.sources), len(rows)):
        for ci, (n, c) in enumerate(cams.items()):
            path = lambda k: os.path.join(args.seq, n, '%06d.jpg' % k)  # noqa: E731
            ref = F.avg_pool2d(gray(path(f), dev), args.scale)
            srcs = [gray(path(f - k), dev) for k in args.sources]
            vb = (body[ci] < 0.5).float()[None, None]
            cost, var, count = sweep(c, rays[n], ref, srcs, [rel(f, f - k) for k in args.sources],
                                     F.avg_pool2d(vb, args.scale) > 0.99, [vb] * len(args.sources), dists, args.win)
            dist, c0, margin = best(cost, dists)
            sane = checks(c, rays[n], dist, dists, [(c, rel(f, f - max(args.sources)), 1.0)], up,
                          float(c.t[2]) - road_z, args.min_shift)
            gt = F.avg_pool2d(gt_depth(args.seq, n, f, c, dev)[None, None], args.scale)[0, 0]
            base = (F.avg_pool2d(vb, args.scale)[0, 0] > 0.99) & (gt < args.max_eval) & (count.amax(0) > 0)
            mono = None
            if args.mono:
                mono = torch.from_numpy(np.load(os.path.join(args.mono, n, '%06d.npy' % f)).astype(np.float32)).to(dev)
                mono = F.avg_pool2d(mono[None, None], args.scale)[0, 0]
            # what stands out of the road (> 0.5 m), where the depth matters most
            obj = c.t[2] + rays[n][..., 2] * gt > road_z + 0.5
            for t in thresholds:
                m = base & (margin > t) & (var > 1e-4) & (sane | args.no_checks)
                for g, mg, bg in (('all', m, base), ('objects', m & obj, base & obj)):
                    cover[(t, g)].append(float(mg.sum() / bg.sum().clamp_min(1)))
                    if mg.sum() > 100:
                        err[(t, g)].append(errors(dist, gt, mg))
                        if mono is not None:
                            mono_err[(t, g)].append(errors(mono, gt, mg))
        if f % 10 == 0:
            print('frame %d/%d' % (f, len(rows)), flush=True)
    print('margin > t: share of pixels kept | motion stereo absrel / delta1 | mono on the same pixels')
    for g in regions:
        for t in thresholds:
            line = '  %-7s t=%.2f: %5.1f%% | %.3f / %.3f' % (g, t, 100 * np.mean(cover[(t, g)]),
                                                         *np.mean(err[(t, g)], 0))
            if mono_err[(t, g)]:
                line += ' | %.3f / %.3f' % tuple(np.mean(mono_err[(t, g)], 0))
            print(line)


if __name__ == '__main__':
    main()
