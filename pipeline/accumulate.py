"""Temporal accumulation of the generative model's outputs along the motion of the scene (the last step of the chase
view, after cloud/harmonizer_infer.py; no learning).

The model draws part of its fine detail tied to the screen (its 16 px token grid), so while the car drives the scenery
wobbles around where it should be, and what a camera does not show (the roof of a car beside ours) is drawn anew each
frame (docs/progress/m4.md, 01/12/2026). Every pixel of the chase view has a depth in the g-buffer, so where the
surface it shows was in the view before is known (pipeline/reproject.py): the accumulated image of the frame before
is carried there, kept within what the pixels around show now (what changed is not dragged along), and blended with
the new output. What moves with the scene adds up; what is tied to the screen or drawn differently each time
averages out. Where the frame before did not show the same surface (hidden then, out of view, another kind of
thing, another distance) and around our own car, the new output stands alone.
  python pipeline/accumulate.py --data data9/val --seq ds_015 ds_031 --outputs data9/val/runs/hz_c_twopass/val_out \
      --gbuffer data9/val/exp/shape/{seq}/gbuffer --out data9/val/runs/hz_c_twopass_acc/val_out
--outputs: <sequence>_<frame>.png (cloud/harmonizer_infer.py); --gbuffer: the g-buffer folder of a sequence with
render/, depth/ and flags/ (pipeline/depthview.py --gbuffer); --data: dataset root with seq/<sequence>/ (calib,
poses, boxes). Writes the same names to --out.
"""
import argparse
import os

import cv2
import numpy as np

from reproject import EGO, OBJECT, Reprojector, load_gbuffer


def accumulate(rp, frames, read, gbuffer, write, alpha=0.25, tol=0.1, clamp=3, rim=5, user_alpha=None,
               user_clamp=None):
    """frames: ascending frame numbers; read(f) -> the model's output (h,w,3) uint8; gbuffer(f) -> (depth, flags);
    write(f, image). A frame after a gap starts anew. user_alpha, user_clamp: the weight and the neighbourhood on road
    users (flags of the object layer), where a model that drops a detail for a frame should not take it from the
    accumulated image. Returns the share of pixels that took history, per frame."""
    kernel = np.ones((2 * clamp + 1, 2 * clamp + 1), np.uint8)
    big = np.ones((2 * user_clamp + 1, 2 * user_clamp + 1), np.uint8) if user_clamp else None
    ring = np.ones((2 * rim + 1, 2 * rim + 1), np.uint8)
    acc, prev, used = None, None, []
    for f in frames:
        out = read(f)
        depth, flags = gbuffer(f)
        if prev is None or prev[0] != f - 1:
            acc, share = out, 0.0
        else:
            f0, depth0, flags0 = prev
            image, ok = rp.warp(f, depth, flags, [(f0, acc, depth0, flags0)], tol=tol)[0]
            ego = (flags & EGO) > 0
            # the model draws our car's outline a few pixels off the g-buffer's, and the road that comes out from
            # under it would take the car's colour along
            ok &= ~((cv2.dilate(ego.astype(np.uint8), ring) > 0) & ~ego)
            o = out.astype(np.float32)
            lo, hi, w = cv2.erode(o, kernel), cv2.dilate(o, kernel), np.full(o.shape[:2], alpha, np.float32)
            if user_clamp or user_alpha:
                user = (flags & OBJECT) > 0
                if user_clamp:
                    lo, hi = np.where(user[..., None], cv2.erode(o, big), lo), np.where(user[..., None], cv2.dilate(o, big), hi)
                if user_alpha:
                    w = np.where(user, user_alpha, w)
            history = np.clip(image, lo, hi)
            acc = np.where(ok[..., None], w[..., None] * o + (1 - w[..., None]) * history, o)
            share = float(ok.mean())
        write(f, np.clip(np.rint(acc), 0, 255).astype(np.uint8))
        acc = acc.astype(np.float32)
        prev = (f, depth, flags)
        used.append(share)
    return used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data9/val')
    ap.add_argument('--seq', nargs='+', required=True)
    ap.add_argument('--outputs', required=True)
    ap.add_argument('--gbuffer', required=True, help='pattern with {seq}')
    ap.add_argument('--out', required=True)
    ap.add_argument('--view', default='drone_gt')
    ap.add_argument('--pose', choices=['gt', 'odom'], default='odom')
    ap.add_argument('--alpha', type=float, default=0.25, help='weight of the new output')
    ap.add_argument('--tol', type=float, default=0.1, help='relative depth difference that still is the same surface')
    ap.add_argument('--clamp', type=int, default=3, help='radius (px) of the neighbourhood the history is kept within')
    ap.add_argument('--rim', type=int, default=5, help='pixels around our car that take no history')
    ap.add_argument('--user-alpha', type=float, default=None, help='weight of the new output on road users')
    ap.add_argument('--user-clamp', type=int, default=None, help='clamp radius on road users')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for s in a.seq:
        gb = a.gbuffer.format(seq=s)
        frames = sorted(int(n[len(s) + 1:-4]) for n in os.listdir(a.outputs) if n.startswith(s + '_'))
        used = accumulate(
            Reprojector(os.path.join(a.data, 'seq', s), a.view, a.pose), frames,
            lambda f: cv2.imread(os.path.join(a.outputs, '%s_%06d.png' % (s, f))),
            lambda f: load_gbuffer(os.path.join(gb, 'render', '%06d.jpg' % f)),
            lambda f, im: cv2.imwrite(os.path.join(a.out, '%s_%06d.png' % (s, f)), im, [cv2.IMWRITE_PNG_COMPRESSION, 1]),
            a.alpha, a.tol, a.clamp, a.rim, a.user_alpha, a.user_clamp)
        print('%s: %d frames, history used on %.1f%% of the pixels' % (s, len(frames), 100 * np.mean(used)))


if __name__ == '__main__':
    main()
