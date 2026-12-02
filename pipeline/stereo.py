"""Depth from the front stereo pair with classic semi-global matching (OpenCV SGBM), the M2 baseline.

The pair is rectified by construction in the simulator (same orientation, horizontal baseline), so depth is
f * B / disparity. On the car the same code runs after cv2.stereoRectify with the measured calibration.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np


def carla_depth_m(bgr):
    # carla depth camera png (as read by opencv) -> planar depth in meters
    b, g, r = [bgr[..., i].astype(np.float64) for i in range(3)]
    return ((r + g * 256 + b * 65536) / (256 ** 3 - 1) * 1000).astype(np.float32)


class StereoDepth:
    def __init__(self, calib, num_disp=128, block=5, scale=1.0):
        left, right = calib['cameras']['stereo_l'], calib['cameras']['stereo_r']
        self.scale = scale
        self.f = left['fx'] * scale
        self.baseline = float(np.linalg.norm(np.array(left['location']) - np.array(right['location'])))
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                                          P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
                                          uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                          mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def __call__(self, left_bgr, right_bgr):
        """Planar depth in meters at the left image resolution, 0 where matching failed."""
        h, w = left_bgr.shape[:2]
        gl, gr = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (left_bgr, right_bgr)]
        if self.scale != 1.0:
            gl, gr = [cv2.resize(x, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA) for x in (gl, gr)]
        disp = self.sgbm.compute(gl, gr).astype(np.float32) / 16.0
        depth = np.where(disp > 0.5, self.f * self.baseline / np.maximum(disp, 0.5), 0).astype(np.float32)
        return cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST) if self.scale != 1.0 else depth


def load_pair(seq, frame):
    return [cv2.imread(os.path.join(seq, n, '%06d.jpg' % frame)) for n in ('stereo_l', 'stereo_r')]


def score(depth, gt, bins=((0, 10), (10, 20), (20, 40), (40, 80))):
    # density and accuracy against ground-truth planar depth, per range bin
    rows = []
    for lo, hi in bins:
        m = (gt >= lo) & (gt < hi)
        v = m & (depth > 0)
        rel = np.abs(depth[v] - gt[v]) / gt[v]
        rows.append((lo, hi, m.sum(), v.sum() / max(m.sum(), 1), np.mean(rel) if v.any() else np.nan,
                     np.mean(rel < 0.05) if v.any() else np.nan))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--frames', type=int, nargs='*', default=[0])
    ap.add_argument('--scale', type=float, default=1.0, help='match at this image scale (0.5 = half resolution)')
    args = ap.parse_args()
    calib = json.load(open(os.path.join(args.seq, 'calib.json')))
    sd = StereoDepth(calib, num_disp=int(128 * args.scale) // 16 * 16 or 16, scale=args.scale)
    print('stereo: f %.1f px (at match scale), baseline %.3f m' % (sd.f, sd.baseline))
    acc, times = {}, []
    for f in args.frames:
        left, right = load_pair(args.seq, f)
        t = time.perf_counter()
        depth = sd(left, right)
        times.append(time.perf_counter() - t)
        gt = carla_depth_m(cv2.imread(os.path.join(args.seq, 'stereo_depth', '%06d.png' % f)))
        for lo, hi, n, dens, rel, a5 in score(depth, gt):
            acc.setdefault((lo, hi), []).append((n, dens, rel, a5))
    print('sgbm %.0f ms per pair (cpu, median)' % (1000 * np.median(times)))
    for (lo, hi), v in acc.items():
        v = np.array(v, dtype=float)
        print('%2d-%2d m: %5.1f%% of pixels, valid %5.1f%%, abs rel error %.3f, within 5%% %.1f%%'
              % (lo, hi, 100 * v[:, 0].mean() / gt.size, 100 * np.nanmean(v[:, 1]), np.nanmean(v[:, 2]),
                 100 * np.nanmean(v[:, 3])))


if __name__ == '__main__':
    main()
