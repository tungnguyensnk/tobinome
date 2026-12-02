"""Check of the "no road user lost" rule in simulation: how many road users of the ground-truth chase view (from its
instance mask) an M2 g-buffer covers with 3D proxies. Pixels outside the proxies may be blurred by the refiner
(wall, hole, fallback regions), so an uncovered vehicle can vanish from the final image.

  python pipeline/proxy_coverage.py --seq data/seq/town10_c --gbuffer data/m2/town10_c/final_odom/gbuffer
"""
import argparse
import os

import cv2
import numpy as np

from surround import GB_FLAGS

# carla semantic tags: pedestrian, rider, car, truck, bus, motorcycle, bicycle
ROAD_USERS = (12, 13, 14, 15, 16, 18, 19)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--gbuffer', required=True)
    ap.add_argument('--view', default='drone_inst', help='instance mask of the ground-truth view')
    ap.add_argument('--covered', type=float, default=0.2, help='an object counts as uncovered below this share')
    args = ap.parse_args()
    protected = GB_FLAGS['proxy'] | GB_FLAGS['fallback']
    frames = sorted(int(n[:6]) for n in os.listdir(os.path.join(args.gbuffer, 'flags')))
    stats = {'50-300 px': [0, 0], '>=300 px': [0, 0]}  # object-frames, of which uncovered
    lost_px = 0
    for f in frames:
        inst = cv2.imread(os.path.join(args.seq, args.view, '%06d.png' % f)).astype(np.int32)
        flags = cv2.imread(os.path.join(args.gbuffer, 'flags', '%06d.png' % f), cv2.IMREAD_UNCHANGED).astype(np.int32)
        tag, iid = inst[..., 2], inst[..., 1] * 256 + inst[..., 0]  # r = semantic tag, g/b = instance id
        m = np.isin(tag, ROAD_USERS) & ((flags & GB_FLAGS['ego']) == 0)
        for i in np.unique(iid[m]):
            o = m & (iid == i)
            n = int(o.sum())
            if n < 50:  # a few pixels far away
                continue
            k = '>=300 px' if n >= 300 else '50-300 px'
            stats[k][0] += 1
            if ((flags[o] & protected) > 0).mean() < args.covered:
                stats[k][1] += 1
                lost_px += n
    for k, (n, bad) in stats.items():
        print('road users %s: %d object-frames, %d (%.1f%%) without proxy cover'
              % (k, n, bad, 100 * bad / max(n, 1)))
    print('road-user pixels without proxy cover: %.0f per frame' % (lost_px / max(len(frames), 1)))


if __name__ == '__main__':
    main()
