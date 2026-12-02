"""Ray march of depthview.py as one Triton kernel: each ray walks its own samples near to far with the state of
every fisheye in registers, refines a front-to-behind crossing by bisection on the spot, runs the free-space check
and stops at the first surface that passes. Same result as the chunked torch version, without its memory traffic.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

NP = 22  # floats per camera: M (3x3 row-major, ego -> opencv camera), T, k1..k4, fx fy cx cy, theta_max, pinhole


@triton.jit
def _field(px, py, pz, P, cam, img, W, H, ROWS, PLANE):
    # signed distance of points behind (+) or in front of (-) the surface camera `cam` sees, validity, distance;
    # points and camera index broadcast against each other
    b = P + cam * 22
    tx, ty, tz = tl.load(b + 9), tl.load(b + 10), tl.load(b + 11)
    dx, dy, dz = px - tx, py - ty, pz - tz
    x = dx * tl.load(b + 0) + dy * tl.load(b + 3) + dz * tl.load(b + 6)
    y = dx * tl.load(b + 1) + dy * tl.load(b + 4) + dz * tl.load(b + 7)
    z = dx * tl.load(b + 2) + dy * tl.load(b + 5) + dz * tl.load(b + 8)
    r = tl.sqrt(x * x + y * y)
    theta = libdevice.atan2(r, z)
    th2 = theta * theta
    thd = theta * (1 + th2 * (tl.load(b + 12) + th2 * (tl.load(b + 13) + th2 * (tl.load(b + 14) + th2 * tl.load(b + 15)))))
    pin = tl.load(b + 21) > 0.5
    s = tl.where(pin, 1.0 / tl.maximum(z, 1e-6), thd / tl.maximum(r, 1e-9))
    u = tl.load(b + 16) * x * s + tl.load(b + 18)
    v = tl.load(b + 17) * y * s + tl.load(b + 19)
    ok = tl.where(pin, z > 1e-6, theta < tl.load(b + 20)) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    # bilinear in the stacked image, zero outside (grid_sample, align_corners=False); far-off coords are clamped
    # first so they fit in int32, their taps are outside either way
    xs = tl.minimum(tl.maximum(u - 0.5, -2.0), W + 1.0)
    ys = tl.minimum(tl.maximum(v + cam * (H + 1) - 0.5, -2.0), ROWS + 1.0)
    x0f, y0f = tl.floor(xs), tl.floor(ys)
    wx, wy = xs - x0f, ys - y0f
    x0, y0 = x0f.to(tl.int32), y0f.to(tl.int32)
    x1, y1 = x0 + 1, y0 + 1
    mx0, mx1 = (x0 >= 0) & (x0 < W), (x1 >= 0) & (x1 < W)
    my0, my1 = (y0 >= 0) & (y0 < ROWS), (y1 >= 0) & (y1 < ROWS)
    o00, o01, o10, o11 = y0 * W + x0, y0 * W + x1, y1 * W + x0, y1 * W + x1
    w00, w01, w10, w11 = (1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy
    disp = (w00 * tl.load(img + o00, mask=my0 & mx0, other=0.0) + w01 * tl.load(img + o01, mask=my0 & mx1, other=0.0)
            + w10 * tl.load(img + o10, mask=my1 & mx0, other=0.0) + w11 * tl.load(img + o11, mask=my1 & mx1, other=0.0))
    inv = (w00 * tl.load(img + PLANE + o00, mask=my0 & mx0, other=0.0)
           + w01 * tl.load(img + PLANE + o01, mask=my0 & mx1, other=0.0)
           + w10 * tl.load(img + PLANE + o10, mask=my1 & mx0, other=0.0)
           + w11 * tl.load(img + PLANE + o11, mask=my1 & mx1, other=0.0))
    dist = tl.sqrt(x * x + y * y + z * z)
    return dist - 1.0 / tl.maximum(disp, 1e-3), ok & (inv < 0.01), dist


@triton.jit
def _march(rays, out_t, out_free, out_unk, ts, P, img, n_rays, n_steps, ox, oy, oz, W, H, ROWS, PLANE,
           hidden, unknown, carve, ex0, ex1, ey0, ey1, C: tl.constexpr, NOW: tl.constexpr, B: tl.constexpr,
           BISECT: tl.constexpr):
    rid = tl.program_id(0) * B + tl.arange(0, B)
    live = rid < n_rays
    dx1 = tl.load(rays + rid * 3, mask=live, other=0.0)
    dy1 = tl.load(rays + rid * 3 + 1, mask=live, other=0.0)
    dz1 = tl.load(rays + rid * 3 + 2, mask=live, other=0.0)
    dx, dy, dz = dx1[:, None], dy1[:, None], dz1[:, None]
    cam = tl.arange(0, C)[None, :]
    t_hit = tl.full([B], float('inf'), tl.float32)
    unk = tl.zeros([B], tl.float32)
    free = tl.zeros([B], tl.int1)
    fp = tl.full([B, C], float('inf'), tl.float32)  # no crossing into the first sample
    okp = tl.zeros([B, C], tl.int1)
    t_prev = tl.load(ts)
    n_active = tl.sum(live.to(tl.int32))
    for i in range(0, n_steps):
        if n_active > 0:
            t = tl.load(ts + i)
            f, ok, _ = _field(ox + dx * t, oy + dy * t, oz + dz * t, P, cam, img, W, H, ROWS, PLANE)
            # vouched: some camera sees the point in front of its surface or on it
            free = tl.max((ok & (f < 0.05 + 0.02 * t)).to(tl.int32), axis=1) > 0
            # only low space counts as hidden, and not the column over the ego car: the cameras on its body cannot
            # see above it, but nothing is there
            px1, py1 = ox + dx1 * t, oy + dy1 * t
            ego = (px1 > ex0) & (px1 < ex1) & (py1 > ey0) & (py1 < ey1)
            unk += tl.where((~free) & (~ego) & (oz + dz1 * t < hidden), t - t_prev, 0.0)
            cross = ok & okp & (fp < 0) & (f >= 0) & (live & (t_hit == float('inf')))[:, None]
            if tl.sum(cross.to(tl.int32)) > 0:
                lo = tl.zeros([B, C], tl.float32) + t_prev
                hi = tl.zeros([B, C], tl.float32) + t
                flo = fp
                for _k in tl.static_range(BISECT):
                    mid = 0.5 * (lo + hi)
                    fm, okm, _d = _field(ox + dx * mid, oy + dy * mid, oz + dz * mid, P, cam, img, W, H, ROWS, PLANE)
                    front = okm & (fm < 0)
                    lo = tl.where(front, mid, lo)
                    hi = tl.where(front, hi, mid)
                    flo = tl.where(front, fm, flo)
                # a real surface: right in front of it the ray is at (almost) no distance from it
                good = cross & (tl.abs(flo) < 0.05 + 0.02 * lo) & (unk[:, None] <= unknown)
                if carve > 0:
                    # free-space check: no other camera may see straight through the surface. Cameras of past
                    # keyframes (NOW and up) do not overrule the current ones: what they saw through may have
                    # moved in since
                    hx, hy, hz = ox + dx * hi, oy + dy * hi, oz + dz * hi
                    # a run-time loop: unrolled over the cameras, 16 of them already take minutes to compile
                    for c2 in range(0, C):
                        f2, ok2, d2 = _field(hx, hy, hz, P, c2, img, W, H, ROWS, PLANE)
                        good = good & ((cam == c2) | (~ok2) | (f2 > -(0.3 + carve * d2)) | ((cam < NOW) & (c2 >= NOW)))
                t_hit = tl.minimum(t_hit, tl.min(tl.where(good, hi, float('inf')), axis=1))
                n_active = tl.sum((live & (t_hit == float('inf'))).to(tl.int32))
            fp, okp, t_prev = f, ok, t
    tl.store(out_t + rid, t_hit, mask=live)
    tl.store(out_free + rid, free.to(tl.int8), mask=live)
    tl.store(out_unk + rid, unk, mask=live)


def march(field, origin, rays, ts, hidden, unknown, carve, ego=(1.0, -1.0, 1.0, -1.0), bisect=12, block=None):
    """first surface along each ray (inf: none), whether the last sample is vouched free, hidden meters crossed;
    ego: x0, x1, y0, y1 of the ego car's footprint (ego frame), whose column never counts as hidden"""
    assert field.n & (field.n - 1) == 0, 'camera count must be a power of two'
    # rays per program: rays x cameras stays at 512 values, more of them take very long to compile
    block = block or max(512 // field.n, 4)
    P = torch.cat([field.M.reshape(-1, 9), field.T, field.k, field.f, field.theta_max[:, None], field.pin[:, None]],
                  1).float().contiguous()
    img = field.img[0].contiguous()  # (2, rows, w)
    n = len(rays)
    t = torch.empty(n, device=rays.device)
    free = torch.empty(n, dtype=torch.int8, device=rays.device)
    unk = torch.empty(n, device=rays.device)
    o = [float(x) for x in origin]
    _march[(triton.cdiv(n, block),)](
        rays.float().contiguous(), t, free, unk, ts.float().contiguous(), P, img, n, len(ts), *o,
        field.w, field.h, img.shape[1], img.shape[1] * img.shape[2], float(hidden), float(unknown), float(carve),
        *[float(x) for x in ego], C=field.n, NOW=field.n0, B=block, BISECT=bisect)
    return t, free.bool(), unk
