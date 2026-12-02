"""Ego pose from simulated in-car sensors instead of the simulator's ground truth.

Wheel speed (OBD-II), a phone gyro and phone GNSS are derived from the ground-truth poses and corrupted with
constant errors and noise; a 2D EKF (x, y, yaw, gyro bias) fuses them. Whenever the wheels report 0 the car
stands still, so the gyro reading is its bias (zero-velocity update); that estimate is removed from later
readings. z, pitch and roll are kept from the ground truth (on the car they come from the IMU gravity vector and
the road model).
Motion is integrated at the rear axle, the point that moves along the heading (kinematic bicycle model); the
actor origin, where GNSS is assumed to be, slides sideways in turns.
Default noise levels are assumptions for phone-grade sensors, not measurements.
"""
import argparse
import csv
import os
from math import cos, degrees, pi, radians, sin

import numpy as np

# rear axle behind the carla model3 actor origin, fitted on recorded turns (lateral slip 4 cm -> 2 mm per frame)
REAR_AXLE = 1.26


def wrap(a):
    return (a + pi) % (2 * pi) - pi


def heading(yaw):
    return np.array([cos(yaw), sin(yaw)])


def simulate_sensors(poses, seed=0, speed_scale=0.01, speed_sigma=0.05, gyro_bias_deg=0.5, gyro_sigma_deg=0.3,
                     gnss_sigma=2.0, gnss_every=10):
    """Per frame: dt, rear wheel speed, yaw rate (both over the interval ending at the frame), GNSS xy or None.
    Wheel speed is exactly 0 at standstill, as wheel ticks are."""
    rng = np.random.default_rng(seed)
    xy = np.array([[float(p['x']), float(p['y'])] for p in poses])
    yaw = np.radians([float(p['yaw']) for p in poses])
    rear = xy - REAR_AXLE * np.stack([np.cos(yaw), np.sin(yaw)], 1)
    out = []
    for i, p in enumerate(poses):
        m = {'dt': 0.0, 'v': 0.0, 'w': 0.0, 'gnss': None}
        if i:
            m['dt'] = float(p['sim_time']) - float(poses[i - 1]['sim_time'])
            v = np.linalg.norm(rear[i] - rear[i - 1]) / m['dt']
            m['v'] = v * (1 + speed_scale) + rng.normal(0, speed_sigma) if v > 0.01 else 0.0
            m['w'] = wrap(yaw[i] - yaw[i - 1]) / m['dt'] + radians(gyro_bias_deg) + rng.normal(0, radians(gyro_sigma_deg))
        if i % gnss_every == 0:
            m['gnss'] = xy[i] + rng.normal(0, gnss_sigma, 2)
        out.append(m)
    return out


class Ekf2D:
    """State [x, y, yaw, gyro bias] of the rear axle; motion driven by wheel speed and gyro."""

    def __init__(self, x, y, yaw, sigma_xy, sigma_yaw, sigma_bias=radians(1.0)):
        self.s = np.array([x, y, yaw, 0.0])
        self.P = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_yaw ** 2, sigma_bias ** 2])

    def predict(self, v, w, dt, sigma_v=0.1, sigma_w=radians(0.5), sigma_bias_walk=radians(0.01)):
        x, y, yaw, b = self.s
        yaw_mid = yaw + 0.5 * (w - b) * dt
        self.s = np.array([x + v * cos(yaw_mid) * dt, y + v * sin(yaw_mid) * dt, wrap(yaw + (w - b) * dt), b])
        F = np.eye(4)
        F[0, 2], F[1, 2] = -v * sin(yaw_mid) * dt, v * cos(yaw_mid) * dt
        F[2, 3] = -dt
        G = np.array([[cos(yaw_mid) * dt, 0], [sin(yaw_mid) * dt, 0], [0, dt], [0, 0]])
        Q = G @ np.diag([sigma_v ** 2, sigma_w ** 2]) @ G.T
        Q[3, 3] = (sigma_bias_walk ** 2) * dt
        self.P = F @ self.P @ F.T + Q

    def update_gnss(self, z, sigma):
        # gnss sits at the actor origin, REAR_AXLE ahead of the state point
        yaw = self.s[2]
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        H[:, 2] = REAR_AXLE * np.array([-sin(yaw), cos(yaw)])
        S = H @ self.P @ H.T + np.eye(2) * sigma ** 2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ (np.asarray(z) - (self.s[:2] + REAR_AXLE * heading(yaw)))
        self.s[2] = wrap(self.s[2])
        self.P = (np.eye(4) - K @ H) @ self.P


def estimate_poses(poses, seed=0, gnss_sigma=2.0, **noise):
    """Two copies of poses with x, y, yaw replaced by estimates (as in ROS REP-105):

    - odom: wheel speed + gyro (minus the standstill bias) integrated, continuous, drifts slowly; used for the
      road history, which needs smooth relative motion. (the EKF bias is not used here: on short drives it
      mostly absorbs the initial heading error.)
    - map: the EKF with GNSS, globally right but jumps at every fix; for navigation.
    Both start from a GNSS fix and a rough heading.
    """
    meas = simulate_sensors(poses, seed, gnss_sigma=gnss_sigma, **noise)
    rng = np.random.default_rng(seed + 1)
    yaw0 = radians(float(poses[0]['yaw'])) + rng.normal(0, radians(2.0))
    rear0 = meas[0]['gnss'] - REAR_AXLE * heading(yaw0)
    ekf = Ekf2D(*rear0, yaw0, gnss_sigma, radians(2.0))
    odom = np.array([*rear0, yaw0])
    bias, n_still = 0.0, 0
    out_odom, out_map = [], []
    for p, m in zip(poses, meas):
        if m['dt'] > 0:
            if m['v'] == 0.0:
                n_still += 1
                bias += (m['w'] - bias) / n_still  # running mean of the gyro while standing
            w = m['w'] - bias
            yaw_mid = odom[2] + 0.5 * w * m['dt']
            odom = odom + [m['v'] * cos(yaw_mid) * m['dt'], m['v'] * sin(yaw_mid) * m['dt'], w * m['dt']]
            ekf.predict(m['v'], w, m['dt'])
            if m['gnss'] is not None:
                ekf.update_gnss(m['gnss'], gnss_sigma)
        for out, s in ((out_odom, odom), (out_map, ekf.s)):
            q = dict(p)
            q['x'], q['y'] = s[:2] + REAR_AXLE * heading(s[2])
            q['yaw'] = degrees(wrap(s[2]))
            out.append(q)
    return out_odom, out_map


def relative_errors(gt, est, window):
    # error of the motion over `window` frames, expressed in the frame of its start (what the road history sees)
    def rel(a, b):
        dx, dy = float(b['x']) - float(a['x']), float(b['y']) - float(a['y'])
        yaw = radians(float(a['yaw']))
        return (cos(yaw) * dx + sin(yaw) * dy, -sin(yaw) * dx + cos(yaw) * dy,
                wrap(radians(float(b['yaw']) - float(a['yaw']))))
    t, r = [], []
    for i in range(len(gt) - window):
        g, e = rel(gt[i], gt[i + window]), rel(est[i], est[i + window])
        t.append(np.hypot(g[0] - e[0], g[1] - e[1]))
        r.append(abs(degrees(wrap(g[2] - e[2]))))
    return np.array(t), np.array(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gnss-sigma', type=float, default=2.0)
    ap.add_argument('--window', type=float, default=1.0, help='seconds for the relative error')
    args = ap.parse_args()
    gt = list(csv.DictReader(open(os.path.join(args.seq, 'poses.csv'))))
    dt = (float(gt[-1]['sim_time']) - float(gt[0]['sim_time'])) / (len(gt) - 1)
    w = min(max(1, int(round(args.window / dt))), len(gt) - 1)
    dist = sum(np.hypot(float(b['x']) - float(a['x']), float(b['y']) - float(a['y'])) for a, b in zip(gt, gt[1:]))
    print('%s: %d frames, %.1f s, %.1f m driven' % (args.seq, len(gt), dt * (len(gt) - 1), dist))
    for name, est in zip(('odom', 'map'), estimate_poses(gt, args.seed, args.gnss_sigma)):
        t, r = relative_errors(gt, est, w)
        ab = [np.hypot(float(a['x']) - float(b['x']), float(a['y']) - float(b['y'])) for a, b in zip(gt, est)]
        print('%-4s relative error over %.1f s: translation mean %.3f m (max %.3f), yaw mean %.2f deg (max %.2f) | '
              'absolute position error mean %.2f m' % (name, w * dt, t.mean(), t.max(), r.mean(), r.max(), np.mean(ab)))


if __name__ == '__main__':
    main()
