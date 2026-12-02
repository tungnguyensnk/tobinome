# Tobinome

A DIY, aftermarket "Reality View"-style 360° chase view for ordinary cars: a drone-like view of the car and everything
around it, built from cameras mounted flush on the body. The driver can orbit the view 360° around the car and raise
or lower it, and a navigation overlay is drawn on top. No self-driving.

Tobinome (鳶の目) is Japanese for "the eye of a black kite". This is a personal project, developed simulation-first in
[CARLA](https://carla.org) before any hardware is bought.

## Latest results

Model `hz_f` (2 December 2026) on sequences held out from training. Each video shows the 9 car cameras on top, the
generated chase view in the middle with per-frame scores, and the ground-truth view of a real camera in CARLA at the
bottom.

**ds_279**: Town10, crowded, hard rain (PSNR 23.9 dB)

https://github.com/user-attachments/assets/f7d4a136-3cfb-4935-9188-4b8d8a2b5c9a

**ds_007**: Town10, wet sunset (PSNR 23.9 dB)

https://github.com/user-attachments/assets/aabcf938-3374-4d22-9f50-86f147e501ba

**ds_111**: Town12, soft rain (PSNR 23.7 dB)

https://github.com/user-attachments/assets/59cc23bb-64f3-48b5-9143-8d5dec1f22d9

**ds_247**: Town10, crowded, cloudy sunset (PSNR 23.2 dB)

https://github.com/user-attachments/assets/cc437774-5348-45fe-aa3e-e6478d6d828b

| 4 crowded held-out sequences | PSNR (dB) ↑ | LPIPS ↓ | People and vehicles (dB) ↑ | Pedestrians (dB) ↑ |
|---|---|---|---|---|
| Rendered input (geometry only) | 16.41 | 0.574 | 16.01 | 15.99 |
| `hz_f` | 20.98 | 0.371 | 19.16 | 18.61 |

On 30 older held-out sequences (Town12, Town15) `hz_f` reaches 21.99 dB PSNR and LPIPS 0.312.

Known gaps: small, far road users are often still missing (67% of those covering 10–40 px), the whole chain takes
about 4 s per frame (not real time yet; most of it is the geometry, the generative model is 0.7 s on an RTX 4090),
and everything so far is simulated.

## How it works

1. **Cameras:** 9 cameras flush with the body, 4 fisheye (front, rear, both sides) and 5 pinhole (two behind the
   windshield, both B-pillars, rear). Nothing on the roof, no LiDAR.
2. **Depth:** per camera from one image (UniK3D, anchored on the road plane), refined by motion stereo and smoothed
   over time.
3. **Geometric render:** every pixel of the virtual camera is ray-marched against the depth maps of all cameras, which
   gives the chase view and a G-buffer (depth, which camera saw it, what is unseen). Parts hidden now are looked up
   in earlier frames.
4. **Road users:** people and vehicles get their own 3D layer (proxy shapes from 3D boxes, with a memory of how they
   looked earlier), so the generative model does not erase them.
5. **Generative refiner:** a fine-tune of NVIDIA's Harmonizer (0.6B-parameter DiT) turns the render into a clean
   image, in two passes with its own earlier outputs as history, then accumulated along the scene motion to keep it
   stable.
6. **In the car (later):** a small distilled model on a Jetson Orin Nano Super.

## Roadmap

| Milestone | Status |
|---|---|
| M0: sensor rig in CARLA 1.0, synchronized recording | Done |
| M1: classical 360° surround view from the fisheyes | Done |
| M2: geometry and a non-AI baseline (EKF odometry, stereo, 3D proxies) | Done |
| M3: first CNN refiner (+3.3 to 4.0 dB PSNR over M2) | Done |
| M4: everything that can be done in simulation (generative refiner, road-user layer, detector, final rig, navigation layer) | In progress |
| M5: sim-to-real on public datasets, port to Jetson | Planned |
| M6: real cameras on a car, Hanoi traffic | Planned |
| M7: turn-by-turn navigation | Planned |

## In this repository

The simulation and geometry parts. Training and inference of the generative model and the cloud tooling are not
public yet.

- `sim/`: the CARLA rig (`rig.py`), synchronized capture (`capture.py`), dataset builder with crowded scenes
  (`make_dataset.py`), a check of the fisheye model (`check_fisheye_model.py`) and the M0 smoke test (`m0_smoke.py`).
- `pipeline/`: classical surround view and G-buffers (`surround.py`), the chase view by ray marching depth maps
  (`depthview.py`, Triton kernel `march.py`), depth (`mono_depth.py`, `motion_stereo.py`, `stereo.py`,
  `kitti360_depth.py`), odometry EKF (`odometry.py`), reprojection and temporal accumulation (`reproject.py`,
  `accumulate.py`), sensor ceiling test (`ceiling.py`, `proxy_coverage.py`) and metrics (`metrics.py`).

Setup: Windows, Python 3.14, the packaged CARLA 1.0 release (`CARLA_ROOT`), PyTorch with CUDA 12.8+, then
`pip install -r requirements.txt`. Each script documents its arguments in its header.

## Acknowledgements

GPU compute provided by [Lium](https://lium.io).

Built on [CARLA](https://carla.org), [UniK3D](https://github.com/lpiccinelli-eth/UniK3D) (CC BY-NC 4.0) and NVIDIA's
Harmonizer; KITTI-360 is used for evaluation only.
