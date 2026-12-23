# Tobinome

A DIY, aftermarket "Reality View"-style 360° chase view for ordinary cars: a drone-like view of the car and everything
around it, built from cameras mounted flush on the body. The driver can orbit the view 360° around the car and raise
or lower it, and a navigation overlay is drawn on top. No self-driving.

Tobinome (鳶の目) is Japanese for "the eye of a black kite". This is a personal project, developed simulation-first in
[CARLA](https://carla.org) before any hardware is bought.

<a href="https://lium.io"><img src="assets/lium-logo-badge.svg" alt="Lium" height="42"></a>

**GPU compute provided by [Lium](https://lium.io).** The datasets, training runs and evaluations of this project run
on Lium GPUs, supported by two Lium grants.

## Latest results

The camera-only chain of 23 December 2026: everything is computed from the 9 cameras plus simulated wheel speed, gyro
and GNSS, with no lidar and no simulator depth. Vehicles and people are tracked in 3D and drawn from templates, then
the generative refiner `hz_f3bm` turns the render into the final image. Each video shows the 9 car cameras on top, the
generated chase view in the middle with per-frame scores, and the ground-truth view of a real camera in CARLA at the
bottom.

**ds_977**: morning, close view (1 − DISTS 91.9%, PSNR 26.0 dB)

https://github.com/user-attachments/assets/9e5fa047-2cf9-4ad5-a58f-de96ae42ec9a

**ds_905**: cloudy noon, seen from the side, kept aside as a check (90.5%, 24.8 dB)

https://github.com/user-attachments/assets/95d803c7-cbbd-463e-9210-51fd6da73a00

| | 1 − DISTS ↑ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Flicker, whole image | Flicker, road users |
|---|---|---|---|---|---|---|
| 5 dry, crowded sequences | **91.0%** | 24.1 | 0.777 | 0.291 | 1.02x | 1.40x |
| `ds_905`, kept aside as a check | **90.5%** | 24.8 | 0.771 | 0.293 | 1.14x | 1.38x |

Flicker is relative to the ground truth (1.00x would be as steady as the real camera). None of the 6 sequences was in
the refiner's training set. The 5 were used to tune the rest of the chain; nothing was tuned on `ds_905`.

These scores are for a finished recording, where the tracking may look at later frames. Looking only 3 frames (0.3 s)
ahead, as in a car, cost about 0.1 point of 1 − DISTS and a little more flicker (about 0.04x) on 3 sequences. The
chain is not real time yet, and the templates are CARLA's own models, so real traffic will need another source.

## Sensor rig study (simulated)

Which sensors a buildable car needs, measured in CARLA before buying anything. Everything stays flush with the body.

**Lidar or cameras only.** The same refiner on three sources of depth, 5 validation sequences (rain included):

| Depth from | 1 − DISTS ↑ | PSNR (dB) ↑ |
|---|---|---|
| the simulator (upper bound) | 89.7% | 23.6 |
| 8 flush lidars, refiner unchanged | 88.2% | 22.3 |
| 8 flush lidars, refiner trained on their renders | 88.3% | 22.7 |

In a comparison of the raw renders, 4 long-range lidars (nose, tail, both sides) did as well as all 8, and as one
spinning lidar on the roof. A single one at the front lost clearly. The simulated lidars are still ideal: 2 cm noise,
no dropouts, no rain, perfect calibration, with the car's pose and the moving objects' boxes from the simulator.
The project goes on with cameras only, because a lidar set is outside the budget of a DIY kit.

**Where the side cameras sit.** Share of the visible pedestrians that get a 3D box within 1 m, on 4 crowded scenes
(944 sightings):

| Side cameras | Simulator's depth | Camera depth | Camera depth, network trained further on pedestrians |
|---|---|---|---|
| on the B-pillars (1.2 m high) | 87% | 86.3% | 89.3% |
| moved to the roof rails (1.42 m; depth network taught the new place) | 91% | 89.1% | 89.3% |
| B-pillars, plus 2 fisheyes on the roof rails | 95% | not measured | not measured |

A higher camera sees over parked cars, but the people it adds are half hidden and often placed 1 to 3 m off. Training
the depth network on pedestrians gave as much as moving the cameras, so the rig stays as it is for now.

## Real images: a first try (6 December 2026)

One [Argoverse 2](https://www.argoverse.org/av2.html) sequence, for evaluation only, run through the chain of that day
without any training on real images. The road, lane markings and near cars came out in the right place. Two gaps set
the work for the next milestone: depth of upright things (27% to 37% of the points were off by more than 25% against
the lidar), and a refiner that pulled real colours towards CARLA's grey look. The current chain has not been run on
real images yet.

## With the simulator's depth: `hz_s1` (9 December 2026)

Model `hz_s1` on dry, crowded Town10 sequences recorded after training and never seen by the model, rendered with
the simulator's depth (an upper bound for the geometry).

**ds_977**: morning, 60 vehicles and 120 pedestrians, close view (1 − DISTS 93.1%, PSNR 27.4 dB)

https://github.com/user-attachments/assets/a25f246f-80cb-4174-8d3c-b80565508c5d

**ds_955**: cloudy sunset, 80 vehicles and 120 pedestrians, close view (92.3%, 26.5 dB)

https://github.com/user-attachments/assets/e841c821-83a9-4907-aa74-73b9ca7325c7

**ds_985**: cloudy sunset, 80 vehicles and 160 pedestrians, Tesla-style framing (91.5%, 24.7 dB)

https://github.com/user-attachments/assets/cb59919c-dd90-4c1b-97bb-7529f8353bc5

**ds_994**: clear noon, 80 vehicles and 120 pedestrians, random view (91.5%, 24.0 dB)

https://github.com/user-attachments/assets/08c8dc8b-6dd0-4920-87dd-1620e988a941

The yardstick is 1 − DISTS, a perceptual likeness to the ground truth (for scale: the ground truth blurred by 1 px
scores 94%, saved as JPEG quality 30 scores 92%). On all 6 new sequences `hz_s1` averages 91.5%, each between 90.3%
and 93.1%; on the 5 validation sequences, which include rain, 89.7% (PSNR 23.6 dB).

Since 8 December the chase view is built geometry-first: every camera's pixels are placed in 3D with accurate depth
and splatted into the virtual view, and the generative model is retrained on those renders. These videos use the
simulator's depth; with a simulated rig of flush-mounted lidars instead, the score is about 1.4 points lower so far.

Known gaps: a tall truck right beside the car, the far band at the top of the frame (softer than the ground truth),
wet roads, and speed (not real time yet).

## How it works

1. **Cameras:** 9 cameras flush with the body, 4 fisheye (front, rear, both sides) and 5 pinhole (two behind the
   windshield, both B-pillars, rear). Nothing sticks out of the body.
2. **Depth:** accurate depth decides the result (5–10% off is too much). Studied so far: depth from one image
   (UniK3D, anchored on the road plane) refined by motion stereo, and flush-mounted solid-state lidars (simulated).
3. **Geometric render:** every camera's pixels are placed in 3D and splatted into the virtual view, checked against
   the cameras that see each point, with a memory of earlier frames for parts hidden now. The older renderer in this
   repository ray-marches the depth maps instead (`pipeline/depthview.py`).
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

The simulation and geometry parts, as of 2 December 2026: older than the latest results above. The newer code,
training and inference of the generative model and the cloud tooling are not public yet.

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

## Earlier results: `hz_f` (2 December 2026)

The chain before the geometry-first rework, on sequences held out from training. Each video shows the 9 car cameras on top, the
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
