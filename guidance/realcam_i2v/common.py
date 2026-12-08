"""Shared pieces of the RealCam-I2V guidance: image size and lens, file locations, the 3D asset reader,
rotations and RealCam-I2V's camera file format.

RealCam-I2V makes 81 frames of 1360 x 768. Its own code resizes a 960 x 540 input image to 1365 x 768, keeps the
centre 1360 columns and uses fx = fy = cx = 682.5 px (half the resized width) and cy = 384 px. Every stage here
uses that lens.

File locations (all relative to the folders given on the command line):
  <benchmark>/inputs_960x540/<object>.png the 960 x 540 copy of the input image, as the model received it
  <benchmark>/captions/<object>.txt       the caption
  <assets>/<file named in videos.json>    the 3D asset and the per-object inputs of this guidance
  <work>/<object>/                        everything this guidance writes for one object
"""
import json
import os

import numpy as np

W, H, FRAMES = 1360, 768, 81
FX = FY = CX = 682.5
CY = 384.0
SH_C0 = 0.28209479177387814          # colour = 0.5 + SH_C0 * f_dc (degree-0 spherical harmonics)
SEEDS = {1: 1234, 2: 1334}           # RealCam-I2V seed of the paper's seed 1 and seed 2
CAMERA_HEADER = "https://synthetic.local/look_at_orbit_level_rc_cam0"   # first line of a camera file; RealCam-I2V skips it

HERE = os.path.dirname(os.path.abspath(__file__))


def load_videos(path=None):
    """videos.json: per-object options and the list of guided videos."""
    with open(path or os.path.join(HERE, "videos.json")) as f:
        return json.load(f)


def object_options(videos, obj):
    return videos["objects"][obj]


def input_image(benchmark, obj):
    return os.path.join(benchmark, "inputs_960x540", f"{obj}.png")


def caption_file(benchmark, obj):
    return os.path.join(benchmark, "captions", f"{obj}.txt")


def work_dir(work, obj):
    d = os.path.join(work, obj)
    os.makedirs(d, exist_ok=True)
    return d


def rot_axis(n, th):
    """Rotation by angle th (radians) about axis n."""
    n = n / np.linalg.norm(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def circle_w2c(n_up, centre, th):
    """World-to-camera matrix (4 x 4) of the camera turned by th about the vertical line through `centre`, in the
    coordinates of camera 0 (so th = 0 is the identity): [R^T | centre - R^T centre] with R = rot_axis(n_up, th)."""
    R = rot_axis(n_up, th)
    M = np.eye(4)
    M[:3, :3] = R.T
    M[:3, 3] = centre - R.T @ centre
    return M


def write_camera_file(path, n_up, centre, angles):
    """A RealCam-I2V camera file (RealEstate10K text layout): one row per frame, then the 3 x 4 world-to-camera matrix."""
    with open(path, "w") as f:
        f.write(CAMERA_HEADER + "\n")
        for i, th in enumerate(angles):
            R_ = rot_axis(n_up, th)
            M = np.concatenate([R_.T, (centre - R_.T @ centre)[:, None]], 1)
            f.write(f"{1000.0 * i:.10f} 0.5000000000 0.5000000000 0.5000000000 0.5000000000 0.0000000000 0.0000000000 "
                    + " ".join(f"{v:.10f}" for v in M.reshape(-1)) + "\n")


def quarter_angles(direction):
    """A quarter turn: 81 poses 1.125 degrees apart, to the right (+1) or to the left (-1)."""
    return direction * np.radians(1.125) * np.arange(FRAMES)


def orbit_angles(benchmark_camera_file):
    """The turn angles of the benchmark's RealCam-I2V orbit (81 poses 360/81 degrees apart), read from its camera file."""
    orb = np.loadtxt(benchmark_camera_file, comments="https")
    ang = []
    for r in orb:
        Rw = r[7:].reshape(3, 4)[:, :3]
        ang.append(np.arctan2(-Rw[2, 0], Rw[0, 0]))
    ang = np.unwrap(np.array(ang))
    ang = ang - ang[0]
    if ang[-1] < 0:
        ang = -ang
    return ang
