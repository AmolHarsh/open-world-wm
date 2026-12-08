"""Commanded camera trajectories: a circle around a point straight ahead of the input camera.

The camera starts at the input view, moves to its right and always looks at the point. The circle is level and
centred on the point, so its radius is the distance from the input camera to the point.

- RealCam-I2V: 81 poses 360/81 = 4.44 degrees apart, so the last pose is at 355.6 degrees; radius 7.0. Written as a
  RealEstate10K-style camera file (one line per frame: timestamp, fx, fy, cx, cy, 0, 0 and the world-to-camera 3x4
  matrix; OpenCV axes, x right, y down, z forward). RealCam-I2V reads only the matrices.
- SANA-WM: 481 camera-to-world poses 0.75 degrees apart (360 degrees over 480 steps), radius 7.026. Saved as a
  (481, 4, 4) float32 .npy.
- SolarWM: 81 camera-to-world poses 4.5 degrees apart (360 degrees over 80 steps), radius 7.026, the same circle as
  SANA-WM. Saved as a (81, 4, 4) float32 .npy.
- GEN3C and Uni3C set the radius from the depth of the input image; their trajectories are made in
  generate/gen3c.py and by Uni3C's own orbit preset.

    python -m generate.trajectory --model realcam_i2v --out orbit360_81.txt
    python -m generate.trajectory --model sana_wm --out orbit481.npy
    python -m generate.trajectory --model solarwm --out orbit81.npy
"""
import argparse
import math

import numpy as np

RADIUS = {"realcam_i2v": 7.0, "sana_wm": float(np.float32(7.026)), "solarwm": float(np.float32(7.026))}   # 7.026 as a 32-bit float
POSES = {"realcam_i2v": 81, "sana_wm": 481, "solarwm": 81}


def look_at_pose(theta_deg, radius, target):
    """Camera-to-world 4x4 on the circle at `theta_deg` from the start, looking at `target`.

    The camera position is target + radius * (sin t, 0, -cos t); the rotation columns are
    (right, y, forward) with forward = towards the target and y = the world's (0, 1, 0)."""
    th = math.radians(theta_deg)
    pos = target + radius * np.array([math.sin(th), 0.0, -math.cos(th)])
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right /= np.linalg.norm(right)
    y = np.cross(fwd, right)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, y, fwd, pos
    return c2w


def c2w_orbit(n, radius, sweep=360.0):
    """n camera-to-world poses from 0 to `sweep` degrees inclusive. The input camera sits at the origin with the
    identity rotation, looking along +z at the point (0, 0, radius); pose i is the input pose turned by
    sweep * i / (n - 1) degrees about the vertical axis through that point, so the camera moves to its right."""
    c = np.array([0.0, 0.0, radius])
    out = []
    for i in range(n):
        th = -2 * np.pi * (sweep / 360.0) * i / (n - 1)
        Ry = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])
        M = np.eye(4)
        M[:3, :3] = Ry
        M[:3, 3] = Ry @ -c + c
        out.append(M)
    return np.stack(out)


def write_realcam_file(path, n=POSES["realcam_i2v"], radius=RADIUS["realcam_i2v"]):
    """RealCam-I2V camera file: n poses 360/n degrees apart around a point at the world origin."""
    step = 360.0 / n
    lines = ["https://synthetic.local/look_at_orbit"]
    for k in range(n):
        w2c = np.linalg.inv(look_at_pose(k * step, radius, np.zeros(3)))
        row = [k * 1000.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0] + list(w2c[:3, :4].reshape(-1))
        lines.append(" ".join(f"{v:.10f}" for v in row))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=sorted(POSES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.model == "realcam_i2v":
        write_realcam_file(a.out)
    else:
        np.save(a.out, c2w_orbit(POSES[a.model], RADIUS[a.model]).astype(np.float32))


if __name__ == "__main__":
    main()
