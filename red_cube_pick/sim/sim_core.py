# sim_core.py
# The sim stand-ins for camera.py and arm.py. Same method names, so detect / servo / pick /
# calibrate / main run unchanged:
#   SimCamera.fresh_frame()                      <->  Camera.fresh_frame()
#   SimArm.move_to / move_xy / set_gripper /     <->  Arm (real) with the same methods
#          gripper_pos / cmd / close
# Physics runs in SIM time (no wall clock, no viewer), so it works headless and can record video.
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # red_cube_pick/
from sim_world import build_model, set_free_body, CAM_W, CAM_H, CUBE_SIZE   # noqa: E402

import mujoco.viewer  # noqa: E402,F401  (your so101_mujoco_utils needs this imported first)
from so101_mujoco_utils import convert_to_list  # noqa: E402  (your degrees/0-100 -> radians)
from config import (INTERP_STEPS, STEP_DT, JOINT_TOL_DEG, MOVE_TIMEOUT, SETTLE_S,  # noqa: E402
                    GRIPPER_OPEN)
import detector  # noqa: E402
from config import DETECTOR, SIM_LENS  # noqa: E402

import numpy as np  # noqa: E402
import cv2  # noqa: E402
import mujoco  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class SimWorld:
    """Model + data + renderers + optional video recording."""

    def __init__(self, distractors=True, video_path=None, fps=30, extras=False, lens=SIM_LENS):
        # lens = path to camera_intrinsics.json: the wrist camera then sees through your real
        # lens (see lens.py). None = ideal pinhole with CAM_FOVY.
        self.lens = None
        fovy = None
        if lens:
            from lens import build_maps
            self.lens = build_maps(lens, CAM_W, CAM_H)
            fovy = self.lens[0]
        self.m, self.spec = build_model(distractors, extras, fovy)
        self.d = mujoco.MjData(self.m)
        self.r_wrist = mujoco.Renderer(self.m, CAM_H, CAM_W)
        self.r_over = mujoco.Renderer(self.m, CAM_H, CAM_W)
        self.fps = fps
        self.next_frame_t = 0.0
        self.writer = None
        self.target_px = None          # drawn on the video once calibration exists
        self.caption = ""
        if video_path:
            self.writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          fps, (2 * CAM_W, CAM_H))

    # ---- rendering ----
    def render(self, cam):
        r = self.r_wrist if cam == "wrist_cam" else self.r_over
        r.update_scene(self.d, camera=cam)
        img = r.render()[:, :, ::-1].copy()           # RGB -> BGR (what OpenCV expects)
        if cam == "wrist_cam" and self.lens is not None:
            from lens import distort
            img = distort(img, self.lens)
        return img

    def render_geom_ids(self, only_group=None):
        """Wrist camera segmentation: per pixel, the id of the geom it shows (-1 = nothing).
        Goes through the same lens distortion as render(), so labels match the image.
        only_group=1 renders just the cubes (nothing in front of them): their full extent."""
        r = self.r_wrist
        r.enable_segmentation_rendering()
        opt = None
        if only_group is not None:
            opt = mujoco.MjvOption()
            opt.geomgroup[:] = 0
            opt.geomgroup[only_group] = 1
        r.update_scene(self.d, camera="wrist_cam", scene_option=opt)
        seg = r.render()
        r.disable_segmentation_rendering()
        ids = np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1)
        if self.lens is not None:
            from lens import distort
            ids = distort((ids + 1).astype(np.float32), self.lens, nearest=True).astype(np.int32) - 1
        return ids

    def _record(self):
        wrist = self.render("wrist_cam")
        dets = detector.find_all_cubes(wrist)
        best = max(dets, key=lambda d: d.get("conf", d["area"])) if dets else None
        detector.draw(wrist, best, self.target_px, dets)
        over = self.render("overview")
        cv2.putText(wrist, f"wrist camera ({DETECTOR})", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(over, f"t = {self.d.time:5.1f} s   {self.caption}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
        self.writer.write(np.hstack([wrist, over]))

    # ---- time ----
    before_step = None   # optional function(world) called before every physics step

    def step(self, seconds):
        n = max(1, int(round(seconds / self.m.opt.timestep)))
        for _ in range(n):
            if self.before_step is not None:
                self.before_step(self)
            mujoco.mj_step(self.m, self.d)
            if self.writer is not None and self.d.time >= self.next_frame_t:
                self._record()
                self.next_frame_t += 1.0 / self.fps

    def close(self):
        if self.writer is not None:
            self.writer.release()


class SimCamera:
    """fresh_frame() renders the wrist camera. Each frame advances the sim by one camera
    period (1/30 s), so detect_stable's 3 looks are 3 real frames in time, like the webcam.
    pixel_noise adds Gaussian noise (std, in 0-255 units) to mimic a real sensor."""

    def __init__(self, world, pixel_noise=0.0, seed=0):
        self.w = world
        self.noise = pixel_noise
        self.rng = np.random.default_rng(seed)

    def fresh_frame(self, flush=4):
        self.w.step(1.0 / 30.0)
        img = self.w.render("wrist_cam")
        if self.noise > 0:
            img = np.clip(img + self.rng.normal(0, self.noise, img.shape), 0, 255).astype(np.uint8)
        return img

    def release(self):
        pass


class SimArm:
    """Same interface as arm.py, driving the MuJoCo position actuators with your IK."""

    def __init__(self, world, ik_fn, start_xyz=None):
        self.w, self.m, self.d = world, world.m, world.d
        self.ik = ik_fn
        self.cmd = None
        self.roll = 0.0          # extra wrist_roll (deg) on top of your IK (set by align.py)
        self.grip = GRIPPER_OPEN
        if start_xyz is not None:                 # start already at a pose (no swing-in)
            q = ik_fn(*start_xyz)
            full = convert_to_list({**q, "gripper": self.grip})
            self.d.qpos[:6] = full
            self.d.ctrl[:6] = full
            mujoco.mj_forward(self.m, self.d)
            self.cmd = np.array(start_xyz, dtype=float)

    # ---------- low level ----------
    def joints(self):
        return {j: float(np.degrees(self.d.qpos[i])) for i, j in enumerate(JOINTS)}

    def gripper_pos(self):
        return float(self.d.qpos[5] / np.pi * 100.0)   # inverse of your convert_to_list

    def _send(self, q, grip):
        self.d.ctrl[:6] = convert_to_list({**q, "gripper": grip})

    def _send_smooth(self, q_target, grip_target):
        q0, g0 = self.joints(), self.gripper_pos()
        for k in range(1, INTERP_STEPS + 1):
            s = k / INTERP_STEPS
            self._send({j: q0[j] + s * (q_target[j] - q0[j]) for j in JOINTS},
                       g0 + s * (grip_target - g0))
            self.w.step(STEP_DT)

    def _wait(self, q_target):
        t0 = self.d.time
        while self.d.time - t0 < MOVE_TIMEOUT:
            cur = self.joints()
            if all(abs(cur[j] - q_target[j]) < JOINT_TOL_DEG for j in JOINTS):
                break
            self.w.step(0.03)
        self.w.step(SETTLE_S)

    # ---------- what the rest of the code uses ----------
    def _ik(self, x, y, z):
        q = self.ik(x, y, z)
        if q is not None:
            q = dict(q, wrist_roll=q["wrist_roll"] + self.roll)
        return q

    def move_to(self, x, y, z):
        q = self._ik(x, y, z)
        if q is None:
            raise ValueError(f"IK: unreachable target {(x, y, z)}")
        self._send_smooth(q, self.grip)
        self._wait(q)
        self.cmd = np.array([x, y, z], dtype=float)

    def move_xy(self, dx, dy):
        x, y, z = self.cmd
        self.move_to(x + dx, y + dy, z)

    def set_gripper(self, value, wait=0.8):
        self.grip = float(value)
        # before any move_to there is no commanded pose yet: hold the joints where they are
        q = self._ik(*self.cmd) if self.cmd is not None else self.joints()
        self._send_smooth(q, self.grip)
        self.w.step(wait)

    def wait(self, seconds):
        self.w.step(seconds)

    def close(self):
        pass


# ---------------- helpers for "the person places the cube" ----------------
def _bottom_points(m, d, body_name, band=0.010):
    """World coordinates of the collision-mesh vertices within `band` of the body's lowest point."""
    pts = []
    for gi in range(m.ngeom):
        if (m.body(m.geom_bodyid[gi]).name == body_name and m.geom_group[gi] == 3
                and m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH):
            mid = m.geom_dataid[gi]
            va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            pts.append(m.mesh_vert[va:va + vn] @ d.geom_xmat[gi].reshape(3, 3).T + d.geom_xpos[gi])
    P = np.vstack(pts)
    return P[P[:, 2] < P[:, 2].min() + band]


def place_cube_between_fingers(world, name="red_cube", gap=0.002):
    """What the person does in calibration Step A: set the cube on the table, centred between
    the open fingers, square with the jaws. Uses the real jaw geometry from the MuJoCo model."""
    m, d = world.m, world.d
    fixed = _bottom_points(m, d, "gripper")
    moving = _bottom_points(m, d, "moving_jaw_so101_v1")
    c_f = fixed.mean(axis=0)
    u = (moving.mean(axis=0) - c_f)[:2]
    u /= np.linalg.norm(u)                                   # opening direction
    inner = (fixed[:, :2] @ u).max()                         # inner face of the fixed jaw
    center = c_f[:2] + u * (inner - c_f[:2] @ u + CUBE_SIZE / 2 + gap)
    yaw = np.degrees(np.arctan2(u[1], u[0]))
    set_free_body(m, d, name, center, yaw)
    mujoco.mj_forward(m, d)
    return center


# ---------------- ground-truth boxes (for checking a tracker) ----------------
def gt_box(world, body="red_cube", cam="wrist_cam", w=CAM_W, h=CAM_H):
    """Exact image box (x1, y1, x2, y2) of a cube in the wrist camera, from MuJoCo's state:
    project the cube's 8 corners through a pinhole with the camera's fovy. Returns None if
    any corner is behind the camera. Occlusion is ignored (a box is returned even if the
    gripper hides the cube), so use it as 'where the object is', like MOT ground truth."""
    m, d = world.m, world.d
    g = m.geom(body + "_geom").id
    half = m.geom_size[g]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    P = corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    c = m.camera(cam).id
    R, p = d.cam_xmat[c].reshape(3, 3), d.cam_xpos[c]
    pc = (P - p) @ R                       # points in the MuJoCo camera frame (looks along -z)
    if np.any(pc[:, 2] >= 0):
        return None
    f = 0.5 * h / np.tan(np.radians(m.cam_fovy[c]) / 2)
    u = w / 2 + f * pc[:, 0] / -pc[:, 2]
    v = h / 2 - f * pc[:, 1] / -pc[:, 2]   # MuJoCo y is up, image v is down
    return (u.min(), v.min(), u.max(), v.max())
