# sim_world.py
# Builds the MuJoCo world for the red-cube pick: your SO-101 model with the hex-nut
# wrist camera mount, plus a MuJoCo camera at the lens, a red cube and distractors.
#
# Nothing in simulation_code/ is modified. The model is loaded from there and the
# extra pieces are added in Python with MjSpec, so your XML files stay untouched.
import os
import sys
from pathlib import Path

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")   # headless (no screen): render offscreen with EGL

import numpy as np
import mujoco

REPO = Path(__file__).resolve().parents[2]
SIM_CODE = REPO / "simulation_code"
sys.path.insert(0, str(SIM_CODE))
from so101_forward_kinematics import BASE_HEIGHT   # noqa: E402  (your FK constant)

MODEL_XML = SIM_CODE / "model" / "so101_new_calib_camera.xml"

# ---- camera (innomaker 32x32 UVC module) ----
CAM_W, CAM_H = 640, 480
# Listings say 130 deg, which is most likely the diagonal FOV. For a pinhole at 4:3:
#   tan(vfov/2) = tan(130/2) * 3/5  ->  vfov ~= 104 deg.
# MuJoCo's fovy is the VERTICAL field of view. Replace with your calibrated value later.
CAM_FOVY = 104.0
# The lens barrel sits on the +z axis of the wrist_camera body, tip at z = 26.3 mm.
# A MuJoCo camera looks along its own -z, so rotate 180 deg about x to make it look along +z.
LENS_POS = [0.0, 0.0, 0.0265]
LENS_QUAT = [0.0, 1.0, 0.0, 0.0]

# ---- objects ----
CUBE_SIZE = 0.0285                 # your lab blocks (BLOCK_WIDTH in your IK file)
RED = [0.85, 0.05, 0.05, 1]


def build_model(distractors=True, extras=False, fovy=None):
    spec = mujoco.MjSpec.from_file(str(MODEL_XML))
    spec.body("base").pos = [0, 0, BASE_HEIGHT]        # same metal base offset your scripts use

    # Wrist camera at the lens
    spec.body("wrist_camera").add_camera(name="wrist_cam", pos=LENS_POS, quat=LENS_QUAT,
                                         fovy=CAM_FOVY if fovy is None else fovy)

    # Finger pads. MuJoCo collides meshes using their CONVEX HULL, and the hull of the fixed
    # jaw part (it includes the wrist housing) has a slanted inner face that pushes the cube
    # down and out instead of pinching it. So the two jaw meshes stop colliding and each
    # finger gets a thin box on its inner face instead (positions measured from the meshes).
    for body, mesh in [("gripper", "wrist_roll_follower_so101_v1"),
                       ("moving_jaw_so101_v1", "moving_jaw_so101_v1")]:
        for g in spec.body(body).geoms:
            if g.meshname == mesh and g.classname.name == "collision":
                g.contype, g.conaffinity = 0, 0
    # STIFF = contact stiffness/damping given directly (N/m, N*s/m). MuJoCo's default contact
    # is mass-scaled and very soft for a 20 g cube, so a 3 N*m gripper squeezes the pads
    # straight through it. With 50 kN/m the pads sink in about 1 mm.
    STIFF = [-50000, -300]
    pad = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, 0.0075, 0.018], solref=STIFF,
               friction=[1.5, 0.01, 0.0001], condim=4, group=3, rgba=[0, 1, 0, 0.3])
    spec.body("gripper").add_geom(name="fixed_pad", pos=[-0.01185, 0.00005, -0.08443],
                                  quat=[0.9997, 0, 0, 0.02434], **pad)
    spec.body("moving_jaw_so101_v1").add_geom(name="moving_pad", pos=[-0.00834, -0.062, 0.01926],
                                              quat=[0.7069, -0.7069, 0.01721, 0.01721], **pad)

    # Grasp-friendly contact settings: elliptic friction cones + higher impratio make friction
    # behave like real (non-creeping) friction, and the noslip pass stops a held cube from
    # slowly sliding out of the fingers. These are MuJoCo's usual settings for grasping.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 5

    wb = spec.worldbody
    # Lighting: one soft overhead light plus a fill light so the arm's shadow isn't pitch black
    wb.add_light(pos=[0.2, 0.0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.6, 0.6, 0.6])
    wb.add_light(pos=[0.6, 0.6, 1.0], dir=[-0.5, -0.5, -1], diffuse=[0.3, 0.3, 0.3])
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]

    # Table: grey mat with a faint grid, like the acrylic grid in your lab
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.62, 0.62, 0.62], rgb2=[0.58, 0.58, 0.58],
                           mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.45, 0.45, 0.45],
                           width=300, height=300)
    mat = spec.add_material(name="table")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [20, 20]
    mat.texuniform = True
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05],
                material="table", friction=[1.0, 0.005, 0.0001])

    def cube(name, rgba, size=CUBE_SIZE, mass=0.02):
        b = wb.add_body(name=name, pos=[0.25, 0.0, size / 2])
        b.add_freejoint(name=name + "_joint")
        b.add_geom(name=name + "_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[size / 2] * 3, rgba=rgba, mass=mass, solref=[-50000, -300],
                   friction=[1.5, 0.01, 0.0001], condim=4, group=1)   # group 1: cubes only
        return b

    cube("red_cube", RED)
    if distractors:
        cube("blue_cube", [0.1, 0.25, 0.85, 1])             # the cube from your video
        cube("orange_cube", [0.95, 0.45, 0.05, 1])          # close to red: tests the hue range
        # a thin red strip on the table, like red tape or a mark on the mat (fails the square test)
        s = wb.add_body(name="red_strip", pos=[0.20, 0.12, 0.0006])
        s.add_geom(name="red_strip_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[0.035, 0.004, 0.0005], rgba=RED, contype=0, conaffinity=0)

    if extras:
        # More objects for training images and harder tests. They start parked off the table
        # (x = 1.5 m and beyond) and get moved into view when a scene needs them.
        def free(name, gtype, size, rgba, k):
            b = wb.add_body(name=name, pos=[1.5 + 0.1 * k, 0.5, 0.05])
            b.add_freejoint(name=name + "_joint")
            b.add_geom(name=name + "_geom", type=gtype, size=size, rgba=rgba, mass=0.02,
                       solref=[-50000, -300], friction=[1.5, 0.01, 0.0001], condim=4)
        cube("red_cube_2", RED).pos = [1.5, 0.0, CUBE_SIZE / 2]
        cube("red_cube_3", RED).pos = [1.6, 0.0, CUBE_SIZE / 2]
        cube("green_cube", [0.1, 0.7, 0.2, 1]).pos = [1.7, 0.0, CUBE_SIZE / 2]
        # red things that are NOT cubes. A puck seen from above is a red circle: fill 0.79,
        # aspect 1.0, so it passes the HSV shape filter. A learned detector can tell it apart.
        free("red_puck", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.016, 0.004, 0], RED, 0)
        free("red_ball", mujoco.mjtGeom.mjGEOM_SPHERE, [0.015, 0, 0], RED, 1)
        free("red_bar", mujoco.mjtGeom.mjGEOM_BOX, [0.03, 0.01, 0.01], RED, 2)
        # A flat "palm" for the handover tests: a kinematic (mocap) slab the cube rests on.
        # Mocap bodies are moved by setting data.mocap_pos; physics doesn't push them around.
        palm = wb.add_body(name="palm", pos=[1.9, -0.5, 0.004], mocap=True)
        palm.add_geom(name="palm_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.04, 0.004],
                      rgba=[0.86, 0.66, 0.52, 1], friction=[1.0, 0.005, 0.0001],
                      solref=[-50000, -300])
        # the palm "holds" the cube (weld) until the person lets go (sim_handover turns it off)
        spec.add_equality(name="palm_hold", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                          name1="palm", name2="red_cube", active=False)
        # skin-coloured bar that sweeps over the scene in tracking clips (a finger/hand
        # passing between camera and cubes). No collisions: it is moved by hand each frame.
        occ = wb.add_body(name="occluder", pos=[1.9, 0.5, 0.05])
        occ.add_freejoint(name="occluder_joint")
        occ.add_geom(name="occluder_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.07, 0.035, 0.008],
                     rgba=[0.86, 0.66, 0.52, 1], contype=0, conaffinity=0, mass=0.02)

    # A fixed camera for demo videos (looks at the workspace from the side)
    eye, target = np.array([0.62, -0.42, 0.42]), np.array([0.20, 0.0, 0.08])
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    wb.add_camera(name="overview", pos=eye, xyaxes=np.r_[right, up], fovy=50)

    model = spec.compile()
    return model, spec


def set_free_body(model, data, name, xy, yaw_deg=0.0, z=None):
    """Teleport a free body (cube) to (x, y) on the table with a yaw rotation."""
    j = model.joint(name + "_joint")
    adr = j.qposadr[0]
    g = model.geom(name + "_geom")
    half = {mujoco.mjtGeom.mjGEOM_SPHERE: g.size[0],
            mujoco.mjtGeom.mjGEOM_CYLINDER: g.size[1]}.get(int(g.type[0]), g.size[2])
    yaw = np.radians(yaw_deg)
    data.qpos[adr:adr + 3] = [xy[0], xy[1], half if z is None else z]
    data.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qvel[model.jnt_dofadr[j.id]:model.jnt_dofadr[j.id] + 6] = 0


def body_pos(model, data, name):
    return data.xpos[model.body(name).id].copy()


if __name__ == "__main__":
    # Save the generated scene so you can open it in the MuJoCo viewer:
    #   python -m mujoco.viewer --mjcf=red_cube_pick/sim/scene_red_cube.xml
    m, spec = build_model()
    out = Path(__file__).with_name("scene_red_cube.xml")
    # point the mesh folder back at simulation_code/model/assets so the file opens from here
    spec.meshdir = os.path.relpath(SIM_CODE / "model" / "assets", out.parent)
    out.write_text(spec.to_xml())
    mujoco.MjModel.from_xml_path(str(out))          # check the saved file loads on its own
    print("bodies:", m.nbody, "cameras:", [m.camera(i).name for i in range(m.ncam)])
    print("wrote", out)
