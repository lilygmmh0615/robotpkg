"""Isaac Sim standalone pick-and-place script.

Converts pick_place_moveit.py  +  pick_place_moveit.launch.py
from the ROS2 / Gazebo / MoveIt2 stack to a self-contained
NVIDIA Isaac Sim (4.x / 2023.1+) Python standalone application.

Mapping from the original stack
────────────────────────────────────────────────────────────────────────────
Gazebo (gzserver)           → omni.isaac.core.World  (PhysX)
gazebo_ros spawn_entity     → DynamicCuboid / FixedCuboid / add_reference_to_stage
URDF + robot_state_publisher→ omni.importer.urdf  (or omni.isaac.urdf on older builds)
ros2_control controllers    → omni.isaac.core.articulations.Articulation
MoveIt2 move_group (OMPL)   → analytic IK  +  set_joint_positions()
                              (drop-in replacement; same IK solver preserved)
                              For full obstacle-aware planning, replace with
                              omni.isaac.motion_generation RMPflow / cuMotion.
libgrasp_plugin (Gazebo)    → finger joints closed via _grip() (PhysX contact)
/detected_block sub         → direct USD stage query (no ROS bridge needed)
/detected_obstacle sub      → direct USD stage query
RViz markers                → USD prim colour changes  (block turns orange/green)
Foxglove                    → Isaac Sim viewport / Omniverse streaming
────────────────────────────────────────────────────────────────────────────

Sequence (9 steps — identical to original):
  1. Open gripper
  2. Arm → above block
  3. Arm → grasp height
  4. Close gripper
  5. Arm → lift clear of table
  6. Arm → above bin
  7. Arm → lower into bin
  8. Open gripper (release)
  9. Arm → home

Run:
    # GUI (default)
    python pick_place_isaac.py --urdf /path/to/arm_hand.urdf

    # Headless / CI
    python pick_place_isaac.py --urdf /path/to/arm_hand.urdf --headless

    # Custom block/bin positions
    python pick_place_isaac.py --urdf /path/to/arm_hand.urdf \\
        --block_x 0.35 --block_y 0.05 \\
        --obstacle_x 0.28 --obstacle_y 0.20

Requirements:
    Isaac Sim 4.x (2023.1+) with the following extensions enabled:
        omni.importer.urdf
        omni.physx
        omni.isaac.core
"""

# ── SimulationApp MUST be instantiated before any other omni import ───────────
import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Isaac Sim pick-and-place")
parser.add_argument("--urdf",        default="robotpkg/arm_hand.urdf",
                    help="Path to arm_hand.urdf")
# World layout — same defaults as the ROS2 launch file
parser.add_argument("--block_x",    type=float, default=0.40)
parser.add_argument("--block_y",    type=float, default=0.00)
parser.add_argument("--block_z",    type=float, default=0.300)  # centre of block (elevated for testing)
parser.add_argument("--bin_x",      type=float, default=0.00)
parser.add_argument("--bin_y",      type=float, default=0.40)
parser.add_argument("--bin_z",      type=float, default=0.00)
parser.add_argument("--obstacle_x", type=float, default=0.28)
parser.add_argument("--obstacle_y", type=float, default=0.20)
parser.add_argument("--obstacle_z", type=float, default=0.00)
# append AppLauncher cli args (provides --headless, --livestream, --device, etc.)
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── Deferred imports (only valid after SimulationApp is running) ───────────────
import math
import time

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

import omni.kit.commands
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.core.api.objects.cuboid import DynamicCuboid, FixedCuboid
from isaacsim.core.api.objects.cylinder import DynamicCylinder
from isaacsim.core.utils.prims import get_prim_at_path, is_prim_path_valid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.nucleus import get_assets_root_path
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.utils.viewports import set_camera_view

# RMPflow / Lula motion generation (obstacle-aware planning)
enable_extension("isaacsim.robot_motion.motion_generation")
from isaacsim.robot_motion.motion_generation import RmpFlow, ArticulationMotionPolicy

# Grasp planner (candidate generation + obstacle-aware selection)
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from grasp_planner import GraspCandidate, plan_grasp

# ── Optional WebRTC streaming ─────────────────────────────────────────────────
# Use --livestream 2 (passed to AppLauncher) for WebRTC browser streaming.
if getattr(args_cli, "livestream", 0) == 2:
    import socket
    _host_ip = socket.gethostbyname(socket.gethostname())
    # The WebRTC server listens on port 8211 once SimulationApp + extension are up.
    print("[stream] ─────────────────────────────────────────────────────")
    print(f"[stream] Open in browser:  http://{_host_ip}:8211/streaming/client/")
    print( "[stream] Or locally:       http://localhost:8211/streaming/client/")
    print("[stream] ─────────────────────────────────────────────────────")
    print("[stream] If the page is blank, wait ~10 s for Isaac Sim to finish")
    print("[stream] loading, then refresh.")
    print()

# NOTE: URDF importer imports are intentionally deferred into
# _import_robot_urdf() below so that a missing extension does not crash
# the script at module load time.


# ── Arm geometry (unchanged from pick_place_moveit.py) ────────────────────────
L1         = 0.28
L2         = 0.22
SHOULDER_Z = 0.35
HAND_LEN   = 0.19
MAX_REACH  = L1 + L2 - 0.005
MIN_REACH  = abs(L1 - L2) + 0.005

# Joint names (must match URDF)
ARM_JOINT_NAMES = [
    'shoulder_pan_joint',
    'shoulder_tilt_joint',
    'elbow_flex_joint',
    'wrist_flex_joint',
    'wrist_rotate_joint',
]
HAND_JOINT_NAMES = [
    'index_mcp_joint',
    'index_pip_joint',
    'middle_mcp_joint',
    'middle_pip_joint',
    'ring_mcp_joint',
    'ring_pip_joint',
    'thumb_cmc_joint',
    'thumb_mcp_joint',
]
ALL_JOINT_NAMES = ARM_JOINT_NAMES + HAND_JOINT_NAMES

# Finger position presets (rad) — used by _grip() to drive the 8 hand joints.
# Joint order: [index_mcp, index_pip, middle_mcp, middle_pip,
#               ring_mcp,  ring_pip,  thumb_cmc,  thumb_mcp]
GRIPPER_OPEN      = [0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]
# ^ All joints fully open including thumb (CMC neutral, MCP neutral).
GRIPPER_PRE_GRASP = [0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]
GRIPPER_SURROUND  = [0.40, 0.50, 0.40, 0.50, 0.40, 0.50, 0.0,  1.50]
# ^ Fingers form a loose cage; thumb_mcp=1.50 pre-braces the block before
#   the fingers start squeezing (prevents the block being knocked away).
GRIPPER_CLOSED    = [1.35, 1.15, 1.35, 1.15, 1.35, 1.15, 0.0,  1.57]
# ^ All three fingers equal (1.35/1.15); thumb fully flexed (mcp=1.57).

# Home arm pose
ARM_HOME = [0.0, 0.70, 1.30, 0.0, 0.0]

# Waypoint offsets (metres)
_HOVER_Z  = 0.40
_GRASP_DZ = 0.0    # palm descends to block top surface; gripper then closes
                   # and fingers curl downward to grip the sides.
_LIFT_Z   = 0.55
_DROP_DZ  = 0.17


# ── USD prim paths ─────────────────────────────────────────────────────────────
ROBOT_PRIM_PATH  = "/World/arm_hand"
BLOCK_PRIM_PATH  = "/World/red_block"
OBSTACLE_PATH    = "/World/obstacle"
GROUND_PATH      = "/World/defaultGroundPlane"


# ── Analytic IK (verbatim from pick_place_moveit.py) ─────────────────────────

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _solve_arm(gx: float, gy: float, gz: float) -> list:
    """Return [pan, tilt, elbow, wrist_flex, wrist_rot] for the given target.

    Raises ValueError when the target is outside the reachable workspace.
    """
    pan = math.atan2(gy, gx)

    dx, dy, dz = gx, gy, gz - SHOULDER_Z
    dist = math.sqrt(dx*dx + dy*dy + dz*dz)

    arm_reach    = L1 + L2
    target_reach = dist - HAND_LEN
    if target_reach > arm_reach:
        raise ValueError(
            f'Target ({gx:.2f}, {gy:.2f}, {gz:.2f}) out of reach: '
            f'requires {target_reach:.3f} m, arm reach = {arm_reach:.3f} m.'
        )

    if dist > HAND_LEN + 0.04:
        f = (dist - HAND_LEN) / dist
        dx, dy, dz = dx*f, dy*f, dz*f
    else:
        s = max(0.04, dist * 0.25) / max(dist, 1e-4)
        dx, dy, dz = dx*s, dy*s, dz*s

    r   = math.sqrt(dx*dx + dy*dy)
    z   = dz
    D   = _clamp(math.sqrt(r*r + z*z), MIN_REACH, MAX_REACH)
    raw = math.sqrt(r*r + z*z)
    if raw > 1e-6:
        r, z = r*D/raw, z*D/raw

    cos_q2 = _clamp((D*D - L1*L1 - L2*L2) / (2.0*L1*L2), -1.0, 1.0)
    q2     = math.acos(cos_q2)
    psi    = math.atan2(r, z)
    delta  = math.atan2(L2*math.sin(q2), L1 + L2*math.cos(q2))
    phi1   = psi - delta

    r_wrist = L1*math.sin(phi1) + L2*math.sin(phi1+q2)
    z_wrist = L1*math.cos(phi1) + L2*math.cos(phi1+q2)
    dr   = math.sqrt(gx*gx + gy*gy) - r_wrist
    dz_w = (gz - SHOULDER_Z) - z_wrist
    approach   = (math.atan2(dr, dz_w)
                  if (abs(dr) > 1e-4 or abs(dz_w) > 1e-4) else phi1+q2)
    wrist_flex = _clamp(approach - (phi1+q2), -1.5, 1.5)

    return [pan, phi1, q2, wrist_flex, 0.0]


def _waypoints(block: tuple, bin_: tuple) -> dict:
    bx, by, bz = block
    nx, ny, _  = bin_
    return dict(
        block_pos   = block,
        bin_pos     = bin_,
        above_block = (bx, by, _HOVER_Z),
        grasp_point = (bx, by, bz + _GRASP_DZ),
        lift_point  = (bx, by, _LIFT_Z),
        above_bin   = (nx, ny, _LIFT_Z),
        drop_point  = (nx, ny, _DROP_DZ),
    )


# ── URDF import helper ────────────────────────────────────────────────────────
#
# Isaac Sim has renamed the URDF importer extension several times:
#   Isaac Sim 4.2+   : isaacsim.asset.importer.urdf
#   Isaac Sim 2023.1–4.1 : omni.importer.urdf
#   Isaac Sim ≤2022  : omni.isaac.urdf
#
# All imports are deferred here (not at module level) so the script does not
# crash at load time when an extension is absent.  If none of the dedicated
# importers are available we fall back to omni.kit.asset_converter, which is
# present in every Kit-based Isaac Sim build and supports URDF → USD.

def _acquire_urdf_module():
    """Return the _urdf sub-module from whichever extension is installed."""
    candidates = [
        # newest namespace first
        ("isaacsim.asset.importer.urdf",  "isaacsim.asset.importer.urdf._urdf"),
        ("omni.importer.urdf",            "omni.importer.urdf._urdf"),
        ("omni.isaac.urdf",               "omni.isaac.urdf._urdf"),
    ]
    last_err = None
    for ext_name, module_path in candidates:
        try:
            enable_extension(ext_name)
            import importlib
            return importlib.import_module(module_path)
        except Exception as e:
            last_err = e
    return None   # caller will use asset_converter fallback


def _import_via_asset_converter(urdf_path: str) -> str:
    """Convert URDF → USD with omni.kit.asset_converter (universal fallback)."""
    import asyncio, tempfile, os
    import omni.kit.asset_converter as ac

    usd_path = os.path.join(tempfile.gettempdir(), "arm_hand_converted.usd")
    ctx = ac.AssetConverterContext()
    ctx.ignore_materials       = False
    ctx.ignore_camera          = True
    ctx.ignore_light           = True
    ctx.export_physics         = True
    ctx.merge_all_meshes       = False

    async def _run():
        task = ac.get_instance().create_converter_task(urdf_path, usd_path, None, ctx)
        ok = await task.wait_until_finished()
        if not ok:
            raise RuntimeError(
                f"omni.kit.asset_converter failed: {task.get_error_message()}")

    asyncio.get_event_loop().run_until_complete(_run())
    print(f"[urdf] Converted via asset_converter → {usd_path}")

    from omni.isaac.core.utils.stage import add_reference_to_stage
    add_reference_to_stage(usd_path, ROBOT_PRIM_PATH)
    return ROBOT_PRIM_PATH


def _import_robot_urdf(urdf_path: str) -> str:
    """Import a URDF into the active USD stage and return its prim path."""
    import os
    _urdf = _acquire_urdf_module()

    if _urdf is not None:
        urdf_interface = _urdf.acquire_urdf_interface()
        cfg = _urdf.ImportConfig()

        # Keep all 13 joints (5 arm + 8 hand) separately drivable.
        cfg.merge_fixed_joints            = False
        cfg.fix_base                      = True
        cfg.make_default_prim             = True
        cfg.self_collision                = False
        cfg.create_physics_scene          = True
        cfg.import_inertia_tensor         = True
        cfg.default_drive_type            = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
        cfg.default_drive_strength        = 1e4   # Nm/rad
        cfg.default_position_drive_damping = 1e3  # Nm·s/rad

        urdf_dir  = os.path.dirname(urdf_path)
        urdf_file = os.path.basename(urdf_path)
        urdf_name = os.path.splitext(urdf_file)[0]

        # isaacsim.asset.importer.urdf (Isaac Sim 4.2+):
        #   parse_urdf(root, filename, config) → UrdfRobot
        #   import_robot(assetRoot, assetName, robot, config, stage, getRoot) → str
        #
        # omni.importer.urdf / omni.isaac.urdf (older):
        #   import_robot(destPrimPath, urdfFilePath, config)
        if hasattr(urdf_interface, "parse_urdf"):
            # isaacsim.asset.importer.urdf (Isaac Sim 4.2+)
            # import_robot places the robot at /<assetName> in the active stage
            # and returns the articulation root prim path when getArticulationRoot=True.
            robot_model = urdf_interface.parse_urdf(urdf_dir, urdf_file, cfg)
            prim_path = urdf_interface.import_robot(
                urdf_dir,     # assetRoot  — where helper USD files are written
                urdf_name,    # assetName  — base name; robot lands at /<assetName>
                robot_model,  # UrdfRobot
                cfg,          # ImportConfig
                "",           # stage path (empty = current active stage)
                True,         # getArticulationRoot — return the prim path
            )
            # Fallback: if the return value is empty/None, derive it from assetName
            if not prim_path:
                prim_path = f"/{urdf_name}"
        else:
            urdf_interface.import_robot(ROBOT_PRIM_PATH, urdf_path, cfg)
            prim_path = ROBOT_PRIM_PATH

        print(f"[urdf] Robot imported → {prim_path}")
        return prim_path

    # ── Fallback: omni.kit.asset_converter ───────────────────────────────────
    print("[urdf] No dedicated URDF importer found — using omni.kit.asset_converter")
    return _import_via_asset_converter(urdf_path)


# ── Joint index lookup ────────────────────────────────────────────────────────

def _joint_indices(robot: Articulation, names: list) -> np.ndarray:
    """Return an array of joint DOF indices for the given joint names."""
    dof_names = robot.dof_names           # list of all joint names in USD order
    return np.array([dof_names.index(n) for n in names], dtype=int)


# ── Link prim path lookup ─────────────────────────────────────────────────────

def _find_link_path(stage, robot_prim_path: str, link_name: str) -> str:
    """Return the USD prim path of a named link anywhere under the robot.

    The isaacsim.asset.importer.urdf API returns the articulation *root joint*
    path (e.g. /arm_hand/root_joint) from import_robot(), not the top-level
    xform.  Link prims live one level up (e.g. /arm_hand/palm_link), so we
    cannot simply append the link name to robot_prim_path.  Instead we walk
    up to the parent and then search downward.
    """
    from pxr import Usd

    # Strategy 1: direct child of robot_prim_path (older importers)
    candidate = f"{robot_prim_path}/{link_name}"
    if stage.GetPrimAtPath(candidate).IsValid():
        return candidate

    # Strategy 2: child of parent (isaacsim 4.2+ articulation root is a joint)
    robot_prim = stage.GetPrimAtPath(robot_prim_path)
    if robot_prim.IsValid():
        parent_path = str(robot_prim.GetParent().GetPath())
        candidate = f"{parent_path}/{link_name}"
        if stage.GetPrimAtPath(candidate).IsValid():
            return candidate

    # Strategy 3: exhaustive stage search (slow, last resort)
    for prim in stage.Traverse():
        if prim.GetName() == link_name:
            return str(prim.GetPath())

    raise RuntimeError(
        f"Could not find link '{link_name}' in stage. "
        f"Check that the URDF contains a link named '{link_name}'."
    )


# ── Block physics material (rigid: high friction, no bounce) ──────────────────

def _apply_block_physics_material(stage) -> None:
    """Rigid high-friction material for the block.

    Compliant contact removed — it replaced PhysX's hard collision wall with
    a spring that allowed penetration by design, making tunnelling worse even
    with CCD enabled.  Rigid contact gives an immediate hard stop.
    """
    mat_path = "/World/BlockPhysicsMat"
    mat_prim = stage.DefinePrim(mat_path, "Material")

    phys_mat = UsdPhysics.MaterialAPI.Apply(mat_prim)
    phys_mat.CreateStaticFrictionAttr().Set(1.0)
    phys_mat.CreateDynamicFrictionAttr().Set(0.9)
    phys_mat.CreateRestitutionAttr().Set(0.0)   # no bounce

    block_prim = stage.GetPrimAtPath(BLOCK_PRIM_PATH)
    if block_prim.IsValid():
        binding = UsdShade.MaterialBindingAPI.Apply(block_prim)
        binding.Bind(
            UsdShade.Material(mat_prim),
            bindingStrength=UsdShade.Tokens.weakerThanDescendants,
            materialPurpose="physics",
        )
        print("[block] Rigid high-friction material applied.")
    else:
        print(f"[warn] Block prim not found at {BLOCK_PRIM_PATH} — material skipped.")


# ── Block CCD + contact offset ───────────────────────────────────────────────

def _enable_block_ccd(stage) -> None:
    """Enable Continuous Collision Detection and widen the contact envelope
    on the red block so it cannot tunnel through finger geometry.

    Why tunneling happens
    ─────────────────────
    PhysX discrete collision detection checks for overlap only at the start
    of each timestep.  A small, light block that accelerates quickly (e.g.
    when a finger pushes it) can travel further than its own diameter in one
    1/60 s frame and end up on the other side of a finger link — the solver
    never sees the penetration.

    CCD fixes this by sweeping the block's trajectory between frames and
    detecting any surface it crosses mid-step.

    contactOffset widens the "halo" around the block's collision shape.
    A larger halo means PhysX generates contact pairs earlier, before actual
    overlap, giving the solver more time to build restoring forces.
    """
    block_prim = stage.GetPrimAtPath(BLOCK_PRIM_PATH)
    if not block_prim.IsValid():
        print(f"[warn ] Block prim not found — CCD skipped.")
        return

    # Enable CCD on the rigid body
    rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(block_prim)
    rb_api.CreateEnableCCDAttr().Set(True)

    # Widen contact offset so contacts are generated before overlap occurs.
    # 4 mm halo on a 3 cm cube gives the solver early warning.
    col_api = PhysxSchema.PhysxCollisionAPI.Apply(block_prim)
    col_api.CreateContactOffsetAttr().Set(0.004)   # metres
    col_api.CreateRestOffsetAttr().Set(0.001)       # metres

    print("[block] CCD enabled, contactOffset=4 mm.")


# ── Hand joint drive softening ────────────────────────────────────────────────

def _soften_hand_drives(stage) -> None:
    """Lower the position-drive stiffness on the 8 hand joints after URDF import.

    The URDF importer stamps all joints with default_drive_strength = 1e4 Nm/rad,
    which is correct for the arm (needed for precise IK tracking) but far too
    stiff for the fingers.  At 1e4 Nm/rad the finger actuators overpower the
    block's contact spring and tunnel straight through it.

    Reducing the hand drives to 100 Nm/rad means a 0.05 rad position error
    produces ~5 Nm of torque → ~100 N at the fingertip.  The block's contact
    spring (10 000 N/m) then deflects ~1 cm under that load — visibly compliant
    without full interpenetration.

    This must be called after world.reset() so the joint prims are finalised.
    """
    hand_joint_set = set(HAND_JOINT_NAMES)
    found = []
    for prim in stage.Traverse():
        if prim.GetName() in hand_joint_set:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateStiffnessAttr().Set(500.0)   # Nm/rad — firm grip, still yields slightly
            drive.CreateDampingAttr().Set(50.0)      # Nm·s/rad
            found.append(prim.GetName())
    if found:
        print(f"[hand ] Softened drives on: {sorted(found)}")
    else:
        print("[warn ] No hand joint prims found in stage — drive softening skipped.")


# ── Block colour helper (replaces RViz marker colour changes) ─────────────────

def _set_block_color(stage, rgb: tuple):
    """Change the block's diffuse colour (red=on_table, orange=in_hand, green=in_bin)."""
    shader_path = f"{BLOCK_PRIM_PATH}/Looks/RedMaterial/Shader"
    if not is_prim_path_valid(shader_path):
        return   # block was added programmatically, no shader prim to update
    prim = stage.GetPrimAtPath(shader_path)
    if prim:
        attr = prim.GetAttribute("inputs:diffuseColor")
        if attr:
            attr.Set(Gf.Vec3f(*rgb))


# ── Motion execution helpers ──────────────────────────────────────────────────

_JOINT_TOL      = 0.015  # rad — "close enough" threshold
_ARM_MOVE_STEPS = 120    # sim steps to interpolate each arm waypoint (~2 s at 60 Hz)
_GRIP_STEPS     = 180    # sim steps to open/close fingers (~3 s at 60 Hz)
                         # Slower closure keeps fingertip velocity low at first
                         # contact so the block isn't knocked away by the impulse.
_PAUSE_STEPS    = 90     # sim steps to pause at key moments (~1.5 s)


def _step_n(world: World, n: int) -> None:
    """Step the simulation forward n frames."""
    for _ in range(n):
        world.step(render=True)


def _arm_to(world: World, robot: Articulation,
            arm_indices: np.ndarray, waypoint: tuple, label: str,
            arm_target: list = None):
    """Smoothly interpolate arm joints over _ARM_MOVE_STEPS frames.

    If arm_target is provided it is used directly instead of solving IK,
    allowing callers to override specific joints (e.g. wrist_flex for palm-down).
    """
    print(f"[arm ] {label} → {waypoint}")
    targets = np.array(arm_target if arm_target is not None else _solve_arm(*waypoint), dtype=float)
    start   = robot.get_joint_positions()[arm_indices].copy()
    full    = robot.get_joint_positions().copy()

    for i in range(1, _ARM_MOVE_STEPS + 1):
        alpha         = i / _ARM_MOVE_STEPS
        full[arm_indices] = start + alpha * (targets - start)
        robot.set_joint_positions(full)
        world.step(render=True)

    print(f"[arm ] {label} done")


def _grip(world: World, robot: Articulation,
          hand_indices: np.ndarray, positions: list, label: str):
    """Smoothly interpolate hand joints over _GRIP_STEPS frames."""
    print(f"[grip] {label}")
    targets = np.array(positions, dtype=float)
    start   = robot.get_joint_positions()[hand_indices].copy()
    full    = robot.get_joint_positions().copy()

    for i in range(1, _GRIP_STEPS + 1):
        alpha              = i / _GRIP_STEPS
        full[hand_indices] = start + alpha * (targets - start)
        robot.set_joint_positions(full)
        world.step(render=True)


# ── RMPflow (Isaac cuMotion) setup ────────────────────────────────────────────

_RMPFLOW_MAX_STEPS = 400   # max frames to wait for convergence
_RMPFLOW_POS_TOL   = 0.03  # metres — "close enough" for Cartesian target
_RMPFLOW_JPOS_TOL  = 0.05  # rad   — "close enough" for cspace (home) target


def _setup_rmpflow(robot: Articulation, obstacle_prim, urdf_path: str):
    """Create RmpFlow + ArticulationMotionPolicy for obstacle-aware arm planning.

    The RmpFlow instance is configured with:
    - robot descriptor (cspace = 5 arm joints)
    - rmpflow tuning config
    - the scene obstacle registered as a static cuboid

    Returns:
        (RmpFlow, ArticulationMotionPolicy)
    """
    import os
    config_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config"
    )
    rmpflow = RmpFlow(
        robot_description_path = os.path.join(config_dir, "arm_hand_robot_descriptor.yaml"),
        urdf_path               = urdf_path,
        rmpflow_config_path     = os.path.join(config_dir, "arm_hand_rmpflow_config.yaml"),
        end_effector_frame_name = "palm_link",
        maximum_substep_size    = 1.0 / 300.0,   # ≈0.00333 s
    )
    # Robot base is at world origin
    rmpflow.set_robot_base_pose(
        robot_position    = np.array([0.0, 0.0, 0.0]),
        robot_orientation = np.array([1.0, 0.0, 0.0, 0.0]),  # w,x,y,z identity
    )
    # Register the obstacle cuboid so RMPflow avoids it reactively.
    # add_cuboid() is used directly since add_obstacle() dispatches based on
    # isinstance checks that need the object to come from isaacsim.core.api.objects.
    if obstacle_prim is not None:
        added = rmpflow.add_cuboid(obstacle_prim, static=True)
        print(f"[rmp ] Obstacle registered: {added}")

    articulation_policy = ArticulationMotionPolicy(
        robot_articulation  = robot,
        motion_policy       = rmpflow,
        default_physics_dt  = 1.0 / 60.0,
    )
    print("[rmp ] RMPflow ready (obstacle-aware return-home enabled)")
    return rmpflow, articulation_policy


def _arm_home_rmpflow(
    world: World,
    robot: Articulation,
    rmpflow: RmpFlow,
    articulation_policy: ArticulationMotionPolicy,
    arm_indices: np.ndarray,
    home_q: list,
    label: str,
):
    """Move arm to ARM_HOME joint positions using RMPflow (obstacle-aware).

    Sets a cspace attractor (joint-space target) and steps the simulation
    until all arm joints converge within _RMPFLOW_JPOS_TOL rad.
    RMPflow repels the arm from registered obstacles during the motion.
    """
    print(f"[rmp ] {label}")
    home_np = np.array(home_q, dtype=np.float64)

    # Clear any previous Cartesian target; RMPflow will use the cspace target.
    rmpflow.set_end_effector_target(None, None)
    rmpflow.set_cspace_target(home_np)

    for step in range(_RMPFLOW_MAX_STEPS):
        rmpflow.update_world()
        articulation_policy.move()
        world.step(render=True)

        # Check convergence on arm joints only
        cur_q = robot.get_joint_positions()
        if cur_q is not None:
            err = np.max(np.abs(cur_q[arm_indices] - home_np))
            if err < _RMPFLOW_JPOS_TOL:
                break

    print(f"[rmp ] {label} done (step={step + 1})")


def _arm_to_rmpflow_cartesian(
    world:               "World",
    robot:               "Articulation",
    rmpflow:             "RmpFlow",
    articulation_policy: "ArticulationMotionPolicy",
    target_pos:          tuple,
    arm_indices:         np.ndarray,
    label:               str,
    target_orient:       "np.ndarray | None" = None,
    max_steps:           int   = _RMPFLOW_MAX_STEPS,
    vel_tol:             float = 5e-4,
    settle_frames:       int   = 15,
    min_steps:           int   = 150,
) -> None:
    """Move the end-effector to target_pos using RMPflow (obstacle-aware).

    target_orient: optional quaternion (w,x,y,z) for the end-effector orientation.
    When None, RMPflow uses position-only and picks the best joint config freely.
    When provided, RMPflow enforces both position and orientation simultaneously —
    this is the correct way to control palm facing direction.

    min_steps: convergence checking is suppressed for this many steps so the arm
    has time to start moving before the velocity-settle check can fire.  The
    old hardcoded threshold (step > 20) fired while the arm was still static at
    the home pose, causing a false-converged exit after ~26 steps.
    """
    print(f"[rmp ] {label} → {target_pos}")
    t_pos   = np.array(target_pos, dtype=np.float64)
    t_quat  = np.array(target_orient, dtype=np.float64) if target_orient is not None else None
    rmpflow.set_end_effector_target(t_pos, t_quat)

    prev_q      = robot.get_joint_positions()
    settled     = 0

    for step in range(max_steps):
        rmpflow.update_world()
        articulation_policy.move()
        world.step(render=True)

        cur_q = robot.get_joint_positions()
        if cur_q is not None and prev_q is not None and step >= min_steps:
            delta = np.max(np.abs(cur_q[arm_indices] - prev_q[arm_indices]))
            if delta < vel_tol:
                settled += 1
                if settled >= settle_frames:
                    break
            else:
                settled = 0
        if cur_q is not None:
            prev_q = cur_q

    print(f"[rmp ] {label} done (step={step + 1})")


# ── Pick-and-place sequence ────────────────────────────────────────────────────

def run_sequence(world: World, robot: Articulation,
                 rmpflow: RmpFlow, articulation_policy: ArticulationMotionPolicy,
                 stage, block_pos: tuple, bin_pos: tuple, obstacle_pos: tuple):
    """Execute the pick-and-place sequence.

    Steps 2 (descent) and 6 use RMPflow Cartesian tracking for obstacle-aware motion.
    The pre-grasp hover above the block is skipped; the arm descends directly.
    The grasp planner selects the best approach direction and wrist angle.
    Grasping is performed by closing the finger joints against the block (PhysX).
    """

    wp       = _waypoints(block_pos, bin_pos)
    arm_idx  = _joint_indices(robot, ARM_JOINT_NAMES)
    hand_idx = _joint_indices(robot, HAND_JOINT_NAMES)

    # ── Grasp planning ────────────────────────────────────────────────────────
    # Select the best reachable approach given the block and obstacle positions.
    grasp = plan_grasp(block_pos, obstacle_pos)

    print("\n=== Pick-and-Place Sequence START ===")
    print(f"  Block     : {wp['block_pos']}")
    print(f"  Bin       : {wp['bin_pos']}")
    print(f"  Grasp plan: {grasp.label}  wrist_rot={math.degrees(grasp.wrist_rot):.0f}°\n")

    # 1 ── open hand (pre_grasp_fingers from planner, fallback to GRIPPER_OPEN)
    pre_fingers  = grasp.pre_grasp_fingers or GRIPPER_OPEN
    wrap_fingers = grasp.grasp_fingers     or GRIPPER_SURROUND
    print(f"[grasp] approach   : {grasp.label}")
    print(f"[grasp] pre_fingers: {pre_fingers}")
    _grip(world, robot, hand_idx, pre_fingers, "Opening fingers")

    # 2 ── Descent via analytic IK.
    # RMPflow Cartesian control repeatedly drove wrist_flex to the wrong sign
    # (+1.56 instead of −1.41), stalling the arm far above the target regardless
    # of step budget, gain tuning, or cspace hints.  The descent is a straight
    # Cartesian move with no obstacles on the path — exactly the case analytic
    # IK handles deterministically.  RMPflow is reserved for step 6 (carry to
    # bin) where reactive obstacle avoidance is actually needed.
    #
    # grasp.arm_joints already has wrist_rot baked in (index 4) by the planner,
    # so we pass it as arm_target to avoid re-solving IK (which hardcodes
    # wrist_rot=0° and causes the karate-chop orientation).
    _arm_to(world, robot, arm_idx, grasp.grasp_pos, "Descending to grasp (analytic IK)",
            arm_target=grasp.arm_joints)

    # 3b ── wait for physics to settle before wrapping fingers
    _step_n(world, _PAUSE_STEPS)

    # 3c ── surround: fingers curl around the block, thumb opposes
    _grip(world, robot, hand_idx, wrap_fingers, "Surrounding block")
    # Let all contacts establish before the final squeeze — prevents the
    # fast-closing fingers from hitting the block and knocking it away.
    _step_n(world, _PAUSE_STEPS * 2)

    # 4 ── close fingers onto the block
    _grip(world, robot, hand_idx, GRIPPER_CLOSED, "Closing fingers on block")
    # Let PhysX build contact / friction forces before lifting.
    _step_n(world, _PAUSE_STEPS)
    _set_block_color(stage, (0.9, 0.6, 0.1))   # orange = in hand

    # 5 ── lift straight up (analytic IK — vertical, no obstacle risk) ───────
    _arm_to(world, robot, arm_idx, wp['lift_point'], "Lifting block")
    _step_n(world, _PAUSE_STEPS)

    # 6 ── carry to above bin (RMPflow — may sweep past obstacle) ─────────────
    _arm_to_rmpflow_cartesian(
        world, robot, rmpflow, articulation_policy,
        wp['above_bin'], arm_idx, "Carrying to bin (RMPflow)",
    )
    _step_n(world, _PAUSE_STEPS)

    # 7 ── lower into bin (analytic IK — straight down into bin) ──────────────
    _arm_to(world, robot, arm_idx, wp['drop_point'], "Lowering into bin")
    _step_n(world, _PAUSE_STEPS)

    # 8 ── open fingers to release block ──────────────────────────────────────
    _grip(world, robot, hand_idx, GRIPPER_OPEN, "Opening fingers — releasing block")
    _set_block_color(stage, (0.2, 0.9, 0.2))   # green = in bin
    # Let block settle in the bin
    _step_n(world, _PAUSE_STEPS)

    # 9 ── return home via RMPflow (obstacle-aware, no hardcoded via-points)
    # RMPflow reactively repels the arm from the registered obstacle while
    # driving all 5 arm joints to ARM_HOME in cspace.
    _arm_home_rmpflow(
        world, robot, rmpflow, articulation_policy,
        arm_idx, ARM_HOME, "Return home (RMPflow)"
    )

    print("\n=== Pick-and-Place Sequence COMPLETE ===\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import os

    # ── World ─────────────────────────────────────────────────────────────────
    world = World(stage_units_in_meters=1.0, physics_dt=1.0/60.0)
    world.scene.add_default_ground_plane(prim_path=GROUND_PATH)

    stage = omni.usd.get_context().get_stage()

    # ── Robot ─────────────────────────────────────────────────────────────────
    urdf_path = os.path.abspath(args_cli.urdf)
    if not os.path.exists(urdf_path):
        sys.exit(f"[error] URDF not found: {urdf_path}\n"
                 "Pass the correct path with --urdf /path/to/arm_hand.urdf")

    robot_prim_path = _import_robot_urdf(urdf_path)
    robot = world.scene.add(
        Articulation(prim_path=robot_prim_path, name="arm_hand"))

    # ── Table under the block (static support surface) ───────────────────────
    _CUBE_HALF = 0.025                               # half of 5 cm cube
    block_bottom   = args_cli.block_z - _CUBE_HALF
    table_height   = max(block_bottom, 0.01)         # must be > 0
    table_centre_z = table_height / 2.0
    if block_bottom > 0.005:                         # only add table if block is elevated
        world.scene.add(
            FixedCuboid(
                prim_path = "/World/block_table",
                name      = "block_table",
                position  = np.array([args_cli.block_x, args_cli.block_y, table_centre_z]),
                scale     = np.array([0.30, 0.30, table_height]),
                color     = np.array([0.6, 0.5, 0.3]),
            )
        )

    # ── Red block (dynamic rigid body) ────────────────────────────────────────
    block = world.scene.add(
        DynamicCuboid(
            prim_path  = BLOCK_PRIM_PATH,
            name       = "red_block",
            position   = np.array([args_cli.block_x, args_cli.block_y, args_cli.block_z]),
            scale      = np.array([0.05, 0.05, 0.05]),   # 5 cm cube
            color      = np.array([0.9, 0.1, 0.1]),
            mass       = 0.02,
        )
    )
    _apply_block_physics_material(stage)   # sponge material
    _enable_block_ccd(stage)               # prevent tunnelling through fingers

    # ── Obstacle (static collider) ────────────────────────────────────────────
    # SDF <static>true</static> → FixedCuboid (no RigidBodyAPI → immovable).
    # Centre the obstacle at z = obstacle_z + 0.25 (half the 0.50 m height)
    # so its base aligns with the floor — matching the SDF spawn convention.
    obs_centre_z = args_cli.obstacle_z + 0.25
    world.scene.add(
        FixedCuboid(
            prim_path = OBSTACLE_PATH,
            name      = "obstacle",
            position  = np.array([args_cli.obstacle_x, args_cli.obstacle_y, obs_centre_z]),
            scale     = np.array([0.08, 0.08, 0.50]),
            color     = np.array([0.2, 0.2, 0.8]),
        )
    )

    # ── Bin (visible drop target) ─────────────────────────────────────────────
    bin_wall_h = 0.06   # height of the bin walls
    world.scene.add(
        FixedCuboid(
            prim_path = "/World/bin",
            name      = "bin",
            position  = np.array([args_cli.bin_x, args_cli.bin_y, bin_wall_h / 2]),
            scale     = np.array([0.20, 0.20, bin_wall_h]),
            color     = np.array([0.1, 0.6, 0.1]),
        )
    )

    # ── Reset / physics warm-up ───────────────────────────────────────────────
    world.reset()
    # Set viewport camera so the whole scene is visible (matches arms.py pattern)
    set_camera_view(
        eye    = np.array([1.5, -1.5, 1.5]),
        target = np.array([0.2,  0.2,  0.2]),
    )
    # Step a few frames so PhysX settles and the articulation initialises.
    for _ in range(60):
        world.step(render=True)

    # Lower hand joint drives so fingers yield to block contact instead of
    # tunnelling through.  Must run after reset() + warm-up so joint prims exist.
    _soften_hand_drives(stage)

    # ── RMPflow (Isaac cuMotion) — obstacle-aware arm planning ────────────────
    # Retrieve the FixedCuboid scene object so RMPflow can track its pose.
    obstacle_obj = world.scene.get_object("obstacle")
    rmpflow, articulation_policy = _setup_rmpflow(robot, obstacle_obj, urdf_path)

    # ── Run sequence ──────────────────────────────────────────────────────────
    block_pos    = (args_cli.block_x,    args_cli.block_y,    args_cli.block_z)
    bin_pos      = (args_cli.bin_x,      args_cli.bin_y,      args_cli.bin_z)
    obstacle_pos = (args_cli.obstacle_x, args_cli.obstacle_y, obs_centre_z)

    try:
        run_sequence(world, robot, rmpflow, articulation_policy,
                     stage, block_pos, bin_pos, obstacle_pos)
    except ValueError as exc:
        print(f"[error] IK failure: {exc}")
    except Exception as exc:
        print(f"[error] Sequence failed: {exc}")
        raise

    # ── Keep viewport alive ───────────────────────────────────────────────────
    # Mirrors the original "node stays alive for visualization" behaviour.
    print("Sequence finished — simulation running. Close the window to exit.")
    while simulation_app.is_running():
        world.step(render=True)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
