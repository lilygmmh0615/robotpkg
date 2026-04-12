"""Grasp candidate generation and selection for pick_place_isaac.py.

Given the block pose and scene obstacle pose, generates ranked grasp
candidates and returns the best reachable one for the arm_hand robot.

A GraspCandidate bundles everything run_sequence() needs:
  grasp_pos  — (x, y, z) world position for the palm link at grasp contact
  hover_pos  — (x, y, z) pre-grasp hover (arm arrives here first)
  wrist_rot  — wrist_rotate_joint angle (rad) set before the final descent
  arm_joints — IK solution for grasp_pos (None → unreachable)
  score      — quality metric (higher = better, -1e9 = unreachable)
  label      — human-readable candidate name

Approach families
-----------------
top_down_*  palm descends from directly above the block at four wrist
            rotation offsets (0°, 45°, 90°, 135°). Preferred because the
            SurfaceGripper makes best contact on the top face and straight
            descents rarely clip the obstacle.

side_*      palm approaches horizontally from one of the four cardinal
            directions (+X, -X, +Y, -Y). Used when a top-down approach is
            blocked or scored poorly.

Scoring weights
---------------
+3.0        top-down approach bonus
+≤2.0       obstacle clearance along hover→grasp segment (10 pts/m, capped)
+0.5        wrist_rot ≈ π/2 bonus (matches empirically validated pose)
-1e9        unreachable (arm_joints is None)
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

# ── Arm geometry — must match pick_place_isaac.py ────────────────────────────
L1         = 0.28
L2         = 0.22
SHOULDER_Z = 0.35
HAND_LEN   = 0.19
MAX_REACH  = L1 + L2 - 0.005
MIN_REACH  = abs(L1 - L2) + 0.005

BLOCK_SIZE = 0.05    # metres (cube side length)
_HOVER_Z   = 0.40    # hover height above the table surface
_GRASP_DZ  = 0.0     # palm descends to block top surface; gripper then closes
                     # and fingers curl downward to grip the sides.

# Finger configurations — joint order must match HAND_JOINT_NAMES in pick_place_isaac.py:
# [index_mcp, index_pip, middle_mcp, middle_pip, ring_mcp, ring_pip, thumb_cmc, thumb_mcp]
_FINGERS_OPEN     = [0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]
# ^ fully open, thumb CMC neutral
_FINGERS_SURROUND = [0.40, 0.50, 0.40, 0.50, 0.40, 0.50, 0.0,  1.50]
# ^ generic cage pose

# Clipper-specific presets: wrist_rot=0 puts the three fingers along the
# approach axis (+X face of block).  thumb_cmc=-1.0 rotates the thumb to
# the OPPOSITE face (-X) so fingers and thumb pinch the block from two sides.
_FINGERS_CLIPPER_SURROUND = [0.40, 0.50, 0.40, 0.50, 0.40, 0.50, -1.0, 1.20]
_FINGERS_CLIPPER_CLOSED   = [1.35, 1.15, 1.35, 1.15, 1.35, 1.15, -1.0, 1.57]


# ── Data type ────────────────────────────────────────────────────────────────

@dataclass
class GraspCandidate:
    label:             str
    grasp_pos:         tuple          # (x, y, z) palm position at grasp
    hover_pos:         tuple          # (x, y, z) pre-grasp hover position
    wrist_rot:         float          # wrist_rotate_joint (rad)
    arm_joints:        Optional[list] = None   # IK solution; None = unreachable
    pre_grasp_fingers: Optional[list] = None   # finger pose during descent (wide open)
    grasp_fingers:     Optional[list] = None   # finger pose to surround block before closing
    score:             float = 0.0


# ── Analytic IK (duplicated here so this module is self-contained) ───────────

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _solve_arm(gx: float, gy: float, gz: float) -> Optional[list]:
    """Return [pan, tilt, elbow, wrist_flex, wrist_rot=0] or None if unreachable."""
    pan = math.atan2(gy, gx)
    dx, dy, dz = gx, gy, gz - SHOULDER_Z
    dist = math.sqrt(dx*dx + dy*dy + dz*dz)

    target_reach = dist - HAND_LEN
    if target_reach > L1 + L2:
        return None  # beyond reach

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
    dr      = math.sqrt(gx*gx + gy*gy) - r_wrist
    dz_w    = (gz - SHOULDER_Z) - z_wrist
    approach    = (math.atan2(dr, dz_w)
                   if (abs(dr) > 1e-4 or abs(dz_w) > 1e-4) else phi1+q2)
    wrist_flex  = _clamp(approach - (phi1+q2), -1.5, 1.5)

    return [pan, phi1, q2, wrist_flex, 0.0]


# ── Geometry helpers ─────────────────────────────────────────────────────────

def _segment_to_point_dist(
    seg_start: np.ndarray,
    seg_end:   np.ndarray,
    point:     np.ndarray,
) -> float:
    """Minimum distance from line segment (seg_start→seg_end) to point."""
    seg = seg_end - seg_start
    denom = float(np.dot(seg, seg))
    if denom < 1e-10:
        return float(np.linalg.norm(point - seg_start))
    t = float(np.clip(np.dot(point - seg_start, seg) / denom, 0.0, 1.0))
    closest = seg_start + t * seg
    return float(np.linalg.norm(point - closest))


def _approach_clearance(
    hover_pos:     tuple,
    grasp_pos:     tuple,
    obstacle_pos:  tuple,
    obstacle_half: float,
) -> float:
    """Signed clearance (m) from the hover→grasp segment to the obstacle surface.

    Positive = clear; negative = segment passes through the obstacle.
    """
    ps  = np.array(hover_pos,    dtype=float)
    pe  = np.array(grasp_pos,    dtype=float)
    ob  = np.array(obstacle_pos, dtype=float)
    return _segment_to_point_dist(ps, pe, ob) - obstacle_half


# ── Candidate generation ─────────────────────────────────────────────────────

def generate_candidates(
    block_pos:     tuple,
    obstacle_pos:  tuple,
    obstacle_half: float = 0.06,
) -> List[GraspCandidate]:
    """Return all grasp candidates (reachable or not) for the given scene.

    Args:
        block_pos:     (x, y, z) centre of the block (bottom face at z).
        obstacle_pos:  (x, y, z) centre of the obstacle cuboid.
        obstacle_half: half-width of the obstacle for clearance scoring (m).

    Returns:
        List of GraspCandidate with arm_joints=None for unreachable ones.
    """
    bx, by, bz = block_pos
    block_top   = bz + BLOCK_SIZE / 2
    candidates  = []

    # ── Clipper candidate (highest priority) ─────────────────────────────
    # wrist_rot=0: fingers align with the arm approach axis (+X for a block
    # in front of the robot).  thumb_cmc=-1.0 rotates the thumb to the
    # OPPOSITE face so the hand pinches like a clip rather than wrapping.
    # Scored at +20 so it always beats the generic top-down candidates.
    clip_ik = _solve_arm(bx, by, block_top + _GRASP_DZ)
    if clip_ik is not None:
        clip_ik    = list(clip_ik)
        clip_ik[4] = 0.0
    candidates.append(GraspCandidate(
        label             = "clipper",
        grasp_pos         = (bx, by, block_top + _GRASP_DZ),
        hover_pos         = (bx, by, _HOVER_Z),
        wrist_rot         = 0.0,
        arm_joints        = clip_ik,
        pre_grasp_fingers = list(_FINGERS_OPEN),
        grasp_fingers     = list(_FINGERS_CLIPPER_SURROUND),
    ))

    # ── Top-down family ───────────────────────────────────────────────────
    # Try four wrist orientations so the scorer can pick the one that keeps
    # fingers spanning across the block (power grasp) rather than along the
    # approach axis (karate chop).  The IK solution is solved once and then
    # wrist_rot is overwritten so the stored arm_joints already include the
    # planned rotation — run_sequence() can pass them directly as arm_target.
    for wrist_deg in (0, 45, 90, 135):
        wr    = math.radians(wrist_deg)
        gpos  = (bx, by, block_top + _GRASP_DZ)
        hpos  = (bx, by, _HOVER_Z)
        ik    = _solve_arm(*gpos)
        if ik is not None:
            ik    = list(ik)
            ik[4] = wr   # bake the planned wrist_rotate_joint into the solution
        candidates.append(GraspCandidate(
            label             = f"top_down_{wrist_deg}",
            grasp_pos         = gpos,
            hover_pos         = hpos,
            wrist_rot         = wr,
            arm_joints        = ik,
            pre_grasp_fingers = list(_FINGERS_OPEN),
            grasp_fingers     = list(_FINGERS_SURROUND),
        ))

    # ── Side-approach family (horizontal) ────────────────────────────────
    # Palm arrives at block-centre height from outside the block face.
    side_standoff = BLOCK_SIZE / 2 + 0.05   # 5 cm outside block face
    side_z        = block_top                # contact at block top edge

    for label, gpos, hpos, wr in (
        ("+X",
         (bx + side_standoff, by,              side_z),
         (bx + _HOVER_Z,      by,              _HOVER_Z),
         0.0),
        ("-X",
         (bx - side_standoff, by,              side_z),
         (bx - _HOVER_Z,      by,              _HOVER_Z),
         math.pi),
        ("+Y",
         (bx,                 by + side_standoff, side_z),
         (bx,                 by + _HOVER_Z,      _HOVER_Z),
         math.pi / 2),
        ("-Y",
         (bx,                 by - side_standoff, side_z),
         (bx,                 by - _HOVER_Z,      _HOVER_Z),
         -math.pi / 2),
    ):
        ik = _solve_arm(*gpos)
        if ik is not None:
            ik    = list(ik)
            ik[4] = wr
        candidates.append(GraspCandidate(
            label             = f"side_{label}",
            grasp_pos         = gpos,
            hover_pos         = hpos,
            wrist_rot         = wr,
            arm_joints        = ik,
            pre_grasp_fingers = list(_FINGERS_OPEN),
            grasp_fingers     = list(_FINGERS_SURROUND),
        ))

    return candidates


# ── Scoring ──────────────────────────────────────────────────────────────────

def score_candidates(
    candidates:    List[GraspCandidate],
    obstacle_pos:  tuple,
    obstacle_half: float = 0.06,
) -> List[GraspCandidate]:
    """Assign scores and return candidates sorted best-first.

    Scoring (additive):
        -1e9   unreachable
        +3.0   top-down approach
        +≤2.0  clearance along hover→grasp path (10 pts/m, capped at 2)
        +0.5   wrist_rot near π/2 (empirically best for this robot)
    """
    for c in candidates:
        if c.arm_joints is None:
            c.score = -1e9
            continue

        score = 0.0

        if c.label == "top_down_90":
            score += 20.0          # best empirical result: top-down, wrist 90°
        elif c.label == "clipper":
            score += 10.0          # kept as fallback
        elif c.label.startswith("top_down"):
            score += 8.0

        clr    = _approach_clearance(c.hover_pos, c.grasp_pos,
                                     obstacle_pos, obstacle_half)
        score += min(clr * 10.0, 2.0)

        c.score = score

    return sorted(candidates, key=lambda c: c.score, reverse=True)


# ── Public entry point ────────────────────────────────────────────────────────

def plan_grasp(
    block_pos:     tuple,
    obstacle_pos:  tuple,
    obstacle_half: float = 0.06,
) -> GraspCandidate:
    """Select and return the best reachable grasp candidate.

    Args:
        block_pos:     (x, y, z) block centre (bottom face at z).
        obstacle_pos:  (x, y, z) obstacle centre in world frame.
        obstacle_half: obstacle half-width for clearance geometry (m).

    Returns:
        The highest-scoring reachable GraspCandidate.

    Raises:
        RuntimeError: if no reachable candidate exists.
    """
    candidates = generate_candidates(block_pos, obstacle_pos, obstacle_half)
    ranked     = score_candidates(candidates, obstacle_pos, obstacle_half)

    print("[grasp_planner] Candidate ranking:")
    for c in ranked[:5]:
        status = f"score={c.score:.2f}" if c.arm_joints is not None else "unreachable"
        print(f"  {c.label:<20} {status}")

    for c in ranked:
        if c.arm_joints is not None:
            print(
                f"[grasp_planner] → {c.label}  score={c.score:.2f}"
                f"  grasp={tuple(round(v, 3) for v in c.grasp_pos)}"
                f"  wrist_rot={math.degrees(c.wrist_rot):.0f}°"
            )
            return c

    raise RuntimeError(
        f"No reachable grasp for block={block_pos}, obstacle={obstacle_pos}"
    )
