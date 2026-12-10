"""Grasp, threading and collider geometry for the KUKA mug and tree.

Use mug_goal(tree_pos, tree_quat) for the scripted seat pose. Positions are
metres in iiwa_link_0, quaternions wxyz. Geometry supplies signed margins;
the native task measures physical contact and owns the final success event.
"""

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from clab.cell.workspace import TABLE_Z
from clab.expert import top_down
from clab.rl.task_geometry import (
    _minimum_piece_gap,
    _rest_margins,
    part_boxes_on,
    quat_matrix,
    straight_through_gate,
    yaw_of,
)
from clab.tasks.mug_hang import task as mug

_BRANCH_MIDPOINT = tuple(
    (i + o) / 2 for i, o in zip(mug.BRANCH_INNER, mug.BRANCH_OUTER, strict=True)
)
_STRICT_PLACEMENT = ("x", "y", "height")


def mug_grasp_pose(mug_pos, mug_quat, tree_quat):
    """Pinch the wall opposite the handle, choosing the expert's J7-safe jaw orientation."""
    rot = quat_matrix(mug_quat)
    tree_yaw = yaw_of(quat_matrix(tree_quat))
    delta = torch.remainder(tree_yaw - yaw_of(rot) + torch.pi, 2 * torch.pi) - torch.pi
    yaw = tree_yaw - delta
    yaw = torch.where(yaw.abs() > mug.MAX_GRASP_YAW, yaw - yaw.sign() * torch.pi, yaw)
    return mug_pos + rot @ mug_pos.new_tensor(mug.GRASP), top_down(yaw)


def mug_goal(tree_pos, tree_quat, *, hole_x=mug.HANG_X, drop=mug.SEAT_DROP, over=0.0):
    """Expert mug root pose: place the hole on the branch, lower to seat, or lift for carry."""
    rot = quat_matrix(tree_quat)
    offset = tree_pos.new_tensor((hole_x, -mug.HOLE[1], mug.BRANCH_Z - drop - mug.HOLE[2]))
    return tree_pos + rot @ offset + tree_pos.new_tensor((0.0, 0.0, over)), rot


def handle_to_hang_target(mug_pos, mug_quat, tree_pos, tree_quat):
    """Tree-frame vector from the handle anchor to the interior midpoint of the branch."""
    handle = mug_pos + quat_apply(
        mug_quat, mug_pos.new_tensor(mug.HANDLE_ANCHOR).expand_as(mug_pos)
    )
    return tree_pos.new_tensor(_BRANCH_MIDPOINT) - quat_apply_inverse(tree_quat, handle - tree_pos)


def handle_geometry(mug_pos, mug_quat, tree_pos, tree_quat):
    """Native radial distance, unclamped projection (metres), signed alignment with mug x."""

    def in_mug(point):
        offset = quat_apply(tree_quat, tree_pos.new_tensor(point).expand_as(tree_pos))
        return quat_apply_inverse(mug_quat, tree_pos + offset - mug_pos)

    inner, outer = in_mug(mug.BRANCH_INNER), in_mug(mug.BRANCH_OUTER)
    direction = (outer - inner) / mug.BRANCH_LENGTH
    anchor = mug_pos.new_tensor(mug.HANDLE_ANCHOR)
    projection = ((anchor - inner) * direction).sum(-1)
    closest = inner + projection.clamp(0, mug.BRANCH_LENGTH)[:, None] * direction
    return (anchor - closest).norm(dim=-1), projection, direction[:, 0]


def mug_placement_margins(mug_pos, mug_quat, tree_pos, tree_quat):
    """Native envelope in the tree frame, table-height lower bound, and finite branch engagement."""
    relative = quat_apply_inverse(tree_quat, mug_pos - tree_pos)
    radial, projection, alignment = handle_geometry(mug_pos, mug_quat, tree_pos, tree_quat)
    return dict(
        x=mug.ROOT_BOX[0] - relative[:, 0].abs(),
        y=mug.ROOT_BOX[1] - relative[:, 1].abs(),
        height=mug_pos[:, 2] - (TABLE_Z + mug.MIN_HEIGHT),
        radial=mug.HANDLE_RADIAL - radial,
        inner=projection + mug.PROJECTION_MARGIN,
        outer=(mug.BRANCH_LENGTH + mug.PROJECTION_MARGIN) - projection,
        alignment=alignment - mug.MIN_ALIGNMENT,
    )


def mug_success_margins(mug_pos, mug_quat, tree_pos, tree_quat, linear_vel, angular_vel):
    return {
        **mug_placement_margins(mug_pos, mug_quat, tree_pos, tree_quat),
        **_rest_margins(linear_vel, angular_vel),
    }


def mug_landed(mug_pos, mug_quat, tree_pos, tree_quat):
    margins = mug_placement_margins(mug_pos, mug_quat, tree_pos, tree_quat)
    return torch.stack(
        [value > 0 if key in _STRICT_PLACEMENT else value >= 0 for key, value in margins.items()],
        -1,
    ).all(-1)


def mug_between_pads(jaws, mug_pos, mug_quat):
    """Straight-through material gate: the opposing pad midpoint lies in a mug collider box."""
    centre, half, orient = part_boxes_on("mug_hang", "mug", mug_pos)
    midpoint = quat_apply_inverse(mug_quat, jaws.mean(dim=1) - mug_pos)
    local = (orient.mT @ (midpoint[:, None] - centre).unsqueeze(-1)).squeeze(-1)
    # Separate convex pieces preserve the hollow cup and the handle opening.
    margin = (half - local.abs()).amin(-1).amax(-1)
    return straight_through_gate(margin >= 0, margin, 0.002)


def mug_pad_grasp(pads, mug_pos, mug_quat):
    """Material lies between the jaws and at least one pad on each jaw is within 1 mm."""
    pos, rot, half = pads
    jaws = pos.reshape(-1, 2, 2, 3).mean(dim=2)
    between = mug_between_pads(jaws, mug_pos, mug_quat)
    mug_pose = mug_pos, quat_matrix(mug_quat)
    mug_boxes = part_boxes_on("mug_hang", "mug", mug_pos)
    for side in (slice(0, 2), slice(2, 4)):
        gap = _minimum_piece_gap((pos[:, side], rot[:, side], half[side]), mug_pose, mug_boxes)
        between = between * straight_through_gate(gap <= 0.001, 0.001 - gap, 0.002)
    return between


def mug_contact_margins(mug_pos, mug_quat, tree_pos, tree_quat, hand_boxes):
    """Tree support within 1 mm and strict 1 mm clearance of every moving hand collider.

    The two tree boxes and its bolted-on branch are exact. Each compiled convex
    mug piece and moving finger mesh uses its own oriented enclosing box.
    """
    mug_boxes = part_boxes_on("mug_hang", "mug", mug_pos)
    tree = part_boxes_on("mug_hang", "tree", tree_pos)
    branch = part_boxes_on("mug_hang", "branch", tree_pos)
    centre, half, orient = (torch.cat(pair) for pair in zip(tree, branch, strict=True))
    rot = quat_matrix(tree_quat)
    tree_boxes = tree_pos[:, None] + centre @ rot.mT, rot[:, None] @ orient, half
    mug_pose = mug_pos, quat_matrix(mug_quat)
    support_gap = _minimum_piece_gap(tree_boxes, mug_pose, mug_boxes)
    release_gap = _minimum_piece_gap(hand_boxes, mug_pose, mug_boxes)
    return dict(supported=0.001 - support_gap, released=release_gap - 0.001)
