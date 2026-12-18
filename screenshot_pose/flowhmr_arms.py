"""Reconstruct articulated directions on supported character rigs."""

import math
import statistics
from types import SimpleNamespace

import bpy
from mathutils import Euler, Matrix, Vector
from . import finger_pose, foot_pose, orientation, orientation_math, retarget


def angle(a, b):
    return math.degrees(a.angle(b))


def hand_observation(source, to_target, prefix):
    bones = source.pose.bones
    points = [to_target @ bones[prefix + "Hand"].head]
    for finger in finger_pose.FINGERS:
        name = prefix + "Hand" + finger.title()
        points.extend(to_target @ bones[f"{name}{i}"].head for i in (1, 2, 3))
        tip = bones.get(f"{name}3_end")
        points.append(to_target @ (tip.head if tip else bones[f"{name}3"].tail))
    across = points[5] - points[17]
    forward = (points[5] + points[17]) * 0.5 - points[0]
    return dict(world=[list(point) for point in points],
                frame=orientation_math.frame(across, forward).tolist(), confidence=1.0)


def align_direction(control, child, direction):
    delta = (child.head - control.head).rotation_difference(direction)
    rotation = delta @ control.matrix.to_quaternion()
    retarget._set_rotation(control, retarget._to_local_rotation(control, rotation))


def key_rotation(bone, frame, previous):
    channel = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(
        bone.rotation_mode, "rotation_euler")
    value = getattr(bone, channel)
    old = previous.get(bone.name)
    if old is not None:
        if channel == "rotation_euler":
            value.make_compatible(old)
        elif channel == "rotation_quaternion" and value.dot(old) < 0:
            value.negate()
    previous[bone.name] = tuple(value) if channel == "rotation_axis_angle" else value.copy()
    bone.keyframe_insert(channel, frame=frame, group=bone.name)


def bake_frames(scene, source, target, mapping, start, end, *, floor=None, root_motion=False):
    """Apply pose-space corrections while both FBX and body action are available."""
    sides = {"L": "Left", "R": "Right"}
    settings = SimpleNamespace(
        head_forward="-Y", index_l="", index_r="", pinky_l="", pinky_r="",
        strength=1.0, hand_strength=1.0, orient_hand_l=True, orient_hand_r=True,
        orientation_threshold=.5, auto_finger_curl=True, finger_joints=True,
        hand_native_roll=False, video_batch_updates=True, hand_left="NONE", hand_right="NONE",
    )
    calibration = orientation.calibration(target, mapping, settings)
    if set(calibration["hands"]) != set(sides):
        raise ValueError("Both target palms need wrist, index and pinky reference bones")
    chains = {
        side: tuple(target.pose.bones[mapping[f"{role}.{side}"]]
                    for role in ("upper_arm", "forearm", "hand"))
        for side in sides
    }
    source_chains = {
        side: tuple(source.pose.bones[prefix + name] for name in ("Arm", "ForeArm", "Hand"))
        for side, prefix in sides.items()
    }
    slider = retarget.slider_fk_profile(target)
    if slider:
        for side, prefix in sides.items():
            chains[side + "_leg"] = tuple(target.pose.bones[mapping[f"{role}.{side}"]]
                                          for role in ("thigh", "shin", "foot"))
            source_chains[side + "_leg"] = tuple(source.pose.bones[prefix + part]
                                                 for part in ("UpLeg", "Leg", "Foot"))
    soles = foot_pose.sole_calibration(target, mapping) if slider and floor is not None else {}
    anchors = {side: [Vector(point) for point in data["anchors"]] for side, data in soles.items()}
    conversion = target.matrix_world.inverted() @ source.matrix_world
    source_toes = [source.pose.bones.get(prefix + "ToeBase") for prefix in sides.values()]
    root = target.pose.bones[mapping["hips"]]
    ground = None
    use_ground = set(anchors) == set(sides) and all(source_toes)
    origin = None
    if use_ground or (slider and root_motion):
        samples = []
        root_samples = []
        source_root = source.pose.bones["Hips"]
        root_location = root.location.copy()
        root_axes = root.bone.matrix_local.to_3x3().inverted()
        for frame in range(start, end + 1, 10):
            scene.frame_set(frame)
            root_samples.append(conversion @ source_root.head)
            if use_ground:
                samples.append(min((conversion @ bone.head).z for bone in source_toes))
        origin = Vector((statistics.median(v.x for v in root_samples),
                         statistics.median(v.y for v in root_samples), 0.))
        if samples:
            ground = sorted(samples)[len(samples) // 10]
    previous = {}
    arm_before, arm_after, palm_after = [], [], []
    limited = 0
    hidden = {obj: obj.hide_get() for obj in bpy.context.view_layer.objects if obj.type == "MESH"}
    try:
        for obj in hidden:
            obj.hide_set(True)
        for frame in range(start, end + 1):
            # The input action has one sample per frame. Earlier corrected keys
            # do not change the existing sample at this frame.
            scene.frame_set(frame)
            retarget._update(target)
            observations = {side: hand_observation(source, conversion, prefix) for side, prefix in sides.items()}
            directions = {}
            ankle_rotations = {}
            for side, (upper, forearm, hand) in chains.items():
                shoulder_pt, elbow_pt, wrist_pt = (conversion @ bone.head for bone in source_chains[side])
                first, second = directions[side] = elbow_pt - shoulder_pt, wrist_pt - elbow_pt
                arm_before.extend((angle(forearm.head - upper.head, first), angle(hand.head - forearm.head, second)))
                if side.endswith("_leg"):
                    ankle_rotations[side] = hand.matrix.to_quaternion()
                align_direction(upper, forearm, first)
            retarget._update(target)
            for side, (_, forearm, hand) in chains.items():
                align_direction(forearm, hand, directions[side][1])
            retarget._update(target)
            for side, (_, forearm, hand) in chains.items():
                if side in ankle_rotations:
                    retarget._set_rotation(hand, retarget._to_local_rotation(hand, ankle_rotations[side]))
                    continue
                palm = Matrix(observations[side]["frame"])
                rest_palm = Matrix(calibration["hands"][side]["frame"])
                hand_rest = hand.bone.matrix_local.to_quaternion()
                desired = (palm @ rest_palm.transposed() @ hand_rest.to_matrix()).to_quaternion()
                neutral = (forearm.matrix.to_quaternion()
                           @ forearm.bone.matrix_local.to_quaternion().inverted() @ hand_rest)
                axis = (hand.head - forearm.head).normalized()
                desired, constrained = orientation._clamp_wrist(desired, neutral, axis, math.radians(85))
                limited += constrained
                retarget._set_rotation(hand, retarget._to_local_rotation(hand, desired))
            retarget._update(target)
            if slider:
                solved = {"touched": [], "properties": []}
                for side, prefix in sides.items():
                    points = [Vector(point) for point in observations[side]["world"]]
                    for index, finger in enumerate(finger_pose.FINGERS, 1):
                        bone = target.pose.bones[f"arm finger control {index} {prefix.lower()}"]
                        a, b, c, d = points[1 + (index - 1) * 4: 1 + index * 4]
                        curl = .55 * (b - a).angle(c - b) + .45 * (c - b).angle(d - c)
                        curl = min(math.radians(72), max(0., curl - math.radians(4)))
                        rotation = Euler((curl if finger == "thumb" else -curl, 0., 0.)).to_quaternion()
                        retarget._set_rotation(bone, rotation)
                        solved["touched"].append(bone.name)
                retarget._update(target)
            else:
                solved = finger_pose.apply(target, mapping, settings, {"orientation": {"hands": observations}}, calibration)
                if len(solved["touched"]) != 30:
                    raise ValueError(f"Frame {frame} has incomplete finger control chains: {solved['warnings']}")
            if origin is not None:
                delta = conversion @ source_root.head - origin
                delta.z = 0.
                root.location = root_location + root_axes @ delta if root_motion else root_location
                retarget._update(target)
            if ground is not None:
                lowest = min((target.matrix_world @ chains[side + "_leg"][2].matrix @ point).z
                             for side, points in anchors.items() for point in points)
                elevation = min(.27, max(0., min((conversion @ bone.head).z for bone in source_toes) - ground - .018))
                delta = target.matrix_world.to_3x3().inverted() @ Vector((0., 0., floor + elevation - lowest))
                root.location += root.bone.matrix_local.to_3x3().inverted() @ delta
                retarget._update(target)
            if origin is not None:
                root.keyframe_insert("location", frame=frame, group=root.name)
            for side, (upper, forearm, hand) in chains.items():
                first, second = directions[side]
                arm_after.extend((angle(forearm.head - upper.head, first), angle(hand.head - forearm.head, second)))
                if side.endswith("_leg"):
                    continue
                palm = Matrix(observations[side]["frame"]).to_quaternion()
                c = calibration["hands"][side]
                index, pinky = (target.pose.bones[c[key]].head for key in ("index", "pinky"))
                actual = Matrix(orientation_math.frame(index - pinky, (index + pinky) * .5 - hand.head).tolist())
                err = math.degrees(actual.to_quaternion().rotation_difference(palm).angle)
                palm_after.append(min(err, abs(360 - err)))
            for bone in [bone for chain in chains.values() for bone in chain] + [
                    target.pose.bones[name] for name in solved["touched"]]:
                key_rotation(bone, frame, previous)
            for name, prop in solved["properties"]:
                target.pose.bones[name].keyframe_insert(f'["{prop}"]', frame=frame, group=name)
            yield frame
    finally:
        for obj, state in hidden.items():
            obj.hide_set(state)
    return {
        "upper_and_lower_arm_direction_median_before_deg": statistics.median(arm_before),
        "upper_and_lower_arm_direction_median_after_deg": statistics.median(arm_after),
        "palm_orientation_median_after_deg": statistics.median(palm_after),
        "palm_orientation_max_after_deg": max(palm_after),
        "wrist_limit_hand_frames": limited,
        "finger_controls": 10 if slider else 30,
    }


def bake(scene, source, target, mapping, action, slot, start, end):
    frames = bake_frames(scene, source, target, mapping, start, end)
    while True:
        try:
            next(frames)
        except StopIteration as finished:
            return finished.value
