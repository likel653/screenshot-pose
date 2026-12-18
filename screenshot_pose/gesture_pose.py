"""Transfer finger rotations using anatomical roles and a rest palm frame."""

import math
from dataclasses import dataclass

from mathutils import Matrix, Quaternion, Vector

from . import finger_pose, gesture_contact, orientation, retarget


@dataclass(frozen=True)
class Preset:
    label: str
    description: str
    extended: tuple = ()
    curl: tuple = (68, 88, 57)
    thumb: tuple = (24, 35, 22)
    spread: tuple = ()


PRESETS = {
    'OPEN': Preset('张开', '五指伸直', extended=finger_pose.FINGERS),
    'FIST': Preset('握拳', '五指收拢成拳'),
    'V': Preset('V 手势', '食指与中指伸直并分开',
                extended=('index', 'middle'), spread=(('index', 12), ('middle', -12))),
    'POINT': Preset('食指指向', '食指伸直，其余手指收拢', extended=('index',)),
    'RELAXED': Preset('自然放松', '五指轻微弯曲，适合垂手和站姿',
                      curl=(10, 22, 12), thumb=(8, 14, 8), spread=(('pinky', -5),)),
    'GRIP': Preset('圆柱握持', '手指围成圆弧，适合握杯、话筒或把手',
                   curl=(35, 54, 31), thumb=(18, 28, 15)),
    'CLAW': Preset('爪形', '指根展开，中节与末节屈曲',
                   curl=(10, 68, 46), thumb=(15, 24, 17),
                   spread=(('index', 11), ('middle', 4), ('ring', -5), ('pinky', -14))),
    'THUMBS_UP': Preset('点赞', '拇指向外伸展，其余四指收拢',
                        extended=('thumb',), spread=(('thumb', 20),)),
    'SHAKA': Preset('电话手势 / 六', '拇指和小指伸展，中间三指收拢',
                    extended=('thumb', 'pinky'), spread=(('thumb', 18), ('pinky', -12))),
    'HORNS': Preset('摇滚手势', '食指和小指伸展，拇指收拢',
                    extended=('index', 'pinky'), spread=(('index', 6), ('pinky', -9))),
    'ILY': Preset('我爱你手势', '拇指、食指和小指伸展，中指与无名指收拢',
                  extended=('thumb', 'index', 'pinky'), spread=(('thumb', 20), ('index', 6), ('pinky', -9))),
    'THREE': Preset('数字三', '食指、中指和无名指伸直',
                    extended=('index', 'middle', 'ring'), spread=(('index', 8), ('ring', -7))),
    'FOUR': Preset('数字四', '四指伸展，拇指向内收',
                   extended=('index', 'middle', 'ring', 'pinky'),
                   spread=(('index', 8), ('pinky', -9))),
    'OK': Preset('OK 手势', '按角色指长拟合拇指和食指指尖',
                 extended=('middle', 'ring', 'pinky'),
                 spread=(('middle', 5), ('pinky', -12))),
    'PINCH': Preset('指尖捏取', '拇指和食指相对，其余三指自然收拢',
                    curl=(25, 40, 25)),
}
TIP_CONTACT = {'OK', 'PINCH'}
HANDS = {'L': ('L',), 'R': ('R',), 'BOTH': ('L', 'R')}
LABELS = {'L': '左手', 'R': '右手', 'BOTH': '双手'}


def hand_chain(rig, mapping, settings, side, *, write=False, write_fingers=None):
    palm = orientation.calibration(rig, mapping, settings)['hands'].get(side)
    if not palm:
        raise ValueError(f'{LABELS[side]}缺少手腕映射或食指 / 小指参考骨，请检查角色校准')
    wrist = rig.pose.bones[palm['hand']]
    frame = Matrix(palm['frame'])
    if getattr(settings, 'rest_palm_flip_' + side.lower()):
        frame @= Matrix.Diagonal((-1., 1., -1.))
    fingers = {}
    for finger in finger_pose.FINGERS:
        chain = [finger_pose.control(rig, finger, index, side) for index in (1, 2, 3)]
        needs_write = write and (write_fingers is None or finger in write_fingers)
        if not all(chain) or (needs_write and not all(finger_pose.writable(bone, rig, finger, side)
                                                     for bone in chain)):
            raise ValueError(f'{LABELS[side]}缺少可用的 {finger} 三节 FK 指骨')
        fingers[finger] = chain
    names = [bone.name for chain in fingers.values() for bone in chain]
    if len(set(names)) != 15 or wrist.name in names:
        raise ValueError(f'{LABELS[side]}的手腕与手指映射重复')
    # ARP attaches the fingers to the evaluated hand, which may be in IK
    # even when the general retargeting map points to the FK wrist control.
    if wrist.name == 'c_hand_fk.' + side.lower():
        evaluated = rig.pose.bones.get('hand.' + side.lower())
        if evaluated and all(evaluated in chain[0].parent_recursive for chain in fingers.values()):
            wrist = evaluated
    return wrist, frame, fingers


def palm_delta(palm, parent, bone):
    # Remove the motion of the preceding phalanx and express the remaining
    # change from rest in a palm basis shared across characters.
    return (
        palm.inverted()
        @ parent.bone.matrix_local.to_quaternion()
        @ parent.matrix.to_quaternion().inverted()
        @ bone.matrix.to_quaternion()
        @ bone.bone.matrix_local.to_quaternion().inverted()
        @ palm
    ).normalized()


def capture(hand):
    wrist, frame, fingers = hand
    palm = frame.to_quaternion()
    return {
        finger: [list(palm_delta(palm, parent, bone))
                 for parent, bone in zip([wrist, *chain], chain)]
        for finger, chain in fingers.items()
    }


def mirror(rotation):
    # Both hands use radial X and distal Y. The palm normal reverses under
    # reflection, so the axial quaternion vector changes signs on X and Y.
    w, x, y, z = rotation
    return Quaternion((w, -x, -y, z))


def preset_rotation(preset, side, finger, index, bone, frame):
    curl = Quaternion()
    if finger not in preset.extended:
        angle = (preset.thumb if finger == 'thumb' else preset.curl)[index]
        axis = finger_pose.hinge_axis(bone, frame, side, finger, False)
        rest_axis = bone.bone.matrix_local.to_quaternion() @ axis
        curl = Quaternion(frame.transposed() @ rest_axis, math.radians(angle))
    angle = next((angle for name, angle in preset.spread if name == finger), 0) if index == 0 else 0
    if not angle:
        return curl
    along = bone.bone.tail_local - bone.bone.head_local
    axis = along.cross(frame.col[0])
    if axis.length < 1e-6:
        return curl
    spread = Quaternion(frame.transposed() @ axis.normalized(), math.radians(angle))
    return spread @ curl


def current_palm(wrist, frame):
    return wrist.matrix.to_quaternion() @ wrist.bone.matrix_local.to_quaternion().inverted() @ frame.to_quaternion()


def finger_geometry(side, name, chain, wrist, frame, seed, spread=0.):
    basis = frame.transposed()
    pose_to_palm = current_palm(wrist, frame).inverted()
    base = pose_to_palm @ (chain[0].head - wrist.head)
    ends = [bone.head for bone in chain[1:]] + [chain[-1].tail]
    # Finger helpers may shift phalanx heads in the evaluated rig. Transport
    # those measured offsets back into neutral palm space before running FK.
    spans = []
    for bone, end in zip(chain, ends):
        posed = bone.matrix.to_quaternion() @ bone.bone.matrix_local.to_quaternion().inverted() @ frame.to_quaternion()
        spans.append(posed.inverted() @ (end - bone.head))
    axes = [
        basis @ (bone.bone.matrix_local.to_quaternion() @ finger_pose.hinge_axis(bone, frame, side, name, False))
        for bone in chain
    ]
    along = basis @ (chain[0].bone.tail_local - chain[0].bone.head_local)
    spread_axis = along.cross(Vector((1, 0, 0)))
    twist_axis = along.normalized() * (1 if side == 'R' else -1)
    limits = [(-12, 83), (-10, 108), (-12, 84), (-32, 36), (-32, 32)]
    if name == 'thumb':
        limits = [(-26, 64), (-18, 84), (-12, 81), (-55, 55), (-43, 43)]

    def rotations(values):
        curl = [Quaternion(axis, math.radians(angle)) for axis, angle in zip(axes, values)]
        if spread_axis.length > 1e-6:
            curl[0] = Quaternion(spread_axis.normalized(), math.radians(values[3])) @ curl[0]
        curl[0] = Quaternion(twist_axis, math.radians(values[4])) @ curl[0]
        return curl

    def points(deltas):
        return gesture_contact.sample(base, spans, deltas)

    return (*seed, spread, 0.), limits, rotations, points


def contact_plan(rig, hand, side, preset, diameter):
    wrist, frame, fingers = hand
    radial = fingers['index'][0].head - fingers['pinky'][0].head
    width = radial.length
    if width < 1e-6:
        return {}, None
    if preset in TIP_CONTACT:
        starts = ((32, 41, 33), (24, 63, 45)) if preset == 'OK' else ((27, 36, 12), (31, 35, 23))
        models = [
            finger_geometry(side, name, fingers[name], wrist, frame, seed, spread)
            for name, seed, spread in zip(('thumb', 'index'), starts, (7., -13.))
        ]
        seeds = [value for model in models for value in model[0]]
        limits = [limit for model in models for limit in model[1]]

        def rotations(values):
            return [model[2](values[i * 5:(i + 1) * 5]) for i, model in enumerate(models)]

        def points(deltas):
            return [model[3](qs) for model, qs in zip(models, deltas)]

        solved = gesture_contact.fit_tips((seeds, limits, rotations, points), width)
        return dict(zip(('thumb', 'index'), rotations(solved))), ('TIPS',)
    if preset != 'GRIP' or diameter <= 0.:
        return {}, None
    transform = rig.matrix_world.to_3x3()
    normal_scale = (transform @ frame.col[2]).length
    if normal_scale < 1e-6:
        return {}, None
    radius = diameter / (2 * normal_scale)
    along = current_palm(wrist, frame) @ Vector((0, 1, 0))
    base = sum(
        (fingers[finger][0].head - wrist.head).dot(along)
        for finger in ('index', 'middle', 'ring', 'pinky')
    ) / 4
    center = (base + radius * .55, radius * (1 if side == 'R' else -1))
    out = {}
    for name, chain in fingers.items():
        seed = PRESETS[preset].thumb if name == 'thumb' else PRESETS[preset].curl
        model = finger_geometry(side, name, chain, wrist, frame, seed)
        out[name] = model[2](gesture_contact.fit_cylinder(model, center, radius, width))
    return out, ('CYLINDER', center, radius, normal_scale)


def contact_error(rig, hand, contact):
    wrist, frame, fingers = hand
    if contact[0] == 'TIPS':
        delta = fingers['thumb'][-1].tail - fingers['index'][-1].tail
        return (rig.matrix_world.to_3x3() @ delta).length
    center, radius, scale = contact[1:]
    to_palm = current_palm(wrist, frame).inverted()
    errors = []
    for chain in fingers.values():
        tip = to_palm @ (chain[-1].tail - wrist.head)
        errors.append(abs(math.hypot(tip.y - center[0], tip.z - center[1]) - radius) * scale)
    return max(errors)


def tweak_rotation(rotation, bone, frame, side, finger, index, offset):
    curl, spread, opposition = offset
    bone_frame = frame.transposed() @ bone.bone.matrix_local.to_quaternion().to_matrix()
    axis = finger_pose.hinge_axis(bone, frame, side, finger, False)
    turn = curl * (.65, 1., .7)[index]
    if turn and index > 0:
        to_local = bone_frame.to_quaternion()
        angle = finger_pose.hinge_angle(to_local.inverted() @ rotation @ to_local, axis)
        lo, hi = ((-10, 110) if index == 1 else (-15, 85))
        angle = max(math.radians(lo), min(math.radians(hi), angle + turn))
        rotation = to_local @ Quaternion(axis, angle) @ to_local.inverted()
    elif turn:
        rotation = Quaternion(bone_frame @ axis, turn) @ rotation
    if index == 0 and (spread or opposition):
        along = bone_frame @ Vector((0, 1, 0))
        axis = along.cross(Vector((1, 0, 0)))
        if spread and axis.length > 1e-6:
            rotation = Quaternion(axis.normalized(), spread) @ rotation
        if opposition:
            rotation = Quaternion(along, opposition * (1 if side == 'R' else -1)) @ rotation
    return rotation


def finger_switches(rig, wrist, fingers, side):
    if retarget.centralized_fk_profile(rig):
        props = rig.pose.bones.get('Properties')
        long_side = {'L': 'left', 'R': 'right'}[side]
        if props:
            for finger in fingers:
                key = f'ik_{long_side}_finger_{finger}1'
                if key in props:
                    yield props, key, 0.
    control = rig.pose.bones.get('c_hand_fk.' + side.lower(), wrist)
    if len(fingers) == 5 and 'fingers_grasp' in control:
        yield control, 'fingers_grasp', 0.
    for finger in fingers:
        base = rig.pose.bones.get(f'c_{finger}1_base.{side.lower()}')
        if base:
            for key, value in (('bend_all', 0.), ('ik_fk_switch', 1.)):
                if key in base:
                    yield base, key, value


def apply(rig, hand, side, strength, *, preset=None, captured=None, source_side=None,
          offsets=None, diameter=0.):
    wrist, frame, fingers = hand
    palm = frame.to_quaternion()
    wrist_before = wrist.matrix.copy()
    contact_deltas, contact = contact_plan(rig, hand, side, preset, diameter)
    offsets = offsets or {}
    preserved = {}
    if preset == 'CURRENT':
        preserved = {bone.name: bone.matrix.copy() for name, chain in fingers.items()
                     if name not in offsets for bone in chain}
        fingers = {name: fingers[name] for name in offsets}
    targets = {}
    offset_controls = set()
    for finger, chain in fingers.items():
        for index, (parent, bone) in enumerate(zip([wrist, *chain], chain)):
            initial = palm_delta(palm, parent, bone)
            if finger in contact_deltas:
                desired = contact_deltas[finger][index]
            elif preset == 'CURRENT':
                desired = initial
            elif preset:
                desired = preset_rotation(PRESETS[preset], side, finger, index, bone, frame)
            else:
                values = captured[finger][index]
                desired = Quaternion(values) if source_side == side else mirror(values)
            if finger in offsets:
                desired = tweak_rotation(desired, bone, frame, side, finger, index, offsets[finger])
            delta = initial.slerp(desired, strength)
            parent_pose = targets.get(parent.name, parent.matrix.to_quaternion())
            targets[bone.name] = (
                parent_pose @ parent.bone.matrix_local.to_quaternion().inverted()
                @ palm @ delta @ palm.inverted() @ bone.bone.matrix_local.to_quaternion()
            )
            if retarget._active_rotation_constraints(bone):
                offset_controls.add(bone.name)
    switches = list(finger_switches(rig, wrist, fingers, side))
    for bone, key, value in switches:
        bone[key] = value
    retarget._update(rig)
    def aligned():
        return all(abs(rig.pose.bones[name].matrix.to_quaternion().dot(rotation.normalized())) >= .999995
                   for name, rotation in targets.items())

    touched = retarget.absolute_targets(rig, targets, batch=True, passes=1, offset_controls=offset_controls)
    if not aligned() and offset_controls:
        retarget.absolute_targets(rig, targets, batch=True, passes=2, offset_controls=offset_controls)
    if not aligned():
        raise ValueError(f'{LABELS[side]}的指骨未达到目标，检查指骨约束或 IK/FK 状态')
    if any(abs(wrist.matrix[i][j] - wrist_before[i][j]) > 2e-5 for i in range(4) for j in range(4)):
        raise ValueError(f'{LABELS[side]}的手指控制器带动了手腕，已撤回')
    for name, matrix in preserved.items():
        now = rig.pose.bones[name].matrix
        if any(abs(now[i][j] - matrix[i][j]) > 2e-5 for i in range(4) for j in range(4)):
            raise ValueError(f'{LABELS[side]}的绑定带动了其他手指，已撤回单指微调')
    return touched, [(bone.name, key) for bone, key, _ in switches], (
        (contact[0], contact_error(rig, hand, contact)) if contact else None
    )
