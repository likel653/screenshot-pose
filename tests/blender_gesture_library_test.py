"""Cross-rig and mirrored gesture transfer with animation-channel isolation."""

import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import bpy
from mathutils import Quaternion, Vector

sys.path.insert(0, os.environ.get('SP_TEST_PACKAGE_PATH', str(Path(__file__).resolve().parents[1])))
import screenshot_pose as addon
from screenshot_pose import finger_pose, gesture_library, gesture_pose


def make_rig(name, size, transform, roll, *, layered=False):
    armature = bpy.data.armatures.new(name)
    rig = bpy.data.objects.new(name, armature)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')

    def edit(name, start, end, parent=None):
        bone = armature.edit_bones.new(name)
        bone.head = transform @ (Vector(start) * size)
        bone.tail = transform @ (Vector(end) * size)
        bone.parent = parent
        bone.roll = roll
        return bone

    body = edit('pelvis', (0, 0, 0), (0, 0, 1))
    for side, sign in (('L', -1), ('R', 1)):
        wrist = edit('hand.' + side, (sign, 0, 2), (sign, 1, 2), body)
        for finger, across in zip(finger_pose.FINGERS, (.24, .15, .03, -.07, -.18)):
            x = sign * (1 + across)
            parent = wrist
            for n in (1, 2, 3):
                y = .65 + n * .33
                name = f'{finger}.{n:02d}.{side}'
                if layered:
                    parent = edit(f'c_{finger}{n}_rot.{side.lower()}', (x, y, 2), (x, y + .33, 2), parent)
                    name = f'c_{finger}{n}.{side.lower()}'
                parent = edit(name, (x, y, 2), (x, y + .33, 2), parent)
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def chain(rig, side):
    return gesture_pose.hand_chain(rig, addon.retarget.auto_map(rig), settings, side)


def close_gestures(expected, actual, mirrored=False):
    for finger, values in expected.items():
        for source, target in zip(values, actual[finger]):
            desired = gesture_pose.mirror(source) if mirrored else Quaternion(source)
            assert abs(desired.dot(Quaternion(target))) > .99999, finger


addon.register()
settings = bpy.context.scene.screenshot_pose
with TemporaryDirectory() as directory:
    # Isolate user data from the Blender profile when testing a ZIP extraction.
    addon.preferences = lambda: SimpleNamespace(pose_library_dir=directory)
    source = make_rig('Capture', 1., Quaternion(), 0.)
    settings.target = source
    settings.gesture_target = 'BOTH'
    extended = {
        'OPEN': set(finger_pose.FINGERS), 'FIST': set(), 'V': {'index', 'middle'},
        'POINT': {'index'}, 'RELAXED': set(), 'GRIP': set(), 'CLAW': set(),
        'THUMBS_UP': {'thumb'}, 'SHAKA': {'thumb', 'pinky'},
        'HORNS': {'index', 'pinky'}, 'ILY': {'thumb', 'index', 'pinky'},
        'THREE': {'index', 'middle', 'ring'}, 'FOUR': {'index', 'middle', 'ring', 'pinky'},
        'OK': {'middle', 'ring', 'pinky'}, 'PINCH': set(),
    }
    assert gesture_pose.PRESETS.keys() == extended.keys()
    angles = {}
    for preset, straight_fingers in extended.items():
        settings.gesture_source = preset
        assert bpy.ops.screenshot_pose.gesture_apply() == {'FINISHED'}
        hands = {side: gesture_pose.capture(chain(source, side)) for side in ('L', 'R')}
        close_gestures(hands['R'], hands['L'], mirrored=True)
        angles[preset] = {
            finger: [math.degrees(2 * math.acos(min(1., abs(q[0])))) for q in rotations]
            for finger, rotations in hands['R'].items()
        }
        candidates = set(finger_pose.FINGERS)
        if preset in gesture_pose.TIP_CONTACT:
            candidates -= {'thumb', 'index'}
        assert {finger for finger in candidates if angles[preset][finger][1] < 1.} == straight_fingers
    assert angles['RELAXED']['middle'][1] < angles['GRIP']['middle'][1] < angles['FIST']['middle'][1]
    assert angles['CLAW']['index'][0] < angles['CLAW']['index'][1] / 2

    settings.gesture_target = 'R'
    settings.gesture_source = 'V'
    assert bpy.ops.screenshot_pose.gesture_apply() == {'FINISHED'}
    right = gesture_pose.capture(chain(source, 'R'))
    assert abs(Quaternion(right['index'][1]).w) > .9999
    assert abs(Quaternion(right['ring'][1]).w) < .85
    assert bpy.ops.screenshot_pose.gesture_save(title='Test V', side='R') == {'FINISHED'}
    key = gesture_library.selected_key(settings)
    assert gesture_library.read(key)['hands'].keys() == {'R'}
    Path(directory, 'gestures', 'invalid.json').write_text('{}', encoding='utf-8')
    assert bpy.ops.screenshot_pose.gesture_manage(action='REFRESH') == {'FINISHED'}
    assert len(settings.gesture_items) == 1

    target = make_rig('Different rig', .58, Quaternion((1, 0, 0), .42), .65)
    settings.target = target
    wrist = target.pose.bones['hand.L']
    wrist.rotation_quaternion = Quaternion((0, 1, 0), .31)
    target.pose.bones['pelvis'].rotation_quaternion = Quaternion((0, 0, 1), .26)
    addon.retarget._update(target)
    settings.gesture_target = 'L'
    before = addon.retarget.snapshot_pose(target)
    assert bpy.ops.screenshot_pose.gesture_apply() == {'FINISHED'}
    close_gestures(right, gesture_pose.capture(chain(target, 'L')), mirrored=True)
    after = addon.retarget.snapshot_pose(target)
    fingers = {bone.name for group in chain(target, 'L')[2].values() for bone in group}
    assert all(after['bones'][name] == state for name, state in before['bones'].items() if name not in fingers)

    scene = bpy.context.scene
    shoulder = target.pose.bones['pelvis']
    shoulder.keyframe_insert(data_path='rotation_quaternion', frame=1)
    shoulder.rotation_quaternion = Quaternion((0, 0, 1), .46)
    shoulder.keyframe_insert(data_path='rotation_quaternion', frame=12)
    scene.frame_set(7)
    body_at_seven = shoulder.rotation_quaternion.copy()
    original = target.animation_data.action
    original_paths = [curve.data_path for curve in addon.animation_preview.curves(original)]
    settings.gesture_target = 'BOTH'
    settings.gesture_keyframe = True
    assert bpy.ops.screenshot_pose.gesture_apply() == {'FINISHED'}
    current = target.animation_data.action
    assert current != original
    assert original_paths == [curve.data_path for curve in addon.animation_preview.curves(original)]
    assert all('rotation_quaternion' in curve.data_path for curve in addon.animation_preview.curves(current))
    scene.frame_set(8)
    scene.frame_set(7)
    assert max(abs(x - y) for x, y in zip(shoulder.rotation_quaternion, body_at_seven)) < 1e-6
    close_gestures(right, gesture_pose.capture(chain(target, 'L')), mirrored=True)
    close_gestures(right, gesture_pose.capture(chain(target, 'R')))

    settings.gesture_keyframe = False
    settings.gesture_target = 'R'
    settings.gesture_source = 'OPEN'
    assert bpy.ops.screenshot_pose.gesture_apply() == {'FINISHED'}
    assert all(abs(Quaternion(q).w) > .99999
               for rotations in gesture_pose.capture(chain(target, 'R')).values() for q in rotations)
    assert target.animation_data.action == current

    # Both controls apply in one transaction and use their own blend amounts.
    settings.gesture_target = 'SPLIT'
    settings.gesture_source_l = 'THUMBS_UP'
    settings.gesture_source_r = 'GRIP'
    settings.gesture_strength_r = .5
    assert bpy.ops.screenshot_pose.gesture_apply() == {'FINISHED'}
    left = gesture_pose.capture(chain(target, 'L'))
    right_grip = gesture_pose.capture(chain(target, 'R'))
    assert abs(left['thumb'][1][0]) > .99999 and abs(left['index'][1][0]) < .85
    angle = math.degrees(2 * math.acos(min(1., abs(right_grip['index'][1][0]))))
    assert abs(angle - angles['GRIP']['index'][1] / 2) < .1
    assert bpy.ops.screenshot_pose.gesture_save(title='Test grip', side='R') == {'FINISHED'}
    grip_key = gesture_library.selected_key(settings)
    assert bpy.ops.screenshot_pose.gesture_manage(action='ASSIGN_R') == {'FINISHED'}
    gesture_library.refresh(settings, key)
    assert bpy.ops.screenshot_pose.gesture_manage(action='ASSIGN_L') == {'FINISHED'}
    assert settings.gesture_entry_l == key and settings.gesture_entry_r == grip_key
    settings.gesture_search = 'Test V'
    gesture_library.refresh(settings)
    assert settings.gesture_entry_name_r == 'Test grip'

    settings.gesture_strength_r = 1.
    settings.gesture_keyframe = True
    assert bpy.ops.screenshot_pose.gesture_apply() == {'FINISHED'}
    scene.frame_set(8)
    scene.frame_set(7)
    close_gestures(right, gesture_pose.capture(chain(target, 'L')), mirrored=True)
    close_gestures(right_grip, gesture_pose.capture(chain(target, 'R')))

    # Skipping a hand also skips its validation and leaves its channels alone.
    settings.gesture_keyframe = False
    settings.gesture_entry_l = ''
    settings.gesture_strength_l = 0.
    settings.gesture_source_r = 'OPEN'
    before = gesture_pose.capture(chain(target, 'L'))
    assert bpy.ops.screenshot_pose.gesture_apply() == {'FINISHED'}
    close_gestures(before, gesture_pose.capture(chain(target, 'L')))
    settings.gesture_strength_l = 1.
    unchanged = addon.retarget.snapshot_pose(target)
    try:
        gesture_library.apply(bpy.context, settings)
    except ValueError as exc:
        assert '左手' in str(exc)
        assert addon.retarget.snapshot_pose(target) == unchanged
    else:
        raise AssertionError('Missing left-hand selection was accepted')

    settings.gesture_search = ''
    gesture_library.refresh(settings, key)
    assert bpy.ops.screenshot_pose.gesture_manage(action='ASSIGN_L') == {'FINISHED'}
    assert bpy.ops.screenshot_pose.gesture_manage(action='RENAME', title='A new name') == {'FINISHED'}
    assert gesture_library.read(key)['name'] == 'A new name'
    assert settings.gesture_entry_name_l == 'A new name'
    assert bpy.ops.screenshot_pose.gesture_manage(action='TRASH') == {'FINISHED'}
    assert list(gesture_library.root().glob(f'.trash/*/{key}.json'))
    assert not settings.gesture_entry_name_l
    assert len(settings.gesture_items) == 1

    # Screenshot review routes to just one hand, with the same live editor.
    assert bpy.ops.screenshot_pose.review_focus(part='HAND_R', fix='GESTURE') == {'FINISHED'}
    assert settings.ui_section == 'CORRECT' and settings.hand_edit_side == 'R'
    assert settings.gesture_quick_open
    settings.gesture_source_r = 'CURRENT'
    settings.gesture_curl_r[1] = 27.
    settings.gesture_strength_r = 1.
    settings.gesture_keyframe = True
    before = addon.retarget.snapshot_pose(target)
    before_action_names = set(bpy.data.actions.keys())
    before_left = gesture_pose.capture(chain(target, 'L'))
    before_right = gesture_pose.capture(chain(target, 'R'))
    assert bpy.ops.screenshot_pose.gesture_preview(side='R') == {'FINISHED'}
    first = gesture_pose.capture(chain(target, 'R'))
    assert abs(Quaternion(before_right['index'][1]).dot(Quaternion(first['index'][1]))) < .995
    for finger in finger_pose.FINGERS:
        if finger != 'index':
            assert all(abs(Quaternion(q).dot(Quaternion(p))) > .99999
                       for q, p in zip(before_right[finger], first[finger])), finger
    close_gestures(before_left, gesture_pose.capture(chain(target, 'L')))
    assert set(bpy.data.actions.keys()) == before_action_names

    settings.gesture_curl_r[1] = 34.
    settings.gesture_finger = 'index'
    gesture_library.update_preview()
    edited = gesture_pose.capture(chain(target, 'R'))
    assert abs(Quaternion(first['index'][1]).dot(Quaternion(edited['index'][1]))) < .999
    gesture_library.update_preview()
    close_gestures(edited, gesture_pose.capture(chain(target, 'R')))
    assert bpy.ops.screenshot_pose.gesture_save(title='Preview finger edit', side='R') == {'FINISHED'}
    preview_entry = next(doc for path in gesture_library.root().glob('*.json') if path.stem not in ('invalid', grip_key)
                         and (doc := gesture_library.read(path.stem))['name'] == 'Preview finger edit')
    close_gestures(edited, preview_entry['hands']['R'])
    assert bpy.ops.screenshot_pose.gesture_preview(action='CANCEL') == {'FINISHED'}
    assert addon.retarget.snapshot_pose(target) == before

    assert bpy.ops.screenshot_pose.gesture_preview(side='R') == {'FINISHED'}
    scene.frame_set(8)
    assert not gesture_library.active(settings)
    scene.frame_set(7)

    assert bpy.ops.screenshot_pose.gesture_preview(action='RESET', side='R') == {'FINISHED'}
    settings.gesture_source_r = 'PINCH'
    assert bpy.ops.screenshot_pose.gesture_preview(side='R') == {'FINISHED'}
    assert bpy.ops.screenshot_pose.gesture_apply(side='R') == {'FINISHED'}
    assert not gesture_library.active(settings)
    scene.frame_set(8)
    scene.frame_set(7)
    close_gestures(before_left, gesture_pose.capture(chain(target, 'L')))
    _, _, chains = chain(target, 'R')
    width = (chains['index'][0].head - chains['pinky'][0].head).length
    assert (chains['thumb'][-1].tail - chains['index'][-1].tail).length < width * .20
    assert set(before_action_names) < set(bpy.data.actions.keys())

# ARP-style overlapping helpers with animation left on BOTH layers.
layered = make_rig('Layered', 1., Quaternion(), 0., layered=True)
for side in ('L','R'):
    for finger in finger_pose.FINGERS:
        for i in (1,2,3):
            fk = layered.pose.bones[f'c_{finger}{i}.{side.lower()}']
            fk.parent.lock_rotation = (True,True,True)
            fk.parent.rotation_quaternion = Quaternion((1,0,0),.42)
            fk.rotation_mode = 'XYZ'
            fk.rotation_euler.z = -.35
            assert finger_pose.control(layered,finger,i,side)==fk
    addon.retarget._update(layered)
    hand = gesture_pose.hand_chain(layered,{'hand.'+side:'hand.'+side},settings,side,write=True)
    gesture_pose.apply(layered,hand,side,1.,preset='OPEN')
    for bones in hand[2].values():
        for fk in bones:
            assert abs(fk.matrix.to_quaternion().w)>.99999
            assert abs(fk.parent.rotation_quaternion.angle-.42)<1e-5

addon.unregister()
print('GESTURE_LIBRARY_PASS')
