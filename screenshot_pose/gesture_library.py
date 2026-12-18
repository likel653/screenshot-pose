"""Local, portable finger gestures and their Blender operators."""

import importlib
import json
import math
import uuid

import bpy
from bpy.app.handlers import persistent
from bpy.props import EnumProperty, StringProperty
from bpy.types import Operator

from . import finger_pose, gesture_pose, library_store, pose_library, retarget

SCHEMA = 'screenshot_pose/gesture_v1'
SIDE_ITEMS = [(side, gesture_pose.LABELS[side], '') for side in gesture_pose.HANDS]
TARGET_ITEMS = SIDE_ITEMS + [('SPLIT', '分别设置', '左右手各选手势和强度，然后一次套用')]
PRESET_ITEMS = [('CUSTOM', '我的手势', '使用列表中选中的本地手势')] + [
    (key, preset.label, preset.description) for key, preset in gesture_pose.PRESETS.items()
] + [('CURRENT', '当前手型', '从角色当前手型开始微调')]
FINGER_ITEMS = [
    (name, label, '') for name, label in zip(finger_pose.FINGERS, ('拇指', '食指', '中指', '无名指', '小指'))
]
SIDE_OVERRIDE = [('SETTINGS', '使用手势库设置', '')] + SIDE_ITEMS[:2]


def addon():
    return importlib.import_module(__package__)


def root():
    return pose_library.root() / 'gestures'


def entry(key):
    if not library_store.ID.fullmatch(key):
        raise ValueError('手势条目编号无效')
    base = root().resolve()
    path = base / f'{key}.json'
    if path.is_symlink() or path.resolve() != path:
        raise ValueError('手势条目路径无效')
    return path


def title(value):
    value = value.strip()
    if not 1 <= len(value) <= 100:
        raise ValueError('请输入 1–100 字的手势名称')
    return value


def read(key):
    path = entry(key)
    if path.stat().st_size > 16384:
        raise ValueError('手势文件过大')
    doc = json.loads(path.read_text(encoding='utf-8'))
    if doc.get('schema') != SCHEMA or doc.get('id') != key:
        raise ValueError('手势文件格式不兼容')
    title(doc['name'])
    hands = doc['hands']
    if not hands or set(hands) - {'L', 'R'}:
        raise ValueError('手势的左右手数据无效')
    for fingers in hands.values():
        if set(fingers) != set(finger_pose.FINGERS):
            raise ValueError('手势缺少手指数据')
        for chain in fingers.values():
            if len(chain) != 3:
                raise ValueError('手势缺少逐节旋转')
            for q in chain:
                if (len(q) != 4 or not all(type(x) in (int, float) and -1.001 <= x <= 1.001 for x in q)
                        or abs(sum(x * x for x in q) - 1.) > .002):
                    raise ValueError('手势旋转无效')
    return doc


def selected_key(settings):
    if not 0 <= settings.gesture_index < len(settings.gesture_items):
        raise ValueError('请刷新并选择一个手势')
    return settings.gesture_items[settings.gesture_index].entry_id


def refresh(settings, select=None):
    if select is None and 0 <= settings.gesture_index < len(settings.gesture_items):
        select = selected_key(settings)
    docs = []
    bad = 0
    for path in root().glob('*.json'):
        try:
            docs.append(read(path.stem))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            bad += 1
    settings.gesture_items.clear()
    names = {doc['id']: doc['name'] for doc in docs}
    for side in ('l', 'r'):
        key = getattr(settings, f'gesture_entry_{side}')
        setattr(settings, f'gesture_entry_name_{side}', names.get(key, ''))
    query = settings.gesture_search.strip().casefold()
    for doc in sorted(docs, key=lambda doc: doc['name'].casefold()):
        side = 'BOTH' if len(doc['hands']) == 2 else next(iter(doc['hands']))
        if query and query not in doc['name'].casefold():
            continue
        item = settings.gesture_items.add()
        item.name = f"{doc['name']} · {gesture_pose.LABELS[side]}"
        item.entry_id = doc['id']
    settings.gesture_index = next(
        (i for i, item in enumerate(settings.gesture_items) if item.entry_id == select), 0
    )
    settings.gesture_status = f'{len(settings.gesture_items)} 个手势'
    if bad:
        settings.gesture_status += f' · 跳过 {bad} 个无效文件'


def check_target(settings, *, write=False, in_preview=False):
    a = addon()
    a.video_review.guard()
    if a._JOB or (settings.candidate_state and not in_preview):
        raise ValueError('请先完成任务或结束候选预览')
    rig = settings.target
    if not rig or rig.type != 'ARMATURE' or rig.mode == 'EDIT':
        raise ValueError('请选择角色骨架并退出骨架编辑模式')
    if write and ((rig.library and not rig.override_library) or rig.data.pose_position != 'POSE'):
        raise ValueError('请使用可编辑的骨架并切换到 Pose Position')
    mapping = a.pose_tools.mapping_for(settings) if settings.mapping else retarget.auto_map(rig)
    if not in_preview:
        retarget._update(rig)
    return rig, mapping


def save(settings, name, side):
    name = title(name)
    previewing = active(settings)
    if previewing:
        refresh_preview(bpy.context, settings)
    rig, mapping = check_target(settings, in_preview=previewing)
    hands = {
        hand: gesture_pose.capture(gesture_pose.hand_chain(rig, mapping, settings, hand))
        for hand in gesture_pose.HANDS[side]
    }
    key = uuid.uuid4().hex
    path = entry(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    library_store.write(path, dict(schema=SCHEMA, id=key, name=name, hands=hands))
    if previewing:
        refresh(settings)
    else:
        settings.gesture_source = 'CUSTOM'
        settings.gesture_search = ''
        if settings.gesture_target != 'SPLIT':
            for saved_side in hands:
                reset_offsets(settings, saved_side)
        refresh(settings, key)
    settings.status = '已保存手势 · ' + name


def requests(settings, forced_side='SETTINGS'):
    if settings.gesture_target == 'SPLIT' or forced_side != 'SETTINGS':
        for side in ('L', 'R') if forced_side == 'SETTINGS' else (forced_side,):
            suffix = side.lower()
            strength = getattr(settings, f'gesture_strength_{suffix}')
            if strength:
                yield side, getattr(settings, f'gesture_source_{suffix}'), strength, getattr(settings, f'gesture_entry_{suffix}')
        return
    if settings.gesture_strength:
        preset = settings.gesture_source
        key = selected_key(settings) if preset == 'CUSTOM' else ''
        for side in gesture_pose.HANDS[settings.gesture_target]:
            yield side, preset, settings.gesture_strength, key


def request_document(side, preset, key):
    if preset != 'CUSTOM':
        return None
    if not key:
        raise ValueError(f'请为{gesture_pose.LABELS[side]}指定一个收藏手势')
    try:
        return read(key)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f'{gesture_pose.LABELS[side]}的收藏手势无法读取，请刷新并重选') from exc


def offsets_for(settings, side):
    suffix = side.lower()
    curl = getattr(settings, f'gesture_curl_{suffix}')
    spread = getattr(settings, f'gesture_spread_{suffix}')
    opposition = getattr(settings, f'gesture_opposition_{suffix}')
    offsets = {}
    for index, finger in enumerate(finger_pose.FINGERS):
        values = (curl[index], spread[index], opposition if finger == 'thumb' else 0.)
        if any(values):
            offsets[finger] = tuple(map(math.radians, values))
    return offsets


def reset_offsets(settings, side):
    side = side.lower()
    setattr(settings, f'gesture_curl_{side}', (0.,) * 5)
    setattr(settings, f'gesture_spread_{side}', (0.,) * 5)
    setattr(settings, f'gesture_opposition_{side}', 0.)


def apply(context, settings, forced_side='SETTINGS', *, preview_snapshot=None):
    a = addon()
    preview = preview_snapshot is not None
    rig, mapping = check_target(settings, write=True, in_preview=preview)
    keyframe = settings.gesture_keyframe and not preview
    if keyframe and a.animation_preview.KEY in rig:
        raise ValueError('请先确认或退出当前姿势预览，再为手势打帧')
    jobs, documents = [], {}
    for side, preset, strength, key in requests(settings, forced_side):
        offsets = offsets_for(settings, side)
        if preset == 'CURRENT' and not offsets:
            continue
        doc = None
        if preset == 'CUSTOM':
            if key not in documents:
                documents[key] = request_document(side, preset, key)
            doc = documents[key]
        chain = gesture_pose.hand_chain(rig, mapping, settings, side, write=True,
                                        write_fingers=offsets if preset == 'CURRENT' else None)
        jobs.append((side, preset, strength, doc, chain, offsets))
    if not jobs:
        settings.status = '等待选择手势或调整手指'
        return
    before = preview_snapshot if preview else retarget.snapshot_pose(rig)
    created = None
    try:
        touched, properties, distances, surfaces = [], [], [], []
        for side, preset, strength, doc, chain, offsets in jobs:
            source_side = side if not doc or side in doc['hands'] else next(iter(doc['hands']))
            names, switches, residual = gesture_pose.apply(
                rig, chain, side, strength,
                preset=preset if doc is None else None,
                captured=doc['hands'][source_side] if doc else None, source_side=source_side,
                offsets=offsets, diameter=getattr(settings, f'gesture_diameter_{side.lower()}'),
            )
            if (getattr(settings,'finger_surface',False) and strength==1 and not offsets
                    and preset not in ('CUSTOM','CURRENT','GRIP')):
                from . import finger_surface
                tips=preset in gesture_pose.TIP_CONTACT
                audit=finger_surface.attempt(context,rig,chain,side,settings,tips)
                if 'after' in audit:
                    surface=audit['after']
                    surfaces.append((side,audit))
                    if tips:
                        residual=('SKIN',surface['gap']*abs(rig.matrix_world.to_scale()[0])) if not surface['pairs'].get('thumb-index') else None
                elif tips:
                    surfaces.append((side,audit))
            touched.extend(names)
            properties.extend(switches)
            if residual:
                distances.append((side, *residual))
        if keyframe:
            solved = retarget.snapshot_pose(rig)
            created = a.pose_tools.copy_action(rig, before)
            frame = context.scene.frame_current
            for name in touched:
                bone = rig.pose.bones[name]
                bone.rotation_mode = solved['bones'][name]['rotation_mode']
                channel = ('rotation_quaternion' if bone.rotation_mode == 'QUATERNION' else
                           'rotation_axis_angle' if bone.rotation_mode == 'AXIS_ANGLE' else 'rotation_euler')
                setattr(bone, channel, solved['bones'][name][channel])
                if not bone.keyframe_insert(data_path=channel, frame=frame, group=name):
                    raise ValueError('无法记录手势旋转关键帧')
            for name, key in properties:
                bone = rig.pose.bones[name]
                bone[key] = solved['bones'][name]['properties'][key]
                if not bone.keyframe_insert(data_path=f'["{key}"]', frame=frame, group=name):
                    raise ValueError('无法记录手指控制器关键帧')
            retarget._update(rig)
    except Exception:
        retarget.restore_pose(rig, before, restore_animation=keyframe)
        if created and created.users == 0:
            bpy.data.actions.remove(created)
        raise
    applied = []
    for side, preset, _, doc, _, _ in jobs:
        name = doc['name'] if doc else ('单指微调' if preset == 'CURRENT' else gesture_pose.PRESETS[preset].label)
        applied.append(f'{gesture_pose.LABELS[side]} {name}')
    settings.status = ('预览 · ' if preview else '已套用 · ') + ' · '.join(applied)
    if keyframe:
        settings.status += f' · 第 {context.scene.frame_current} 帧'
    scale = context.scene.unit_settings.scale_length
    for side,audit in surfaces:
        if 'skipped' in audit:
            settings.status+=' · 指腹检查跳过，显示骨端距离'
        else:
            settings.status+=f" · {gesture_pose.LABELS[side]}相交面片对 {audit['before']['crossings']}→{audit['after']['crossings']}"
    for side, kind, distance in distances:
        measure = {'TIPS':'骨端间距','SKIN':'指腹间距'}.get(kind,'最大表面偏差')
        unit = context.scene.unit_settings.system
        value = f'{distance * scale * 1000:.1f} mm' if unit != 'NONE' else f'{distance:.4f} BU'
        settings.status += f' · {gesture_pose.LABELS[side]}{measure} {value}'


def active(settings):
    return bool(settings.candidate_state and json.loads(settings.candidate_state).get('kind') == 'GESTURE')


def cancel_preview(settings, quiet=False):
    state = json.loads(settings.candidate_state)
    settings.candidate_state = ''
    rig = bpy.data.objects.get(state['target'])
    if rig:
        retarget.restore_pose(rig, state['snapshot'], restore_animation=False)
    if not quiet:
        settings.status = '已取消手势预览，恢复原手型'


def refresh_preview(context, settings):
    state = json.loads(settings.candidate_state)
    rig = settings.target
    if not rig or rig.name != state['target'] or abs(context.scene.frame_current_final - state['frame']) > 1e-6:
        cancel_preview(settings)
        raise ValueError('角色或帧已改变，请重新开始预览')
    retarget.restore_pose(rig, state['snapshot'], restore_animation=False)
    apply(context, settings, state['side'], preview_snapshot=state['snapshot'])


def update_preview():
    scene = bpy.context.scene
    if not scene or not hasattr(scene, 'screenshot_pose') or not active(scene.screenshot_pose):
        return None
    settings = scene.screenshot_pose
    try:
        refresh_preview(bpy.context, settings)
    except (RuntimeError, ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        settings.status = '手势预览 · ' + str(exc)
    return None


def queue_preview(settings, context):
    # Blender may invoke RNA updates off the main thread.
    if active(settings) and not bpy.app.timers.is_registered(update_preview):
        bpy.app.timers.register(update_preview, first_interval=.04)


@persistent
def before_frame(scene, *_args):
    if hasattr(scene, 'screenshot_pose'):
        settings = scene.screenshot_pose
        if active(settings) and abs(scene.frame_current_final - json.loads(settings.candidate_state)['frame']) > 1e-6:
            cancel_preview(settings)


@persistent
def before_save(*_args):
    for scene in bpy.data.scenes:
        if hasattr(scene, 'screenshot_pose') and active(scene.screenshot_pose):
            cancel_preview(scene.screenshot_pose)


class SP_OT_gesture_save(Operator):
    bl_idname = 'screenshot_pose.gesture_save'
    bl_label = '保存当前手势'

    title: StringProperty(name='名称', maxlen=100)
    side: EnumProperty(name='保存范围', items=SIDE_ITEMS, default='R')

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        self.layout.prop(self, 'title')
        self.layout.prop(self, 'side')

    def execute(self, context):
        try:
            save(context.scene.screenshot_pose, self.title, self.side)
        except (RuntimeError, ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class SP_OT_gesture_apply(Operator):
    bl_idname = 'screenshot_pose.gesture_apply'
    bl_label = '套用手势'
    bl_options = {'REGISTER', 'UNDO'}
    side: EnumProperty(items=SIDE_OVERRIDE, default='SETTINGS', options={'HIDDEN'})

    def execute(self, context):
        settings = context.scene.screenshot_pose
        try:
            side = self.side
            if active(settings):
                side = json.loads(settings.candidate_state)['side']
                cancel_preview(settings, quiet=True)
            apply(context, settings, side)
        except (RuntimeError, ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class SP_OT_gesture_preview(Operator):
    bl_idname = 'screenshot_pose.gesture_preview'
    bl_label = '手势预览'

    action: EnumProperty(items=[('START', '开始预览', ''), ('CANCEL', '取消预览', ''),
                                ('RESET', '清除单指微调', '')], default='START', options={'HIDDEN'})
    side: EnumProperty(items=SIDE_OVERRIDE, default='SETTINGS', options={'HIDDEN'})

    def execute(self, context):
        settings = context.scene.screenshot_pose
        try:
            if self.action == 'RESET':
                if self.side == 'SETTINGS':
                    raise ValueError('请选择要清除微调的手')
                reset_offsets(settings, self.side)
            elif self.action == 'CANCEL':
                if active(settings):
                    cancel_preview(settings)
            else:
                rig, _ = check_target(settings, write=True)
                settings.candidate_state = json.dumps(dict(
                    kind='GESTURE', target=rig.name, frame=context.scene.frame_current_final,
                    snapshot=retarget.snapshot_pose(rig), side=self.side,
                ))
                try:
                    refresh_preview(context, settings)
                except Exception:
                    cancel_preview(settings, quiet=True)
                    raise
        except (RuntimeError, ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class SP_OT_gesture_manage(Operator):
    bl_idname = 'screenshot_pose.gesture_manage'
    bl_label = '管理本地手势'

    action: EnumProperty(items=[
        ('SHOW', '打开手势库', ''), ('REFRESH', '刷新列表', ''), ('OPEN', '打开本地文件夹', ''),
        ('RENAME', '改名', ''), ('TRASH', '移入回收目录', ''),
        ('ASSIGN_L', '指定给左手', ''), ('ASSIGN_R', '指定给右手', ''),
    ], options={'HIDDEN'})
    title: StringProperty(name='名称', maxlen=100)

    def invoke(self, context, event):
        if self.action == 'RENAME':
            try:
                self.title = read(selected_key(context.scene.screenshot_pose))['name']
            except (RuntimeError, ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def execute(self, context):
        settings = context.scene.screenshot_pose
        try:
            if self.action == 'OPEN':
                root().mkdir(parents=True, exist_ok=True)
                bpy.ops.wm.path_open(filepath=str(root()))
            elif self.action == 'RENAME':
                key = selected_key(settings)
                doc = read(key)
                doc['name'] = title(self.title)
                library_store.write(entry(key), doc)
                refresh(settings, key)
            elif self.action in ('ASSIGN_L', 'ASSIGN_R'):
                side = self.action[-1].lower()
                key = selected_key(settings)
                doc = read(key)
                setattr(settings, f'gesture_entry_{side}', key)
                setattr(settings, f'gesture_entry_name_{side}', doc['name'])
                setattr(settings, f'gesture_source_{side}', 'CUSTOM')
            elif self.action == 'TRASH':
                path = entry(selected_key(settings))
                trash = path.parent / '.trash'
                if trash.resolve() != trash:
                    raise ValueError('回收目录路径无效')
                trash = trash / uuid.uuid4().hex
                trash.mkdir(parents=True)
                path.rename(trash / path.name)
                refresh(settings)
                settings.status = '手势已移入 .trash 回收目录'
            else:
                refresh(settings)
                if self.action == 'SHOW':
                    settings.ui_section = 'LIBRARY'
        except (RuntimeError, ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


OPERATORS = (SP_OT_gesture_save, SP_OT_gesture_apply, SP_OT_gesture_preview, SP_OT_gesture_manage)
