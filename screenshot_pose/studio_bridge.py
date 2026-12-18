"""Local, single-request Blender adapter. Only Blender's main thread touches bpy."""
import importlib
import json
import os
import re
import time
import uuid
from pathlib import Path

import bpy
from . import studio_mesh

frozen = None
save_copy = None
unsaved = False

ROOT = Path(os.getenv('LOCALAPPDATA', Path.home())) / 'ScreenshotPoseStudio'
session = None
pending = None


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False), 'utf8')
    tmp.replace(path)


def reset():
    global pending
    pending = None


def scene_id():
    c = bpy.context
    return [bpy.data.filepath, c.scene.session_uid, c.view_layer.name, c.scene.frame_current, c.scene.frame_subframe]


def stamp(a, s):
    rig = s.target
    action = rig.animation_data.action if rig.animation_data else None
    return (scene_id(), rig.session_uid, s.json_path, s.last_result,
            action.session_uid if action else None, a.review_tools.context_stamp(s))


def handle(a, req):
    global pending, frozen, unsaved
    ctx = bpy.context
    s = ctx.scene.screenshot_pose
    if abs(time.time() - req['sent']) > 12 or req['scene'] != scene_id():
        raise ValueError('请求已过期或场景、帧已变化，请重新操作')
    rig = ctx.view_layer.objects.get(req['rig'])
    if not rig or rig.type != 'ARMATURE' or rig.session_uid != req['uid'] or not rig.is_editable:
        raise ValueError('角色已变化或不可编辑')
    if (ctx.mode not in ('OBJECT', 'POSE') or a._JOB or s.candidate_state or a.video_review.active()
            or (ctx.screen and ctx.screen.is_animation_playing) or bpy.app.is_job_running('RENDER')):
        raise ValueError('请结束播放、渲染、编辑模式或其他预览任务')
    op = req['op']
    if pending and (not s.target or pending['stamp'] != stamp(a, s)):
        reset()
    if op == 'SAVE_COPY' and save_copy and unsaved:
        path = save_copy()
        unsaved = False
        return '已保存副本 · ' + path
    if unsaved and op != 'SURFACE':
        raise ValueError('请先重试保存当前工程副本')
    if op == 'SURFACE':
        return '已同步角色网格'
    if op in ('KEYFRAME', 'CANCEL', 'ADJUST'):
        if (not pending or req['token'] != pending['token'] or s.target != rig
                or pending['stamp'] != stamp(a, s)):
            raise ValueError('预览已变更，请检查角色并重新预览')
        if req.get('revision',0) != pending['revision']:
            raise ValueError('预览已更新，请重新检查')
        if op == 'ADJUST':
            studio_mesh.adjust(a,s,pending,req)
            return '已更新关节 · ' + a.label(req['role'])
        if op == 'CANCEL':
            a.animation_preview.end(rig)
            a.retarget.restore_pose(rig, pending['before'])
            s.last_result = pending['last']
            reset()
            return '已还原预览前的姿势'
        try:
            if pending['revision']:
                result = a.pose_tools.last_result(s)
                result['studio_angles'] = pending['angles']
                result['touched'] = list(set(result.get('touched',[])) |
                                         {pending['controls'][r][0] for r in pending['angles']})
                frozen = (a.retarget.snapshot_pose(rig),result)
            if bpy.ops.screenshot_pose.workflow_apply(action='KEYFRAME') != {'FINISHED'}:
                raise ValueError('打帧失败')
        finally:
            frozen = None
        reset()
        if save_copy:
            unsaved = True
            try:
                path = save_copy()
            except Exception as exc:
                raise ValueError('已打帧，保存失败，请重试保存 · ' + str(exc))
            unsaved = False
            return '已保存副本 · ' + path
        return '已写入独立动作 · ' + rig.animation_data.action.name
    if op != 'PREVIEW' or not re.fullmatch('[0-9a-f]{32}', req['job']):
        raise ValueError('未知请求')
    if pending:
        raise ValueError('请先撤销或确认上一次预览')
    folder = ROOT / 'jobs' / req['job']
    result = folder / 'pose.json'
    if result.resolve() != ROOT.resolve() / 'jobs' / req['job'] / 'pose.json':
        raise ValueError('无效任务目录')
    data = a.pose_data.read_pose(result)
    if req['profile'] not in ('ANIME', 'LEGACY', 'REALISTIC'):
        raise ValueError('无效角色类型')
    if s.target != rig:
        s.target = rig
    if not s.mapping:
        a.set_mapping(s)
    rig.sp_target_profile = req['profile']
    a.animation_preview.end(rig)
    before = a.retarget.snapshot_pose(rig)
    a.frame_tools.accept(s)
    s.json_path, s.overlay_path = str(result), str(folder / 'overlay.png')
    s.image_path = str(folder / 'input.png')
    s.backend, s.screenshot_quality_mode, s.screenshot_hands = req['options'][:3]
    s.orient_head = s.orient_hand_l = s.orient_hand_r = s.foot_pose = data.get('source') in ('rtmw3d_wholebody', 'sam3d_mhr')
    if data.get('suggested_mode') == 'HYBRID':
        s.coordinate_mode, s.depth, s.mirror, s.yaw = 'HYBRID', 1, False, 0
    a.preview.make_preview(ctx, s, data)
    a.hand_tools.screenshot_status(s, data, result)
    if bpy.ops.screenshot_pose.workflow_apply(action='PREVIEW') != {'FINISHED'}:
        raise ValueError('预览失败')
    pending = dict(token=uuid.uuid4().hex, before=before, stamp=stamp(a, s), last='',
                   job=req['job'], rig=rig.name, controls=studio_mesh.controls(a,s), angles={}, revision=0)
    return '姿势预览完成，可微调关节后打帧'


def poll():
    global session
    try:
        if time.time() - (ROOT / 'client').stat().st_mtime > 8:
            return 1.
        a = importlib.import_module(__package__)
        ctx = bpy.context
        s = ctx.scene.screenshot_pose
        session.mkdir(parents=True, exist_ok=True)
        state = session / 'state.json'
        request = session / 'request.json'
        answer = None
        if request.exists():
            work = request.rename(session / 'processing.json')
            try:
                req = json.loads(work.read_text('utf8'))
                if re.fullmatch('[0-9a-f]{32}', req['id']):
                    try:
                        message = handle(a, req)
                        reply = dict(ok=True, message=message)
                        if req.get('surface'):
                            try:
                                rig = ctx.view_layer.objects[req['rig']]
                                reply['mesh'] = studio_mesh.surface(rig,session / 'surface.bin')
                            except Exception as exc:
                                reply['message'] += ' · 网格同步失败 · ' + str(exc)
                    except Exception as e:
                        reply = dict(ok=False, message=str(e))
                    answer = (session / (req['id'] + '.json'), reply)
            finally:
                work.unlink(missing_ok=True)
        rigs = [[o.name, o.session_uid, o.sp_target_profile] for o in ctx.view_layer.objects
                if o.type == 'ARMATURE' and o.is_editable]
        preview = None
        if pending and (not s.target or pending['stamp'][0] != scene_id()
                        or pending['stamp'][1] != s.target.session_uid or s.last_result != pending['stamp'][3]):
            reset()
        if pending:
            preview = {k: pending[k] for k in ('token', 'job', 'rig', 'angles', 'revision')}
            preview['roles'] = [[r,a.label(r)] for r in pending['controls']]
        write(state, dict(protocol=1, viewport=1, host=bool(save_copy), unsaved=unsaved, pid=os.getpid(), scene=scene_id(), name=ctx.scene.name,
                          rigs=rigs, target=s.target.name if s.target else '', preview=preview,
                          log=a.pose_timing.history(s), runtime=str(a.runtime_dir()),
                          python=str(a.runtime_python('MEDIAPIPE')), gpu_python=str(a.runtime_python('SAM3D')),
                          sam_root=(a.sam_root_args() or ['', ''])[1], addon=str(a.HERE)))
        if answer:
            write(*answer)
    except FileNotFoundError:
        return 1.
    except Exception as e:
        print('Studio bridge:', e)
        return 2.
    return .65


def start():
    global session
    if os.name == 'nt' and not bpy.app.timers.is_registered(poll):
        session = ROOT / 'bridge' / (str(os.getpid()) + '-' + uuid.uuid4().hex)
        bpy.app.timers.register(poll, first_interval=1., persistent=True)


def stop():
    reset()
    if bpy.app.timers.is_registered(poll):
        bpy.app.timers.unregister(poll)
    if session:
        (session / 'state.json').unlink(missing_ok=True)
        (session / 'surface.bin').unlink(missing_ok=True)
