"""One verified still preview per Blender process. Never persisted in a blend."""
import hashlib
import json
from pathlib import Path

import bpy
import numpy as np

from . import pose_timing, studio_mesh

_entry = None
IGNORE = {'rna_type','keyframe','last_result','performance_log','status','ui_section',
          'show_render_audit','ui_part','local_scope','diagnosis','quality_warnings','direct_undo_state'}
HAND = {side: {'hand_left' if side=='L' else 'hand_right','hand_grip_'+side.lower()}
        for side in 'LR'}


@bpy.app.handlers.persistent
def clear(*args):
    global _entry
    _entry = None


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).digest()


def signature(a,ctx,s):
    rig = s.target
    ctx.view_layer.update()
    params = {}
    for prop in s.bl_rna.properties:
        k = prop.identifier
        if k in IGNORE or prop.type=='COLLECTION':
            continue
        v = getattr(s,k)
        if prop.type=='POINTER':
            v = (v.session_uid,[list(row) for row in v.matrix_world]) if v else None
        elif getattr(prop,'is_array',False):
            v = tuple(v)
        params[k] = digest(v)
    path = Path(bpy.path.abspath(s.json_path))
    data = a.pose_data.read_pose(path)
    document = a.pose_tools.signature(s)
    image = a.frame_tools.source_key(data)
    graph = ctx.evaluated_depsgraph_get()
    mesh = hashlib.sha256()
    for obj in ctx.view_layer.objects:
        if not studio_mesh.belongs(obj,rig):
            continue
        ob = obj.evaluated_get(graph)
        coords = np.empty(len(ob.data.vertices)*3,np.float32)
        ob.data.vertices.foreach_get('co',coords)
        mesh.update(digest((obj.session_uid,obj.data.session_uid,len(ob.data.polygons),
                            [tuple(r) for r in ob.matrix_world])))
        mesh.update(coords)
    pose = a.retarget.snapshot_pose(rig)
    anim = rig.animation_data
    action = anim.action if anim else None
    # Original animation can be edited while its muted preview copy is active.
    temporary = rig.get('sp_animation_preview')
    original = bpy.data.actions.get(json.loads(temporary)['snapshot'].get('action') or '') if temporary else None
    curves = hashlib.sha256()
    for act in (action,original):
        if not act:
            continue
        curves.update(digest((act.name,act.session_uid)))
        for fc in a.animation_preview.curves(act):
            curves.update(digest((fc.data_path,fc.array_index,fc.mute)))
            for attr in ('co','handle_left','handle_right'):
                arr = np.empty(2*len(fc.keyframe_points),np.float32)
                if len(arr):
                    fc.keyframe_points.foreach_get(attr,arr)
                    curves.update(arr)
    identity = (curves.hexdigest(),ctx.scene.session_uid,ctx.view_layer.name,ctx.scene.frame_current,ctx.scene.frame_subframe,
                rig.session_uid,rig.data.session_uid,rig.sp_target_profile,rig.mode,
                action.session_uid if action else None,
                [(t.name,t.mute,t.is_solo) for t in anim.nla_tracks] if anim else [],
                a.character_tools.fingerprint(rig),document,image,mesh.hexdigest(),
                [(r.role,r.bone,r.enabled) for r in s.mapping],rig.get('sp_animation_preview'),
                [[tuple(row) for row in b.matrix] for b in rig.pose.bones],pose,
                [(k,rig.get(k)) for k in rig.keys() if k.startswith(('sp_','screenshot_pose'))],
                s.last_result)
    markers = {o['sp_joint']:(o.session_uid,tuple(o.location),tuple(o.matrix_world.translation))
               for o in a.preview.marker_objects(s)}
    if not markers:
        raise ValueError('关节点已移除')
    return digest(identity),params,markers,pose


def plan(old,current,s):
    if not old or old[0]!=current[0]:
        return 'FULL'
    changed = {k for k,v in old[1].items() if current[1].get(k)!=v}
    if old[2].keys()!=current[2].keys():
        return 'FULL'
    moved = {k for k,v in old[2].items() if current[2][k]!=v}
    if not changed and not moved:
        return 'HIT'
    if (s.keyframe or s.strength!=1 or s.contact_enabled or s.ground_feet
            or s.mesh_contact_mode!='OFF' or s.chosen_candidate or s.render_refine):
        return 'FULL'
    if not moved and changed=={'hand_spread'}:
        sides = [k for k,p in [('L',s.hand_left),('R',s.hand_right)] if p=='V']
        if len(sides)==1:
            return 'HAND_'+sides[0]
    for side in 'LR':
        preset = s.hand_left if side=='L' else s.hand_right
        if not moved and changed <= HAND[side] and preset!='NONE':
            return 'HAND_'+side
        if not changed and moved <= {'knee.'+side,'ankle.'+side}:
            return 'LEG_'+side
    return 'FULL'


def local(a,ctx,s,scope,result):
    report = a.pose_tools.apply_local(ctx,s,scope=scope,update_palm=False,keyframe=False)
    if not report['touched']:
        raise ValueError('未更新控制器')
    result['local_update'] = report
    result['touched'] = sorted(set(result.get('touched',[]))|set(report['touched']))
    result['warnings'] = list(dict.fromkeys(result.get('warnings',[])+report['warnings']))
    if scope.startswith('HAND'):
        result.get('fingers',{}).get('hands',{}).pop(scope[-1],None)
    if result.get('fit'):
        if scope.startswith('LEG'):
            data = a.pose_data.read_pose(bpy.path.abspath(s.json_path))
            obs,weights = a.projection_fit.observations(s,data)
            result['fit'].update(observed=obs.tolist(),weights=weights.tolist())
        a.contact_targets.refresh_fit(s.target,a.pose_tools.mapping_for(s),result['fit'],contact=False)
    return result


def apply(a,ctx,s):
    global _entry
    eligible = bool(s.preview_reuse and s.target and s.strength and not a.studio_bridge.frozen
                    and not s.candidate_state and not s.chosen_candidate and ctx.mode in ('POSE','OBJECT'))
    previous = _entry
    clear()
    mode = 'FULL' if eligible else 'OFF'
    frozen = a.studio_bridge.frozen
    if eligible and previous:
        try:
            current = pose_timing.call('cache',signature,a,ctx,s)
            mode = plan(previous,current,s)
            if mode!='FULL':
                result = a.pose_tools.last_result(s)
                if mode!='HIT':
                    try:
                        result = pose_timing.call('local',local,a,ctx,s,mode,result)
                    except Exception:
                        a.retarget.restore_pose(s.target,current[3])
                        raise
                frozen = (a.retarget.snapshot_pose(s.target),result)
        except Exception as exc:
            print('Screenshot Pose cache fallback:',exc)
            mode = 'FULL'
    def solve(context,settings):
        result = a._solve_current(context,settings)
        if settings.render_refine:
            from . import render_fit
            data = a.pose_data.read_pose(bpy.path.abspath(settings.json_path))
            result['render_fit'] = pose_timing.call('render',render_fit.refine,a,context,settings,data,result)
        return result
    result = a.frame_tools.apply(ctx,s,solve,frozen)
    result['reuse'] = mode
    result['review_context'] = a.review_tools.context_stamp(s)
    s.last_result = json.dumps(result,ensure_ascii=False,default=str)
    if result.get('fit',{}).get('source_guard'):
        s.status += '；源三维姿势保护'
    if mode not in ('FULL','OFF'):
        s.status += ' · '+pose_timing.reuse_label(mode)
    if eligible and not s.keyframe:
        try:
            _entry = pose_timing.call('cache',signature,a,ctx,s)[:3]
        except Exception as exc:
            print('Screenshot Pose cache unavailable:',exc)
    return result
