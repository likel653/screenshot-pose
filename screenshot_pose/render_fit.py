"""Bounded analysis-by-synthesis of actual evaluated mesh silhouettes."""
import json
import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from mathutils import Quaternion,Vector
from . import camera_data,projection_fit,render_math,render_score,retarget,source_fit_math,studio_mesh


def reference(a,data,obs):
    h,w=data['image']['height'],data['image']['width']
    scale=min(1.,512/max(w,h))
    size=[round(h*scale),round(w*scale)]
    spec=dict(image=data['image']['path'],shape=[h,w],size=size,uv=(obs*size[1]).tolist())
    with TemporaryDirectory(prefix='sp_fit_') as tmp:
        file=Path(tmp)/'source.json'
        file.write_text(json.dumps(spec),'utf8')
        env=dict(os.environ,PYTHONUTF8='1')
        proc=subprocess.run([str(a.runtime_python()),str(a.HERE/'worker_render_mask.py'),str(file)],
                capture_output=True,env=env,timeout=40,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if proc.returncode:
            raise ValueError(proc.stderr.decode('utf8','replace').strip().splitlines()[-1][:140] if proc.stderr else '原图分割失败')
        return np.fromfile(file.with_suffix('.mask'),np.uint8).reshape(size)>0


def surface(ctx,rig,camera,shape):
    graph=ctx.evaluated_depsgraph_get()
    mask=np.zeros(shape,bool)
    count=0
    for obj in ctx.view_layer.objects:
        if not studio_mesh.belongs(obj,rig):
            continue
        ob=obj.evaluated_get(graph)
        me=ob.data
        n=len(me.loop_triangles)
        if not n:
            continue
        count+=n
        if count>2500000:
            raise ValueError('网格过密，请降低视口细分')
        co=np.empty((len(me.vertices),3),np.float32)
        me.vertices.foreach_get('co',co.ravel())
        mat=np.array(ob.matrix_world)
        uv=camera_data.project(co@mat[:3,:3].T+mat[:3,3],camera)*shape[1]
        if not np.isfinite(uv).all():
            raise ValueError('投影无效')
        faces=np.empty((n,3),np.int32)
        me.loop_triangles.foreach_get('vertices',faces.ravel())
        mask |= render_math.raster(uv,faces,shape)
    if not count or not mask.any():
        raise ValueError('未找到可见的角色蒙皮')
    return mask


def skip(reason):
    return dict(state='跳过',note=reason,touched=[])


def refine(a,ctx,s,data,result):
    rig=s.target
    fit=result.get('fit') or {}
    if not fit.get('camera') or s.strength!=1 or not s.switch_fk:
        return skip('需要完整投影拟合、FK 和 100% 强度')
    if s.contact_enabled or s.ground_feet or s.mesh_contact_mode!='OFF':
        return skip('优先保留接触与接地')
    if (s.chosen_candidate or data.get('pose_count',1)!=1 or data.get('edited_indices')
            or a.pose_tools.edited(s,data) or a.pose_data.lower_body_cropped(data)):
        return skip('仅用于单人全身原图，保留手动编辑')
    before=retarget.snapshot_pose(rig)
    try:
        return optimize(a,ctx,s,data,result,fit)
    except Exception as exc:
        retarget.restore_pose(rig,before)
        return skip('已保留原姿势 · '+str(exc)[:140])


def optimize(a,ctx,s,data,result,fit):
    rig=s.target
    mapping=a.pose_tools.mapping_for(s)
    camera=fit['camera']
    obs,w=projection_fit.observations(s,data)
    ref=reference(a,data,obs)
    width=data['image']['width']
    R=np.array(camera['rotation'])
    axis=Vector(R[1])
    base=projection_fit.points(rig,mapping)
    guard=fit.get('source_guard') or {}
    anchor=np.array(guard.get('reference_points',base))
    max_change=max(8.5,max(source_fit_math.deviation(base,anchor)))
    # Fixed windows and camera prevent a proposal from moving its own scoring area.
    pixels=obs*width
    rules=render_score.depth_rules(data,pixels,w)
    palms={}
    hand_uv={}
    for side,info in result.get('orientation',{}).get('hands',{}).items():
        if side not in ('L','R') or 'target_quaternion' not in info:
            continue
        hand=rig.pose.bones.get(mapping.get('hand.'+side,''))
        forearm=rig.pose.bones.get(mapping.get('forearm.'+side,''))
        if hand is None or forearm is None:
            continue
        palms[side]=(hand,forearm,Quaternion(info['target_quaternion']).normalized())
        points=data.get('orientation',{}).get('hands',{}).get(side,{}).get('landmarks')
        if points is not None:
            uv=np.asarray(points,float)
            if uv.shape==(21,2) and np.isfinite(uv).all() and np.max(np.abs(uv))<2:
                hand_uv[side]=uv*np.array([ref.shape[1],ref.shape[0]])
    windows=render_score.regions(ref.shape,obs*ref.shape[1],w,hand_uv)
    def metrics(p):
        angles={}
        for side,(hand,_,target) in palms.items():
            q=hand.matrix.to_quaternion().rotation_difference(target)
            angles[side]=math.degrees(min(q.angle,abs(2*math.pi-q.angle)))
        return dict(rms=camera_data.error(camera_data.project(p,camera),obs,w)*width,
                    palms=angles,depth=render_score.margins(p,R,rules).tolist())
    def measure(m):
        mask=surface(ctx,rig,camera,ref.shape)
        m.update(iou=render_math.iou(mask,ref),parts=render_score.local_iou(mask,ref,windows))
        m['score']=render_score.score(m,width)
        return m
    initial=measure(metrics(base))
    if initial['iou']<.35 or initial['rms']>width*.09:
        return skip('轮廓或相机可信度不足，保留原姿势')

    # Preserve the chosen palm target (including manual flip, roll and wrist limits).
    def compensate(side):
        if side not in palms:
            return
        hand,forearm,target=palms[side]
        if any(hand.lock_rotation) or not a.orientation._safe(hand,rig):
            return
        neutral=(forearm.matrix.to_quaternion()@forearm.bone.matrix_local.to_quaternion().inverted()
                 @hand.bone.matrix_local.to_quaternion())
        q,_=a.orientation._clamp_wrist(target,neutral,(hand.head-forearm.head).normalized(),s.wrist_limit)
        a.orientation._absolute(rig,hand,q)

    links=[]
    locked=set(data.get('screenshot_recovered_wrists',()))|set(data.get('hidden_arms',()))
    for side,idx in [('L',0),('R',6)]:
        for role,child,j in [('upper_arm','forearm',idx),('forearm','hand',idx+1),
                             ('thigh','shin',idx+3),('shin','foot',idx+4)]:
            arm=j%6<3
            if min(w[j:j+2])<.45 or (arm and side in locked):
                continue
            if not arm and (s.foot_pose or guard.get('explicit_support_priority')):
                continue
            bone=rig.pose.bones[mapping[role+'.'+side]]
            distal=rig.pose.bones[mapping[child+'.'+side]]
            if a.full_rig.safe(bone,rig) and not any(bone.lock_rotation):
                links.append((role+'.'+side,bone,distal,j,side if arm else None))
    if not links:
        return skip('没有可安全微调的四肢控制骨')
    bones={b.name:b for _,b,_,_,_ in links}
    bones.update({hand.name:hand for hand,_,_ in palms.values()})
    attrs={name:{'QUATERNION':'rotation_quaternion','AXIS_ANGLE':'rotation_axis_angle'}.get(b.rotation_mode,'rotation_euler')
           for name,b in bones.items()}
    def read():
        return {n:tuple(getattr(b,attrs[n])) for n,b in bones.items()}
    def restore(state):
        changed=False
        for n,b in bones.items():
            if tuple(getattr(b,attrs[n]))!=state[n]:
                setattr(b,attrs[n],state[n])
                changed=True
        if changed:
            retarget._update(rig)
    def safe_geometry(p):
        return (max(source_fit_math.deviation(p,base))<=4. and
                max(source_fit_math.deviation(p,anchor))<=max_change+.0001 and
                np.max(np.abs((p-base)@R[1]))<.004*max(np.ptp(base,axis=0)))

    # Keep multiple complete evaluated poses, including alternatives that a
    # greedy search would discard before a second link can compensate.
    original=read()
    winner=(initial,original,[])
    beam=[winner]
    trials=rendered=0
    rejected={}
    for step in (2.,.8):
        for role,bone,distal,j,side in links:
            candidates=list(beam)
            for parent,state,edits in beam:
                restore(state)
                start=projection_fit.points(rig,mapping)
                vector=Vector(start[j+1]-start[j])
                moves=[(axis,step,'plane'),(axis,-step,'plane')]
                # Permit a very small depth adjustment only at an evidenced overlap.
                if any(min(r[:2])<=j+1<=max(r[:2]) or min(r[3:5])<=j+1<=max(r[3:5]) for r in rules):
                    tilt=axis.cross(vector)
                    if tilt.length>1e-6:
                        moves.extend((tilt.normalized(),sign*step*.35,'depth') for sign in (-1,1))
                for direction,degrees,kind in moves:
                    restore(state)
                    projection_fit._aim_link(rig,bone,distal,Quaternion(direction,math.radians(degrees))@vector)
                    if side:
                        compensate(side)
                    trials+=1
                    p=projection_fit.points(rig,mapping)
                    m=metrics(p)
                    reason='geometry' if not safe_geometry(p) else render_score.guard(initial,dict(m,parts={}))
                    if not reason:
                        measure(m)
                        rendered+=1
                        reason=render_score.guard(initial,m)
                    if reason:
                        rejected[reason]=rejected.get(reason,0)+1
                        continue
                    proposal=(m,read(),edits+[[role,degrees,kind]])
                    candidates.append(proposal)
                    if m['score']>winner[0]['score'] and render_score.acceptable(initial,m,width):
                        winner=proposal
            beam=[]
            seen=set()
            for item in sorted(candidates,key=lambda x:-x[0]['score']):
                key=tuple(round(x,5) for values in item[1].values() for x in values)
                if key not in seen:
                    beam.append(item)
                    seen.add(key)
                if len(beam)==3:
                    break

    _,state,edits=winner
    restore(state)
    final=projection_fit.points(rig,mapping)
    verified=measure(metrics(final))
    touched=sorted(n for n in state if state[n]!=original[n])
    if touched and (not safe_geometry(final) or not render_score.acceptable(initial,verified,width)):
        raise ValueError('最终复核未改善')
    if touched:
        fit.update(points=final.tolist(),after_projection=camera_data.project(final,camera).tolist(),
                   after_px=verified['rms'],accepted=True,touched=sorted(set(fit.get('touched',[]))|set(touched)))
        if guard:
            guard['final_max_link_change_deg']=max(source_fit_math.deviation(final,anchor))
        result['touched']=sorted(set(result.get('touched',[]))|set(touched))
        for side,error in verified['palms'].items():
            result['orientation']['hands'][side]['rotation_error_deg']=error
    first=(initial['iou'],initial['rms'])
    last=(verified['iou'],verified['rms'])
    note=(f'轮廓交并比 {first[0]:.2%} → {last[0]:.2%}，关节误差 {first[1]:.2f} → {last[1]:.2f} px，'
          f'试算 {trials} 次，网格复核 {rendered} 次')
    return dict(state='采用' if touched else '保留',note=note,before=first,after=last,
                trials=trials,rendered=rendered,touched=touched,edits=edits,resolution=list(ref.shape),
                initial=initial,verified=verified,orders=rules,rejected=rejected)
