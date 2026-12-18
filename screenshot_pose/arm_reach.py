"""Reach assistance for full still poses and explicit world-space palm pins."""
import math
import numpy as np
from mathutils import Matrix,Vector
from . import (camera_data,contact_targets,fit_math,orientation,projection_fit,
               reach_math as rm,retarget,torso_fit,whole_body_fit)


def controls(rig,mapping,sides,limit):
    extra=[]
    for side in sides:
        arm=rig.pose.bones[mapping['upper_arm.'+side]]
        for b in arm.parent_recursive:
            if any(token in b.name.lower() for token in ('clavicle','shoulder','锁骨','鎖骨','肩')):
                if b.name.startswith(('DEF-','MCH-','ORG-')):
                    continue
                extra.append(b.name)
                break
    candidates=torso_fit.controls_for(rig,mapping,respect_locks=True,extra_shoulders=extra)
    torso={mapping.get('spine'),mapping.get('chest')}
    selected=[]
    for c in candidates:
        if c['name']==mapping.get('hips') or set(c['points'])&{3,4,5,9,10,11}:
            continue
        if not any(rm.ROOTS[side] in c['points'] for side in sides):
            continue
        spine=c['name'] in torso
        selected.append(dict(c,torso=spine,limit=math.radians(min(limit*.25,3.) if spine else limit)))
    for c in selected:
        parent=rig.pose.bones[c['name']]
        c['children']=[i for i,child in enumerate(selected) if parent in rig.pose.bones[child['name']].parent_recursive]
    return selected


def angle(q,r):
    return math.degrees(2*math.acos(min(1.,abs(q.normalized().dot(r.normalized())))))


def solve(rig,mapping,s,goals,poles=None,screen=None,objects=()):
    result=dict(accepted=False,reason='within_reach',touched=[])
    if not goals:
        return result
    before=projection_fit.points(rig,mapping)
    lengths=rm.spans(before)
    span=float(lengths.sum(1).mean())
    goals={side:np.array(t,float) for side,t in goals.items()}
    def errors(p):
        return {side:float(np.linalg.norm(p[i+2]-goals.get(side,before[i+2]))) for side,i in rm.ROOTS.items()}
    initial=errors(before)
    result['before']=initial
    if max(initial.values())<span*.003:
        return result
    scale=rig.matrix_world.to_scale()
    if min(scale)<=0 or max(scale)>min(scale)*1.001:
        return dict(result,reason='nonuniform_scale')
    snapshot=retarget.snapshot_pose(rig)
    try:
        group=controls(rig,mapping,goals,s.shoulder_reach_limit)
        if not group:
            return dict(result,reason='no_controls')
        plan=rm.propose(before,group,goals)
        if not plan:
            return dict(result,reason='no_reach_gain')
        result['stage']=plan['stage']
        head=rig.pose.bones.get(mapping.get('head',''))
        if head:
            head_pos=rig.matrix_world@head.head
            head_rot=head.matrix.to_quaternion().copy()
        pins=[(obj,np.array(obj.matrix_world)) for obj in objects if obj is not None]
        chains={side:contact_targets.chain(rig,mapping,'HAND',side) for side in rm.ROOTS}
        rotations={side:b[-1].matrix.to_quaternion().copy() for side,b in chains.items()}
        world=rig.matrix_world.to_quaternion().to_matrix()
        touched=[]
        amounts={}
        for c,v in zip(group,plan['rotations']):
            if np.linalg.norm(v)<1e-6:
                continue
            bone=rig.pose.bones[c['name']]
            delta=world.transposed()@Matrix(fit_math.rotation(v).tolist())@world
            orientation._absolute(rig,bone,delta.to_quaternion()@bone.matrix.to_quaternion())
            amounts[bone.name]=float(np.degrees(np.linalg.norm(v)))
            touched.append(bone.name)
        if head and plan['stage']=='torso' and orientation._safe(head,rig) and not any(head.lock_rotation):
            orientation._absolute(rig,head,head_rot)
            touched.append(head.name)
        for side,i in rm.ROOTS.items():
            bones=chains[side]
            if side not in goals and (rig.matrix_world@bones[2].head-Vector(before[i+2])).length<span*1e-5:
                continue
            pole=(poles or {}).get(side,Vector(before[i+1]))
            contact_targets.solve_chain(rig,bones,Vector(goals.get(side,before[i+2])),pole,rotations[side])
            touched.extend(b.name for b in bones)
        actual=projection_fit.points(rig,mapping)
        residual=errors(actual)
        legs=[3,4,5,9,10,11]
        drift=float(np.linalg.norm(actual[legs]-before[legs],axis=1).max())
        head_drift=(rig.matrix_world@head.head-head_pos).length if head else 0.
        result.update(trial=residual,rotations_deg=amounts,leg_drift=drift,head_drift=head_drift)
        if not np.isfinite(actual).all() or max(abs((rm.spans(actual)/lengths-1).ravel()))>.002:
            return dict(result,reason='length_guard')
        if drift>span*.0002 or head_drift>span*.08 or (head and angle(head_rot,head.matrix.to_quaternion())>1):
            return dict(result,reason='body_guard')
        if any(np.max(abs(np.array(obj.matrix_world)-old))>1e-5 for obj,old in pins):
            return dict(result,reason='moving_target')
        for side,i in rm.ROOTS.items():
            if angle(rotations[side],chains[side][-1].matrix.to_quaternion())>1:
                return dict(result,reason='orientation_guard')
            if residual[side]>initial[side]+span*.001:
                return dict(result,reason='other_wrist_guard')
            # Keep the bend side whenever the old elbow plane is well defined.
            def plane(p):
                return np.cross(p[i+1]-p[i],p[i+2]-p[i+1])
            a,b=plane(before),plane(actual)
            if min(np.linalg.norm(a),np.linalg.norm(b))>span**2*.02 and a@b<0:
                return dict(result,reason='elbow_guard')
        if sum(initial.values())-sum(residual.values())<max(.002*span,.025*sum(initial.values())):
            return dict(result,reason='insufficient_gain')
        if screen is not None:
            obs,weights,cam,width,guard=screen
            if guard:
                from . import source_fit_math
                reference=np.asarray(guard['reference_points'])
                prev,trial=[source_fit_math.deviation(q,reference) for q in (before,actual)]
                if any(y>max(8.5,x+.01) for x,y in zip(prev,trial)):
                    return dict(result,reason='source_guard')
            old,new=[camera_data.project(p,cam) for p in (before,actual)]
            a,b=[camera_data.error(x,obs,weights)*width for x in (old,new)]
            result['trial_px']=[float(a),float(b)]
            if b>=a or np.any((np.linalg.norm(new-obs,axis=1)-np.linalg.norm(old-obs,axis=1))[weights>.7]>.008):
                return dict(result,reason='projection_guard')
        result.update(accepted=True,reason='verified',touched=sorted(set(touched)))
        return result
    finally:
        if not result['accepted']:
            retarget.restore_pose(rig,snapshot,restore_animation=False)


def screenshot(rig,mapping,s,data,fit):
    p=projection_fit.points(rig,mapping)
    w,h=data['image']['width'],data['image']['height']
    lm=[data['landmarks'][i] for i in (11,13,15,23,25,27,12,14,16,24,26,28)]
    uv=np.array([[x['x'],x['y']*h/w] for x in lm])
    confidence=np.array([0. if x.get('outside_frame') else min(x['visibility'],x['presence']) for x in lm])
    weights=whole_body_fit.effective_weights(data,confidence)
    info=data.get('precision_body',{}).get('image_fit',{})
    for idx in info.get('uncertain',[])+info.get('hidden',[]):
        weights[idx]=0
    for side in set(data.get('screenshot_wrist_disagreements',()))|set(data.get('hidden_arms',())):
        weights[rm.ROOTS[side]+2]=0
    if min(weights[[0,3,6,9]])<.6:
        return dict(accepted=False,reason='weak_torso')
    if fit and fit.get('camera'):
        cam=fit['camera']
    else:
        anchors=weights.copy()
        anchors[[2,8]]=0
        _,cam,_=fit_math.project(p,uv,anchors)
    goals=rm.image_goals(p,uv,weights,cam)
    return solve(rig,mapping,s,goals,screen=(uv,weights,cam,w,(fit or {}).get('source_guard')))
