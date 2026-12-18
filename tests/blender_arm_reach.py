"""Real rig reach, dual palm pins, scope guards, and evaluated mesh checks."""
import sys,json
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import screenshot_pose as a
from screenshot_pose import arm_reach
a.register()
ctx=bpy.context
s=ctx.scene.screenshot_pose
rig=bpy.data.objects['rig_D']
s.target=rig
a.set_mapping(s)
mapping=a.pose_tools.mapping_for(s)
if rig.animation_data:
    rig.animation_data.action=None
    for t in rig.animation_data.nla_tracks:t.mute=True
s.keyframe=False
s.json_path=str(root/'test_output/v049/live/SAM3D/pose.json')
data=a.pose_data.read_pose(s.json_path)
a.preview.make_preview(ctx,s,data)
a.apply_current(ctx,s)
s.contact_enabled=True
s.support_l=s.support_r='FREE'
s.support_move_pelvis=False
s.hand_contact_l=s.hand_contact_r='FREE'
for side in 'LR':
    assert bpy.ops.screenshot_pose.contact_target(endpoint='HAND_'+side)=={'FINISHED'}
a.retarget._update(rig)
initial=a.retarget.snapshot_pose(rig)
cal=a.foot_pose.sole_calibration(rig,mapping)
def positions():
    return a.projection_fit.points(rig,mapping)
base=positions()
objs=[s.hand_target_l,s.hand_target_r]
offsets=[obj.matrix_world.translation-Vector(base[i]) for obj,i in zip(objs,(2,8))]
def endpoint(i,amount):
    direction=Vector((.15 if i==0 else -.15,-1.,.02)).normalized()
    length=sum(np.linalg.norm(np.diff(base[i:i+3],axis=0),axis=1))
    return Vector(base[i])+direction*float(length+amount)
out=root/'test_output/v050'
out.mkdir(exist_ok=True)
rows=[]
def mesh():
    dep=ctx.evaluated_depsgraph_get()
    blocks=[]
    for obj in ctx.scene.objects:
        if obj.type!='MESH' or not obj.visible_get() or obj.find_armature()!=rig:continue
        ev=obj.evaluated_get(dep)
        v=ev.data.vertices
        xyz=np.empty(3*len(v),dtype=np.float32)
        v.foreach_get('co',xyz)
        blocks.append(xyz.reshape(-1,3))
    result=np.concatenate(blocks)
    assert len(result)>0 and np.isfinite(result).all()
    return result
for name,gap,second,scope in [('short',.012,None,'ALL'),('long',.04,None,'ALL'),
                              ('dual',.035,.025,'ALL'),('reachable',-.06,None,'ALL'),
                              ('local',.04,None,'HAND_L'),('far',.22,None,'ALL')]:
    s.hand_contact_l='SURFACE'
    s.hand_contact_r='FREE' if second is None else 'SURFACE'
    objs[0].location=endpoint(0,gap)+offsets[0]
    if second is not None:objs[1].location=endpoint(6,second)+offsets[1]
    row=dict(case=name)
    for enabled in (False,True):
        a.retarget.restore_pose(rig,initial)
        s.shoulder_reach=enabled
        report=a.contact_targets.apply(rig,mapping,s,data,scope,calibration=cal)
        after=positions()
        state=dict(error={k:v['palm_error'] for k,v in report['hands'].items()},
                   opposite_drift=float(np.linalg.norm(after[8]-base[8])),
                   foot_drift=float(np.linalg.norm(after[[5,11]]-base[[5,11]])),
                   reach=report.get('reach',{}))
        row['on' if enabled else 'off']=state
        if not enabled:baseline=mesh()
        else:
            moved=np.linalg.norm(mesh()-baseline,axis=1)
            row.update(vertices=len(moved),moved=int(np.sum(moved>1e-5)))
    rows.append(row)
    print('REACH_RESULT',name,row['off']['error'],row['on'],row['moved'],flush=True)
    (out/'rig.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
    if name in ('local','reachable'):
        assert row['moved']==0
    else:
        assert state['reach']['accepted'] and row['moved']>0
        assert all(v<row['off']['error'][side] for side,v in state['error'].items())
        assert state['foot_drift']<1e-5
        if second is None:assert state['opposite_drift']<1e-5

# Synthetic screenshot on evaluated rig
from screenshot_pose import camera_data
import copy
a.retarget.restore_pose(rig,initial)
s.contact_enabled=False
s.shoulder_reach=True
bones=a.contact_targets.chain(rig,mapping,'HAND','L')
length=float(sum(np.linalg.norm(np.diff(base[:3],axis=0),axis=1)))
direction=Vector((.4,0,.92)).normalized()
a.contact_targets.solve_chain(rig,bones,Vector(base[0])+direction*(length+.01),Vector(base[1]),bones[2].matrix.to_quaternion().copy())
doc=copy.deepcopy(data)
doc.pop('screenshot_wrist_disagreements',None)
doc.update(precision_body={},wholebody=[])
cam=dict(rotation=np.eye(3).tolist(),shift=[.5,1.1],scale=.45)
q=positions()
q[:3]+=np.array(direction)*.02
uv=camera_data.project(q,cam)
w,h=doc['image']['width'],doc['image']['height']
for k,(x,y) in zip((11,13,15,23,25,27,12,14,16,24,26,28),uv):
    doc['landmarks'][k].update(x=float(x),y=float(y*w/h),visibility=1.,presence=1.,outside_frame=False)
original=positions()
# Force the projection guard to reject a valid geometric solution.
rejected=arm_reach.solve(rig,mapping,s,{'L':q[2]},screen=(camera_data.project(original,cam),np.ones(12),cam,w,None))
assert rejected['reason']=='projection_guard',rejected
rollback=float(np.max(abs(positions()-original)))
assert rollback<1e-5,rollback
screen=arm_reach.screenshot(rig,mapping,s,doc,dict(camera=cam,source_guard=dict(reference_points=original.tolist())))
print('SCREEN_CHECK',screen,flush=True)
a.animation_preview.end(rig)
s.hand_contact_l='SURFACE'
s.hand_contact_r='FREE'
s.contact_enabled=True
s.keyframe=True
objs[0].location=endpoint(0,.035)+offsets[0]
a.retarget._update(rig)
r=a.apply_current(ctx,s)
print('KEY_CHECK',r.get('contacts'),flush=True)
frame=ctx.scene.frame_current
pts=positions()
ctx.scene.frame_set(frame+1)
ctx.scene.frame_set(frame)
drift=float(np.max(abs(positions()-pts)))
extra=dict(rollback=rollback,screen=screen,replay_drift=drift,action=rig.animation_data.action.name,contacts=r['contacts'])
(out/'extra.json').write_text(json.dumps(extra,indent=2,ensure_ascii=False,default=str),encoding='utf8')
assert r['contacts']['reach']['accepted'] and drift<1e-5,drift
assert screen['accepted'] and screen['trial_px'][1]<screen['trial_px'][0]
print('REACH_COMPLETE',len(rows))
