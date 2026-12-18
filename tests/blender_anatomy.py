"""Compare ManoTorch refinements on the six cached controlled poses with 3D labels."""
import sys,json
from pathlib import Path
import bpy,numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import screenshot_pose as a
sys.path.insert(0,str(root/'tools'))
import acceptance_metrics as metric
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

s.fit_projection=True
s.coordinate_mode='HYBRID'
s.full_source_rotation=True
s.auto_full_quality=True
s.auto_depth_select=True
s.whole_body=True
s.fit_iterations=40
(root/'test_output/v052').mkdir(exist_ok=True)
def vertices():
    dep=ctx.evaluated_depsgraph_get()
    blocks=[]
    for obj in ctx.scene.objects:
        if obj.type!='MESH' or not obj.visible_get() or obj.find_armature()!=rig:
            continue
        verts=obj.evaluated_get(dep).data.vertices
        xyz=np.empty(3*len(verts),dtype=np.float32)
        verts.foreach_get('co',xyz)
        blocks.append(xyz.reshape(-1,3))
    xyz=np.concatenate(blocks)
    assert np.isfinite(xyz).all()
    return xyz

rows=[]
cases=json.loads((root/'test_output/acceptance_v1/controlled.json').read_text('utf8'))['cases']
def hand_points(side):
 p=[list(rig.matrix_world@rig.pose.bones[mapping['hand.'+side]].head)]
 for f in a.finger_pose.FINGERS:
  chain=[a.finger_pose.control(rig,f,i,side) for i in (1,2,3)]
  if not all(chain):return None
  p.extend([list(rig.matrix_world@b.head) for b in chain]+[list(rig.matrix_world@chain[-1].tail)])
 return p

from screenshot_pose import precision,hand3d
import os
runtime=Path(os.environ.get('SP_RUNTIME',str(a.runtime_dir())))
a.runtime_dir=lambda:runtime
s.orient_hand_l=s.orient_hand_r=True
cal=a.orientation.calibration(rig,mapping,s)
initial=a.retarget.snapshot_pose(rig)
for key in sorted((case['id'] for case in cases),key=lambda name:name!='control_fists'):
    data=a.pose_data.read_pose(str(root/'test_output/v049'/(key+'.json')))
    gt=json.loads((root/'test_output/acceptance_v1/cases'/key/'ground_truth.json').read_text('utf8'))
    # Repopulate the new in-memory peer field from archived per-model results.
    folder=root/'test_output/v044'/key/'final.hands'
    for side,hd in data['orientation']['hands'].items():
        if hd.get('native_source')!='MANO':continue
        candidates={}
        for mode in ('HAMER','HAMER_TEXTURE','WILOR'):
            file=folder/(mode.lower()+'.json')
            if not file.exists():continue
            doc=json.loads(file.read_text('utf8'))
            if doc['hand_refinement']['hands'][side].get('adopted'):
                candidates[mode]=doc['orientation']['hands'][side]
        best,scores=precision.rank_hands(candidates,hand3d.hand_box(data,side))
        if best:
            hd['anatomy_peers']=precision.anatomy_peers(hd,candidates,best,scores)
    row=dict(case=key)
    for enabled in (False,True):
        a.retarget.restore_pose(rig,initial)
        s.hand_anatomy=enabled
        result=a.finger_pose.apply(rig,mapping,a.pose_tools.SettingsProxy(s,batch_fingers=True),data,cal)
        assert not result.get('anatomy_error'),result.get('anatomy_error')
        state={}
        for side in 'LR':
            state[side]=metric.hand(hand_points(side),gt['hands_world'][side])
        if enabled:
            row.update(on=state,audit={k:v.get('anatomy') for k,v in result['hands'].items()})
            diff=np.linalg.norm(vertices()-old,axis=1)
            row['moved']=int(np.sum(diff>1e-5))
        else:
            row.update(off=state)
            old=vertices()
    for side,audit in row['audit'].items():
        if not audit:continue
        assert audit['loss'][1]<=audit['loss'][0]+.001
        assert all(not audit['verified_px'][f] or audit['verified_px'][f][1]<=audit['verified_px'][f][0]+.001 for f in audit['accepted'])
        assert abs(row['off'][side]['palm_frame_deg']-row['on'][side]['palm_frame_deg'])<.001
    rows.append(row)
    print('ANATOMY_RESULT',key,row['moved'],[(side,row['off'][side]['finger_direction_deg'],row['on'][side]['finger_direction_deg']) for side in 'LR'],flush=True)
    (root/'test_output/v052/final.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
assert len(rows)==6 and any(r['moved'] for r in rows)
