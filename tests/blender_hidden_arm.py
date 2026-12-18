"""Compare hidden arm inference on the six cached controlled poses with 3D labels."""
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
(root/'test_output/v051').mkdir(exist_ok=True)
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
for key in sorted((case['id'] for case in cases),key=lambda name:name!='control_occluded'):
    file=root/'test_output/v049'/(key+'.json')
    a.animation_preview.end(rig)
    gt=json.loads((root/'test_output/acceptance_v1/cases'/file.stem/'ground_truth.json').read_text('utf8'))
    target=np.array(gt['body_world'])@np.array(gt['world_to_camera_axes']).T
    s.json_path=str(file)
    data=a.pose_data.read_pose(s.json_path)
    a.preview.make_preview(ctx,s,data)
    before=a.retarget.snapshot_pose(rig)
    row=dict(case=file.stem)
    for enabled in (False,True):
        a.animation_preview.end(rig)
        a.retarget.restore_pose(rig,before)
        s.hidden_arm_l=s.hidden_arm_r='AUTO' if enabled else 'OFF'
        result=a.apply_current(ctx,s)
        points=a.projection_fit.points(rig,a.pose_tools.mapping_for(s))
        assert np.isfinite(points).all()
        camera=np.array(result['fit']['camera']['rotation'])
        row['on' if enabled else 'off']=metric.body(points@camera.T,target)
        if not enabled:
            baseline=points
            original=vertices()
        else:
            changed=np.linalg.norm(vertices()-original,axis=1)
            row.update(vertices=len(original),moved=int(np.sum(changed>1e-5)))
        if enabled:
            row.update(review=result.get('hidden_arm'),drift=float(np.max(abs(points-baseline))))
    print('REGRESSION',row['case'],row['review'],flush=True)
    assert row['review'] is not None
    if key=='control_occluded':
        assert row['moved']>0
        assert row['review']['applied']=={'R':'BACK'},row
        assert row['on']['mean_direction_deg']<row['off']['mean_direction_deg']
        a.animation_preview.end(rig)
        a.retarget.restore_pose(rig,before)
        s.hidden_arm_l='NECK'
        result=a.apply_current(ctx,s)
        points=a.projection_fit.points(rig,mapping)
        row['hint']=metric.body(points@np.array(result['fit']['camera']['rotation']).T,target)
        assert result['hidden_arm']['applied']=={'R':'BACK','L':'NECK'}
        assert row['hint']['mean_direction_deg']<row['on']['mean_direction_deg']
    else:
        assert not row['review']['applied'] and row['drift']<1e-5 and not row['moved']
    rows.append(row)
    (root/'test_output/v051/verified.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False,default=str),encoding='utf8')
assert len(rows)==6
