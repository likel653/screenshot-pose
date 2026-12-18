"""Replay cached native poses on the actual rig, without saving the input project."""
import sys,json
from pathlib import Path

import bpy
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
import screenshot_pose as a
from screenshot_pose import depth_search as ds,worker_sam,sam_data
import acceptance_metrics as metric

a.register()
scene=bpy.context.scene
s=scene.screenshot_pose
rig=bpy.data.objects['rig_D']
s.target=rig
a.set_mapping(s)
mapping=a.pose_tools.mapping_for(s)
if rig.animation_data:
    rig.animation_data.action=None
    for t in rig.animation_data.nla_tracks:
        t.mute=True
s.keyframe=False
s.fit_projection=True
s.coordinate_mode='HYBRID'
s.full_source_rotation=True
s.auto_full_quality=True
s.auto_depth_select=True
s.whole_body=True
s.fit_iterations=40
initial=a.retarget.snapshot_pose(rig)
meshes=[o for o in scene.objects if o.type=='MESH' and o.visible_get() and any(
    m.type=='ARMATURE' and m.object==rig for m in o.modifiers)]
assert meshes,'No visible skinned meshes'
def coordinates():
    dep=bpy.context.evaluated_depsgraph_get()
    blocks=[]
    for obj in meshes:
        ev=obj.evaluated_get(dep)
        v=ev.data.vertices
        xyz=np.empty(3*len(v),dtype=np.float32)
        v.foreach_get('co',xyz)
        mat=np.array(ev.matrix_world)
        blocks.append(xyz.reshape(-1,3)@mat[:3,:3].T+mat[:3,3])
    mesh=np.concatenate(blocks)
    assert len(mesh)>0 and np.isfinite(mesh).all()
    return mesh
root=ROOT/'test_output'
limbs='--limbs' in sys.argv
image_review='--image-fit' in sys.argv
extra='--pilot' in sys.argv
if limbs:
    out=root/('v049/pilot_release' if extra else 'v049/release')
else:
    out=root/('v047/rig' if image_review else 'v046/rig')
out.mkdir(parents=True,exist_ok=True)
def read(p):
    return json.loads(p.read_text(encoding='utf8'))

names=read(ROOT/'screenshot_pose/sam_geometry.json')['names']
results=[]
cases=read(root/'v045/replay.json')
if extra:
    assert limbs
    cases=[r for r in read(root/'v049/pilot.json') if r['report']['changed']]
    s.orient_hand_l=False;s.orient_hand_r=False;s.finger_joints=False;s.foot_pose=False
for row in cases:
    key=row['case']
    if not limbs:
        folder=root/'v044'/key
        base=read(folder/'final.json')
        raw={'original':worker_sam.read_result(folder/'ultra.body.sam.bin')}
        for k in ('tight','wide','context','mirror'):
            raw[k]=worker_sam.read_result(folder/'ultra.body.precision'/(k+'.bin'))
        views=[ds.sam_view(v,names,k=='mirror') for k,v in raw.items() if 'rejected' not in row['body']['candidates'][k]]
        if row['after']!=row['before']:
            doc=sam_data.convert(raw[row['after']],read(folder/'ultra.body.sam.reference.json'),camera=base['sam3d']['camera_estimate'])
            for field in ('world_landmarks','full_skeleton','body_candidates'):
                base[field]=doc[field]
        base['precision_body']=row['body']
    gt=read(root/'pose_lab/pilot'/key/'labels.json' if extra else root/'acceptance_v1/cases'/key/'ground_truth.json')
    target=np.array(gt['body_world'])@np.array(gt['world_to_camera_axes']).T
    result=dict(case=key)
    if limbs:
        current=read(root/'v049'/(key+'.json'))
        pairs=[('before',current),('after',current)]
    elif image_review:
        pairs=[('before',read(root/'v046/rig'/(key+'_after.json'))),
               ('after',read(root/'v047/poses'/(key+'.json')))]
    else:
        pairs=[('before',base),('after',ds.refine(base,views,native=True))]
    for version,data in pairs:
        if limbs:s.limb_mix_enabled=version=='after'
        path=out/(key+'_'+version+'.json')
        path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf8')
        a.retarget.restore_pose(rig,initial)
        s.last_result='';s.chosen_candidate='';s.chosen_signature='';s.json_path=str(path)
        for prop in ('screenshot_pose_backup','sp_frame_context'):
            if prop in rig:del rig[prop]
        a.preview.make_preview(bpy.context,s,data)
        report=a.apply_current(bpy.context,s)
        bpy.context.view_layer.update()
        evaluated=rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
        body=a.projection_fit.points(evaluated,mapping)
        camera=np.array(report['fit']['camera']['rotation'])
        result[version]=metric.body(body@camera.T,target)
        result[version]['chosen']=report.get('full_source_comparison',{}).get('chosen')
        result[version]['body']=body.tolist()
        vertices=coordinates()
        if version=='before':
            baseline=vertices
        else:
            moved=np.linalg.norm(vertices-baseline,axis=1)
            result.update(vertices=len(moved),changed_vertices=int(np.sum(moved>1e-5)),
                          max_displacement=float(moved.max()),applied=data['precision_body']['image_fit' if image_review else 'depth_search'].get('applied',[]))
            if limbs:
                trial=report['limb_mix']
                print('MIX_TRIAL',key,trial,flush=True)
                assert trial['tested']>0 and trial['actual_overlap'][1]<=trial['actual_overlap'][0]+1e-6
                result.update(trial=trial,applied=trial['changed'] if trial['accepted'] else [])
            if result['applied']:assert result['changed_vertices']>0
            else:assert result['max_displacement']<1e-4

    results.append(result)
    print('DEPTH_RIG',key,*[result[k]['mean_direction_deg'] for k in ('before','after')],flush=True)
    (out/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf8')
assert len(results)==len(cases) and len(cases)>0
assert np.mean([r['after']['mean_direction_deg']-r['before']['mean_direction_deg'] for r in results])<=0
print('DEPTH_RIG_PASS',len(results),flush=True)
