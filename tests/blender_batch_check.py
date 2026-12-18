"""Measure real screenshot preview and keyframe paths without saving the rig."""
import sys,json,os
from pathlib import Path
import bpy,numpy as np

root=Path(__file__).resolve().parents[1]

import screenshot_pose as a
import addon_utils
if not a.preferences():
    addon_utils.disable('screenshot_pose',default_set=True)
    addon_utils.enable('screenshot_pose',default_set=True)
mode=sys.argv[-1]
assert mode in ('serial','batch','guarded') and bpy.app.background
case=os.environ.get('SP_BATCH_CASE','control_fists')
assert case in ('control_fists','control_crossed','control_raised_leg','control_seated','control_stand_open','control_occluded')
out=root/'test_output/v057'/('' if case=='control_fists' else case)/mode
out.mkdir(exist_ok=True,parents=True)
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
if hasattr(s,'preview_reuse'):s.preview_reuse=False

s.fit_projection=True
s.coordinate_mode='HYBRID'
s.full_source_rotation=True
s.auto_full_quality=True
s.auto_depth_select=True
s.whole_body=True
s.fit_iterations=40
if hasattr(s,'batch_screenshot'):s.batch_screenshot=mode!='serial'

import time
if os.environ.get('SP_RUNTIME'):
    a.runtime_dir=lambda:Path(os.environ['SP_RUNTIME'])
s.json_path=str(root/'test_output/v049'/(case+'.json'))
s.orient_hand_l=s.orient_hand_r=True
a.preview.make_preview(ctx,s,a.pose_data.read_pose(s.json_path))
actions=('PREVIEW','KEYFRAME') if case=='control_fists' else ('PREVIEW',)
for action in actions:
    start=time.perf_counter()
    assert bpy.ops.screenshot_pose.workflow_apply(action=action)=={'FINISHED'}
    elapsed=(time.perf_counter()-start)*1000
    log=json.loads(s.performance_log)
    (out/(action+'.json')).write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf8')
    record=log[0]
    rows={row['key']:row for row in record['rows']}
    assert record['error']=='' and 0<record['total_ms']<=elapsed
    assert abs(sum(row['ms'] for row in rows.values())-record['total_ms'])<.01
    assert min(row['ms'] for row in rows.values())>=0
    assert rows['scene']['calls']
    if case=='control_fists':assert rows['anatomy']['calls'] and rows['skin']['calls']
    assert rows['preview']['calls']==int(action=='PREVIEW')
    assert bool(rows['key']['calls'])==(action=='KEYFRAME')
    assert sum(v['calls'] for v in record['scene_sources'])==record['updates']
    assert abs(sum(v['ms'] for v in record['scene_sources'])-rows['scene']['ms'])<.01
    assert rows['mesh']['state']=='跳过'
    path=out/(action+'.bin')
    a.studio_bridge.studio_mesh.surface(rig,path)
    matrices=np.asarray([np.asarray(b.matrix) for b in rig.pose.bones])
    np.save(out/(action+'.npy'),matrices)
    print('BATCH',len(matrices),record['scene_sources'],flush=True)
    if mode!='serial':
        ref=out.parent/'serial'
        assert record['updates'] < json.loads((ref/(action+'.json')).read_text('utf8'))[0]['updates']
        before=np.load(ref/(action+'.npy'))
        verts=lambda p:np.fromfile(p,dtype='f4',offset=32).reshape(-1,9)[:,:3]
        delta=np.abs(before-matrices)
        dist=np.linalg.norm(verts(path)-verts(ref/path.name),axis=1)
        print('BATCH_DIFF',action,delta.max(),dist.max(),dist.mean(),flush=True)
        assert delta.max()<1e-5 and dist.max()<1e-5
    print('BATCH_TIME' ,action,record['total_ms'],elapsed,record['updates'],flush=True)
if len(actions)==2:assert len(log)==2 and rig.animation_data.action
