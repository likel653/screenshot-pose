"""Measure real screenshot preview and keyframe paths without saving the rig."""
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
if hasattr(s,'preview_reuse'):s.preview_reuse=False

s.fit_projection=True
s.coordinate_mode='HYBRID'
s.full_source_rotation=True
s.auto_full_quality=True
s.auto_depth_select=True
s.whole_body=True
s.fit_iterations=40
(root/'test_output/v054').mkdir(exist_ok=True)

import time,os
if os.environ.get('SP_RUNTIME'):
    a.runtime_dir=lambda:Path(os.environ['SP_RUNTIME'])
s.json_path=str(root/'test_output/v049/control_fists.json')
s.orient_hand_l=s.orient_hand_r=True
a.preview.make_preview(ctx,s,a.pose_data.read_pose(s.json_path))
for action in ('PREVIEW','KEYFRAME'):
    start=time.perf_counter()
    assert bpy.ops.screenshot_pose.workflow_apply(action=action)=={'FINISHED'}
    elapsed=(time.perf_counter()-start)*1000
    log=json.loads(s.performance_log)
    (root/'test_output/v054'/(action+'.json')).write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf8')
    record=log[0]
    rows={row['key']:row for row in record['rows']}
    assert record['error']=='' and 0<record['total_ms']<=elapsed
    assert abs(sum(row['ms'] for row in rows.values())-record['total_ms'])<.01
    assert min(row['ms'] for row in rows.values())>=0
    assert rows['scene']['calls'] and rows['anatomy']['calls'] and rows['skin']['calls']
    assert rows['preview']['calls']==int(action=='PREVIEW')
    assert bool(rows['key']['calls'])==(action=='KEYFRAME')
    assert sum(v['calls'] for v in record['scene_sources'])==record['updates']
    assert abs(sum(v['ms'] for v in record['scene_sources'])-rows['scene']['ms'])<.01
    assert rows['mesh']['state']=='跳过'
    print('TIMING_PASS',action,record['total_ms'],elapsed,record['updates'],flush=True)
assert len(log)==2 and rig.animation_data.action

from screenshot_pose import performance_page
(root/'test_output/v054/performance.html').write_text(performance_page.render(log),encoding='utf8')
print('REPORT_PASS',len(log),flush=True)
