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
assert mode in ('cache','local','render','animated') and bpy.app.background
case=os.environ.get('SP_BATCH_CASE','control_fists')
assert case in ('control_fists','control_crossed','control_raised_leg','control_seated','control_stand_open','control_occluded')
out=root/'test_output/v059'/('' if case=='control_fists' else case)/mode
out.mkdir(exist_ok=True,parents=True)
ctx=bpy.context
s=ctx.scene.screenshot_pose
rig=bpy.data.objects['rig_D']
s.target=rig
a.set_mapping(s)
mapping=a.pose_tools.mapping_for(s)
if mode!='animated' and rig.animation_data:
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
if hasattr(s,'batch_screenshot'):s.batch_screenshot=mode!='serial'

import time
if os.environ.get('SP_RUNTIME'):
    a.runtime_dir=lambda:Path(os.environ['SP_RUNTIME'])
s.json_path=str(root/'test_output/v049'/(case+'.json'))
s.orient_hand_l=s.orient_hand_r=True
a.preview.make_preview(ctx,s,a.pose_data.read_pose(s.json_path))

s.render_refine=mode=='render'
if mode=='animated':
    bone=rig.pose.bones[mapping['upper_arm.L']]
    channel={'QUATERNION':'rotation_quaternion','AXIS_ANGLE':'rotation_axis_angle'}.get(bone.rotation_mode,'rotation_euler')
    bone.keyframe_insert(data_path=channel,frame=ctx.scene.frame_current)
    original_action=rig.animation_data.action
    channels=lambda act: [(c.data_path,c.array_index,[(tuple(k.co),k.interpolation) for k in c.keyframe_points]) for c in a.animation_preview.curves(act)]
    saved_curves=channels(original_action)
s.preview_reuse=True
def run(action):
    start=time.perf_counter()
    assert bpy.ops.screenshot_pose.workflow_apply(action=action)=={'FINISHED'}
    result=a.pose_tools.last_result(s)
    print('CHECK',mode,action,result['reuse'],time.perf_counter()-start,result.get('render_fit'),flush=True)
    return result['reuse']
def surface(name):
    path=out/(name+'.bin')
    a.studio_bridge.studio_mesh.surface(rig,path)
    return np.fromfile(path,dtype='f4',offset=32).reshape(-1,9)[:,:3]
assert run('PREVIEW')=='FULL'
assert a.preview_cache._entry is not None
def check():
    old=a.preview_cache._entry
    now=a.preview_cache.signature(a,ctx,s)
    print('CHECK stamp',old[0]==now[0], [k for k,v in old[1].items() if v!=now[1].get(k)],old[2]==now[2],flush=True)
    return a.preview_cache.plan(old,now,s)
assert check()=='HIT'
if mode=='animated':
    assert 'sp_animation_preview' in rig
    point=next(c for c in a.animation_preview.curves(original_action) if len(c.keyframe_points)).keyframe_points[0]
    y=point.co.y
    point.co.y=y+.1
    assert check()=='FULL'
    point.co.y=y
    assert check()=='HIT'
if mode=='render':
    audit=a.pose_tools.last_result(s)['render_fit']
    s.show_render_audit=True
    assert check()=='HIT'
    from screenshot_pose import render_score
    old,new=audit['initial'],audit['verified']
    assert not render_score.guard(old,new)
    assert audit['state']!='采用' or render_score.acceptable(old,new,a.pose_data.read_pose(s.json_path)['image']['width'])
    assert all(new['parts'][k]>=v for k,v in old['parts'].items())
    assert len(new['parts'])>=2
    if case=='control_crossed':
        assert audit['orders'] and len(new['palms'])==2 and audit['state']=='采用'
    assert audit['trials']>0 and audit['after'][0]>=audit['before'][0] and audit['after'][1]<=audit['before'][1]+1e-6
s.strength=.5
assert check()=='FULL'
s.strength=1
if mode=='local':
    other=rig.pose.bones[mapping['hand.R']]
    hand_before=other.matrix.copy()
    s.hand_left='FIST'
    assert run('PREVIEW')=='HAND_L'
    assert np.allclose(hand_before,other.matrix,atol=1e-6)
    other=rig.pose.bones[mapping['shin.L']]
    leg_before=other.matrix.copy()
    marker=next(o for o in a.preview.marker_objects(s) if o['sp_joint']=='knee.R')
    marker.location.x+=.015
    assert run('PREVIEW')=='LEG_R'
    assert np.allclose(leg_before,other.matrix,atol=1e-6)
before=surface('before')
mat=np.array([np.asarray(b.matrix) for b in rig.pose.bones])
controls=set(a.pose_tools.last_result(s)['preview_controls'])
def authored():
    return np.array([np.asarray(b.matrix_basis) for b in rig.pose.bones if b.name in controls])
written=authored()
if os.environ.get('SP_UNCACHED'):
    s.preview_reuse=False
    assert run('KEYFRAME')=='OFF'
else:
    assert run('KEYFRAME')=='HIT'
assert rig.animation_data.action
assert not a.preview_cache._entry
def inspect(tag):
    delta=np.abs(mat-np.array([np.asarray(b.matrix) for b in rig.pose.bones])).max(axis=(1,2))
    print('CHECK',tag,[(rig.pose.bones[int(i)].name,float(delta[i])) for i in np.argsort(-delta)[:8]],flush=True)
inspect('BEFORE FRAME')
if mode=='animated':
    assert rig.animation_data.action!=original_action and saved_curves==channels(original_action)
    ctx.scene.frame_set(ctx.scene.frame_current)
    inspect('AFTER FRAME')
    a.retarget._update(rig)
    inspect('UPDATE')
after=surface('after')
diff=np.abs(mat-np.array([np.asarray(b.matrix) for b in rig.pose.bones])).max()
print('CHECK diff',diff,np.abs(before-after).max(),'channels',np.abs(written-authored()).max(),flush=True)
np.save(out/('uncached' if os.environ.get('SP_UNCACHED') else 'hit'),np.array([np.asarray(b.matrix) for b in rig.pose.bones]))
assert np.abs(written-authored()).max()<1e-5 and np.abs(before-after).max()<1e-5
if mode=='animated':
    # Preview mutes original action curves. Compare the evaluated bake against
    # an independent unmuted, full solve, including the rig's auxiliary IK chains.
    if os.environ.get('SP_UNCACHED'):
        (out/'uncached.bin').write_bytes((out/'after.bin').read_bytes())
    else:
        baseline=np.load(out/'uncached.npy')
        reference=np.fromfile(out/'uncached.bin',dtype='f4',offset=32).reshape(-1,9)[:,:3]
        matrix_delta=np.abs(np.load(out/'hit.npy')-baseline).max()
        mesh_delta=np.abs(reference-after).max()
        print('CHECK bake vs serial',matrix_delta,mesh_delta,flush=True)
        assert matrix_delta<1e-5 and mesh_delta<1e-5
else:
    assert diff<1e-5
(out/'log.json').write_text(s.performance_log,'utf8')
print('CHECK PASS',flush=True)
