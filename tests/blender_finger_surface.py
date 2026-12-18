"""Evaluated finger skin, palm intersections, gesture integration and playback."""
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


from screenshot_pose import finger_surface as fs
import math
out=root/'test_output/v053'
out.mkdir(exist_ok=True)
rows=[]
initial=a.retarget.snapshot_pose(rig)
def positions(hand):
    return np.array([np.array(b.matrix) for chain in hand[2].values() for b in chain])
for side in 'LR':
    hand=a.gesture_pose.hand_chain(rig,mapping,s,side,write=True)
    for preset,offset in [('PINCH',{}),('OK',{}),('OPEN',{}),('FIST',{}),
                          ('OPEN',{'index':(0,math.radians(-14),0)}),
                          ('FIST',{'middle':(math.radians(18),0,0)}),
                          ('FIST',{'index':(math.radians(30),0,0)})]:
        a.retarget.restore_pose(rig,initial)
        a.gesture_pose.apply(rig,hand,side,1.,preset=preset,offsets=offset)
        wrist=np.array(hand[0].matrix)
        before=positions(hand)
        tips=preset in ('PINCH','OK')
        audit=fs.refine(ctx,rig,hand,side,pinch=tips)
        audit.update(side=side,preset=preset,stress=list(offset),drift=float(np.max(abs(before-positions(hand)))))
        assert np.max(abs(wrist-np.array(hand[0].matrix)))<1e-5
        assert audit['after']['crossings']<=audit['before']['crossings']
        if not audit['touched']:assert audit['drift']<1e-5
        if tips:
            assert not audit['after']['crossings'] and audit['after']['gap']<audit['width']*.022,audit
        print('VERIFIED',side,preset,offset,audit['before'],audit['after'],flush=True)
        rows.append(audit)
        (out/'skin.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
assert any('palm-middle' in r['before']['pairs'] and not r['after']['crossings'] for r in rows)
assert any('index-middle' in r['before']['pairs'] and not r['after']['crossings'] for r in rows)
a.retarget.restore_pose(rig,initial)
s.gesture_target='BOTH'
s.gesture_source='PINCH'
s.gesture_keyframe=False
s.gesture_target='R'
right=a.gesture_pose.hand_chain(rig,mapping,s,'R')
before=positions(right)
assert bpy.ops.screenshot_pose.gesture_preview()=={'FINISHED'}
assert a.gesture_library.active(s)
a.gesture_library.cancel_preview(s)
assert np.max(abs(positions(right)-before))<1e-5
assert not rig.animation_data or not rig.animation_data.action
s.gesture_target='BOTH'
s.gesture_keyframe=True
assert bpy.ops.screenshot_pose.gesture_apply()=={'FINISHED'}
frame=ctx.scene.frame_current
hands=[a.gesture_pose.hand_chain(rig,mapping,s,side) for side in 'LR']
saved=np.stack([positions(h) for h in hands])
ctx.scene.frame_set(frame+1)
ctx.scene.frame_set(frame)
err=float(np.max(abs(saved-np.stack([positions(h) for h in hands]))))
assert err<1e-5,err
for hand,side in zip(hands,'LR'):
    skin,width=fs.scan(ctx,rig,side,hand)
    measured=fs.measure(fs.read(ctx,rig,skin),True)
    assert measured['crossings']==0 and measured['gap']<.022*width
(out/'playback.json').write_text(json.dumps(dict(error=err,status=s.status),ensure_ascii=False),encoding='utf8')
print('FINGER_SURFACE_PASS',len(rows),err)
