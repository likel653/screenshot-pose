"""Factory-startup Blender check of serial fallback and angular tolerance."""
from types import SimpleNamespace as NS
from mathutils import Quaternion
from unittest.mock import patch
import bpy
from screenshot_pose import retarget as r

assert bpy.app.background
bpy.ops.object.armature_add(enter_editmode=True)
rig=bpy.context.object
names=['c_root_master.x','c_hand_fk.l','c_hand_fk.r']
for i,name in enumerate(names):
    b=rig.data.edit_bones.new(name)
    b.head=(i+1,0,0)
    b.tail=(i+1,1,0)
bpy.ops.object.mode_set(mode='OBJECT')
bones=rig.pose.bones
targets={name:Quaternion((0,0,1),.3) for name in names[1:]}
original=r.absolute_targets
s=NS(batch_screenshot=True)
def solve(error=0):
    calls=[]
    def spy(rig,t,**kwargs):
        batch=kwargs.get('batch',False)
        calls.append(batch)
        if len(calls)>1:
            assert all(abs(bones[n].rotation_quaternion.w-1)<1e-6 for n in t)
        ordered=original(rig,t,**kwargs)
        if batch and error:
            bones[names[1]].rotation_quaternion=Quaternion((0,0,1),.3+error)
            r._update(rig)
        return ordered
    for name in targets:
        bones[name].rotation_quaternion=Quaternion()
    r._update(rig)
    with patch.object(r,'absolute_targets',spy):
        r.screenshot_targets(rig,targets,s)
    return calls
assert solve(.0005)==[True]
assert solve(.001)==[True,False]
s.batch_screenshot=False
assert solve()==[False]
s.batch_screenshot=True
constraint=bones[names[2]].constraints.new('COPY_ROTATION')
constraint.target=rig
constraint.subtarget=names[1]
assert solve()==[False]
bones[names[2]].constraints.remove(constraint)
constraint=bones[names[2]].constraints.new('COPY_LOCATION')
constraint.target=rig
constraint.subtarget=names[1]
with patch.object(r,'_update',wraps=r._update) as update:
    assert solve()==[True]
    # Initial evaluation plus two groups over three passes.
    assert update.call_count==7,update.call_count
print('BATCH_GUARD_PASS')
