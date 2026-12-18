import sys,bpy,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
dest=root/'test_output/v049'
dest.mkdir(parents=True,exist_ok=True)
import screenshot_pose as a
from screenshot_pose import body_capsules
a.register()
s=bpy.context.scene.screenshot_pose
s.target=bpy.data.objects['rig_D']
a.set_mapping(s)
profile=body_capsules.scan_target(bpy.context,s.target,a.pose_tools.mapping_for(s))
(dest/'profile.json').write_text(json.dumps(profile,indent=2))
print('SCAN_OK',profile['vertices'],profile['samples'],profile['radii'])
