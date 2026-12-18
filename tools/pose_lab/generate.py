"""Generate an isolated multiview dataset from the existing FK control actions."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector, Quaternion
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import screenshot_pose as addon

def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(path):
    return path.read_text(encoding='utf8')

def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')

def main(args):
    addon.register()
    src = ROOT/'test_output/acceptance_v1'
    fixture = json.loads(read(src/'controlled.json'))
    project = Path(bpy.data.filepath)
    if not project.samefile(fixture['project']):
        raise ValueError('Use the frozen control .blend')
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    scene = bpy.context.scene
    s = scene.screenshot_pose
    rig = scene.objects['rig_D']
    s.target = rig
    addon.set_mapping(s)
    mapping = addon.pose_tools.mapping_for(s)
    cam = scene.camera
    assert cam and cam.data.type=='PERSP'
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.film_transparent = True
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGBA'
    W,H = 576,768
    scene.render.resolution_x=W
    scene.render.resolution_y=H
    scene.render.resolution_percentage=100
    scene.render.use_border=False
    scene.render.use_file_extension=True
    scene.display.render_aa='5'
    rows=[]
    def update():
        bpy.context.view_layer.update()
    def points():
        return addon.projection_fit.points(rig,mapping)
    def hand(side):
        joints=[rig.matrix_world@rig.pose.bones[mapping['hand.'+side]].head]
        for finger in addon.finger_pose.FINGERS:
            chain=[addon.finger_pose.control(rig,finger,i,side) for i in (1,2,3)]
            joints.extend(rig.matrix_world@b.head for b in chain)
            joints.append(rig.matrix_world@chain[-1].tail)
        return np.array(joints)
    def pixel(p):
        q=world_to_camera_view(scene,cam,Vector(p))
        if q.z<=0:
            raise ValueError('Behind camera')
        return [q.x*W,(1-q.y)*H]
    for index,case in enumerate(fixture['cases']):
        info=json.loads(read(Path(case['ground_truth'])))
        for variant in range(args.variants):
            addon.retarget._assign_action(rig,bpy.data.actions[case['action']])
            scene.frame_set(1)
            update()
            ref=points()
            delta=float(np.max(np.abs(ref-np.asarray(info['body_world']))))
            print('REPLAY',case['id'],variant,delta,flush=True)
            if delta>.001:raise ValueError('Action replay mismatch')
            # Detach before perturbation so frame evaluation never replaces edited rotations.
            rig.animation_data.action=None
            if variant:
                rng=np.random.default_rng([args.seed,index,variant])
                for side in 'LR':
                    for role in ('upper_arm','thigh'):
                        b=rig.pose.bones[mapping[role+'.'+side]]
                        if b.rotation_mode!='QUATERNION' or any(b.lock_rotation):continue
                        b.rotation_quaternion=b.rotation_quaternion @ Quaternion(Vector(rng.normal(size=3)),math.radians(rng.uniform(-9,9)))
                update()
                if np.max(np.abs(points()-ref))<.001:raise ValueError('No FK variation')
            body=points()
            hands={side:hand(side) for side in 'LR'}
            deps=bpy.context.evaluated_depsgraph_get()
            objects=[o.evaluated_get(deps) for o in scene.objects if o.type=='MESH' and not o.hide_render]
            corners=[obj.matrix_world@Vector(q) for obj in objects for q in obj.bound_box]
            center=Vector((np.max(corners,axis=0)+np.min(corners,axis=0))*.5)
            for view in range(args.views):
                yaw=(-60+120*(view+.5)/args.views)+variant%3*3
                pitch=(-8,5,12,-3)[view%4]
                cam.data.lens=(55,70,85,60)[view%4]
                direction=Matrix.Rotation(math.radians(yaw),3,'Z')@Vector((0,-1,math.tan(math.radians(pitch))))
                cam.rotation_euler=(-direction).to_track_quat('-Z','Y').to_euler()
                for attempt in range(22):
                    cam.location=center+direction*3.5*1.1**attempt
                    update()
                    bounds=np.array([pixel(p) for p in corners])/[W,H]
                    if bounds.min()>.025 and bounds.max()<.975:break
                else:raise ValueError('Camera framing failed')
                key=f"{case['id']}_p{variant:03}_v{view:02}"
                folder=out/key
                folder.mkdir()
                image=folder/'rgba.png'
                scene.render.filepath=str(image)
                bpy.ops.render.render(write_still=True)
                if np.max(np.abs(points()-body))>1e-4 or any(np.max(np.abs(hand(side)-hands[side]))>1e-4 for side in 'LR'):
                    raise ValueError('Pose drift during render')
                R=Matrix(((1,0,0),(0,0,-1),(0,1,0)))@cam.matrix_world.inverted().to_3x3()
                projection=cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=W,y=H)
                label=dict(body_world=body.tolist(),body_names=addon.projection_fit.NAMES,
                    body_pixels=[pixel(p) for p in body],hands_world={k:v.tolist() for k,v in hands.items()},
                    hands_pixels={k:[pixel(p) for p in v] for k,v in hands.items()},world_to_camera_axes=np.array(R).tolist(),
                    camera_world=np.array(cam.matrix_world).tolist(),projection=np.array(projection).tolist(),
                    size=[W,H],lens_mm=cam.data.lens,yaw=yaw,pitch=pitch)
                path=folder/'labels.json'
                write(path,label)
                rows.append(dict(id=key,action=case['id'],family=info['case']['family'],variant=variant,
                                 view=view,image_sha256=digest(image),label_sha256=digest(path)))
                print('SAMPLE',key,flush=True)
    write(out/'manifest.json',dict(schema='pose_lab/1',rig=rig.name,seed=args.seed,views=args.views,
          variants=args.variants,blender=bpy.app.version_string,source_sha256=digest(project),samples=rows))
    print('GENERATED',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,default=4401)
    p.add_argument('--views',type=int,default=4)
    p.add_argument('--variants',type=int,default=2)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if min(args.views,args.variants)<1:raise ValueError('Need positive counts')
    main(args)
