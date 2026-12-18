"""Render evaluated meshes in a temporary scene. Never save the loaded blend."""
import argparse,sys,json,math
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix,Vector
sys.path.insert(0,str(Path(__file__).parent))
from generate import digest,write,addon
from families import TRAIN,HOLD,apply_pose


def sources(scene,rig):
    if rig.name=='rig_D':
        return [o for o in scene.objects if o.type=='MESH' and o.visible_get() and not o.hide_render and o.find_armature()==rig]
    # The fixture has outfits hidden. Enable only the long sweater, boots and gloves in memory.
    keep=['Ada Body','Ada Eyes','Ada Hairs - Hairs','Ada Mouth','Ada Eyebrows','Ada Eyelashes']
    objects=[scene.objects[n] for n in keep]
    for suffix in ('Sweater Dress','Boots','Left Glove','Right Glove'):
        src=scene.objects['Ada Resident Evil 4 Remake - '+suffix]
        obj=src.copy()
        obj.animation_data_clear()
        scene.collection.objects.link(obj)
        obj.hide_viewport=False
        obj.hide_set(False)
        for m in obj.modifiers:m.show_viewport=m.type=='ARMATURE'
        assert obj.find_armature()==rig
        objects.append(obj)
    return objects


def camera_scene():
    scene=bpy.data.scenes.new('Pose Lab')
    scene.world=bpy.data.worlds.new('Studio')
    scene.render.engine='BLENDER_WORKBENCH'
    scene.render.film_transparent=True
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGBA'
    scene.render.resolution_x=576
    scene.render.resolution_y=768
    scene.render.resolution_percentage=100
    scene.display.render_aa='5'
    sh=scene.display.shading
    sh.light='STUDIO'
    sh.color_type='OBJECT'
    sh.show_shadows=True
    sh.show_cavity=True
    cam=bpy.data.objects.new('Lab camera',bpy.data.cameras.new('Lab lens'))
    scene.collection.objects.link(cam)
    scene.camera=cam
    return scene,cam


def snapshot(objects,target,graph):
    copies=[]
    for obj in objects:
        ev=obj.evaluated_get(graph)
        mesh=bpy.data.meshes.new_from_object(ev,depsgraph=graph)
        if not mesh.vertices:
            bpy.data.meshes.remove(mesh)
            continue
        copy=bpy.data.objects.new('Snapshot '+obj.name,mesh)
        copy.matrix_world=ev.matrix_world
        name=obj.name.lower()
        if 'hair' in name:copy.color=(.17,.13,.115,1)
        elif any(s in name for s in ('face','body','arm','vanilla')):copy.color=(.72,.56,.43,1)
        elif 'dress' in name:copy.color=(.48,.09,.12,1)
        elif 'boots' in name or 'glove' in name:copy.color=(.08,.085,.1,1)
        else:copy.color=(.23,.33,.51,1)
        target.collection.objects.link(copy)
        copies.append(copy)
    return copies


def main(args):
    addon.register()
    path=Path(bpy.data.filepath)
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    is_second=args.rig=='Ada'
    original=bpy.context.scene
    rig=original.objects[args.rig]
    settings=original.screenshot_pose
    settings.target=rig
    addon.set_mapping(settings)
    mapping=addon.pose_tools.mapping_for(settings)
    items=sources(original,rig)
    print('INPUT',args.rig,[o.name for o in items],flush=True)
    if rig.animation_data:
        rig.animation_data.action=None
        for t in rig.animation_data.nla_tracks:t.mute=True
    for b,k,v in addon.retarget._fk_switches(rig,mapping):b[k]=v
    for b,i,v in addon.retarget.location_fk_switches(rig,mapping):b.location[i]=v
    for name in addon.frame_tools.controls(settings):
        bone=rig.pose.bones.get(name)
        if not bone:continue
        bone.matrix_basis=Matrix.Identity(4)
        for k in ('bend_all','fingers_grasp'):
            if k in bone:bone[k]=0.
    addon.retarget._update(rig)
    neutral=addon.retarget.snapshot_pose(rig)
    scene,cam=camera_scene()
    W,H=scene.render.resolution_x,scene.render.resolution_y
    plan=([] if is_second else TRAIN)+HOLD
    if args.smoke:plan=plan[:1]
    lock=dict(rig=args.rig,project=digest(path),generator=digest(Path(__file__)),
              families=digest(Path(__file__).with_name('families.py')),plan=[list(x) for x in plan],
              variants=args.variants,views=args.views,blender=bpy.app.version_string)
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=lock:
        raise ValueError('Use a new run directory')
    write(out/'plan.json',lock)
    rows=[]
    for key in plan:
        for variant in range(args.variants):
            family=key[0]
            group=f'{family}_p{variant:02}'
            done=out/(group+'.json')
            if done.exists():
                rows.extend(json.loads(done.read_text()))
                continue
            addon.retarget.restore_pose(rig,neutral)
            apply_pose(addon,rig,mapping,key,variant)
            graph=bpy.context.evaluated_depsgraph_get()
            body=addon.projection_fit.points(rig,mapping)
            hands={}
            for side in 'LR':
                joints=[rig.matrix_world@rig.pose.bones[mapping['hand.'+side]].head]
                for f in addon.finger_pose.FINGERS:
                    chain=[addon.finger_pose.control(rig,f,i,side) for i in (1,2,3)]
                    joints.extend(rig.matrix_world@b.head for b in chain)
                    joints.append(rig.matrix_world@chain[-1].tail)
                hands[side]=np.array(joints)
            copies=snapshot(items,scene,graph)
            scene.view_layers[0].update()
            corners=np.array([list(o.matrix_world@Vector(p)) for o in copies for p in o.bound_box])
            center=Vector((corners.min(0)+corners.max(0))/2)
            for view in range(args.views):
                yaw=-72+144*(view+.5)/args.views+variant*3
                pitch=(-8,6,12,-2)[(view+variant)%4]
                cam.data.lens=(55,70,85,60)[(view*3+variant)%4]
                direction=Matrix.Rotation(math.radians(yaw),3,'Z')@Vector((0,-1,math.tan(math.radians(pitch))))
                quat=(-direction).to_track_quat('-Z','Y')
                P=np.array(cam.calc_matrix_camera(graph,x=W,y=H))
                local=(corners-np.array(center))@np.array(quat.to_matrix())
                dist=float(np.max(np.abs(local[:,:2])*[P[0,0],P[1,1]]/.92+local[:,2:]))
                cam.location=center+direction.normalized()*dist
                cam.rotation_euler=quat.to_euler()
                scene.view_layers[0].update()
                M=np.array(cam.matrix_world)
                def uv(x):
                    p=np.c_[x,np.ones(len(x))]@np.linalg.inv(M).T@P.T
                    return ((p[:,:2]/p[:,3:4]*[.5,-.5]+.5)*[W,H]).tolist()
                ident=f'{group}_v{view:02}'
                folder=out/ident
                folder.mkdir(exist_ok=True)
                image=folder/'rgba.png'
                scene.render.filepath=str(image)
                bpy.ops.render.render(scene=scene.name,write_still=True)
                R=np.array([[1,0,0],[0,0,-1],[0,1,0]])@np.linalg.inv(M)[:3,:3]
                label=dict(body_world=body.tolist(),body_names=addon.projection_fit.NAMES,body_pixels=uv(body),
                           hands_world={k:v.tolist() for k,v in hands.items()},hands_pixels={k:uv(v) for k,v in hands.items()},
                           world_to_camera_axes=R.tolist(),camera_world=M.tolist(),projection=P.tolist(),
                           size=[W,H],lens_mm=cam.data.lens,yaw=yaw,pitch=pitch)
                gt=folder/'labels.json'
                write(gt,label)
                rows.append(dict(id=ident,action=family,family=family,split='hold' if key in HOLD else 'train',
                                 variant=variant,view=view,image_sha256=digest(image),label_sha256=digest(gt)))
            for obj in copies:
                mesh=obj.data
                bpy.data.objects.remove(obj,do_unlink=True)
                bpy.data.meshes.remove(mesh)
            write(done,rows[-args.views:])
            print('COMPLETE',group,len(rows),flush=True)
    write(out/'manifest.json',dict(**lock,samples=rows))
    print('GENERATED',len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rig',choices=['rig_D','Ada'],required=True)
    parser.add_argument('--views',type=int,default=8)
    parser.add_argument('--variants',type=int,default=2)
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args(sys.argv[sys.argv.index('--')+1:]))
