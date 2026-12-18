"""Evaluated, world-space Studio surface. No changes to mesh datablocks."""
import math
import os
import struct

import bpy
import numpy as np
from mathutils import Euler, Quaternion


def belongs(obj, rig):
    if obj.type != 'MESH' or not obj.visible_get() or obj.get('screenshot_pose_preview'):
        return False
    owner = obj.find_armature()
    if owner:
        return owner == rig
    parent = obj.parent
    while parent:
        if parent.type == 'ARMATURE':
            return parent == rig
        parent = parent.parent
    return False


def surface(rig, path):
    graph = bpy.context.evaluated_depsgraph_get()
    count = parts = 0
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    tmp = path.with_suffix('.part')
    try:
        with tmp.open('wb') as f:
            f.write(bytes(32))
            for original in bpy.context.view_layer.objects:
                if not belongs(original, rig):
                    continue
                obj = original.evaluated_get(graph)
                mesh = obj.data
                tris = mesh.loop_triangles
                n = len(tris)
                if not n:
                    continue
                count += n
                if count > 3000000:
                    raise ValueError('超过 300 万三角面，请降低视口细分后刷新')
                pos = np.empty((len(mesh.vertices),3), np.float32)
                normal = np.empty_like(pos)
                mesh.vertices.foreach_get('co', pos.ravel())
                mesh.vertices.foreach_get('normal', normal.ravel())
                mat = np.asarray(obj.matrix_world, np.float32)
                pos = pos @ mat[:3,:3].T + mat[:3,3]
                normal = normal @ np.asarray(obj.matrix_world.to_3x3().inverted_safe(), np.float32)
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
                ind = np.empty((n,3),np.int32)
                tris.foreach_get('vertices',ind.ravel())
                mids = np.empty(n,np.int32)
                tris.foreach_get('material_index',mids)
                colors = [m.diffuse_color[:3] if m else (.57,.65,.72) for m in mesh.materials]
                palette = np.asarray(colors or [(.57,.65,.72)],np.float32)
                palette = np.clip(palette,0,1)**.4545
                # Soft studio clay tint for materials with no viewport color.
                if np.allclose(palette, palette[0]) and np.ptp(palette[0]) < .02:
                    palette[:] = (.72,.79,.86)
                for i in range(0,n,65536):
                    idx = ind[i:i+65536]
                    block = np.empty((len(idx),3,9),np.float32)
                    block[:,:,:3] = pos[idx]
                    block[:,:,3:6] = normal[idx]
                    block[:,:,6:] = palette[mids[i:i+65536].clip(0,len(palette)-1),None,:]
                    if not np.isfinite(block).all():
                        raise ValueError('网格含无效坐标')
                    low = np.minimum(low,block[:,:,:3].min(axis=(0,1)))
                    high = np.maximum(high,block[:,:,:3].max(axis=(0,1)))
                    block.tofile(f)
                parts += 1
            if not count:
                raise ValueError('没有可见的绑定网格，请检查角色或集合可见性')
            f.seek(0)
            f.write(struct.pack('<4sI6f',b'SPM1',count,*low,*high))
        os.replace(tmp,path)
        return dict(parts=parts,triangles=count)
    finally:
        tmp.unlink(missing_ok=True)


def controls(a,s):
    result = {}
    for role,name in a.pose_tools.mapping_for(s).items():
        bone = s.target.pose.bones.get(name)
        if bone and not any(bone.lock_rotation) and not a.retarget._driver_controls_rotation(s.target,bone):
            result[role] = (name,tuple(bone.matrix_basis.to_quaternion()))
    return result


def adjust(a,s,pending,req):
    role = req['role']
    angles = req['angles']
    if role not in pending['controls'] or len(angles)!=3 or not all(
            type(v) in (int,float) and math.isfinite(v) and abs(v)<=90 for v in angles):
        raise ValueError('无效的关节或旋转值')
    name,base = pending['controls'][role]
    rig = s.target
    bone = rig.pose.bones[name]
    old = bone.matrix_basis.to_quaternion()
    rot = Quaternion(base) @ Euler(tuple(map(math.radians,angles)),'XYZ').to_quaternion()
    try:
        a.retarget._set_rotation(bone,rot)
        a.retarget._update(rig)
        if abs(rot.dot(bone.matrix_basis.to_quaternion())) < .99999:
            raise ValueError('该控制器受动作驱动，无法直接修改')
    except Exception:
        a.retarget._set_rotation(bone,old)
        a.retarget._update(rig)
        raise
    pending['angles'][role] = angles
    pending['revision'] += 1
