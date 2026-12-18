"""Conservative screenshot-only correction against evaluated, skinned surfaces."""
import re
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import orientation, contact_targets, retarget, projection_fit, camera_data, source_fit_math

HAND = re.compile(r'hand|finger|index|thumb|pinky|little|middle|(?<![a-z])ring[._0-9]|palm|wrist')
BODY = re.compile(r'spine|chest|pelvis|hips?|thigh|upperleg|torso|waist|neck|head|jaw|cheek|belly|breast|^root[._]')
EXCLUDE = re.compile(r'hair|[ _]acc|earring|eyelash|eyebrow|pendant|ribbon|帽|头发|髮|饰品')


def region(name):
    name = name.lower()
    if HAND.search(name):
        if re.search(r'left|[._ -]l([._ -]|$)', name):
            return 'L'
        if re.search(r'right|[._ -]r([._ -]|$)', name):
            return 'R'
    if BODY.search(name) and not EXCLUDE.search(name):
        return 'body'
    return ''


def zones_for(rig, mapping, settings):
    zones = {}
    world = rig.matrix_world
    for side,cal in orientation.calibration(rig,mapping,settings)['hands'].items():
        wrist = world @ rig.pose.bones[cal['hand']].head
        width = (world @ rig.pose.bones[cal['index']].head - world @ rig.pose.bones[cal['pinky']].head).length
        zones[side] = wrist, width
    return zones


def geometry(context, rig, zones):
    """Read post-modifier positions and weights, including subdivided clothing."""
    graph = context.evaluated_depsgraph_get()
    trees, hands = [], {'L': [], 'R': []}
    for obj in context.view_layer.objects:
        if (obj.type != 'MESH' or not obj.visible_get() or obj.find_armature() != rig
                or EXCLUDE.search(obj.name.lower())):
            continue
        groups = {g.index: region(g.name) for g in obj.vertex_groups
                  if g.name in rig.data.bones and rig.data.bones[g.name].use_deform}
        if not any(groups.values()):
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.data
        coords = np.empty(len(mesh.vertices)*3, dtype=np.float32)
        mesh.vertices.foreach_get('co', coords)
        mat = np.array(ev.matrix_world)
        points = coords.reshape(-1,3) @ mat[:3,:3].T + mat[:3,3]
        nearby = np.zeros(len(points), dtype=bool)
        for wrist,width in zones.values():
            nearby |= np.sum((points-np.array(wrist))**2, axis=1) < (width*5.5)**2
        body = np.zeros(len(points), dtype=bool)
        for i in np.flatnonzero(nearby):
            v = mesh.vertices[int(i)]
            best = max((g for g in v.groups if g.group in groups), key=lambda g:g.weight, default=None)
            tag = groups[best.group] if best and best.weight >= .25 else ''
            if tag in zones and (Vector(points[i])-zones[tag][0]).length < zones[tag][1]*4.5:
                hands[tag].append(Vector(points[i]))
            elif tag == 'body':
                body[i] = True
        if body.any():
            indices = np.empty(len(mesh.loop_triangles)*3, dtype=np.int32)
            mesh.loop_triangles.foreach_get('vertices', indices)
            triangles = indices.reshape(-1,3)
            faces = triangles[body[triangles].all(axis=1)]
            if len(faces):
                used, local = np.unique(faces.ravel(), return_inverse=True)
                faces = local.reshape(-1,3)
                if ev.matrix_world.to_3x3().determinant() < 0:
                    faces = faces[:,::-1]
                trees.append((obj.name, BVHTree.FromPolygons(points[used].tolist(), faces.tolist(), all_triangles=True)))
    return trees, hands


def measure(trees, points, width):
    # A signed local distance is only an estimate on open clothing surfaces.
    # Reject tangential edge hits and isolated vertices.
    candidates = []
    for name, tree in trees:
        hits = []
        for p in points:
            q, n, _, d = tree.find_nearest(p, width*.45)
            if q is None or n.length < .9:
                continue
            signed = (p-q).dot(n)
            if abs(signed) >= .85*d:
                hits.append((signed/width, n))
        if len(hits) < 4:
            continue
        hits.sort(key=lambda h:h[0])
        distance, normal = hits[2]
        support = [n for gap,n in hits if gap <= distance+.05 and n.dot(normal)>.8]
        if len(support) >= 3:
            candidates.append((distance, sum(support, Vector()).normalized(), name))
    return min(candidates, key=lambda c:c[0], default=None)


def suggestion(hit, mode):
    if hit is None:
        return None
    gap = hit[0]
    if (mode in ('PUSH','FIT') and -.32 <= gap < -.008) or (mode=='FIT' and .025 < gap <= .12):
        return .012-gap
    return None


def projection_guard(rig, mapping, fit):
    if not fit or not all(k in fit for k in ('camera','observed','weights','image')):
        return True
    actual = projection_fit.points(rig, mapping)
    pred = camera_data.project(actual, fit['camera'])
    error = camera_data.error(pred, np.array(fit['observed']), np.array(fit['weights']))*fit['image']['width']
    guard = fit.get('source_guard')
    if guard and max(source_fit_math.deviation(actual, np.array(guard['reference_points']))) > 4.01:
        return False
    return error <= fit['after_px'] + max(.5, .001*fit['image']['width'])


def correct(context, rig, mapping, settings, side, trees, samples, fit, mode):
    bones = contact_targets.chain(rig, mapping, 'HAND', side)
    if any(any(b.lock_rotation) for b in (bones[0],bones[2])):
        return dict(message='旋转已锁定')
    cal, _, _ = contact_targets.palm(rig, mapping, settings, side)
    world = rig.matrix_world
    width = (world @ rig.pose.bones[cal['index']].head - world @ rig.pose.bones[cal['pinky']].head).length
    shoulder, elbow, wrist = [world @ b.head for b in bones]
    if not 1e-6 < width < (elbow-wrist).length*.65 or len(samples)<12:
        return dict(message='缺少可靠的手部网格或校准')
    hit = measure(trees, samples, width)
    delta = suggestion(hit, mode)
    if delta is None:
        return dict(message='穿入较深，请手动复核' if hit and hit[0]<-.32 else '未发现可修正的近距离接触')
    gap, normal, name = hit
    report = dict(surface=name, before=gap, width=width, message='未通过复核，保留原姿势')
    channels = ['rotation_quaternion' if b.rotation_mode=='QUATERNION' else
                'rotation_axis_angle' if b.rotation_mode=='AXIS_ANGLE' else 'rotation_euler' for b in bones]
    old = [tuple(getattr(b,channel)) for b,channel in zip(bones,channels)]
    rotation = bones[-1].matrix.to_quaternion()
    accepted = False
    try:
        goal = wrist + normal*(delta*width)
        if any(bones[1].lock_rotation):
            # Preserve hinge controls by turning the whole arm at the shoulder.
            inv = world.inverted_safe().to_3x3()
            direction = inv @ normal
            arm = inv @ (wrist-shoulder)
            axis = arm.normalized()
            tangent = direction - axis*direction.dot(axis)
            if tangent.length < .5*direction.length:
                return report
            offset = tangent * (delta*width*direction.length_squared/tangent.length_squared)
            turn = arm.rotation_difference(arm+offset)
            orientation._absolute(rig,bones[0],turn @ bones[0].matrix.to_quaternion())
            orientation._absolute(rig,bones[2],rotation)
            miss = abs(((world @ bones[2].head)-goal).dot(normal))
        else:
            miss = contact_targets.solve_chain(rig, bones, goal, elbow, rotation)
        now = [world @ b.head for b in bones]
        if (miss > width*.025 or (now[1]-elbow).length > width*.55
                or (now[2]-wrist).length > width*.36
                or not projection_guard(rig, mapping, fit)):
            return report
        # Re-evaluate both surfaces to catch actual skinning, drivers and layered clothing.
        updated, hands = geometry(context, rig, zones_for(rig, mapping, settings))
        after = measure(updated, hands[side], width)
        if (not after or after[2]!=name or len(hands[side]) != len(samples) or after[0] < -.008
                or abs(after[0]-.012) >= abs(gap-.012)*.7 or after[0] > .04):
            return report
        report.update(after=after[0], message='已减少穿模' if gap<0 else '已贴近表面',
                      touched=[b.name for b,channel,value in zip(bones,channels,old)
                               if tuple(getattr(b,channel)) != value])
        accepted = True
        return report
    finally:
        if not accepted:
            for b,channel,value in zip(bones,channels,old):
                if tuple(getattr(b,channel)) != value:
                    setattr(b,channel,value)
            retarget._update(rig)


def refine(context, settings, mapping, result):
    rig = settings.target
    mode = settings.mesh_contact_mode
    report = dict(mode=mode, sides={}, touched=[])
    result['mesh_contact'] = report
    trees = None
    for side in ('L','R'):
        if settings.contact_enabled and getattr(settings,'hand_contact_'+side.lower())!='FREE':
            item = dict(message='保留指定接触')
        else:
            try:
                if trees is None:
                    trees, hands = geometry(context, rig, zones_for(rig, mapping, settings))
                item = (correct(context, rig, mapping, settings, side, trees, hands[side], result.get('fit'), mode)
                        if trees else dict(message='没有可用的身体表面'))
            except (ValueError, RuntimeError, KeyError, ArithmeticError) as exc:
                item = dict(message='已跳过：'+str(exc))
        report['sides'][side] = item
        if item.get('touched'):
            report['touched'].extend(item['touched'])
            trees = None
    if report['touched'] and result.get('fit'):
        fit = result['fit']
        contact_targets.refresh_fit(rig, mapping, fit)
        if fit.get('source_guard'):
            fit['source_guard']['final_max_link_change_deg'] = max(source_fit_math.deviation(
                np.array(fit['points']), np.array(fit['source_guard']['reference_points'])))
    return report
