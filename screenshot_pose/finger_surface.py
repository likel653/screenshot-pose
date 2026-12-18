"""Finger self-contact on the evaluated skin. All geometry is in rig space."""
import re
import math
import itertools
import numpy as np
from mathutils import Vector,Quaternion
from mathutils.bvhtree import BVHTree
from . import finger_pose,gesture_pose,retarget

NAMES=('palm',)+finger_pose.FINGERS
PAIRS=tuple(itertools.combinations(range(6),2))


def label(name,side):
    name=name.lower()
    if not re.search(r'(^|[._ -])'+side.lower()+r'([._ -]|$)|'+('left' if side=='L' else 'right'),name):
        return -1,0
    for i,key in enumerate(NAMES[1:],1):
        match=re.search(('(?:pinky|little)' if key=='pinky' else key)+r'[._ -]*0?([123])',name)
        if match:
            if 'base' in name or 'palm' in name:
                return 0,0
            return i,int(match[1])
    return (0,0) if 'hand' in name or 'palm' in name else (-1,0)


def coords(obj,rig):
    mesh=obj.data
    pts=np.empty(len(mesh.vertices)*3,dtype=np.float32)
    mesh.vertices.foreach_get('co',pts)
    mat=np.array(rig.matrix_world.inverted()@obj.matrix_world)
    return pts.reshape(-1,3)@mat[:3,:3].T+mat[:3,3]


def scan(ctx,rig,side,hand):
    wrist,_,chains=hand
    scale=np.abs(np.array(rig.matrix_world.to_scale()))
    if scale.min()<1e-7 or scale.max()>scale.min()*1.001:
        raise ValueError('骨架缩放不均匀')
    width=(chains['index'][0].head-chains['pinky'][0].head).length
    if width<1e-6:
        raise ValueError('无法测量掌宽')
    graph=ctx.evaluated_depsgraph_get()
    best=None
    for obj in ctx.view_layer.objects:
        if obj.type!='MESH' or not obj.visible_get() or obj.find_armature()!=rig:
            continue
        labels={g.index:label(g.name,side) for g in obj.vertex_groups
                if g.name in rig.data.bones and rig.data.bones[g.name].use_deform}
        if not all((k,3) in labels.values() for k in range(1,6)):
            continue
        ev=obj.evaluated_get(graph)
        mesh=ev.data
        xyz=coords(ev,rig)
        near=np.flatnonzero(np.sum((xyz-np.array(wrist.head))**2,axis=1)<(width*5)**2)
        tags=np.full((len(xyz),2),-1,dtype=np.int16)
        for j in near:
            group=max((g for g in mesh.vertices[int(j)].groups if g.group in labels),key=lambda g:g.weight,default=None)
            if group and group.weight>=.22 and group.group in labels:
                tags[j]=labels[group.group]
        triangles=np.empty(len(mesh.loop_triangles)*3,dtype=np.int32)
        mesh.loop_triangles.foreach_get('vertices',triangles)
        triangles=triangles.reshape(-1,3)
        triangles=triangles[tags[triangles[:,0],0]>=0]
        triangles=triangles[(tags[triangles,0]==tags[triangles[:,:1],0]).all(1)]
        groups=[]
        for i in range(6):
            faces=triangles[tags[triangles[:,0],0]==i]
            idx,local=np.unique(faces.ravel(),return_inverse=True)
            segment=tags[idx,1]
            if len(faces)<12 or (i and np.sum(segment==3)<4):
                break
            groups.append((idx,local.reshape(-1,3),segment))
        if len(groups)==6:
            coverage=min(np.sum(g[2]==3) for g in groups[1:])
            if best is None or coverage>best[0]:
                best=(coverage,obj,len(xyz),groups)
    if best is None:
        raise ValueError('未找到含完整掌面与五指权重的可见网格')
    return best[1:],width


class Surface:
    def __init__(self,points,group):
        self.points=points
        self.group=group
        _,faces,self.segment=group
        self.tree=BVHTree.FromPolygons(points.tolist(),faces.tolist(),all_triangles=True)
        self.distal=self.segment[faces].max(1)>=2
        self.tips=points[self.segment==3]
        self.cap=None

    def tip_tree(self):
        if self.cap is None:
            faces=self.group[1]
            cap=faces[(self.segment[faces]==3).all(1)]
            if not len(cap):
                raise ValueError('缺少指尖表面')
            self.cap=BVHTree.FromPolygons(self.points.tolist(),cap.tolist(),all_triangles=True)
        return self.cap


def read(ctx,rig,skin):
    obj,n,groups=skin
    xyz=coords(obj.evaluated_get(ctx.evaluated_depsgraph_get()),rig)
    if len(xyz)!=n or not np.isfinite(xyz).all():
        raise ValueError('求解期间网格拓扑或坐标异常')
    return [Surface(xyz[group[0]],group) for group in groups]


def intersections(a,b):
    # Ignore webbing where the two proximal phalanges naturally share skin.
    return sum(1 for i,j in a.tree.overlap(b.tree) if a.distal[i] or b.distal[j])


def tip_gap(a,b):
    if a.tip_tree().overlap(b.tip_tree()):
        return 0.
    return min(dst.tip_tree().find_nearest(Vector(p))[3] for src,dst in ((a,b),(b,a)) for p in src.tips)


def measure(surfaces,pinch):
    pairs={NAMES[i]+'-'+NAMES[j]:n for i,j in PAIRS
           if (n:=intersections(surfaces[i],surfaces[j]))}
    return dict(pairs=pairs,crossings=sum(pairs.values()),
                gap=tip_gap(surfaces[1],surfaces[2]) if pinch else None)


def candidates(hand,surfaces,i,j,side):
    """Move one proximal joint at a time. Do not twist a finger around its shaft."""
    wrist,frame,chains=hand
    moves=[]
    for k,other in ((i,j),(j,i)):
        if not k:
            continue
        chain=chains[NAMES[k]]
        base=chain[0]
        tip=Vector(surfaces[k].tips.mean(0))
        direction=(base.tail-base.head).normalized()
        away=tip-Vector(surfaces[other].tips.mean(0)) if other else tip-wrist.head
        normal=(tip-base.head).cross(away)
        normal-=direction*direction.dot(normal)
        curl=base.matrix.to_quaternion()@finger_pose.hinge_axis(base,frame,side,NAMES[k],False)
        if normal.length<1e-6:
            normal=curl
        axes=[normal.normalized(),curl.normalized(),direction.cross(curl).normalized()]
        for axis in axes:
            if axis.length<.99:
                continue
            if any(m==k and abs(axis.dot(a))>.995 for m,a in moves):
                continue
            moves.append((k,axis))
    return moves


def proposal(hand,surfaces,width,i,j,pinch,limit,side):
    """Predict rigid digit motion, then let Blender verify the skinned result."""
    old=[intersections(surfaces[k],surfaces[l]) for k,l in PAIRS]
    best=None
    target=PAIRS.index((i,j))
    def test(k,axis,angle):
        nonlocal best
        base=hand[2][NAMES[k]][0]
        origin=np.array(base.head)
        delta=Quaternion(axis,math.radians(angle))
        pts=(surfaces[k].points-origin)@np.array(delta.to_matrix()).T+origin
        changed=Surface(pts,surfaces[k].group)
        other=surfaces[j if k==i else i]
        hits=intersections(changed,other)
        if hits:
            return False
        for pair,count in zip(PAIRS,old):
            if k in pair and pair!=(i,j):
                partner=pair[1] if pair[0]==k else pair[0]
                if intersections(changed,surfaces[partner])>count:
                    return True
        gap=tip_gap(changed,other)/width if pinch else 0.
        cost=(abs(gap-.006)*200 if pinch else 0)+abs(angle)
        if best is None or cost<best[0]:
            best=(cost,k,axis,angle)
        return True
    for k,axis in candidates(hand,surfaces,i,j,side):
        for sign in (1,-1):
            low=0.
            for high in np.linspace(limit/6,limit,6):
                if best and best[0]<low:
                    break
                if not test(k,axis,sign*high):
                    if pinch and not old[target]:
                        # A previously open pinch just crossed the opposite skin.
                        for _ in range(6):
                            mid=(low+high)/2
                            if test(k,axis,sign*mid):
                                low=mid
                            else:
                                high=mid
                        break
                    low=high
                    continue
                if old[target]:
                    for _ in range(5):
                        mid=(low+high)/2
                        if test(k,axis,sign*mid):
                            high=mid
                        else:
                            low=mid
                    test(k,axis,sign*min(limit,high+.35))
                    break
    return best


def release(rig,chain,side,name,frame,amount,original):
    accum=Quaternion()
    targets={}
    offsets=set()
    for j,(bone,q) in enumerate(zip(chain,original)):
        axis=finger_pose.hinge_axis(bone,frame,side,name,False)
        turn=math.radians(amount)*(.65,1.,.7)[j]
        if j:
            prev=chain[j-1]
            rest=prev.bone.matrix_local.to_quaternion().inverted()@bone.bone.matrix_local.to_quaternion()
            rel=(original[j-1]@rest).inverted()@q
            turn=min(turn,max(0.,finger_pose.hinge_angle(rel,axis)))
        accum=accum@Quaternion(q@axis,-turn)
        targets[bone.name]=accum@q
        if retarget._active_rotation_constraints(bone):
            offsets.add(bone.name)
    retarget.absolute_targets(rig,targets,batch=True,passes=1,offset_controls=offsets)
    return all(abs(b.matrix.to_quaternion().dot(targets[b.name]))>.99999 for b in chain)


def eligible(rig,chain,side,name):
    return all(finger_pose.writable(b,rig,name,side) and (not any(b.lock_rotation)
               or b.name==f'c_{name}{j}_rot.{side.lower()}') for j,b in enumerate(chain,1))


def refine(ctx,rig,hand,side,*,pinch=False,limit=12.):
    skin,width=scan(ctx,rig,side,hand)
    surfaces=read(ctx,rig,skin)
    start=measure(surfaces,pinch)
    current=start
    audit=dict(mesh=skin[0].name,width=width,before=start,after=start,touched=[],moves=[])
    wrist,_,chains=hand
    wrist_matrix=np.array(wrist.matrix)
    if not start['crossings'] and (not pinch or start['gap']<=.012*width):
        return audit
    saved=retarget.snapshot_pose(rig)
    exhausted=set()
    try:
        for _ in range(8):
            issues=[(n,i,j) for i,j in PAIRS if (n:=current['pairs'].get(NAMES[i]+'-'+NAMES[j],0))]
            if pinch and current['gap']>.012*width and not current['pairs'].get('thumb-index'):
                issues.append((0,1,2))
            issue=next(((i,j) for _,i,j in sorted(issues,reverse=True) if (i,j) not in exhausted),None)
            if not issue:
                break
            i,j=issue
            exhausted.add(issue)
            tips=pinch and issue==(1,2)
            if i==0:
                name=NAMES[j]
                chain=chains[name]
                if (not eligible(rig,chain,side,name) or chain[0].name in audit['touched']
                        or (pinch and j in (1,2))):
                    continue
                original=[b.matrix.to_quaternion() for b in chain]
                before=retarget.snapshot_pose(rig)
                for amount in np.linspace(limit/6,limit,6):
                    aligned=release(rig,chain,side,name,hand[1],float(amount),original)
                    actual=read(ctx,rig,skin)
                    result=measure(actual,pinch)
                    if (aligned and 'palm-'+name not in result['pairs']
                            and all(n<=current['pairs'].get(key,0) for key,n in result['pairs'].items())
                            and np.max(abs(np.array(wrist.matrix)-wrist_matrix))<1e-5):
                        audit['moves'].append(dict(finger=name,release_deg=float(amount)))
                        audit['touched'].extend(b.name for b in chain)
                        surfaces,current=actual,result
                        audit['after']=current
                        break
                    retarget.restore_pose(rig,before,restore_animation=False)
                continue
            move=proposal(hand,surfaces,width,i,j,tips,limit,side)
            if move is None:
                continue
            _,k,axis,angle=move
            bone=chains[NAMES[k]][0]
            if pinch and not tips and k in (1,2):
                continue
            if bone.name in audit['touched'] or not finger_pose.writable(bone,rig,NAMES[k],side):
                continue
            # ARP FK channels are UI-locked even when controlled by our gesture solver.
            if any(bone.lock_rotation) and bone.name!=f'c_{NAMES[k]}1_rot.{side.lower()}':
                continue
            before=retarget.snapshot_pose(rig)
            original=bone.matrix.to_quaternion()
            accepted=False
            for margin in (0.,.45,1.,2.):
                trial=math.copysign(min(limit,abs(angle)+margin),angle)
                delta=Quaternion(axis,math.radians(trial))
                desired=delta@original
                retarget.absolute_targets(rig,{bone.name:desired},batch=True,passes=1,
                    offset_controls={bone.name} if retarget._active_rotation_constraints(bone) else ())
                if np.max(abs(np.array(wrist.matrix)-wrist_matrix))>1e-5:
                    raise ValueError('手腕随动，已回退')
                actual=read(ctx,rig,skin)
                result=measure(actual,pinch)
                safe=all(n<=current['pairs'].get(key,0) for key,n in result['pairs'].items())
                safe&=abs(desired.dot(bone.matrix.to_quaternion()))>.99999
                improved=result['crossings']<current['crossings']
                if tips:
                    # A zero gap during penetration is not a successful pinch.
                    safe&=not result['pairs'].get('thumb-index') and result['gap']<=.022*width
                    improved|=result['gap']<current['gap']-.002*width
                if safe and improved:
                    audit['moves'].append(dict(finger=NAMES[k],degrees=float(trial)))
                    audit['touched'].append(bone.name)
                    surfaces,current=actual,result
                    audit['after']=current
                    accepted=True
                    break
                retarget.restore_pose(rig,before,restore_animation=False)
            if not accepted:
                continue
        return audit
    except Exception:
        retarget.restore_pose(rig,saved,restore_animation=False)
        raise


def attempt(ctx,rig,hand,side,s,pinch=False):
    try:
        return refine(ctx,rig,hand,side,pinch=pinch,limit=s.finger_surface_limit)
    except (ValueError,KeyError,RuntimeError,TypeError,IndexError,ArithmeticError) as exc:
        return dict(skipped=str(exc)[:120],touched=[])


def automatic(ctx,rig,mapping,s,data,report,side):
    from . import hand_presets
    if (not getattr(s,'finger_surface',False) or s.strength*s.hand_strength<.99999 or getattr(s,'mirror',False)
            or getattr(s,'finger_scope',None) is not None or data.get('edited_indices')
            or getattr(s,'video_batch_updates',False) or getattr(s,'fit_video_observations',False)
            or hand_presets.manual_fingers(data,side) or side in data.get('hidden_arms',())
            or (s.contact_enabled and getattr(s,'hand_contact_'+side.lower())!='FREE')):
        return
    try:
        hand=gesture_pose.hand_chain(rig,mapping,s,side,write=True)
    except ValueError:
        return
    from . import pose_timing
    audit=pose_timing.call('skin',attempt,ctx,rig,hand,side,s)
    report.setdefault('finger_surface',{})[side]=audit
    touched=report.setdefault('touched',[])
    touched.extend(n for n in audit['touched'] if n not in touched)
