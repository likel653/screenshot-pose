"""Arm workspace and bounded shoulder-girdle fitting, in rig world units."""
import numpy as np
try:
    from . import fit_math, torso_math
except ImportError:
    import fit_math, torso_math

ROOTS={'L':0,'R':6}


def spans(p):
    return np.array([[np.linalg.norm(p[i+1]-p[i]),np.linalg.norm(p[i+2]-p[i+1])]
                     for i in (0,6)])


def project_to_ray(shoulder,wrist,uv,camera):
    """Return nearest wrist depth on an observation ray and its minimum reach."""
    r=np.array(camera['rotation'],float)
    if camera.get('type')=='PERSPECTIVE':
        fx,fy,cx,cy=camera['normalized_intrinsics']
        origin=-r.T@np.asarray(camera['translation'])
        ray=np.array([(uv[0]-cx)/fx,1.,(cy-uv[1])/fy])
        ray=r.T@ray/np.linalg.norm(ray)
        if min((shoulder-origin)@ray,(wrist-origin)@ray)<=0:
            raise ValueError('目标位于相机后方')
    else:
        x,z=(uv-np.asarray(camera['shift']))/camera['scale']
        origin=r.T@np.array([x,0.,-z])
        ray=r[1]
    nearest=origin+ray*((shoulder-origin)@ray)
    return origin+ray*((wrist-origin)@ray),float(np.linalg.norm(nearest-shoulder))


def image_goals(p,uv,weights,camera):
    goals={}
    for side,i in ROOTS.items():
        if min(weights[i:i+3])<.7:
            continue
        arm=np.linalg.norm(p[i+1]-p[i])+np.linalg.norm(p[i+2]-p[i+1])
        target,minimum=project_to_ray(p[i],p[i+2],uv[i+2],camera)
        # Reject clearly inconsistent detections and strongly foreshortened arms.
        if (arm*1.015<minimum<arm*1.15 and np.linalg.norm(target-p[i+2])<arm*.18
                and np.linalg.norm(p[i+2]-p[i])>.92*arm):
            goals[side]=target
    return goals


def propose(p,controls,goals):
    """First use clavicles alone, then allow torso assistance if still short."""
    p=np.asarray(p,float)
    if p.shape!=(12,3) or not np.isfinite(p).all():
        raise ValueError('身体坐标无效')
    bones=spans(p)
    if bones.min()<1e-6:
        raise ValueError('手臂骨长无效')
    targets=np.array([goals.get(side,p[i+2]) for side,i in ROOTS.items()])
    if targets.shape!=(2,3) or not np.isfinite(targets).all():
        raise ValueError('手腕目标无效')
    reach=bones.sum(1)
    def gap(q):
        distance=np.linalg.norm(q[[0,6]]-targets,axis=1)
        return np.maximum(distance-reach,np.abs(bones[:,0]-bones[:,1])-distance).clip(min=0)/reach
    old=gap(p)
    if old.max()<.003 or not controls:
        return None
    limits=np.array([c['limit'] for c in controls])
    torso=np.array([c['torso'] for c in controls])
    def bounded(x):
        v=x.reshape(-1,3)
        return (v*np.minimum(1,limits/np.maximum(np.linalg.norm(v,axis=1),1e-9))[:,None]).ravel()
    def residual(x):
        q=torso_math.geometry(p,controls,bounded(x))
        return np.r_[gap(q)*10,((q[[0,6]]-p[[0,6]])/reach[:,None]).ravel()*.12,
                     x*np.repeat(np.where(torso,.35,.07),3)]
    best=None
    for allow_torso in (False,True):
        if allow_torso and not torso.any():
            break
        bound=np.repeat(np.where(torso & (not allow_torso),0.,limits),3)
        if not bound.any():
            continue
        # Exclude frozen axes from the Jacobian as well as the final step.
        active=bound>0
        def expand(v):
            x=np.zeros_like(bound)
            x[active]=v
            return x
        b=bound[active]
        x=bounded(expand(fit_math.least_squares(lambda v:residual(expand(v)),np.zeros_like(b),-b,b,30)))
        q=torso_math.geometry(p,controls,x)
        new=gap(q)
        if (new.sum()<old.sum()-.001 and np.all(new<=old+.0005)
                and (best is None or new.sum()<best['remaining']-.001)):
            best=dict(rotations=x.reshape(-1,3),remaining=float(new.sum()),
                      stage='torso' if allow_torso else 'clavicle')
        if new.max()<.002:
            break
    return best
