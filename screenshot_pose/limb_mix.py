"""Bounded whole-limb proposals. No mixing of raw joint translations or roll."""
from itertools import product
import numpy as np
try:
    from . import depth_search as ds,body_capsules as caps,image_fit
except ImportError:
    import depth_search as ds,body_capsules as caps,image_fit

KEYS=('original','tight','wide','context')


def pack(report,views):
    # Worker order follows the insertion order of the retained crop evidence.
    keys=[k for k,v in report.get('candidates',{}).items() if 'rejected' not in v]
    if len(keys)!=len(views):
        return {}
    return {k:ds.directions(p).tolist() for k,p in zip(keys,views)
            if k in KEYS and not report['candidates'][k].get('blocked_links')}


def axes(p):
    left=ds.unit(p[0]-p[6]+p[3]-p[9])
    front=ds.unit(np.cross(left,p[0]+p[6]-p[3]-p[9]))
    up=np.cross(front,left)
    return np.stack([left,front,up])


def proxy(p,profile):
    # Warp rest shoulder/hip anchors into the observed torso frame.
    rest=np.array(profile['rest'])
    q=(rest-rest[[3,9]].mean(0))@axes(rest).T@axes(p)
    return q


def assemble(base,dirs,lengths):
    xyz=np.broadcast_to(base,(len(dirs),12,3)).copy()
    for n in range(4):
        start=3*n
        xyz[:,start+1:start+3]=base[start]+np.cumsum(
            dirs[:,2*n:2*n+2]*lengths[2*n:2*n+2,None],axis=1)
    return xyz


def choose(p,pool,selected,pixels,confidence,size,profile,locked=()):
    uv=np.asarray(pixels,float)
    weights=np.clip(np.asarray(confidence,float),0,1)
    weights[weights<.45]=0
    keys=[selected]+[k for k in KEYS if k!=selected and k in pool]
    if selected not in KEYS or selected not in pool or len(keys)<2 or np.count_nonzero(weights)<8:
        return p,dict(reason='insufficient_evidence',tested=0,changed=[])
    raw=np.array([pool[k] for k in keys],float)
    if raw.shape!=(len(keys),8,3) or not np.isfinite(raw).all() or np.max(abs(ds.norm(raw)-1))>.001:
        raise ValueError('肢体候选方向无效')
    base=ds.directions(p)
    views=raw.copy()
    views[0]=base
    # Retain source limb lengths and limit changes in a single proposal.
    idx=np.array(list(product(range(len(keys)),repeat=4)))
    dirs=views[np.repeat(idx,2,axis=1),np.arange(8)]
    # Preserve the elevation already chosen by the depth solver. Rotate
    # around the optical axis only if that projection is well-conditioned.
    original_delta=ds.angle(dirs,base)
    xy=dirs[:,:,[0,2]]
    radius=ds.norm(base[:,[0,2]])
    stable=(ds.norm(xy)>.15)&(radius>.15)
    dirs[:,:,[0,2]]=ds.unit(xy)*radius[None,:,None]
    dirs[:,:,1]=base[:,1]
    dirs=np.where(stable[:,:,None],dirs,base)
    delta=ds.angle(dirs,base)
    ok=original_delta.max(1)<=18
    bend=ds.angle(dirs[:,::2],dirs[:,1::2])
    ok &= (bend<=np.maximum([160,155,160,155],bend[0])).all(1)
    for n,part in enumerate(ds.PARTS):
        if part in locked or not weights[n*3:n*3+3].all():
            ok &= idx[:,n]==0
    lengths=ds.norm(p[ds.START+1]-p[ds.START])
    poses=assemble(p,dirs,lengths)
    cam=image_fit.camera(p,uv,weights,np.asarray(size)*.5)
    span=max(ds.norm(np.ptp(uv[weights>0],axis=0)),1.)
    errors=ds.norm(image_fit.project(poses,cam)-uv)/span
    per=(np.minimum(errors,.08)*weights).reshape(-1,4,3).sum(2)
    ok &= (per<=per[0]+.003).all(1)
    ok &= ((errors-errors[0])*weights<=.01).all(1)
    # Penalize unsupported outliers even when their endpoint projects well.
    disagreement=np.median(ds.angle(dirs[:,None],raw[None]),axis=1)
    consensus=disagreement.reshape(-1,4,2).mean(2)
    ok &= (consensus<=consensus[0]+2).all(1)
    target=assemble(proxy(p,profile),dirs,np.array(profile['lengths']))
    overlap=caps.collisions(target,profile)
    ok &= (overlap<=overlap[0]+.002).all(1)
    total=overlap.sum(1)
    ok &= total<=total[0]+1e-8
    # A low pixel residual alone can reward a bad foreshortened limb.
    # Require a second signal from the crop ensemble or the target mesh.
    agreement=(consensus<consensus[0]-.25)&(per<per[0]-.001)
    relief=total<total[0]-.01
    # An unrelated arm cannot hitchhike on a better leg collision score.
    local=np.zeros_like(agreement)
    for n in range(4):
        pairs=(caps.A//2==n)|(caps.B//2==n)
        local[:,n]=overlap[:,pairs].sum(1)<overlap[0,pairs].sum()-.005
    ok &= np.all((idx==0)|agreement|(relief[:,None]&local),axis=1)
    cost=per.sum(1)+.001*consensus.sum(1)+.0002*delta.sum(1)+.12*total
    ok[0]=True
    winner=int(np.argmin(np.where(ok,cost,np.inf)))
    if cost[0]-cost[winner]<(.002 if relief[winner] else .004):
        winner=0
    chosen={part:keys[i] for part,i in zip(ds.PARTS,idx[winner])}
    report=dict(tested=len(idx),valid=int(ok.sum()),choices=chosen,
                changed=[k for k,v in chosen.items() if v!=selected],
                score=[float(cost[0]),float(cost[winner])],
                overlap=[float(total[0]),float(total[winner])],
                reason='proposal' if winner else 'keep')
    return (poses[winner] if winner else p),report


def bounded_direction(prior,chosen,current):
    """Do not apply a correction twice when the target fit has already made it."""
    phase=lambda v:np.arctan2(v[2],v[0])
    wrap=lambda a:np.arctan2(np.sin(a),np.cos(a))
    wanted=wrap(phase(chosen)-phase(prior))
    remaining=wrap(phase(chosen)-phase(current))
    if remaining*wanted<=0 or abs(remaining)>np.pi/2:
        return current
    turn=np.sign(wanted)*min(abs(wanted),abs(remaining))
    radius=np.hypot(current[0],current[2])
    return np.array([radius*np.cos(phase(current)+turn),current[1],radius*np.sin(phase(current)+turn)])


def apply(context,rig,mapping,data,fit):
    """Verify the shortlisted pose on evaluated FK before any key insertion."""
    from . import projection_fit,retarget,camera_data
    profile=caps.scan_target(context,rig,mapping)
    width,height=data['image']['width'],data['image']['height']
    lm=[data['landmarks'][k] for k in ds.IDS]
    uv=np.array([[point['x']*width,point['y']*height] for point in lm])
    weights=np.array([0. if point.get('outside_frame') else min(point['visibility'],point['presence']) for point in lm])
    if len(data.get('wholebody',[]))==133:
        weights=np.minimum(weights,[data['wholebody'][k]['confidence'] for k in ds.COCO])
    before=projection_fit.points(rig,mapping)
    source=np.array([data['full_skeleton']['bones'][k]['pose_head'] for k in ds.NAMES])
    locked=['ARM_'+side for side in data.get('screenshot_recovered_wrists',())]
    locked.extend('ARM_'+side for side in data.get('hidden_arms',()))
    info=data['precision_body']
    for idx in info.get('image_fit',{}).get('uncertain',[]):
        locked.append(ds.PARTS[idx//3])
    q,report=choose(source,data['limb_views'],info['selected'],uv,weights,(width,height),profile,locked)
    report.update(vertices=profile['vertices'],radii=profile['radii'],accepted=False,touched=[])
    initial=caps.collisions(before,profile)
    report['actual_overlap']=[float(initial.sum())]*2
    if not report['changed']:
        return report
    if fit and fit.get('camera'):
        cam=fit['camera']
        def project(x):
            return camera_data.project(x,cam)*width
    else:
        cam=image_fit.camera(before,uv,weights,np.array([width,height])*.5)
        def project(x):
            return image_fit.project(x,cam)
    def error(x):
        return float(np.average(ds.norm(project(x)-uv),weights=weights))
    prior=ds.directions(source)
    chosen=ds.directions(q)
    current=ds.directions(before)
    touched=[]
    controls=[]
    for n,part in enumerate(ds.PARTS):
        if part not in report['changed']:
            continue
        names=projection_fit.NAMES[n*3:n*3+3]
        bones=[rig.pose.bones[mapping[projection_fit.JOINT_ROLES[k.split('.')[0]]+'.'+k[-1]]] for k in names]
        if any(retarget._active_rotation_constraints(b) or retarget._driver_controls_rotation(rig,b) for b in bones):
            return dict(report,reason='locked_controls')
        controls.append((n,bones,bones[-1].matrix.to_quaternion().copy()))
    snapshot=retarget.snapshot_pose(rig)
    try:
        for n,bones,end in controls:
            for j in range(2):
                k=n*2+j
                d=bounded_direction(prior[k],chosen[k],current[k])
                projection_fit._aim_link(rig,bones[j],bones[j+1],d)
            retarget._set_rotation(bones[-1],retarget._to_local_rotation(bones[-1],end))
            retarget._update(rig)
            touched.extend(b.name for b in bones)
        actual=projection_fit.points(rig,mapping)
        overlap=caps.collisions(actual,profile)
        px0,px1=error(before),error(actual)
        report.update(trial_overlap=float(overlap.sum()),trial_px=[px0,px1])
        lengths=lambda x:ds.norm(x[ds.START+1]-x[ds.START])
        sane=np.isfinite(actual).all() and np.max(abs(lengths(actual)/lengths(before)-1))<.002
        sane &= np.all(overlap<=initial+.002) and overlap.sum()<=initial.sum()+1e-6
        sane &= ds.angle(ds.directions(actual),current).max()<=18.1
        if fit and fit.get('source_guard'):
            ref=ds.directions(np.array(fit['source_guard']['reference_points']))
            sane &= np.all(ds.angle(ds.directions(actual),ref)<=np.maximum(8.5,ds.angle(current,ref)+.01))
        relief=overlap.sum()<initial.sum()-.005
        if not sane or not ((relief and px1<=px0+.01) or px1<px0-width*.0002):
            report['reason']='fk_rollback'
            return report
        report['actual_overlap'][1]=float(overlap.sum())
        report.update(accepted=True,touched=touched,reason='verified')
        return report
    finally:
        if not report['accepted']:
            retarget.restore_pose(rig,snapshot,restore_animation=False)
