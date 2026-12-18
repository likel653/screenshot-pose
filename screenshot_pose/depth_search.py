"""Constrained two-link depth search in camera axes X right, Y away, Z up.

Each candidate keeps both measured bone lengths. The image determines the
in-plane direction, not which side of the image plane a bone points to.
"""
import numpy as np

IDS = [11,13,15,23,25,27,12,14,16,24,26,28]
COCO = [5,7,9,11,13,15,6,8,10,12,14,16]
PARTS = ('ARM_L','LEG_L','ARM_R','LEG_R')
NAMES = [s+n for s in ('l_','r_') for n in ('uparm','lowarm','wrist','upleg','lowleg','foot')]
START = np.array([0,1,3,4,6,7,9,10])


def norm(x):
    return np.linalg.norm(x,axis=-1)


def unit(x):
    return x/np.maximum(norm(x)[...,None],1e-8)


def angle(a,b):
    return np.degrees(np.arccos(np.clip((a*b).sum(axis=-1),-1,1)))


def directions(p):
    return unit(p[...,START+1,:]-p[...,START,:])


def search(points, peers, pixels, confidence, *, native=False):
    """Use same-person observations only. No ground truth or camera labels."""
    p = np.asarray(points,float)
    views = np.asarray(peers,float)
    uv = np.asarray(pixels,float)*[1,-1]
    weights = np.clip(np.asarray(confidence,float),0,1)
    if (p.shape!=(12,3) or views.ndim!=3 or views.shape[1:]!=p.shape or len(views)<2
            or uv.shape!=(12,2) or weights.shape!=(12,)
            or not all(np.isfinite(x).all() for x in (p,views,uv,weights))):
        raise ValueError('深度复核缺少有效同人候选')
    lengths = norm(p[START+1]-p[START])
    if lengths.min()<1e-6:
        raise ValueError('肢体骨长无效')
    up = unit(p[0]+p[6]-p[3]-p[9])
    front = unit(np.cross(p[0]-p[6]+p[3]-p[9],up))
    if norm(front)<.99:
        raise ValueError('无法确定躯干朝向')
    limbs = directions(views)
    current = directions(p)
    observed = uv[START+1]-uv[START]
    # Robust weak-perspective scale from torso and visible links.
    screen = norm((p[START+1]-p[START])[:,[0,2]])
    good = (screen>.5*lengths)&(np.minimum(weights[START],weights[START+1])>=.45)
    torso = norm((p[0]+p[6]-p[3]-p[9])[[0,2]])
    scales = norm(observed[good])/screen[good]
    if torso>1e-5:
        scales = np.r_[scales,[norm(uv[0]+uv[6]-uv[3]-uv[9])/torso]*3]
    if not len(scales) or np.median(scales)<1e-6:
        raise ValueError('投影比例不可靠')
    scale = np.median(scales)
    out = p.copy()
    audit = {}
    for chain,part in enumerate(PARTS):
        i,j = 3*chain,2*chain
        legs = part.startswith('LEG')
        row = audit[part] = dict(applied=False)
        pair = slice(j,j+2)
        src = current[pair]
        link_px = observed[pair]
        if min(weights[i:i+3])<.45 or norm(link_px).min()<3:
            row['reason']='weak_projection'
            continue
        votes = limbs[:,pair]
        if norm(src[:,[0,2]]).min()<.05:
            row['reason']='ambiguous_axis'
            continue
        projection = unit(src[:,[0,2]])
        # Keep the native image-plane direction to avoid changing joint roll.
        pitch = np.degrees(np.arcsin(np.clip(src[:,1],-1,1)))
        grid = [np.unique(np.r_[np.arange(-82.5,84,3),a,-a,
                np.degrees(np.arcsin(np.clip(votes[:,k,1],-1,1)))]) for k,a in enumerate(pitch)]
        grid = np.radians(np.stack(np.meshgrid(*grid),axis=-1).reshape(-1,2))
        xy = projection[None,:,:]*np.cos(grid)[:,:,None]
        v = np.stack((xy[:,:,0],np.sin(grid),xy[:,:,1]),axis=2)
        v = np.concatenate((src[None],v))
        delta = angle(v,src)
        bend = angle(v[:,0],v[:,1])
        # Broad geometric limits. A near-straight limb has no reliable pole.
        pole = (v[:,0]-v[:,1])@front
        wrong = np.maximum(0,(-pole if legs else pole)-(.08 if legs else .35))
        anatomical = (wrong*(1.3 if legs else .65))**2 + (np.maximum(bend-145,0)/15)**2
        if not legs and not native:
            # A wrist far behind the shoulder plane is unusual; keep a soft
            # prior to allow reaching backwards and tilted torsos.
            reach = v@front
            anatomical += 3*np.maximum(-reach[:,1],0)**2 + 2*np.maximum(-reach[:,0]-.2,0)**2
        residual = (v[:,:,[0,2]]*lengths[pair,None]-link_px/scale)/lengths[pair,None]
        reproj = (np.minimum(norm(residual),.6)**2).sum(axis=1)
        consensus = np.mean(np.minimum(angle(v[:,None],votes[None]),70)**2,axis=1).sum(axis=1)
        cost = consensus/45**2 + (delta**2).sum(axis=1)/(38 if native else 45)**2
        cost += 3*reproj + anatomical
        limit = 25 if native else 45
        ok = (delta.max(axis=1)<=limit)&(bend<=(155 if legs else 160))
        ok &= reproj<=reproj[0]+.01
        ok &= anatomical<=anatomical[0]+.02
        # Crossing the image plane is ambiguous. Require a clear majority
        # pointing into the new half-space, excluding nearly flat votes.
        flip = v[:,:,1]*src[:,1]<0
        support = (np.sign(v[:,None,:,1])*votes[None,:,:,1]>.08).sum(axis=1)
        # For low-precision lifts allow a minority vote only when the new
        # direction resolves a backwards knee or shoulder configuration.
        supported = (support*2>len(votes)) | ((support>=1) &
                    (anatomical[:,None]+.05<anatomical[0]))
        ok &= (~flip | supported).all(axis=1)
        if not native:
            ok &= (delta.mean(axis=1)<=20)
        if native:
            ok &= (~flip | (support>=len(votes)-1) & (abs(v[:,:,1])>.12)).all(axis=1)
        ok[0]=True
        best = int(np.argmin(np.where(ok,cost,np.inf)))
        gain = float(cost[0]-cost[best])
        row.update(tested=len(cost),valid=int(ok.sum()),gain=gain,
                   bend_before=float(bend[0]),bend_after=float(bend[best]),
                   change_deg=delta[best].tolist(),reprojection=[float(reproj[0]),float(reproj[best])])
        if gain<(.02 if native else .015) or delta[best].max()<2:
            row['reason']='keep'
            continue
        out[i+1:i+3] = p[i]+np.cumsum(v[best]*lengths[pair,None],axis=0)
        row.update(applied=True,reason='constrained_gain',crossed_plane=bool(flip[best].any()))
    return out,audit

def sam_view(raw,names,mirror=False):
    xyz = raw['joints'][0,[names.index(k) for k in NAMES]][:,[0,2,1]]*[1,1,-1]
    return xyz[np.r_[6:12,0:6]]*[-1,1,1] if mirror else xyz


def rotation(a,b):
    """Shortest arc for non-antiparallel unit vectors."""
    x,y,z = np.cross(a,b)
    skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+skew+skew@skew/(1+a@b)


def move_skeleton(skeleton,p,q,*,follow_wrists=False):
    # Apply rigid transforms to the entire subtrees, including twist helpers.
    # Preserve global hand and foot rotations for the local refinement stage.
    bones = skeleton['bones']
    transforms = {}
    for i in range(0,12,3):
        if np.array_equal(p[i:i+3],q[i:i+3]):
            continue
        for k in (i,i+1,i+2):
            r = np.eye(3) if k==i+2 else rotation(unit(p[k+1]-p[k]),unit(q[k+1]-q[k]))
            if follow_wrists and k==i+2 and i in (0,6):
                r=transforms[NAMES[k-1]][0]
            transforms[NAMES[k]] = (r,p[k],q[k])
    for name,bone in bones.items():
        parent = name
        for _ in range(len(bones)+1):
            if parent is None or parent in transforms:
                break
            parent = bones[parent]['parent']
        else:
            raise ValueError('骨架父子关系循环')
        if parent is None:
            continue
        r,a,b = transforms[parent]
        for field in ('pose_head','pose_tail'):
            bone[field] = (r@(np.asarray(bone[field])-a)+b).tolist()
        bone['pose_rotation'] = (r@bone['pose_rotation']).tolist()


def consensus_refine(points, views, uv, confidence):
    """Refine small directional errors only when the same limb agrees across crops."""
    out = points.copy()
    directions_per_view = directions(np.asarray(views))
    source = directions(points)
    lengths = norm(points[START+1]-points[START])
    observed = np.asarray(uv)*[1,-1]
    accepted = []
    for index,part in enumerate(PARTS):
        i = index*3
        pair = slice(2*index,2*index+2)
        votes = directions_per_view[:,pair]
        center = unit(np.median(votes,axis=0))
        inliers = (angle(votes,center)<=15).all(axis=1)
        if inliers.sum()<max(4,.65*len(views)) or min(confidence[i:i+3])<.45:
            continue
        target = unit(votes[inliers].mean(axis=0))
        base = source[pair]
        if angle(base,target).max()>12 or (base[:,1]*target[:,1]<0).any():
            continue
        proposal = unit(.25*base+.75*target)
        if angle(proposal[0],proposal[1])>155:
            continue
        screen = np.diff(observed[i:i+3],axis=0)
        if norm(screen).min()<5 or norm(base[:,[0,2]]).min()<.12:
            continue
        def residual(v):
            return angle(unit(v[:,[0,2]]),unit(screen))
        if residual(base).max()>30 or (residual(proposal)>residual(base)+2).any():
            continue
        out[i+1:i+3] = points[i]+np.cumsum(proposal*lengths[pair,None],axis=0)
        accepted.append(part)
    return out,accepted


def refine(doc,views,*,native,rgb=None):
    """Return a separate document so a failed review never corrupts the input."""
    import copy
    if doc.get('edited_indices') or doc.get('reference_2d_source')!='rtmw_384x288' or len(views)<2:
        return doc
    lm = doc['landmarks']
    w,h = doc['image']['width'],doc['image']['height']
    uv = [[lm[i]['x']*w,lm[i]['y']*h] for i in IDS]
    confidence = [min(lm[i]['visibility'],lm[i]['presence']) if not lm[i].get('outside_frame') else 0 for i in IDS]
    if len(doc.get('wholebody',[]))==133:
        confidence = np.minimum(confidence,[doc['wholebody'][i]['confidence'] for i in COCO])
    if native:
        bones = doc['full_skeleton']['bones']
        p = np.array([bones[k]['pose_head'] for k in NAMES])
    else:
        p = world_points(doc)
    q,rows = search(p,views,uv,confidence,native=native)
    result = copy.deepcopy(doc)
    report = result.setdefault('precision_body',dict(selected='RTMW3D',reason='multi_crop'))
    report['depth_search'] = dict(views=len(views),parts=rows,applied=[k for k,v in rows.items() if v['applied']])
    if native and report.get('offset_review') and len(views)>=6:
        q,accepted = consensus_refine(q,views,uv,confidence)
        report['depth_search']['consensus_parts'] = accepted
    if rgb is not None:
        if doc.get('pose_count',1)>1:
            report['image_fit']=dict(reason='multiple_people')
        else:
            try:
                try:from . import image_fit
                except ImportError:import image_fit
                adjusted,info=image_fit.fit(q,views,uv,confidence,rgb)
                if not np.isfinite(adjusted).all():
                    raise ValueError('nonfinite_projection')
                report['image_fit']=info
                q=adjusted
            except Exception as exc:
                report['image_fit']=dict(reason='unavailable',detail=str(exc)[:160])
                result.setdefault('backend_warnings',[]).append('轮廓与相机复核不可用，保留原深度搜索结果')
    review=set(report.get('review_parts',[]))
    for part,row in rows.items():
        if row.get('crossed_plane') or row.get('reason')=='ambiguous_axis' or row.get('bend_before',0)>155:
            review.add(part)
    report['review_parts']=sorted(review)
    if not (report['depth_search']['applied'] or report['depth_search'].get('consensus_parts') or report.get('image_fit',{}).get('applied')):
        return result
    original = doc['world_landmarks']
    if native:
        result.setdefault('full_skeleton_candidates',[]).append(dict(source='sam3d_original',
            name='SAM 原始完整骨架',skeleton=doc['full_skeleton'],world_landmarks=original))
        move_skeleton(result['full_skeleton'],p,q)
    delta = (q-p)[:,[0,2,1]]*[1,-1,1]
    shifts = dict(zip(IDS,delta))
    for end in (15,16,27,28):
        for offset in ((2,4,6) if end<17 else (2,4)):
            shifts[end+offset] = shifts[end]
    for idx,d in shifts.items():
        point=result['world_landmarks'][idx]
        for axis,value in zip('xyz',d):
            point[axis] += float(value)
    candidates = result.setdefault('body_candidates',[])
    for candidate in candidates:
        if candidate['source']==doc['depth_source']:
            candidate['world_landmarks']=result['world_landmarks']
    candidates.append(dict(source='depth_before_search',manual_only=True,world_landmarks=original))
    return result


def world_points(doc):
    return np.array([[doc['world_landmarks'][i][k] for k in 'xzy'] for i in IDS])*[1,1,-1]


def rtmw_views(doc,pose,bgr,box,lift):
    """Use one loaded session, mirror observations back to anatomical sides."""
    h,w=bgr.shape[:2]
    box=np.asarray(box,float)[:4]
    center=np.tile((box[:2]+box[2:])/2,2)
    span=max(box[2]-box[0],box[3]-box[1])
    origin=np.array([[doc['landmarks'][i]['x']*w,doc['landmarks'][i]['y']*h] for i in IDS])
    views=[world_points(doc)]
    for factor,mirror in ((.85,False),(1.11,False),(1.,True)):
        rect=center+(box-center)*factor
        image=bgr
        if mirror:
            rect[[0,2]]=w-rect[[2,0]]
            image=np.ascontiguousarray(bgr[:,::-1])
        raw,_,_,xy=pose(image,bboxes=[rect.astype(np.float32)])
        xyz,_=lift(xy[0],raw[0,:,2],(w,h))
        p=xyz[COCO][:,[0,2,1]]*[1,1,-1]
        uv=xy[0,COCO].copy()
        if mirror:
            swap=np.r_[6:12,0:6]
            p=p[swap]*[-1,1,1]
            uv=uv[swap]
            uv[:,0]=w-1-uv[:,0]
        shift=norm(uv-origin)/max(span,1)
        if np.median(shift)<.08 and shift[[0,3,6,9]].max()<.15 and np.isfinite(p).all():
            views.append(p)
    return views
