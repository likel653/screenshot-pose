"""Image-space refinement for still poses. Camera axes are right, away, up."""
import numpy as np

try:
    from .depth_search import START, PARTS, norm, unit, angle, directions
except ImportError:
    from depth_search import START, PARTS, norm, unit, angle, directions


def segment(rgb,uv):
    """Only accept foreground masks that cover this person's torso and joints."""
    import cv2
    h,w=rgb.shape[:2]
    border=np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]])
    bg=np.median(border,axis=0)
    if np.quantile(norm(border-bg),.95)<10:
        mask=(norm(rgb.astype(np.float32)-bg.astype(np.float32))>12).astype('uint8')
        method='border'
    else:
        # Foreground seeds are probabilistic on limbs: a hidden wrist must
        # not force a patch of background into the final silhouette.
        scale=min(1.,640/max(w,h))
        image=cv2.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
        points=np.rint(uv*scale).astype(np.int32)
        span=norm(np.ptp(points,axis=0))
        if span<40:
            return None,'small_subject'
        seeds=np.full(image.shape[:2],cv2.GC_PR_BGD,np.uint8)
        hull=cv2.convexHull(points[[0,3,6,9]])
        cv2.fillConvexPoly(seeds,hull,cv2.GC_PR_FGD)
        for a in START:
            cv2.line(seeds,tuple(points[a]),tuple(points[a+1]),cv2.GC_PR_FGD,max(2,int(span*.05)))
        mid=tuple(np.rint(points[[0,3,6,9]].mean(0)).astype(int))
        cv2.circle(seeds,mid,max(2,int(span*.035)),cv2.GC_FGD,-1)
        cv2.rectangle(seeds,(0,0),(seeds.shape[1]-1,seeds.shape[0]-1),cv2.GC_BGD,2)
        if not (seeds==cv2.GC_FGD).any():
            return None,'offscreen'
        cv2.grabCut(image,seeds,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK)
        mask=cv2.resize(seeds&1,(w,h),interpolation=cv2.INTER_NEAREST)
        method='grabcut'
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _,labels=cv2.connectedComponents(mask)
    center=np.rint(uv[[0,3,6,9]].mean(axis=0)).astype(int)
    if not (0<=center[0]<w and 0<=center[1]<h):
        return None,'offscreen'
    label=labels[center[1],center[0]]
    if not label:
        return None,'missing_torso'
    mask=(labels==label).astype('uint8')
    if not .015<mask.mean()<.80:
        return None,'area'
    x,y=np.rint(uv).astype(int).T
    inside=(x>=0)&(x<w)&(y>=0)&(y<h)
    if mask[y[inside],x[inside]].sum()<8:
        return None,'identity'
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
    return dist,method


def project(p,cam):
    center,scale,offset,k,principal=cam
    d=p-center
    return principal+(d[...,[0,2]]*[1,-1]*scale+offset)/np.maximum(.35,1+k*d[...,1,None])


def camera(p,uv,weights,principal):
    """Robust scaled orthographic fit and bounded perspective alternatives."""
    center=p[[0,3,6,9]].mean(axis=0)
    d=p-center
    radius=max(abs(d[:,1]).max(),norm(d).max()*.5,1e-6)
    span=max(norm(np.ptp(uv[weights>0],axis=0)),1)
    best=None
    for amount in (0,.04,.08,.12,.16):
        # Orthographic is the zero-inverse-distance limit.
        k=amount/radius
        denom=1+k*d[:,1,None]
        x=d[:,[0,2]]*[1,-1]
        target=(uv-principal)*denom
        w=weights.copy()
        for _ in range(4):
            a=np.average(x,axis=0,weights=w)
            b=np.average(target,axis=0,weights=w)
            scale=float(np.sum(w[:,None]*(x-a)*(target-b))/max(np.sum(w*norm(x-a)**2),1e-9))
            cam=center,scale,b-scale*a,k,principal
            err=norm(project(p,cam)-uv)/span
            w=weights/np.maximum(1,err/.025)
        loss=np.average(np.minimum(err,.1)**2,weights=weights)+.04*amount**2
        if scale>0 and (best is None or loss<best[0]):
            best=loss,cam
    if best is None or best[0]>.005:
        raise ValueError('unreliable_camera')
    return best[1]


def overlaps(uv,views,span):
    """Compare a joint with another projected segment, including the torso axis."""
    hidden=set()
    uncertain=set()
    orders=[]
    for idx in START+1:
        for a,b in [(int(s),int(s+1)) for s in START]+[(12,13)]:
            if a<12 and idx//3==a//3:
                continue
            if a==12:
                u,v=uv[[0,6]].mean(0),uv[[3,9]].mean(0)
                left,right=views[:,[0,6]].mean(1),views[:,[3,9]].mean(1)
                width=.36*norm(uv[0]-uv[6])
            else:
                u,v=uv[a],uv[b]
                left,right=views[:,a],views[:,b]
                width=.036*span
            t=float(np.clip((uv[idx]-u)@(v-u)/max((v-u)@(v-u),1),0,1))
            if norm(uv[idx]-(u+(v-u)*t))>width:
                continue
            gap=views[:,idx,1]-(left[:,1]*(1-t)+right[:,1]*t)
            margin=.08*norm(views[:,0]-views[:,3])
            order=1 if np.mean(gap>margin)>=.75 else -1 if np.mean(gap<-margin)>=.75 else 0
            if order==1:
                hidden.add(int(idx))
            elif not order:
                uncertain.add(int(idx))
            orders.append((int(idx),a,b,t,order))
    return hidden,uncertain,orders


def crossings(uv,views):
    """Interior segment intersections missed by joint-to-segment tests."""
    result=[]
    for i,a in enumerate(START):
        for b in START[i+1:]:
            if a//3==b//3:
                continue
            matrix=np.stack([uv[a+1]-uv[a],uv[b]-uv[b+1]],axis=1)
            if abs(np.linalg.det(matrix))<1e-5:
                continue
            t,u=np.linalg.solve(matrix,uv[b]-uv[a])
            if not (.05<t<.95 and .05<u<.95):
                continue
            z=views[:,:,1]
            gap=z[:,a]*(1-t)+z[:,a+1]*t-z[:,b]*(1-u)-z[:,b+1]*u
            margin=.08*norm(views[:,0]-views[:,3])
            sign=1 if np.mean(gap>margin)>=.75 else -1 if np.mean(gap<-margin)>=.75 else 0
            result.append((int(a),int(b),float(t),float(u),sign))
    return result


def samples(chain):
    parts=[]
    for k in range(2):
        a=chain[...,k,:]
        b=chain[...,k+1,:]
        parts.append(a[...,None,:]+(b-a)[...,None,:]*np.linspace(.15,1,7)[:,None])
    return np.concatenate(parts,axis=-2)


def outside(chain,cam,dist,span):
    xy=project(samples(chain),cam)
    h,w=dist.shape
    x,y=np.moveaxis(np.rint(xy).astype(int),-1,0)
    margin=dist[y.clip(0,h-1),x.clip(0,w-1)]
    edge=np.minimum(np.minimum(x,w-1-x),np.minimum(y,h-1-y))
    return np.square(np.clip(.012-np.minimum(edge,margin)/span,0,.08)).mean(axis=-1)


def alternatives(v,step):
    yaw=np.arctan2(v[2],v[0])
    # Preserve the depth solver's signed elevations exactly. A silhouette
    # alone cannot tell which side of the camera plane a limb points to.
    a=yaw+np.radians(np.arange(-4,5)*step)
    radius=norm(v[[0,2]])
    return np.stack([np.cos(a)*radius,np.full_like(a,v[1]),np.sin(a)*radius],axis=-1)


def fit(points,peers,pixels,confidence,rgb):
    p=np.asarray(points,float)
    views=np.asarray(peers,float)
    uv=np.asarray(pixels,float)
    weights=np.clip(np.asarray(confidence,float),0,1)
    weights[weights<.45]=0
    if np.count_nonzero(weights)<8 or not weights[[0,3,6,9]].all():
        return p,dict(reason='insufficient_anchors')
    span=norm(np.ptp(uv[weights>0],axis=0))
    if span<64:
        return p,dict(reason='small_subject')
    dist,method=segment(rgb,uv)
    hidden,uncertain,orders=overlaps(uv,views,span)
    crossed=crossings(uv,views)
    for a,b,t,u,order in crossed:
        if not order:
            uncertain.update([a+1,b+1])
    weights[list(uncertain)]*=.5
    weights[list(hidden)]*=.2
    audit=dict(mask=method,hidden=sorted(hidden),uncertain=sorted(uncertain),orders=orders,crossings=crossed,applied=[])
    principal=np.array(rgb.shape[1::-1])*.5
    if dist is None:
        return p,dict(audit,reason='unverified_mask')
    cam=camera(p,uv,weights,principal)
    original=cam
    q=p.copy()
    prior=directions(p)
    for step in (1.5,.5):
        for n,part in enumerate(PARTS):
            i=3*n
            if min(weights[i:i+3])<=0:
                continue
            chain=q[i:i+3]
            seg=np.diff(chain,axis=0)
            if norm(seg).min()<1e-6:
                continue
            a,b=[alternatives(v,step) for v in unit(seg)]
            dirs=np.stack([np.repeat(a,len(b),axis=0),np.tile(b,(len(a),1))],axis=1)
            dirs=np.concatenate([unit(seg)[None],dirs])
            orig=prior[2*n:2*n+2]
            change=angle(dirs,orig)
            valid=(change.max(axis=1)<=9)&(angle(dirs[:,0],dirs[:,1])<=(155 if n%2 else 160))
            valid &= (dirs[:,:,1]*orig[:,1]>=0).all(axis=1)
            trial=np.zeros((len(dirs),3,3))+chain[0]
            trial[:,1:]+=np.cumsum(dirs*norm(seg)[None,:,None],axis=1)
            # Depth is locked. Keep hidden or ambiguous crossings anchored
            # to the source pose even if moving them would improve mask fit.
            for idx in hidden | uncertain:
                if i<idx<i+3:
                    valid &= norm(trial[:,idx-i]-p[idx])<=.05*norm(seg).mean()
            offset=project(trial,cam)-uv[i:i+3]
            err=norm(offset)/span
            loss=(np.minimum(err,.07)**2*weights[i:i+3]).sum(1)
            cost=loss+.000012*np.sum(change**2,axis=1)
            leak=outside(trial,cam,dist,span)
            if leak[0]<1e-6:
                continue
            valid &= leak<=leak[0]*.8
            cost+=6*leak
            valid &= loss<=loss[0]+1e-6
            valid[0]=True
            best=int(np.argmin(np.where(valid,cost,np.inf)))
            if cost[best]+.00004<cost[0]:
                q[i:i+3]=trial[best]
        cam=camera(q,uv,weights,principal)
    def measure(x,c):
        return float(np.average(norm(project(x,c)-uv),weights=weights))
    def leakage(x,c):
        return float(outside(x.reshape(4,3,3),c,dist,span).mean()) if dist is not None else 0.
    before,after=measure(p,original),measure(q,cam)
    old,new=leakage(p,original),leakage(q,cam)
    audit.update(error_px=[before,after],leakage=[old,new])
    if np.array_equal(q,p):
        audit['reason']='keep'
        return p,audit
    # Fixed depths alone do not preserve order if the intersection moves.
    def ordered(x,c):
        pairs=crossings(project(x,c),x[None])
        return {(a,b):sign for a,b,_,_,sign in pairs}
    old_order=ordered(p,original)
    new_order=ordered(q,cam)
    for a,b,_,_,sign in crossed:
        if sign and old_order.get((a,b))==sign and new_order.get((a,b))!=sign:
            audit['reason']='crossing_order'
            return p,audit
    if after>.95*before or new>.5*old or old<1e-6:
        audit['reason']='rollback'
        return p,audit
    audit['applied']=[name for n,name in enumerate(PARTS) if not np.array_equal(p[3*n:3*n+3],q[3*n:3*n+3])]
    audit.update(reason='accepted' if audit['applied'] else 'keep',
                 camera=dict(principal=principal.tolist(),center=cam[0].tolist(),scale=cam[1],offset=cam[2].tolist(),inverse_distance=float(cam[3])))
    return q,audit
