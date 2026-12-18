"""Candidate generation and deployable feature extraction. No label access."""
import cv2
import numpy as np

CHAINS=((0,1,2),(3,4,5),(6,7,8),(9,10,11))
A,B=np.array([(u,v) for a,b,c in CHAINS for u,v in [(a,b),(b,c)]]).T
NAMES=('ref_mean','ref_max','direction_2d','direction_3d','asymmetry','base_delta',
       'outside','narrow','limb_iou_loss')


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)


def links(p):
    return unit(p[B]-p[A])


def subject_mask(image):
    # Only for renders on a flat background. Alpha is reserved for evaluation.
    background=np.median(image[0],axis=0)
    mask=(np.linalg.norm(image.astype(float)-background,axis=2)>9).astype('uint8')
    return cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))


def spin(p,chain,degrees):
    """Rotate the elbow/knee about the root-to-end line, preserving both lengths."""
    a,b,c=chain
    axis=unit(p[c]-p[a])
    q=p.copy()
    if np.linalg.norm(axis)<.99:return q
    vec=p[b]-p[a]
    t=np.radians(degrees)
    q[b]=p[a]+vec*np.cos(t)+np.cross(axis,vec)*np.sin(t)+axis*(axis@vec)*(1-np.cos(t))
    return q


def hypotheses(doc):
    rows={k:(np.array(v['xyz'],float),np.array(v['uv'],float)) for k,v in doc['candidates'].items()}
    p,uv=rows['base']
    xy=p[:,[0,2]]*[1,-1]
    scale=np.linalg.norm(uv-uv.mean(0))/max(np.linalg.norm(xy-xy.mean(0)),1e-7)
    for chain,name in zip(CHAINS,['arm_L','leg_L','arm_R','leg_R']):
        for degrees in (-25,25):
            trial=spin(p,chain,degrees)
            projected=uv+(trial-p)[:,[0,2]]*[scale,-scale]
            rows[f'{name}_{degrees}']=(trial,projected)
    return rows


def features(doc,mask):
    rows=hypotheses(doc)
    ref=np.array(doc['reference'])
    span=max(np.linalg.norm(np.ptp(ref,axis=0)),1.)
    h,w=mask.shape
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
    directions=np.stack([links(rows[k][0]) for k in doc['candidates']])
    ts=np.linspace(.05,.95,16).reshape(1,-1,1)
    result=[]
    for p,uv in rows.values():
        delta=np.linalg.norm(ref-uv,axis=1)/span
        lengths=np.linalg.norm(p[B]-p[A],axis=1)
        asym=np.abs(lengths[:4]-lengths[4:]).mean()/max(lengths.mean(),1e-7)
        dis=np.linalg.norm(directions-links(p),axis=2)
        xx,yy=np.rint(uv[A,None,:]*(1-ts)+uv[B,None,:]*ts).astype(int).transpose(2,0,1)
        inside=dist[yy.clip(0,h-1),xx.clip(0,w-1)]/span
        inside[(xx<0)|(yy<0)|(xx>=w)|(yy>=h)]=-.1
        # Coarse projected limb capsules, not a reconstruction of the costume.
        proxy=np.zeros_like(mask)
        pts=np.rint(uv).astype(int)
        for a,b in zip(A,B):
            cv2.line(proxy,tuple(pts[a]),tuple(pts[b]),1,max(2,round(span*(.045 if a%6>=3 else .031))))
        iou=(proxy & mask).sum()/max((proxy | mask).sum(),1)
        result.append([delta.mean(),delta.max(),np.linalg.norm(links(uv)-links(ref),axis=1).mean(),
                       dis.mean(),asym,dis[0].mean(),np.maximum(-inside,0).mean(),
                       np.maximum(.014-inside,0).mean(),1-iou])
    X=np.array(result)
    if not np.isfinite(X).all():raise ValueError('Nonfinite features')
    return rows,X


def train(X,y):
    # Pairwise ridge regression on within-image differences. Remove global case difficulty.
    x=X-X.mean(axis=1,keepdims=True)
    scale=np.maximum(x.std(axis=(0,1)),1e-6)
    z=(x/scale).reshape(-1,x.shape[-1])
    t=(y-y.mean(axis=1,keepdims=True)).ravel()
    return np.linalg.solve(z.T@z+len(z)*.2*np.eye(z.shape[1]),z.T@t)/scale


def grouped_predictions(X,y,families):
    families=np.array(families)
    result=np.empty_like(y,dtype=float)
    folds={}
    for group in sorted(set(families)):
        train_idx=families!=group
        if not train_idx.any():raise ValueError('Need multiple families')
        coef=train(X[train_idx],y[train_idx])
        result[~train_idx]=X[~train_idx]@coef
        folds[group]=dict(train=sorted(set(families[train_idx].tolist())),weights=coef.tolist())
    return result,folds
