"""Infer a hidden forearm only when its apparent continuation lacks image support."""
import copy
import numpy as np
try:
    from . import depth_search as ds
except ImportError:
    import depth_search as ds

SIDES={'L':0,'R':6}


def read_rgb(image):
    import bpy
    path=bpy.path.abspath(image['path'])
    obj=bpy.data.images.load(path,check_existing=False)
    try:
        w,h=obj.size
        if (w,h)!=(image['width'],image['height']) or not 0<w*h<=16000000:
            raise ValueError('原图尺寸不匹配或过大')
        rgba=np.empty((h,w,4),np.float32)
        obj.pixels.foreach_get(rgba.ravel())
        return rgba[::-1,:,:3]
    finally:
        bpy.data.images.remove(obj)


def support(rgb,uv,i,alternative):
    """Check both edges of a forearm strip against a uniform background."""
    h,w=rgb.shape[:2]
    border=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
    bg=np.median(border,axis=0)
    if np.quantile(ds.norm(border-bg),.95)>.025:
        return dict(reason='complex_background')
    torso=uv[[0,6]].mean(0)-uv[[3,9]].mean(0)
    span=ds.norm(torso)
    a,b=uv[i+1:i+3]
    if span<64 or not .3*span<ds.norm(b-a)<.9*span:
        return dict(reason='poor_scale')
    v=ds.unit(b-a)
    normal=np.array([-v[1],v[0]])
    strip=np.linspace(a,b,32)[6:,None]+np.array([-.055,0.,.055])[None,:,None]*span*normal
    xy=np.vstack((strip.reshape(-1,2),uv[[0,3,6,9]].mean(0)))
    x,y=np.rint(xy).astype(int).T
    if min(x)<0 or max(x)>=w or min(y)<0 or max(y)>=h:
        return dict(reason='cropped')
    fg=ds.norm(rgb[y,x]-bg)>.036
    if not fg[-1]:
        return dict(reason='missing_torso')
    left,center,right=fg[:-1].reshape(-1,3).mean(0)
    # The proposed arm should disappear into the foreground, not empty space.
    path=np.linspace(a,alternative,20)[3:]
    x,y=np.rint(path).astype(int).T
    if min(x)<0 or max(x)>=w or min(y)<0 or max(y)>=h:
        return dict(reason='alternative_cropped')
    if np.mean(ds.norm(rgb[y,x]-bg)>.036)<.94:
        return dict(reason='alternative_outside')
    weak=min(left,right)<.2 and max(left,right)>.75 and center<.90
    return dict(reason='unsupported' if weak else 'visible_strip',
                coverage=[float(left),float(center),float(right)])


def proposal(p,i,mode):
    """Body-relative direction prior. Retain lengths and the visible elbow."""
    top=p[[0,6]].mean(0)
    down=ds.unit(p[[3,9]].mean(0)-top)
    back=ds.unit(np.cross(p[0]-p[6],down))
    if ds.norm(back)<.99:
        raise ValueError('躯干方向无效')
    a,b,c=p[i:i+3]
    upper=ds.unit(b-a)
    lower=ds.unit(c-b)
    if mode=='BACK':
        if upper@down<.45 or upper@back<-.1:
            return None
        # Fold inward along the back with a small upward inclination.
        inward=ds.unit(top-a)
        aim=ds.unit(back+.5*inward-.3*down)
    elif mode=='NECK':
        if upper@down>-.45:
            return None
        # A high elbow with the wrist hidden behind the shoulder.
        upper=ds.unit(upper-.65*(upper@back)*back)
        b=a+upper*ds.norm(b-a)
        aim=ds.unit(a-b+back*ds.norm(c-p[i+1])*.65+.18*(top-a))
    else:
        return None
    if ds.angle(upper,aim)>157 or ds.angle(lower,aim)>120:
        return None
    return np.array([a,b,b+aim*ds.norm(c-p[i+1])])


def refine(data,modes,loader=read_rgb):
    report=dict(applied={},review=[],checks={})
    if (data.get('source')!='sam3d_mhr' or not data.get('precision_body')
            or data.get('edited_indices') or data.get('pose_count',1)!=1):
        return data,report
    p=np.array([data['full_skeleton']['bones'][k]['pose_head'] for k in ds.NAMES],float)
    if p.shape!=(12,3) or not np.isfinite(p).all():
        raise ValueError('骨架坐标无效')
    q=p.copy()
    image=data['image']
    uv=np.array([[data['landmarks'][k]['x']*image['width'],data['landmarks'][k]['y']*image['height']] for k in ds.IDS])
    rgb=None
    for side,i in SIDES.items():
        mode=modes.get(side,'OFF')
        if mode=='OFF' or side in data.get('screenshot_recovered_wrists',()):
            continue
        if mode=='AUTO':
            hand=data.get('automatic_hands',{}).get('hands',{}).get(side,{})
            if (side not in data.get('screenshot_wrist_disagreements',())
                    or hand.get('adopted') is not False or len(hand.get('candidates',{}))<2):
                continue
            report['review'].append(side)
            lm=[data['landmarks'][k] for k in ds.IDS[i:i+3]]
            if any(x.get('outside_frame') or min(x['presence'],x['visibility'])<.65 for x in lm):
                continue
            views=np.array(list(data.get('limb_views',{}).values()),float)
            if len(views)<3 or views.shape[1:]!=(8,3) or not np.isfinite(views).all():
                continue
            u,v=views[:,i//3*2:i//3*2+2].transpose(1,0,2)
            # Near-straight downward arm, elbow receding from the camera.
            if np.mean((u[:,2]<-.55)&(u[:,1]>.2)&(ds.angle(u,v)<25))<.75:
                continue
            if data['precision_body'].get('image_fit',{}).get('mask')!='border':
                continue
            candidate=proposal(p,i,'BACK')
            if candidate is None:
                continue
            # Only infer occlusion if the torso faces the camera and the
            # new endpoint is farther away and projects into the torso.
            top=p[[0,6]].mean(0)
            down=p[[3,9]].mean(0)-top
            if ds.unit(np.cross(p[0]-p[6],down))[1]<.75:
                continue
            span=ds.norm(uv[[0,6]].mean(0)-uv[[3,9]].mean(0))
            delta=candidate[2]-candidate[1]
            endpoint=uv[i+1]+delta[[0,2]]*[1,-1]*span/max(ds.norm(down),1e-6)
            if delta[1]<=0 or ds.norm(endpoint-uv[[0,3,6,9]].mean(0))>.45*span:
                continue
            if rgb is None:
                try:
                    rgb=loader(image)
                except (OSError,RuntimeError,ValueError):
                    report['checks'][side]=dict(reason='image_unavailable')
                    continue
            check=support(rgb,uv,i,endpoint)
            report['checks'][side]=check
            if check['reason']!='unsupported':
                continue
            mode='BACK'
        chain=proposal(p,i,mode)
        if chain is None:
            report['checks'][side]=dict(reason='incompatible_elbow')
            continue
        q[i:i+3]=chain
        report['applied'][side]=mode
    if not report['applied']:
        return data,report
    out=copy.deepcopy(data)
    out['hidden_arms']=list(report['applied'])
    ds.move_skeleton(out['full_skeleton'],p,q,follow_wrists=True)
    for side in out['hidden_arms']:
        i=SIDES[side]
        out.get('orientation',{}).get('hands',{}).pop(side,None)
        for k in (i+1,i+2):
            delta=(q[k]-p[k])[[0,2,1]]*[1,-1,1]
            for offset in ((0,) if k==i+1 else (0,2,4,6)):
                point=out['world_landmarks'][ds.IDS[k]+offset]
                for axis,value in zip('xyz',delta):
                    point[axis]+=float(value)
    return out,report
