"""Fixed image regions and consensus depth tests, independent of Blender."""
import numpy as np

try:
    from . import depth_search as ds, image_fit, render_math
except ImportError:
    import depth_search as ds, image_fit, render_math


def regions(shape, uv, weights, hands):
    """Measure the silhouette in local windows. These are not semantic masks."""
    h,w = shape
    y,x = np.ogrid[:h,:w]
    radius = max(5.,.065*np.linalg.norm(np.ptp(uv,axis=0)))
    out = {}
    for i,key in enumerate(ds.PARTS):
        start = i*3
        region = np.zeros(shape,bool)
        for j in (start,start+1):
            if min(weights[j:j+2])<.45:
                continue
            a = uv[j]
            d = uv[j+1]-a
            t = np.clip(((x-a[0])*d[0]+(y-a[1])*d[1])/max(1.,d@d),0,1)
            region |= (x-a[0]-t*d[0])**2+(y-a[1]-t*d[1])**2 <= radius**2
        if region.any():
            out[key] = np.flatnonzero(region)
    for side,points in hands.items():
        center = (points.max(0)+points.min(0))/2
        r = np.clip(.75*np.linalg.norm(np.ptp(points,axis=0)),5.,1.5*radius)
        window = (x-center[0])**2+(y-center[1])**2<=r*r
        if window.any():
            out['HAND_'+side] = np.flatnonzero(window)
    return out


def local_iou(mask, ref, windows):
    return {k:render_math.iou(mask.ravel()[ids],ref.ravel()[ids])
            for k,ids in windows.items() if np.count_nonzero(ref.ravel()[ids])>=12}


def depth_rules(data, uv, weights):
    """Reconstruct crop-specific chains with the source's anchors and lengths."""
    pool = data.get('limb_views') or {}
    bones = (data.get('full_skeleton') or {}).get('bones',{})
    try:
        p = np.array([bones[n]['pose_head'] for n in ds.NAMES],float)
    except (KeyError,TypeError,ValueError):
        return []
    if p.shape!=(12,3) or not np.isfinite(p).all():
        return []
    views = []
    lengths = ds.norm(p[ds.START+1]-p[ds.START])
    for key in ('original','tight','wide','context'):
        try:
            dirs = np.asarray(pool.get(key),float)
        except (ValueError,TypeError):
            continue
        if dirs.shape!=(8,3) or not np.isfinite(dirs).all() or np.max(abs(ds.norm(dirs)-1))>.002:
            continue
        view = p.copy()
        for n in range(4):
            j = n*3
            links = slice(n*2,n*2+2)
            view[j+1:j+3] = p[j]+np.cumsum(dirs[links]*lengths[links,None],axis=0)
        views.append(view)
    if len(views)<3:
        return []
    views = np.asarray(views)
    _,_,near = image_fit.overlaps(uv,views,np.linalg.norm(np.ptp(uv,axis=0)))
    rules = []
    for j,a,b,t,sign in near:
        ids = [j,a,b] if a<12 else [j,0,3,6,9]
        if sign and min(weights[ids])>=.45:
            rules.append((j,j,0.,a,b,t,sign))
    for a,b,t,u,sign in image_fit.crossings(uv,views):
        if sign and min(weights[[a,a+1,b,b+1]])>=.45:
            rules.append((a,a+1,t,b,b+1,u,sign))
    return rules


def margins(points,rotation,rules):
    """Positive = expected order. Units are fractions of torso length."""
    z = points@rotation[1]
    z = np.r_[z,z[[0,6]].mean(),z[[3,9]].mean()]
    torso = max(1e-8,np.linalg.norm(points[[0,6]].mean(0)-points[[3,9]].mean(0)))
    return np.array([sign*((1-t)*z[a]+t*z[b]-(1-u)*z[c]-u*z[d])/torso
                     for a,b,t,c,d,u,sign in rules])


def guard(base, candidate):
    if candidate['rms']>base['rms']+1e-8:
        return 'joints'
    if any((y>0 and x<=0) or x<min(.04,y)-.0001 for x,y in zip(candidate['depth'],base['depth'])):
        return 'depth'
    if any(angle>base['palms'][side]+.5 for side,angle in candidate['palms'].items()):
        return 'palm'
    for name,value in candidate['parts'].items():
        if value < base['parts'][name]-(.002 if name.startswith('HAND') else .004):
            return 'region'
    return ''


def score(m,width):
    local = np.mean(list(m['parts'].values())) if m['parts'] else m['iou']
    penalty = sum(max(0.,.06-gap) for gap in m['depth'])
    return float(.65*m['iou']+.35*local-.6*m['rms']/width
                 -.03*penalty-.0003*sum(m['palms'].values()))


def acceptable(base,m,width):
    # Small local losses can survive one intermediate beam step. Never accept
    # them in the final pose, even when another region gained much more.
    return (all(m['parts'][k]>=v for k,v in base['parts'].items())
            and not guard(base,m) and render_math.improves((base['iou'],base['rms']),(m['iou'],m['rms']))
            and score(m,width)>score(base,width)+.00005)
