"""Rest-mesh radii and analytic, batched segment collision tests (no scene edits)."""
import numpy as np

START=np.array([0,1,3,4,6,7,9,10])
LABELS=('左上臂','左前臂','左大腿','左小腿','右上臂','右前臂','右大腿','右小腿','躯干')
# Adjacent segments and the upper-arm/hip sockets touch by design.
PAIRS=[(i,j) for i in range(8) for j in range(i+1,9)
       if i//2!=j//2 and not (j==8 and i%2==0)]
A,B=np.array(PAIRS).T


def dot(x,y):
    return np.sum(x*y,axis=-1)


def distance(a,b,c,d):
    """Segment distance including clamped boundaries and parallel cases."""
    u,v,w=b-a,d-c,a-c
    uu,vv,uv=dot(u,u),dot(v,v),dot(u,v)
    uw,vw=dot(u,w),dot(v,w)
    det=uu*vv-uv*uv
    uu=np.maximum(uu,1e-15)
    vv=np.maximum(vv,1e-15)
    def sq(s,t):
        x=w+np.asarray(s)[...,None]*u-np.asarray(t)[...,None]*v
        return dot(x,x)
    edge=np.minimum.reduce([sq(0,np.clip(vw/vv,0,1)),sq(1,np.clip((vw+uv)/vv,0,1)),
                            sq(np.clip(-uw/uu,0,1),0),sq(np.clip((uv-uw)/uu,0,1),1)])
    denom=np.maximum(det,1e-15)
    s=(uv*vw-vv*uw)/denom
    t=(uu*vw-uv*uw)/denom
    interior=(det>1e-12*uu*vv)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    return np.sqrt(np.where(interior,sq(s,t),edge))


def segments(points):
    p=np.asarray(points,float)
    a=np.concatenate([p[...,START,:],p[...,[0,6],:].mean(-2,keepdims=True)],axis=-2)
    b=np.concatenate([p[...,START+1,:],p[...,[3,9],:].mean(-2,keepdims=True)],axis=-2)
    return a,b


def penetration(p,radii):
    a,b=segments(p)
    radii=np.asarray(radii)
    return np.maximum(0,radii[A]+radii[B]-distance(a[...,A,:],b[...,A,:],a[...,B,:],b[...,B,:]))


def scan(rest,vertices):
    """Estimate nine radii from the middle portions of skinned mesh segments."""
    a,b=segments(rest)
    length=np.linalg.norm(b-a,axis=1)
    if length.min()<1e-6:
        raise ValueError('静置骨长无效')
    scale=length[-1]
    points=(np.asarray(vertices,float)-a[-1])/scale
    b=(b-a[-1])/scale
    a=(a-a[-1])/scale
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('缺少有效蒙皮顶点')
    # Nearest axis rejects neighboring body parts. Quantiles exclude loose garments.
    samples=[[] for _ in a]
    for chunk in np.array_split(points,max(1,(len(points)+8191)//8192)):
        d=chunk[:,None,:]-a
        f=dot(d,b-a)/dot(b-a,b-a)
        dist=np.linalg.norm(d-np.clip(f,0,1)[...,None]*(b-a),axis=-1)
        near=dist.argmin(1)
        for i in range(len(a)):
            valid=(near==i)&(f[:,i]>.2)&(f[:,i]<.8)
            samples[i].extend(dist[valid,i].tolist())
    if any(len(v)<12 for v in samples):
        raise ValueError('局部蒙皮采样不足')
    r=np.array([np.quantile(s,.55) for s in samples])
    caps=np.array([.14,.12,.21,.16]*2+[.34])
    r=np.clip(r,.025,caps)
    normalized=np.asarray(rest)/scale
    return dict(radii=r.tolist(),rest_overlap=penetration(normalized,r).tolist(),
                samples=[len(v) for v in samples],vertices=len(points),
                lengths=(length[:-1]/scale).tolist(),rest=normalized.tolist())


def scan_target(context,rig,mapping):
    from . import mesh_contact,projection_fit,retarget
    joints=retarget._rest_joints(rig,mapping)
    rest=np.array([tuple(rig.matrix_world@joints[k]) for k in projection_fit.NAMES])
    blocks=[]
    for obj in context.view_layer.objects:
        if (obj.type!='MESH' or not obj.visible_get() or obj.find_armature()!=rig
                or mesh_contact.EXCLUDE.search(obj.name.lower())):
            continue
        mesh=obj.data
        groups={g.index for g in obj.vertex_groups if g.name in rig.data.bones and rig.data.bones[g.name].use_deform}
        if not groups:
            continue
        ids=[v.index for v in mesh.vertices if any(g.group in groups and g.weight>.15 for g in v.groups)]
        if not ids:
            continue
        xyz=np.empty(len(mesh.vertices)*3,dtype=np.float32)
        mesh.vertices.foreach_get('co',xyz)
        mat=np.asarray(obj.matrix_world)
        blocks.append(xyz.reshape(-1,3)[ids]@mat[:3,:3].T+mat[:3,3])
    if not blocks:
        raise ValueError('未找到可见蒙皮网格')
    return scan(rest,np.concatenate(blocks))


def collisions(p,profile):
    scale=np.linalg.norm((p[...,0,:]+p[...,6,:]-p[...,3,:]-p[...,9,:])*.5,axis=-1)
    if np.min(scale)<1e-7:
        raise ValueError('躯干比例无效')
    overlap=penetration(p/scale[...,None,None],profile['radii'])
    return np.maximum(0,overlap-profile['rest_overlap']-.005)
