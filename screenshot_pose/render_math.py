"""CPU triangle silhouette at pixel centers. No GPU context or scene render settings."""
import numpy as np


def raster(xy, triangles, shape):
    h,w = shape
    delta = np.zeros(h*(w+1),np.int64)
    for i in range(0,len(triangles),32768):
        tri = xy[triangles[i:i+32768]]
        # Split each triangle at the middle vertex. Horizontal edges are half-open.
        tri = np.take_along_axis(tri,tri[:,:,1].argsort(axis=1)[:,:,None],axis=1)
        top,mid,bot = tri.transpose(1,0,2)
        for a,b in ((top,mid),(mid,bot)):
            start = np.ceil(a[:,1]-.5).clip(0,h).astype(int)
            end = np.ceil(b[:,1]-.5).clip(0,h).astype(int)
            n = end-start
            if not n.any():
                continue
            idx = np.repeat(np.arange(len(n)),n)
            rows = np.arange(len(idx))+(end-n.cumsum())[idx]
            def at(p,q):
                u = p[idx]
                d = q[idx]-u
                return np.ceil(u[:,0]+(rows+.5-u[:,1])*d[:,0]/d[:,1]-.5).clip(0,w).astype(int)
            x,z = at(a,b),at(top,bot)
            np.add.at(delta,rows*(w+1)+np.minimum(x,z),1)
            np.add.at(delta,rows*(w+1)+np.maximum(x,z),-1)
    return delta.reshape(h,w+1)[:,:w].cumsum(axis=1)>0


def iou(mask,reference):
    return float(np.count_nonzero(mask & reference)/max(1,np.count_nonzero(mask | reference)))


def improves(old,new):
    # One fixed camera for the entire search. Both criteria must agree.
    return bool(new[0] > old[0]+.00015 and new[1] <= old[1]+1e-8)
