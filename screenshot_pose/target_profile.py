"""Target-specific objectives for full-source screenshot retargeting."""
import numpy as np

LINKS = ((0,1),(1,2),(3,4),(4,5),(6,7),(7,8),(9,10),(10,11))
A,B = np.array(LINKS).T


def lengths(p):
    torso = np.linalg.norm((p[0]+p[6]-p[3]-p[9])*.5)
    return np.linalg.norm(p[B]-p[A],axis=1)/max(torso,1e-8)


def settings(kind, target, source, observed, weights):
    """Limb lengths are relative to torso, so rig scene units cancel."""
    if kind not in ('ANIME','REALISTIC'):
        return None
    ratio = lengths(target)/np.maximum(lengths(source),1e-8)
    if not np.isfinite(ratio).all() or min(ratio)<.2 or max(ratio)>5:
        return None
    mismatch = np.clip(abs(np.log(ratio)),0,.6)
    # Prefer image directions when absolute endpoints require stretching a stylized limb.
    visible = np.minimum(weights[A],weights[B])
    projected = observed[B]-observed[A]
    span = np.linalg.norm(projected,axis=1)
    reliability = np.sqrt(visible)*np.clip((span-.015)/.055,0,1)
    direction_weight = (.35+1.55*mismatch if kind=='ANIME' else .12+.25*mismatch)
    return dict(kind=kind, ratio=ratio, projected=projected,
                factor=reliability*direction_weight,
                hold=.17 if kind=='ANIME' else .23,
                bound=4. if kind=='ANIME' else 3.)


def residual(predicted, config):
    # Perpendicular image error ignores the length mismatch along the observed link.
    links=predicted[B]-predicted[A]
    ref=config['projected']
    norm=np.maximum(np.linalg.norm(ref,axis=1),.015)
    lateral=(links[:,0]*ref[:,1]-links[:,1]*ref[:,0])/norm
    reverse=np.minimum((links*ref).sum(axis=1)/norm,0.)
    return np.r_[lateral*config['factor'],reverse*config['factor']]


def validate_projection(predicted, baseline, observed, weights, config):
    reliable=weights>=.65
    delta=np.linalg.norm(predicted-observed,axis=1)-np.linalg.norm(baseline-observed,axis=1)
    if np.any(delta[reliable]>.012):
        return False
    return np.linalg.norm(residual(predicted,config))<=np.linalg.norm(residual(baseline,config))+.002
