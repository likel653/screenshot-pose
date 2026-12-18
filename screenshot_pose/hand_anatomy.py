"""Optional ManoTorch worker. Input is numeric hand observations, never a model path."""
import json
import sys
import numpy as np
import torch
from manotorch.axislayer import AxisAdaptiveLayer
from manotorch.anatomy_loss import AnatomyConstraintLossEE
from manotorch.utils.geometry import matrix_to_euler_angles,euler_angles_to_matrix
from hand_precision import FINGERS,MANO_BASES
from orientation_math import C_DOWN

ORDER=[1,2,4,3,0]  # MANO finger order to landmark order is its inverse.



def extract(h,side):
    # Undo the crop reflection before using the official right-hand template.
    t=C_DOWN@np.diag([1 if side=='R' else -1,1,1])
    rest=np.zeros((21,3))
    rotations=np.empty((16,3,3))
    rotations[0]=np.array(h['frame'])@np.array(h['source_rest_palm']).T
    for i,(name,base) in enumerate(zip(FINGERS,MANO_BASES)):
        for j in range(3):
            bone=h['bone_frames'][f'{name}:{j+1}']
            rest[1+4*i+j:3+4*i+j]=[bone['rest_head'],bone['rest_tail']]
            rotations[base+j]=bone['pose_rotation']
    if not np.isfinite(rest).all() or not np.allclose(rotations@rotations.transpose(0,2,1),np.eye(3),atol=.002):
        raise ValueError('invalid MANO frames')
    r=torch.Tensor(t.T@rotations@t)
    joints=torch.Tensor(rest@t)[None]
    axes=torch.stack(AxisAdaptiveLayer(side='right')(joints,torch.eye(4).repeat(1,16,1,1)),dim=-1)[0,1:]
    parent=torch.cat((r[:1].expand(5,-1,-1)[:,None],r[1:].reshape(5,3,3,3)[:,:2]),1).reshape(15,3,3)
    angles=matrix_to_euler_angles(axes.mT@parent.mT@r[1:]@axes,'XYZ')
    if not torch.isfinite(angles).all():
        raise ValueError('invalid anatomical axes')
    return torch.Tensor(t),r,axes,angles


def solve(job,steps=70):
    h=job['hand']
    t,r,axes,seed=extract(h,job['side'])
    p=torch.Tensor(h['world'])
    size=torch.Tensor(job['size'])
    xy=torch.Tensor(h['landmarks'])*size
    refs=torch.Tensor(job['refs'])
    conf=torch.Tensor(job['weights'])
    if p.shape!=(21,3) or xy.shape!=(21,2) or refs.shape!=(21,2) or conf.shape!=(21,):
        raise ValueError('invalid observations')
    if not all(torch.isfinite(a).all() for a in (p,xy,refs,conf)):
        raise ValueError('nonfinite observation')
    # Preserve each MCP anchor and evaluate finger offsets, removing detector crop bias.
    idx=torch.tensor([list(range(1+4*i,5+4*i)) for i in ORDER])
    screen=lambda v:torch.stack((v[...,0],-v[...,2]),dim=-1)
    span=torch.linalg.norm(xy.amax(0)-xy.amin(0)).clamp_min(12)
    metric=screen(p-p[0])
    scale=((xy-xy[0])*metric).sum()/metric.square().sum().clamp_min(1e-8)
    if scale<=0 or torch.linalg.norm(screen(p)*scale+xy[0]-xy,dim=-1).mean()>.08*span:
        raise ValueError('camera mismatch')
    weights=conf[idx[:,1:]]*conf[idx[:,:1]]
    goal=refs[idx[:,1:]]-refs[idx[:,:1]]
    base=xy[idx[:,1:]]-xy[idx[:,:1]]
    weights=torch.where((weights>.32)&(torch.linalg.norm(goal-base,dim=-1)<.32*span),weights,0.)
    # Retain the original segment lengths and the mesh-tip residual at zero update.
    vec=torch.diff(p[idx],dim=1)
    orig=r[1:].reshape(5,3,3,3)
    local=(orig.mT@t.T@vec[...,None])
    def forward(x):
        rel=(axes@euler_angles_to_matrix(x,'XYZ')@axes.mT).reshape(-1,5,3,3,3)
        a=r[0]@rel[:,:,0]
        b=a@rel[:,:,1]
        rot=torch.stack((a,b,b@rel[:,:,2]),dim=2)
        vectors=(t@rot@local).squeeze(-1)
        points=p[idx[:,:1]]+vectors.cumsum(2)
        uv=base+screen(points-p[idx[:,1:]])*scale
        return rot,points,uv

    loss=AnatomyConstraintLossEE(reduction='none')
    loss.setup(finger_mcp=['+-:12','+-:26','+:95,-:22'],finger_pip=['+-:5','+-:5','+:112,-:10'],
               finger_dip=['+-:6','+-:5','+:90,-:15'],thumb_cmc=['+-:50','+:55,-:35','+:55,-:30'],
               thumb_mcp=['+-:15','+-:20','+:85,-:15'],thumb_pip=['+-:8','+-:8','+:90,-:20'])
    def evaluate(x):
        rot,points,uv=forward(x)
        angles=torch.cat((torch.zeros_like(x[:,:1]),x),1)
        # Official loss returns MCP, PIP, DIP in index/middle/ring/little order, then thumb.
        raw=loss(angles)
        penalty=torch.cat((raw[:,:12].reshape(-1,3,4).sum(1)[:,[0,1,3,2]],raw[:,12:].sum(1,keepdim=True)),1)
        err=torch.linalg.norm(uv-goal,dim=-1)/span
        reproj=(weights*err).sum(2)/weights.sum(1).clamp_min(1)
        change=(x-seed).reshape(-1,5,9).square().mean(2)
        current=torch.diff(torch.cat((p[idx[:,:1]].expand(len(x),-1,-1,-1),points),2),dim=2)
        unit=torch.nn.functional.normalize(current,dim=-1)
        prior=torch.nn.functional.normalize(vec,dim=-1)
        deviation=(unit-prior).square().sum(-1).mean(-1)
        if peers:
            # Cap distant peer votes so one wildly different grasp cannot pull a finger.
            distance=(unit[:,None]-torch.stack(peers)).square().sum(-1).mean(-1)
            deviation=deviation+distance.clamp_max(.35).mean(1)
        cost=.10*penalty+reproj+.45*change+.35*deviation
        return cost,penalty,reproj,rot,points

    starts=[seed]
    peers=[]
    for alt in job.get('peers',[])[:2]:
        try:
            other=extract(alt,job['side'])[3]
            peer=torch.Tensor(alt['world'])@torch.Tensor(alt['frame'])@torch.Tensor(h['frame']).T
            d=torch.nn.functional.normalize(torch.diff(peer[idx],dim=1),dim=-1)
            if torch.isfinite(d).all():
                peers.append(d)
                starts.append(seed+(other-seed).clamp(-.35,.35))
        except (KeyError,ValueError,TypeError,RuntimeError):
            continue
    # Give low-confidence fingers both more open and more curled initial poses.
    weak=weights.mean(1)<.55
    if weak.any():
        for offset in (-.22,.22):
            start=seed.clone().reshape(5,3,3)
            start[weak,:,2]+=offset
            starts.append(start.reshape(15,3))
    x=torch.stack(starts).requires_grad_(True)
    initial=evaluate(seed[None])
    best=seed.reshape(5,3,3).clone()
    minimum=initial[0][0].clone()
    winner=torch.full((5,),-1)
    # Independent finger objectives permit a different hypothesis per digit.
    m=torch.zeros_like(x)
    v=torch.zeros_like(x)
    for step in range(1,steps+1):
        cost,penalty,px,rot,points=evaluate(x)
        grad,=torch.autograd.grad(cost.sum(),x)
        with torch.no_grad():
            cosine=((rot*orig).sum((-2,-1))-1)/2
            safe=(cosine.amin(2)>np.cos(np.radians(28)))&(penalty<=initial[1]+1e-5)&(px<=initial[2]+.0001)
            safe&=(penalty<initial[1]-.015)|(px<initial[2]-.002)
            score,which=cost.masked_fill(~safe,float('inf')).min(0)
            take=score<minimum-.00001
            best[take]=x.reshape(-1,5,3,3)[which,torch.arange(5)][take]
            winner[take]=which[take]
            minimum[take]=score[take]
            m.mul_(.9).add_(grad,alpha=.1)
            v.mul_(.999).addcmul_(grad,grad,value=.001)
            lr=.025*(1-.92*step/steps)
            x.addcdiv_(m/(1-.9**step),(v/(1-.999**step)).sqrt()+1e-8,value=-lr)
            x.copy_(seed+(x-seed).clamp(-.40,.40))
    final=evaluate(best.reshape(1,15,3))
    changes={}
    for k,i in enumerate(ORDER):
        if winner[k]<0:
            continue
        changes[FINGERS[i]]=dict(points=final[4][0,k].tolist(),rotations=(t@final[3][0,k]@t.T).tolist(),
                                 hypothesis=int(winner[k]))
    return dict(changes=changes,starts=len(starts),models=len(starts)-(2 if weak.any() else 0),
                loss=[float(z[1].sum()) for z in (initial,final)],
                pixel_error=[float(z[2].sum()*span/(weights.sum(1)>0).sum().clamp_min(1)) for z in (initial,final)],
                observed=int((weights>0).sum()),steps=steps)


if __name__=='__main__':
    torch.set_num_threads(1)
    results={}
    for key,job in json.load(sys.stdin).items():
        try:
            results[key]=solve(job)
            json.dumps(results[key],allow_nan=False)
        except Exception as exc:
            results[key]=dict(error=str(exc)[:160])
    print(json.dumps(results,allow_nan=False))
