"""Compare optional MANO refinements against evaluated Blender phalanges."""
import copy
import json
from pathlib import Path
import subprocess
import numpy as np

FINGERS=('thumb','index','middle','ring','pinky')


def jobs(data,s,report):
    if (not getattr(s,'hand_anatomy',False) or not getattr(s,'hand_native_roll',True)
            or s.strength*s.hand_strength<.99999 or getattr(s,'video_batch_updates',False)
            or getattr(s,'fit_video_observations',False) or getattr(s,'finger_scope',None) is not None
            or data.get('edited_indices') or getattr(s,'mirror',False)):
        return {}
    result={}
    for side,info in report['hands'].items():
        if info.get('joints')!=15 or side in data.get('hidden_arms',()):
            continue
        h=data['orientation']['hands'][side]
        if (h.get('manual_fingers') or h.get('native_source')!='MANO'
                or h.get('anatomical_side')!=side or h.get('source')=='manual_hand_landmarks'
                or not h.get('landmarks') or h.get('reference_image')):
            continue
        if getattr(s,'hand_reference_'+side.lower(),''):
            continue
        if getattr(s,'contact_enabled',False) and getattr(s,'hand_contact_'+side.lower(),'FREE')!='FREE':
            continue
        size=[data['image']['width'],data['image']['height']]
        refs=np.zeros((21,2))
        confidence=np.zeros(21)
        wb=data.get('wholebody',[])
        if len(wb)==133 and h.get('localization',{}).get('source')=='wholebody_hand_points':
            start=91 if side=='L' else 112
            pts=wb[start:start+21]
            refs=np.array([[x['x'],x['y']] for x in pts])*size
            confidence=np.clip([x.get('confidence',0.) for x in pts],0.,1.)
            if np.linalg.norm(refs[0]-np.asarray(h['landmarks'][0])*size)>.5*np.linalg.norm(np.ptp(refs,axis=0)):
                confidence[:]=0
        result[side]=dict(hand={k:h[k] for k in ('frame','bone_frames','world','source_rest_palm','landmarks')},
                          side=side,size=size,refs=refs.tolist(),weights=confidence.tolist(),
                          peers=list(h.get('anatomy_peers',{}).values())[:2])
    return result


def run(batch,runtime):
    from . import hand3d
    _,cfg=hand3d.configuration(runtime)
    worker=Path(__file__).with_name('hand_anatomy.py')
    proc=subprocess.run([cfg['python'],'-B','-X','utf8',str(worker)],input=json.dumps(batch,allow_nan=False).encode(),
                        capture_output=True,timeout=90,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if proc.returncode:
        msg=proc.stderr.decode('utf8','replace').splitlines()
        raise ValueError(msg[-1][:140] if msg else 'ManoTorch worker failed')
    return json.loads(proc.stdout)


def error(job,fi,vectors):
    """Transfer actual joint directions to source lengths before image comparison."""
    h=job['hand']
    p=np.asarray(h['world'])
    xy=np.asarray(h['landmarks'])*job['size']
    screen=lambda z:z[..., [0,2]]*[1,-1]
    project=screen(p-p[0])
    scale=((xy-xy[0])*project).sum()/max((project**2).sum(),1e-9)
    i=1+fi*4
    v=np.diff(p[i:i+4],axis=0)
    pred=vectors*np.linalg.norm(v,axis=1)[:,None]
    offsets=xy[i+1:i+4]-xy[i]+screen(np.cumsum(pred-v,0))*scale
    refs=np.array(job['refs'])[i:i+4]
    w=np.array(job['weights'])[i:i+4]
    weights=w[0]*w[1:]
    weights[weights<.32]=0
    return float(np.sum(weights*np.linalg.norm(offsets-(refs[1:]-refs[0]),axis=1))/max(weights.sum(),1e-6))


def agreement(job,fi,old,new):
    # Compare in palm space, independent of avatar size and wrist rotation.
    hand=job['hand']
    i=1+4*fi
    def direction(h):
        v=np.diff(np.asarray(h['world'])[i:i+4],axis=0)@np.asarray(h['frame'])@np.asarray(hand['frame']).T
        return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
    def angle(a,b):
        return float(np.degrees(np.arccos(np.clip((a*b).sum(1),-1,1))).mean())
    drift=angle(old,new)
    base=direction(hand)
    peers=[direction(h) for h in job['peers']]
    reliable=[v for v in peers if angle(v,base)<38]
    if not reliable:
        return drift<6 and angle(new,base)<angle(old,base)+4
    delta=np.mean([angle(new,v)-angle(old,v) for v in reliable])
    if not any(job.get('weights',[1.])):
        # No independent image evidence: don't disturb well-supported digits
        # unless the candidate moves closer to the other models.
        return drift<12 and delta<-.5 and angle(new,base)<angle(old,base)+8
    return drift<16 and delta<.5 and angle(new,base)<angle(old,base)+10


def apply(rig,mapping,s,data,calibration,report):
    batch=jobs(data,s,report)
    if not batch:
        return
    from . import pose_timing
    return pose_timing.call('anatomy',_review,rig,mapping,s,data,calibration,report,batch)


def _review(rig,mapping,s,data,calibration,report,batch):
    from . import finger_pose as fp,pose_tools,retarget,runtime_dir
    results=run(batch,runtime_dir())
    for side,job in batch.items():
        audit=results[side]
        if 'error' in audit:
            report['anatomy_error']=audit['error']
            continue
        changes=audit.pop('changes')
        audit.update(accepted=[],verified_px={},hypotheses={k:v['hypothesis'] for k,v in changes.items()})
        if not audit['observed']:
            audit['pixel_error']=None
        info=report['hands'][side]
        info['anatomy']=audit
        if not changes:
            continue
        trial=copy.deepcopy(data)
        h=trial['orientation']['hands'][side]
        for name,patch in changes.items():
            i=1+FINGERS.index(name)*4
            h['world'][i+1:i+4]=patch['points']
            for j,rot in enumerate(patch['rotations'],1):
                h['bone_frames'][f'{name}:{j}']['pose_rotation']=rot
        hand=rig.pose.bones[mapping['hand.'+side]]
        palm=np.array(hand.matrix.to_3x3().normalized())@np.array(hand.bone.matrix_local.to_3x3().normalized()).T
        transform=palm@np.array(calibration['hands'][side]['frame'])@np.array(h['frame']).T
        chains={name:[fp.control(rig,name,j,side) for j in (1,2,3)] for name in changes}
        def directions(chain):
            v=np.array([list(b.tail-b.head) for b in chain])@transform
            return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
        original={name:directions(chain) for name,chain in chains.items()}
        snapshot=retarget.snapshot_pose(rig)
        accepted=[]
        try:
            proxy=pose_tools.SettingsProxy(s,batch_fingers=True,hand_side=side,finger_scope=set(changes))
            test=fp._apply(rig,mapping,proxy,trial,calibration)
            errors=test['hands'][side]['errors_deg']
            for name,chain in chains.items():
                before=original[name]
                after=directions(chain)
                a,b=[error(job,FINGERS.index(name),v) for v in (before,after)]
                audit['verified_px'][name]=[a,b] if audit['observed'] else None
                if (np.isfinite(after).all() and b<=a+.001 and np.min((before*after).sum(1))>.86
                        and agreement(job,FINGERS.index(name),before,after)
                        and max(errors.get(bone.name,180) for bone in chain)<3
                        and np.max(abs(after-before))>1e-5):
                    accepted.append(name)
        finally:
            retarget.restore_pose(rig,snapshot,restore_animation=False)
        if accepted:
            try:
                proxy=pose_tools.SettingsProxy(s,batch_fingers=True,hand_side=side,finger_scope=set(accepted))
                final=fp._apply(rig,mapping,proxy,trial,calibration)['hands'][side]
                for name in accepted:
                    v=directions(chains[name])
                    if audit['observed'] and error(job,FINGERS.index(name),v)>audit['verified_px'][name][0]+.001:
                        raise ValueError('指骨联动后误差增加')
                info['errors_deg'].update(final['errors_deg'])
                audit['accepted']=accepted
            except Exception:
                retarget.restore_pose(rig,snapshot,restore_animation=False)
                raise
