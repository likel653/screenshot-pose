"""Replay frozen ULTRA candidates. Ground truth is used only after selection."""
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tools'), str(ROOT/'screenshot_pose')]
import acceptance_metrics as metrics
import hand3d
import precision
import worker_sam


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def evaluate(case, labels):
    old = read(case/'final.json')['precision_report']
    base = read(case/'ultra.body.json')
    ref = read(case/'ultra.body.sam.reference.json')
    with (case/'ultra.body.sam.input').open('rb') as f:
        w,h,_,*box = struct.unpack('<8xIII4f',f.read(36))
    names = read(ROOT/'screenshot_pose/sam_geometry.json')['names']
    raw = {'original':worker_sam.read_result(case/'ultra.body.sam.bin')}
    for key in ('tight','wide','context','mirror'):
        raw[key] = worker_sam.read_result(case/'ultra.body.precision'/(key+'.bin'))
    rows = {k:precision.evidence(v,names,w,k=='mirror') for k,v in raw.items()}
    body = precision.choose_body(rows,ref,(w,h),box)
    docs = {k:read(case/(k+'.json')) for k in ('HAMER','HAMER_TEXTURE','WILOR')}
    hands = {}
    for side in 'LR':
        candidates = {k:d['orientation']['hands'][side] for k,d in docs.items()
                      if d['hand3d_refinement']['hands'][side]['adopted']}
        best,scores = precision.rank_hands(candidates,hand3d.hand_box(base,side))
        prior = old['hands'][side]
        hands[side] = dict(before=prior['backend'] if prior['backend'] in docs else None,
                           after=best,scores=scores,candidates=candidates)
    gt = read(labels/case.name/'ground_truth.json')
    rot = np.array(gt['world_to_camera_axes'])
    target = np.array(gt['body_world'])@rot.T
    ids = [names.index(side+role) for side in ('l_','r_')
           for role in ('uparm','lowarm','wrist','upleg','lowleg','foot')]
    def depth(p):
        return metrics.unit(np.array([p[b]-p[a] for a,b in metrics.LINKS]))[:,1]
    errors = {}
    for k,v in raw.items():
        if k=='mirror':
            continue
        xyz = v['joints'][0,ids][:,[0,2,1]]*[1,1,-1]
        result = metrics.body(xyz,target)
        result['depth_reversals'] = int(np.sum((depth(xyz)*depth(target)<0)&(abs(depth(target))>.2)))
        errors[k] = result
    for side,item in hands.items():
        target = np.array(gt['hands_world'][side])@rot.T
        item['errors'] = {k:metrics.hand(v['world'],target,v['frame'])
                          for k,v in item.pop('candidates').items()}
    return dict(case=case.name,before=old['body']['selected'],after=body['selected'],
                body=body,errors=errors,hands=hands)


if __name__=='__main__':
    root = ROOT/'test_output'
    cases = sorted((root/'v044').glob('control_*'))
    if not cases:
        raise SystemExit('Missing cached ULTRA cases')
    rows = [evaluate(c,root/'acceptance_v1/cases') for c in cases]
    out = root/'v045'
    out.mkdir(exist_ok=True)
    (out/'replay.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')

    all_hands = [h for row in rows for h in row['hands'].values()]
    common = [h for h in all_hands if h['before'] and h['after']]
    if not common:
        raise SystemExit('No paired hands')
    summary = {}
    for version in ('before','after'):
        b = [r['errors'][r[version]] for r in rows]
        hand = [h['errors'][h[version]] for h in common]
        summary[version] = dict(body_deg=float(np.mean([v['mean_direction_deg'] for v in b])),
            body_reversals=sum(v['depth_reversals'] for v in b),
            adopted=sum(bool(h[version]) for h in all_hands),paired=len(common),
            finger_deg=float(np.mean([v['finger_direction_deg'] for v in hand])),
            palm_deg=float(np.mean([v['palm_frame_deg'] for v in hand])),
            palm_flips=sum(h['errors'][h[version]]['palm_frame_deg']>90 for h in all_hands if h[version]))

    # Separate RTMW3D stress test. Replay only the safety gate on frozen fold choices.
    from pose_lab import ranking
    lab = root/'pose_lab'
    pilot = []
    for item in read(lab/'metrics.json')['rows']:
        name = item['id']
        doc = read(lab/'predictions'/(name+'.json'))
        d = {k:ranking.links(np.array(v['xyz'])) for k,v in doc['candidates'].items()}
        k = item['chosen']['four_mask']
        blocked,_ = precision.link_guard(d,k,'base',1)
        gt = read(lab/'pilot'/name/'labels.json')
        truth = ranking.links(np.array(gt['body_world'])@np.array(gt['world_to_camera_axes']).T)
        trial = dict(case=name,blocked=blocked)
        for version,key in [('before',k),('after','base' if blocked else k)]:
            error = item['errors'][key]
            z = truth[:,1]
            trial[version] = dict(key=key,depth_mae=float(abs(z-d[key][:,1]).mean()),error=error,regression=error-item['errors']['base']>5,
                                  reversals=int(np.sum((z*d[key][:,1]<0)&(abs(z)>.2))))
        pilot.append(trial)
    for version,record in summary.items():
        record.update(pilot_depth_mae=float(np.mean([t[version]['depth_mae'] for t in pilot])),
                      pilot_deg=float(np.mean([t[version]['error'] for t in pilot])),
                      pilot_regressions=sum(t[version]['regression'] for t in pilot),
                      pilot_reversals=sum(t[version]['reversals'] for t in pilot))
    print(json.dumps(summary,indent=2))
    (out/'summary.json').write_text(json.dumps(dict(summary=summary,pilot=pilot),indent=2),encoding='utf8')
    assert len(rows)==6 and len(pilot)==48 and len(common)==10
    assert all(r['before'] in r['errors'] for r in rows)
    assert any(summary['after'][k]<summary['before'][k] for k in ('body_deg','palm_deg','finger_deg'))
    for key,value in summary['before'].items():
        if key=='adopted':
            assert summary['after'][key]>=value,key
        elif key!='paired':
            assert summary['after'][key]<=value+1e-6,key
