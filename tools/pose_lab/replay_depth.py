"""Paired evaluation on existing pilot views, with labels read after prediction."""
from pathlib import Path
import json,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'screenshot_pose'),str(ROOT/'tools')]
import depth_search as ds
import acceptance_metrics as m
import worker_sam,precision

root=ROOT/'test_output'
out=root/'v046'
lab=root/'pose_lab'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))

names=read(ROOT/'screenshot_pose/sam_geometry.json')['names']
ids=[names.index(k) for k in ds.NAMES]
def xyz(raw):
    return raw['joints'][0,ids][:,[0,2,1]]*[1,1,-1]

def test(name,source,p,peers,uv,conf,labels):
    q,audit=ds.search(p,peers,uv,conf,native=source.startswith('SAM'))
    gt=read(labels)
    t=np.array(gt['body_world'])@np.array(gt['world_to_camera_axes']).T
    z=ds.directions(t)[:,1]
    def measure(x):
        err=m.body(x,t)
        depth=ds.directions(x)[:,1]
        return dict(deg=err['mean_direction_deg'],reversals=int(np.sum((z*depth<0)&(abs(z)>.2))),
                    depth=float(abs(depth-z).mean()),severe=int(np.sum(np.array(err['per_link_deg'])>60)))
    return dict(case=name,source=source,before=measure(p),after=measure(q),audit=audit)


def run():
    rows=[]
    for row in read(root/'v045/summary.json')['pilot']:
        key=row['case']
        labels=lab/'pilot'/key/'labels.json'
        doc=read(lab/'predictions'/(key+'.json'))
        obs=doc['reference'],doc['confidence'],labels
        views={k:np.array(v['xyz']) for k,v in doc['candidates'].items()}
        for method,k in [('RTMW45',row['after']['key']),('RTMW', 'base')]:
            rows.append(test(key,method,views[k],list(views.values()),*obs))
        raw={k:worker_sam.read_result(out/'sam'/(key+'.'+k+'.bin')) for k in ('original','tight','wide')}
        views=[xyz(r) for r in raw.values()]
        rows.append(test(key,'SAM',views[0],views,*obs))
        for k in ('context','mirror'):
            raw[k]=worker_sam.read_result(out/'sam'/(key+'.'+k+'.bin'))
        import cv2
        h,w=cv2.imread(str(lab/'pilot'/key/'rgba.png')).shape[:2]
        landmarks=[{} for _ in range(33)]
        for i,(x,y),c in zip(ds.IDS,doc['reference'],np.clip(doc['confidence'],0,1)):
            landmarks[i]=dict(x=x/w,y=y/h,presence=c,visibility=c)
        reference=dict(landmarks=landmarks,reference_2d_source='rtmw_384x288')
        inputs={k:precision.evidence(v,names,w,k=='mirror') for k,v in raw.items()}
        report=precision.choose_body(inputs,reference,(w,h),(.05*w,.05*h,.95*w,.95*h))
        views=[ds.sam_view(raw[k],names,k=='mirror') for k,v in report['candidates'].items() if 'rejected' not in v]
        rows.append(test(key,'SAM5',xyz(raw[report['selected']]),views,*obs))
    for row in read(root/'v045/replay.json'):
        key=row['case']
        folder=root/'v044'/key
        ref=read(folder/'ultra.body.sam.reference.json')
        raw={'original':worker_sam.read_result(folder/'ultra.body.sam.bin')}
        for k in ('tight','wide','context','mirror'):
            raw[k]=worker_sam.read_result(folder/'ultra.body.precision'/(k+'.bin'))
        views=[xyz(v) if k!='mirror' else xyz(v)[np.r_[6:12,0:6]]*[-1,1,1] for k,v in raw.items()]
        pixels=[[ref['landmarks'][i][a]*ref['image'][b] for a,b in [('x','width'),('y','height')]] for i in ds.IDS]
        conf=[ref['wholebody'][i]['confidence'] for i in ds.COCO]
        rows.append(test(key,'SAM6',xyz(raw[row['after']]),views,pixels,conf,root/'acceptance_v1/cases'/key/'ground_truth.json'))
    summary={}
    for method in ('RTMW45','RTMW','SAM','SAM5','SAM6'):
        group=[r for r in rows if r['source']==method]
        item=summary[method]=dict(cases=len(group),changed=sum(any(a['applied'] for a in r['audit'].values()) for r in group))
        for version in ('before','after'):
            item[version]={k:round(float((np.mean if k in ('deg','depth') else np.sum)([r[version][k] for r in group])),5) for k in group[0][version]}
        item['max_regression']=round(max(r['after']['deg']-r['before']['deg'] for r in group),3)
        print(method,item)
    (out/'depth.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,allow_nan=False),encoding='utf8')
    for method,item in summary.items():
        if item['cases']!=(6 if method=='SAM6' else 48):
            raise AssertionError('Incomplete replay: '+method)
        for metric in ('deg','reversals','depth','severe'):
            if item['after'][metric]>item['before'][metric]+1e-6:
                raise AssertionError((method,metric,item))
        if item['max_regression']>5:
            raise AssertionError(('large regression',method,item))
    if summary['RTMW45']['after']['reversals']>=summary['RTMW45']['before']['reversals']:
        raise AssertionError('No improvement on original reversal benchmark')
    return summary

if __name__=='__main__':
    run()
