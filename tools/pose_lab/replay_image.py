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
    import cv2,image_fit
    from predict import render_rgb
    if source=='SAM6':
        rgb=cv2.imread(str(root/'v044'/name/'ultra.reference.png'))[:,:,::-1]
    else:
        rgb=render_rgb(cv2.imread(str(lab/'pilot'/name/'rgba.png'),-1))[:,:,::-1]
    p=q
    try:
        q,audit=image_fit.fit(p,peers,uv,conf,rgb)
    except ValueError as exc:
        if str(exc)!='unreliable_camera':raise
        audit=dict(reason=str(exc))
    gt=read(labels)
    t=np.array(gt['body_world'])@np.array(gt['world_to_camera_axes']).T
    z=ds.directions(t)[:,1]
    np.testing.assert_allclose(ds.directions(p)[:,1],ds.directions(q)[:,1],atol=1e-7)
    np.testing.assert_allclose(ds.norm(p[ds.START+1]-p[ds.START]),ds.norm(q[ds.START+1]-q[ds.START]),atol=1e-7)
    def measure(x):
        err=m.body(x,t)
        depth=ds.directions(x)[:,1]
        # Evaluate against independently projected joints, never used for fitting.
        w=np.clip(np.asarray(conf,float),0,1)
        w[w<.45]=0
        w[audit.get('uncertain',[])]*=.5
        w[audit.get('hidden',[])]*=.2
        cam=image_fit.camera(x,np.array(uv),w,np.array(rgb.shape[1::-1])*.5)
        gap=ds.norm(image_fit.project(x,cam)-np.asarray(gt['body_pixels']))
        return dict(label_px=float(gap.mean()),deg=err['mean_direction_deg'],reversals=int(np.sum((z*depth<0)&(abs(z)>.2))),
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
        rows.append(test(key,'RTMW',views['base'],list(views.values()),*obs))
        raw={k:worker_sam.read_result(out/'sam'/(key+'.'+k+'.bin')) for k in ('original','tight','wide')}
        views=[xyz(r) for r in raw.values()]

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
        # Prepare paired documents for the evaluated Blender comparison.
        import cv2
        from sam_data import convert
        base=read(folder/'final.json')
        if row['after']!=row['before']:
            data=convert(raw[row['after']],ref,camera=base['sam3d']['camera_estimate'])
            for field in ('world_landmarks','full_skeleton','body_candidates'):
                base[field]=data[field]
        base['precision_body']=row['body']
        rgb=cv2.imread(str(folder/'ultra.reference.png'))[:,:,::-1]
        adjusted=ds.refine(base,views,native=True,rgb=rgb)
        poses=root/'v047/poses'
        poses.mkdir(parents=True,exist_ok=True)
        (poses/(key+'.json')).write_text(json.dumps(adjusted,allow_nan=False),encoding='utf8')
        rows.append(test(key,'SAM6',xyz(raw[row['after']]),views,pixels,conf,root/'acceptance_v1/cases'/key/'ground_truth.json'))
    summary={}
    for method in ('RTMW','SAM5','SAM6'):
        group=[r for r in rows if r['source']==method]
        if not group:continue
        item=summary[method]=dict(cases=len(group),changed=sum(bool(r['audit'].get('applied')) for r in group))
        for version in ('before','after'):
            item[version]={k:round(float((np.mean if k in ('deg','depth','label_px') else np.sum)([r[version][k] for r in group])),5) for k in group[0][version]}
        item['max_regression']=round(max(r['after']['deg']-r['before']['deg'] for r in group),3)
        print(method,item)
    dest=root/'v047/image_fit.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,allow_nan=False),encoding='utf8')
    for k,v in summary.items():
        assert v['cases']==(6 if k=='SAM6' else 48) and v['max_regression']<1
        for metric,value in v['before'].items():
            assert v['after'][metric]<=value+1e-6,(k,metric)
    return summary

if __name__=='__main__':
    run()
