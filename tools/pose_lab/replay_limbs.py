"""Offline replay using the rest scan from scan_limb_profile.py and v0.47 images."""
import sys,json,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'screenshot_pose'),str(root/'tools')]
import depth_search as ds,limb_mix as mix,body_capsules as caps,worker_sam,precision,image_fit
import acceptance_metrics as m

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

out=root/'test_output'
dest=out/'v049'
profile=read(dest/'profile.json')
names=read(root/'screenshot_pose/sam_geometry.json')['names']
lab=out/'pose_lab'

def case(key,small):
    import cv2
    if small:
        folder=out/'v044'/key
        old=read(out/'v047/poses'/(key+'.json'))
        pick=old['precision_body']
        raw={k:worker_sam.read_result(folder/('ultra.body.sam.bin' if k=='original' else 'ultra.body.precision/'+k+'.bin')) for k in mix.KEYS+('mirror',)}
        views=[ds.sam_view(raw[k],names,k=='mirror') for k,v in pick['candidates'].items() if 'rejected' not in v]
        pool=mix.pack(pick,views)
        old['limb_views']=pool
        dest.joinpath(key+'.json').write_text(json.dumps(old,allow_nan=False),encoding='utf8')
        p=np.array([old['full_skeleton']['bones'][n]['pose_head'] for n in ds.NAMES])
        w,h=old['image']['width'],old['image']['height']
        lm=old['landmarks']
        uv=np.array([[lm[i]['x']*w,lm[i]['y']*h] for i in ds.IDS])
        conf=np.array([min(lm[i]['visibility'],lm[i]['presence']) for i in ds.IDS])
        labels=out/'acceptance_v1/cases'/key/'ground_truth.json'
    else:
        from predict import render_rgb
        rgb=render_rgb(cv2.imread(str(lab/'pilot'/key/'rgba.png'),-1))[:,:,::-1]
        h,w=rgb.shape[:2]
        d=read(lab/'predictions'/(key+'.json'))
        uv=np.array(d['reference'])
        conf=np.clip(d['confidence'],0,1)
        lm=[{} for _ in range(33)]
        for i,(x,y),v in zip(ds.IDS,uv,conf):
            lm[i]=dict(x=x/w,y=y/h,presence=v,visibility=v)
        raw={k:worker_sam.read_result(out/'v046/sam'/(key+'.'+k+'.bin')) for k in mix.KEYS+('mirror',)}
        evidence={k:precision.evidence(v,names,w,k=='mirror') for k,v in raw.items()}
        pick=precision.choose_body(evidence,dict(landmarks=lm,reference_2d_source='rtmw_384x288'),(w,h),(.05*w,.05*h,.95*w,.95*h))
        views=[ds.sam_view(raw[k],names,k=='mirror') for k,v in pick['candidates'].items() if 'rejected' not in v]
        pool=mix.pack(pick,views)
        initial=ds.sam_view(raw[pick['selected']],names)
        p,_=ds.search(initial,views,uv,conf,native=True)
        p,_=image_fit.fit(p,views,uv,conf,rgb)
        labels=lab/'pilot'/key/'labels.json'
    q,report=mix.choose(p,pool,pick['selected'],uv,conf,(w,h),profile)
    if not small and report['changed']:
        import sam_data,pose_data
        doc=pose_data.template_pose(width=w,height=h)
        for k in ds.IDS: doc['landmarks'][k].update(lm[k])
        doc.update(reference_2d_source='rtmw_384x288',depth_source='flat_fallback',pose_count=1)
        doc=sam_data.convert(raw[pick['selected']],doc)
        doc['precision_body']=pick
        doc['limb_views']=pool
        doc=ds.refine(doc,views,native=True,rgb=rgb)
        dest.joinpath(key+'.json').write_text(json.dumps(doc,allow_nan=False),encoding='utf8')
    gt=read(labels)
    t=np.array(gt['body_world'])@np.array(gt['world_to_camera_axes']).T
    z=ds.directions(t)[:,1]
    def measure(x):
        deg=m.body(x,t)
        cam=image_fit.camera(x,uv,conf,np.array([w,h])*.5)
        depth=ds.directions(x)[:,1]
        return dict(deg=deg['mean_direction_deg'],px=float(ds.norm(image_fit.project(x,cam)-gt['body_pixels']).mean()),
                    depth=float(abs(depth-z).mean()),reversals=int(np.sum((z*depth<0)&(abs(z)>.2))),
                    severe=int(np.sum(np.array(deg['per_link_deg'])>60)))
    np.testing.assert_allclose(ds.norm(p[ds.START]-p[ds.START+1]),ds.norm(q[ds.START]-q[ds.START+1]))
    return dict(case=key,before=measure(p),after=measure(q),report=report)

if __name__=='__main__':
    for small in (True,False):
        keys=[r['case'] for r in read(out/'v045/replay.json')] if small else [r['case'] for r in read(out/'v045/summary.json')['pilot']]
        rows=[case(k,small) for k in keys]
        print('changed',sum(bool(r['report']['changed']) for r in rows),'of',len(rows))
        for v in ('before','after'):
            print(v,{k:round(float((np.sum if k in ('reversals','severe') else np.mean)([r[v][k] for r in rows])),4) for k in rows[0][v]})
        print('worst',max(r['after']['deg']-r['before']['deg'] for r in rows))
        assert len(rows)==(6 if small else 48)
        for r in rows:
            info=r['report']
            assert info['tested'] in (16,81,256)
            assert info['overlap'][1]<=info['overlap'][0]+1e-7
            assert r['after']['reversals']==r['before']['reversals']
            assert abs(r['after']['depth']-r['before']['depth'])<1e-6
        assert sum(r['after']['deg']-r['before']['deg'] for r in rows)<=1e-6
        (dest/('fixed.json' if small else 'pilot.json')).write_text(json.dumps(rows,indent=2),encoding='utf8')
