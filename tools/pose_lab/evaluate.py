"""Evaluate grouped candidate ranking and replay frozen v0.44 source estimates."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

from predict import sha,render_rgb
from ranking import features,subject_mask,grouped_predictions,NAMES
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
import acceptance_metrics as metric


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def check_projection(gt):
    world=np.vstack([gt['body_world'],gt['hands_world']['L'],gt['hands_world']['R']])
    pixels=np.vstack([gt['body_pixels'],gt['hands_pixels']['L'],gt['hands_pixels']['R']])
    if world.shape!=(54,3) or pixels.shape!=(54,2):raise ValueError('Expected 54 control points')
    p=np.c_[world,np.ones(len(world))]@np.linalg.inv(gt['camera_world']).T@np.array(gt['projection']).T
    if (p[:,3]<=0).any():raise ValueError('Point behind camera')
    uv=(p[:,:2]/p[:,3:4]*[.5,-.5]+.5)*gt['size']
    error=float(np.max(np.linalg.norm(uv-pixels,axis=1)))
    if not np.isfinite(error) or error>.05:raise ValueError(f'Projection mismatch {error:.3f}px')
    if (uv<0).any() or (uv>=gt['size']).any():raise ValueError('Offscreen label')
    return error


def frozen():
    import worker_sam
    names=load(ROOT/'screenshot_pose/sam_geometry.json')['names']
    ids=[names.index(side+role) for side in ('l_','r_') for role in ('uparm','lowarm','wrist','upleg','lowleg','foot')]
    result={}
    for case in load(ROOT/'test_output/acceptance_v1/controlled.json')['cases']:
        k=case['id']
        folder=ROOT/'test_output/v044'/k
        gt=load(Path(case['ground_truth']))
        rot=np.array(gt['world_to_camera_axes'])
        ref=np.array(gt['body_world'])@rot.T
        inferred=load(folder/'final.json')['precision_report']
        errors={}
        for key in ['original','tight','wide','context']:
            path=folder/'ultra.body.sam.bin' if key=='original' else folder/'ultra.body.precision'/(key+'.bin')
            points=worker_sam.read_result(path)['joints'][0,ids][:,[0,2,1]]*[1,1,-1]
            errors[key]=metric.body(points,ref)['mean_direction_deg']
        selected=inferred['body']['selected']
        hands={}
        for side in 'LR':
            scores={}
            for model in ['HAMER','HAMER_TEXTURE','WILOR']:
                doc=load(folder/(model+'.json'))
                if not doc['hand3d_refinement']['hands'][side]['adopted']:continue
                hand=doc['orientation']['hands'][side]
                m=metric.hand(hand['world'],np.array(gt['hands_world'][side])@rot.T,hand['frame'])
                scores[model]=dict(fingers=m['finger_direction_deg'],palm=m['palm_frame_deg'])
            hands[side]=dict(selected=inferred['hands'][side]['backend'],errors=scores)
        result[k]=dict(selected=selected,errors=errors,hands=hands)
    if len(result)!=6:raise ValueError('Incomplete frozen suite')
    return result


def summary(scores):
    return dict(mean=float(np.mean(scores)),p95=float(np.percentile(scores,95)),worst=float(np.max(scores)))


def evaluate(dataset,predictions):
    manifest=load(dataset/'manifest.json')
    config=load(predictions/'inference.json')
    if config['input_manifest']!=sha(dataset/'manifest.json'):raise ValueError('Wrong predictions')
    records=manifest['samples']
    if len({r['image_sha256'] for r in records})!=len(records):raise ValueError('Duplicate images')
    if len({r['id'] for r in records})!=len(records):raise ValueError('Duplicate IDs')
    x=[];y=[];audit=[];groups=[]
    for row in records:
        key=row['id']
        folder=dataset/key
        gt=load(folder/'labels.json')
        doc=load(predictions/(key+'.json'))
        if sha(folder/'labels.json')!=row['label_sha256'] or sha(folder/'rgba.png')!=row['image_sha256'] or doc['image_sha256']!=row['image_sha256']:
            raise ValueError('Changed input '+key)
        rgba=cv2.imread(str(folder/'rgba.png'),-1)
        if rgba.shape!=(gt['size'][1],gt['size'][0],4):raise ValueError(key)
        mask=subject_mask(render_rgb(rgba))
        truth=rgba[:,:,3]>=128
        iou=float((truth & mask).sum()/max((truth | mask).sum(),1))
        if truth[0].any() or truth[-1].any() or truth[:,0].any() or truth[:,-1].any() or not truth.any():
            raise ValueError('Unexpected silhouette crop '+key)
        candidates,features_i=features(doc,mask)
        if len(candidates)!=12 or list(candidates)[:4]!=['base','tight','wide','mirror']:
            raise ValueError('Unexpected candidate layout')
        ref=np.array(gt['body_world'])@np.array(gt['world_to_camera_axes']).T
        scores=[metric.body(points,ref)['mean_direction_deg'] for points,_ in candidates.values()]
        x.append(features_i)
        y.append(scores)
        groups.append(row['family'])
        audit.append(dict(id=key,group=row['family'],mask_iou=iou,projection_px=check_projection(gt),
                          errors=dict(zip(candidates,scores)),chosen={}))
    X=np.array(x);Y=np.array(y)
    models={};results={'base':Y[:,0]}
    for name,n,m in [('four',4,6),('four_mask',4,9),('twelve',12,6),('twelve_mask',12,9)]:
        pred,folds=grouped_predictions(X[:,:n,:m],Y[:,:n],groups)
        models[name]=dict(features=NAMES[:m],folds=folds)
        chosen=pred.argmin(axis=1)
        results[name]=Y[np.arange(len(Y)),chosen]
        for i,item in enumerate(audit):
            item['chosen'][name]=list(item['errors'])[chosen[i]]
    results.update(best_four=Y[:,:4].min(1),best_twelve=Y.min(1))
    stats={}
    for k,values in results.items():
        diff=values-results['base']
        stats[k]=dict(**summary(values),improved=int((diff<-.01).sum()),worse=int((diff>.01).sum()),
                      severe=int((diff>5).sum()),groups={g:float(values[np.array(groups)==g].mean()) for g in sorted(set(groups))})
    return dict(schema='pose_lab/report_1',inference=config,model_folds=models,stats=stats,rows=audit)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('dataset','predictions','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--frozen',action='store_true')
    args=p.parse_args()
    report=evaluate(args.dataset,args.predictions)
    if args.frozen:report['frozen']=frozen()
    with args.output.open('x',encoding='utf8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('QA',len(report['rows']),max(r['projection_px'] for r in report['rows']),np.mean([r['mask_iou'] for r in report['rows']]))
    for k,v in report['stats'].items():print(k,round(v['mean'],3),round(v['p95'],3),v['improved'],v['worse'],v['severe'])
