"""Produce CPU-only body candidates. Uses RGB pixels, never control joint labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'screenshot_pose'))
from worker_gpu import lift_points

IDS=np.array([5,7,9,11,13,15,6,8,10,12,14,16])
SWAP=np.r_[6:12,0:6]
BACKGROUND=np.array([130,112,95])
CROPS={'base':.90,'tight':.76,'wide':1.,'mirror':.90}


def render_rgb(rgba):
    alpha=rgba[:,:,3:4].astype(float)/255.
    return np.rint(rgba[:,:,:3]*alpha+(1-alpha)*BACKGROUND).astype(np.uint8)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def predict(im,pose2,pose3):
    h,w=im.shape[:2]
    # Control renders have one centered subject. No oracle crop or camera.
    def rect(factor):
        return np.array([w*(1-factor),h*(1-factor),w*(1+factor),h*(1+factor)],np.float32)*.5
    xy,confidence=pose2(im,bboxes=[rect(CROPS['base'])])
    rows={}
    for key,factor in CROPS.items():
        data=cv2.flip(im,1) if key=='mirror' else im
        raw,scores,_,pix=pose3(data,bboxes=[rect(factor)])
        xyz,_=lift_points(pix[0],raw[0,:,2],(w,h))
        xyz=xyz[IDS][:,[0,2,1]]*[1,1,-1]
        uv=pix[0,IDS].astype(float)
        c=scores[0,IDS]
        if key=='mirror':
            xyz,uv,c=xyz[SWAP],uv[SWAP],c[SWAP]
            xyz[:,0]*=-1
            uv[:,0]=w-1-uv[:,0]
        rows[key]=dict(xyz=xyz.tolist(),uv=uv.tolist(),confidence=c.tolist())
    return dict(reference=xy[0,IDS].tolist(),confidence=confidence[0,IDS].tolist(),candidates=rows)


def main(args):
    from rtmlib import RTMPose
    from rtmlib.tools.pose_estimation.rtmpose3d import RTMPose3d
    args.out.mkdir(parents=True,exist_ok=True)
    opts=dict(backend='onnxruntime',device='cpu',model_input_size=(288,384))
    models=[args.models/n for n in ('rtmw_pose.onnx','rtmw3d_pose.onnx')]
    config=dict(models=[sha(m) for m in models],script=sha(Path(__file__)),crops=CROPS,
                input_manifest=sha(args.dataset/'manifest.json'))
    meta=args.out/'inference.json'
    if meta.exists() and json.loads(meta.read_text())!=config:
        raise ValueError('Use a fresh output directory after changes')
    meta.write_text(json.dumps(config,indent=2))
    pose2=RTMPose(str(models[0]),**opts)
    pose3=RTMPose3d(str(models[1]),**opts)
    cv2.setNumThreads(1)
    manifest=json.loads((args.dataset/'manifest.json').read_text(encoding='utf8'))
    for entry in manifest['samples']:
        key=entry['id']
        path=args.dataset/key/'rgba.png'
        if sha(path)!=entry['image_sha256']:raise ValueError(key)
        dest=args.out/(key+'.json')
        if dest.exists():continue
        im=render_rgb(cv2.imread(str(path),cv2.IMREAD_UNCHANGED))
        row=predict(im,pose2,pose3)
        row['image_sha256']=entry['image_sha256']
        temp=dest.with_suffix('.part')
        temp.write_text(json.dumps(row,allow_nan=False))
        temp.replace(dest)
        print('PREDICTED',key,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['dataset','models','out']:
        parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
