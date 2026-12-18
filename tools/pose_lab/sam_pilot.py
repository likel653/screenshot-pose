"""Obtain independent SAM pose estimates from the existing flat-background pilot RGBs."""
import sys,struct,json,os
from pathlib import Path
import cv2
import numpy as np
from predict import render_rgb,sha
from inference_session import NativeWorker
from worker_sam import native_root,read_result

root=Path(__file__).resolve().parents[2]
lab=root/'test_output/pose_lab'
out=root/'test_output/v046/sam'
out.mkdir(parents=True,exist_ok=True)
binary=native_root()/'native_build/vulkan/bin'
models=Path(json.loads((root/'screenshot_pose/local_runtime.json').read_text())['runtime'])/'sam3d_gguf'
assets=[models/n for n in ('body-dinov3-f32.gguf','body-pose-branch-f32.gguf','mhr-lod1-f32.gguf')]
env=dict(os.environ,GGML_VK_DISABLE_F16='1',GGML_VK_DISABLE_COOPMAT='1',GGML_VK_DISABLE_COOPMAT2='1')
env['PATH']=str(binary)+os.pathsep+env.get('PATH','')
engine=NativeWorker([binary/'sam3d-body-infer.exe','--worker',binary/'ggml-vulkan.dll','Vulkan','0','-',*assets,'8'],env,out/'sam.log')
wire=out/'frame.input'
try:
    for key,factor in [('original',.9),('tight',.76),('wide',1.),('context',1.10),('mirror',.9)]:
        for row in json.loads((lab/'pilot/manifest.json').read_text(encoding='utf8'))['samples']:
            name=row['id']
            image=lab/'pilot'/name/'rgba.png'
            assert sha(image)==row['image_sha256']
            target=out/(name+'.'+key+'.bin')
            if target.exists():
                read_result(target)
                continue
            rgb=render_rgb(cv2.imread(str(image),-1))[:,:,::-1]
            if key=='mirror':rgb=rgb[:,::-1]
            h,w=rgb.shape[:2]
            box=np.array([w*(1-factor),h*(1-factor),w*(1+factor),h*(1+factor)])*.5
            focal=np.hypot(w,h)
            wire.write_bytes(struct.pack('<8sIII8f',b'S3DIMG01',w,h,w*3,*box,focal,focal,w/2,h/2)+rgb.tobytes())
            tmp=target.with_suffix('.part')
            engine.infer(wire,tmp)
            read_result(tmp)
            tmp.replace(target)
            print(name,key,flush=True)
finally:
    engine.close()
    wire.unlink(missing_ok=True)
