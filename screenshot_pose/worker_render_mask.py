"""Extract a foreground mask using the same image-space checks as body inference."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from image_fit import segment


def main(path):
    spec=json.loads(Path(path).read_text('utf8'))
    rgb=cv2.imdecode(np.fromfile(spec['image'],dtype=np.uint8),cv2.IMREAD_COLOR)
    if rgb is None or list(rgb.shape[:2])!=spec['shape']:
        raise ValueError('原图尺寸不符')
    h,w=spec['size']
    rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
    cv2.setRNGSeed(0)
    field,method=segment(rgb,np.array(spec['uv']))
    if field is None:
        raise ValueError('原图分割不可靠 · '+method)
    (field>0).astype(np.uint8).tofile(Path(path).with_suffix('.mask'))
    print(method)


if __name__=='__main__':
    main(sys.argv[1])
