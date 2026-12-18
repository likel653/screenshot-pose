"""Compare paired SAM screenshot output against camera-space control joints."""
import argparse
import json
from pathlib import Path
import numpy as np
import acceptance_metrics as metrics

NAMES = [s+n for s in ('l_', 'r_') for n in ('uparm','lowarm','wrist','upleg','lowleg','foot')]
IDS = (11,13,15,23,25,27,12,14,16,24,26,28)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def measure(doc, truth):
    axes = np.array(truth['world_to_camera_axes']).T
    points = [doc['full_skeleton']['bones'][k]['pose_head'] for k in NAMES]
    pixels = np.array([[doc['landmarks'][i][c] for c in 'xy'] for i in IDS])*truth['image_size']
    body = metrics.body(points,np.array(truth['body_world'])@axes)
    image = metrics.image_points(pixels,truth['body_pixels'],truth['image_size'])
    row = dict(body_deg=body['mean_direction_deg'],body_error=body['torso_normalized_mean'],
               body_px=image['mean_px'],crop=doc['precision_body']['selected'],hands={})
    for side in 'LR':
        hand = doc.get('orientation',{}).get('hands',{}).get(side,{})
        ref = np.array(truth['hands_world'][side])@axes
        observation = metrics.hand(hand.get('world'),ref,hand.get('frame'))
        if observation['available']:
            row['hands'][side] = dict(palm_deg=observation['palm_frame_deg'],
                                      finger_deg=observation['finger_direction_deg'],
                                      shape=observation['palm_local_shape_error'],source=hand['source'])
    return row


def compare(root,cases):
    modes = ('ULTRA','DEEP')
    rows = {}
    for folder in sorted(cases.glob('control_*')):
        files = [root/mode/folder.name/'pose.json' for mode in modes]
        truth = read(folder/'ground_truth.json')
        pair = rows[folder.name] = {}
        for mode,path in zip(modes,files):
            doc = read(path)
            if doc['precision_report']['quality'] != mode:
                raise ValueError(path)
            pair[mode] = measure(doc,truth)
        if files[0].with_suffix('.reference.png').read_bytes()!=files[1].with_suffix('.reference.png').read_bytes():
            raise ValueError('Different input snapshots for '+folder.name)
    if not rows:
        raise ValueError('No control cases')
    hands = [(row,s) for row in rows.values() for s in 'LR' if all(s in row[m]['hands'] for m in modes)]
    summary = {}
    for mode in modes:
        means = {k:float(np.mean([row[mode][k] for row in rows.values()])) for k in ('body_deg','body_error','body_px')}
        if hands:
            means.update({k:float(np.mean([row[mode]['hands'][s][k] for row,s in hands]))
                          for k in ('palm_deg','finger_deg','shape')})
        summary[mode] = dict(means,observed_hands=sum(len(row[mode]['hands']) for row in rows.values()))
    return dict(cases=rows,paired_hands=len(hands),summary=summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--cases',type=Path,default=Path('test_output/acceptance_v1/cases'))
    args = parser.parse_args()
    result = compare(args.root,args.cases)
    (args.root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(result['summary'],indent=2))
