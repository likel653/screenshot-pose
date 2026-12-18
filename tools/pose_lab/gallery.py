"""Local gallery for cross-validated scores. No labels used for inference."""
import argparse
from pathlib import Path
import json
import numpy as np
from ranking import hypotheses, A, B
from evaluate import load


def make(root,predictions,dataset,report):
    titles={'base':'RTMW3D 原框','four':'4 候选','four_mask':'4 候选＋轮廓','twelve':'12 候选',
            'twelve_mask':'12 候选＋轮廓','best_four':'事后最优 4 选 1','best_twelve':'事后最优 12 选 1'}
    labels={'stand_open':'站立','fists':'握拳','crossed':'交叉腿','seated':'坐姿','raised_leg':'抬腿','occluded':'遮挡'}
    content=[]
    for name,title in titles.items():
        s=report['stats'][name]
        content.append(f'<tr><td>{title}</td><td>{s["mean"]:.2f}°</td><td>{s["p95"]:.2f}°</td><td>{s["improved"]}</td><td>{s["worse"]}</td><td>{s["severe"]}</td></tr>')
    table=''.join(content)
    rows=[]
    for row in report['rows']:
        k=row['id']
        gt=load(dataset/k/'labels.json')
        candidates=hypotheses(load(predictions/(k+'.json')))
        ref=np.array(gt['body_world'])@np.array(gt['world_to_camera_axes']).T
        name=labels[k.split('_p')[0].removeprefix('control_')]
        chosen=row['chosen']['four_mask']
        delta=row['errors'][chosen]-row['errors']['base']
        rows.append(dict(name=name,id=k,yaw=gt['yaw'],delta=delta,ref=ref.tolist(),uv=gt['body_pixels'],
                         chosen=chosen,errors=row['errors'],candidates={key:[p.tolist(),uv.tolist()] for key,(p,uv) in candidates.items()}))
    rows.sort(key=lambda r:-r['delta'])
    manifest=load(dataset/'manifest.json')
    if len(rows)!=len(manifest['samples']):raise ValueError('Report size mismatch')
    summary=(f"{len(rows)} 张单人合成图，每个动作 {manifest['variants']} 个姿势版本和 {manifest['views']} 个视角。"
             f"按 {len(set(r['group'] for r in report['rows']))} 个动作家族轮流留出验证，握拳和站立同组。全部来自 rig_D。")
    output=root/'report.html'
    import os
    rel=Path(os.path.relpath(dataset,root)).as_posix()
    page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Screenshot Pose · 候选评测</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:28px 4vw 64px;background:#f2f5f8;color:#19324a;font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1180px}
h1{line-height:1.25;font-size:32px}h2{font-size:21px;margin:25px 0 12px}small,b{color:#00685d}p{max-width:86ch}
table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}th,td{padding:8px 12px;text-align:right;white-space:nowrap;border-bottom:1px solid #e6edf4}th{background:#20394f;color:white}th:first-child,td:first-child{text-align:left}tr:nth-child(4){background:#d9f1ea}tr:nth-last-child(-n+2){color:#607483}
section{overflow:auto}button,select{font:inherit;padding:6px 10px;border-radius:5px;border:1px solid #b3c4d1;color:inherit;background:white;margin:3px}
button:hover{background:#d9f1ea}figure{margin:0}main{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}canvas{width:100%;background:#344355;border-radius:7px}em{color:#aa3525;font-style:normal}
@media(max-width:680px){main{grid-template-columns:1fr}body{font-size:14px}td,th{padding:6px}}
</style>
<small>SCREENSHOT POSE　 /　 P0 ＋ P1　 /　 CPU 试验</small>
<h1>增加候选，选对了吗？</h1>
<p>SUMMARY本页评估原始身体预测，未经过角色重定向。数据和模型与 v0.44 的 SAM 测试不同。</p>
<section><table><tr><th>方法</th><th>平均误差</th><th>第 95 百分位</th><th>改善</th><th>退步</th><th>退步超 5°</th></tr>TABLE</table></section>
<p>每张图取 8 段四肢方向的平均角度误差，越低越好。改善和退步相对原框统计，差异不超过 0.01° 计为持平。最后两行用真值事后选择，只用于判断候选的潜力。轮廓由纯色背景估计，复杂场景尚未验证。</p>
<h2>逐图检查</h2>
<p>按四候选加轮廓的退步幅度排序。可切换查看全部候选，侧面图把各自骨盆移到原点并按躯干长度归一化。青色为骨架标注，橙色为候选。</p>
<button id="prev">上一张</button><select id="case"></select><button id="next">下一张</button><select id="choice"></select>
<p id="msg"></p><main><figure>参考图与关节标注<canvas width="576" height="768"></canvas></figure><figure>候选在图中的位置<canvas width="576" height="768"></canvas></figure><figure>侧面深度对比<canvas width="576" height="768"></canvas></figure></main>
<p>左、右均按角色自身方向。新增肘膝候选固定上下两端并旋转中间关节，二维位置按弱透视近似。仅供诊断，未写入已安装插件。</p>
<script>
const rows=DATA, el=id=>document.getElementById(id), list=el('case'), choice=el('choice'), canvases=[...document.querySelectorAll('canvas')];
const edges=[[0,1],[1,2],[3,4],[4,5],[6,7],[7,8],[9,10],[10,11],[0,6],[0,3],[3,9],[6,9]];
const label={base:'原框',wide:'扩框',tight:'紧框',mirror:'镜像'};
const title=k=>label[k]||k.replace('arm_L','左臂').replace('arm_R','右臂').replace('leg_L','左腿').replace('leg_R','右腿').replace('_',' ')+'°';
rows.forEach((r,i)=>list.add(new Option((i+1)+' / '+rows.length+'　'+r.name+'　'+r.yaw+'°　'+(r.delta>0?'+':'')+r.delta.toFixed(2)+'°',i)));
function draw(c,p,color){
 c.lineWidth=4;c.strokeStyle=color;c.fillStyle=color;
 for(let [a,b] of edges){c.beginPath();c.moveTo(...p[a]);c.lineTo(...p[b]);c.stroke()}
 for(let xy of p){c.beginPath();c.arc(...xy,5,0,2*Math.PI);c.fill()}
}
function side(p){
 const o=p[3].map((v,i)=>(v+p[9][i])/2), l=Math.hypot(...o.map((v,i)=>v-(p[0][i]+p[6][i])/2));
 return p.map(q=>[288+128*(q[1]-o[1])/l,346-128*(q[2]-o[2])/l])
}
let serial=0;
function show(reset){
 let current=++serial,r=rows[list.selectedIndex];
 if(reset){choice.innerHTML='';for(let k in r.errors)choice.add(new Option(title(k)+(r.chosen==k?' · 自动采用':'')+'　'+r.errors[k].toFixed(2)+'°',k));choice.value=r.chosen}
 let k=choice.value, im=new Image();
 el('msg').textContent=r.id+'　原框 '+r.errors.base.toFixed(2)+'°　当前 '+r.errors[k].toFixed(2)+'°　事后最优 '+Math.min(...Object.values(r.errors)).toFixed(2)+'°';
 im.onload=()=>{if(serial!=current)return;
 let [x,y,z]=canvases.map(q=>{let c=q.getContext('2d');c.fillStyle='#41546b';c.fillRect(0,0,576,768);return c});
 x.drawImage(im,0,0);y.drawImage(im,0,0);draw(x,r.uv,'#46f2dd');draw(y,r.candidates[k][1],'#ffae52');draw(z,side(r.ref),'#46f2dd');draw(z,side(r.candidates[k][0]),'#ffae52')};
 im.src=DIR+'/'+r.id+'/rgba.png'
}
list.onchange=()=>show(true);choice.onchange=()=>show(false);
for(let [id,d] of [['prev',-1],['next',1]])el(id).onclick=()=>{list.selectedIndex=(list.selectedIndex+d+rows.length)%rows.length;show(true)};
show(true)
</script></html>"""
    output.write_text(page.replace('SUMMARY',summary).replace('TABLE',table).replace('DIR',json.dumps(rel)).replace('DATA',json.dumps(rows,ensure_ascii=False,allow_nan=False)),encoding='utf8')
    print(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['dataset','predictions','metrics']:
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    make(args.metrics.parent,args.predictions,args.dataset,load(args.metrics))
