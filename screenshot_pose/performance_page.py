"""Self-contained offline performance viewer, without loading external assets."""
from html import escape
try:
    from .pose_timing import duration
except ImportError:
    from pose_timing import duration


def e(value):
    return escape(str(value),quote=True)


def panel(run):
    total=run['total_ms']
    top=run['rows'][0]
    rows=[]
    skipped=[]
    for item in run['rows']:
        if not item['calls']:
            skipped.append(f"<li><b>{e(item['label'])}</b><span>{e(item['note'])}</span></li>")
            continue
        share=100*item['ms']/max(total,.0001)
        state=item['state']
        mark='ok' if state=='采用' else 'warn' if state in ('回退','异常') else ''
        rows.append(f"""<div class="stage"><div><b>{e(item['label'])}</b> <small class="{mark}">{e(state)}</small>
            <p>{e(item['note'])}</p></div><div class="track"><i style="width:{share:.3f}%"></i></div>
            <div class="num">{duration(item['ms'])}<p>{share:.1f}% · {item['calls']} 次</p></div></div>""")
    sources=''.join(f"<li><b>{e(s['label'])}</b><span>{s['calls']} 次　{duration(s['ms'])}</span></li>"
                    for s in run.get('scene_sources',[]))
    error=f"<p class='warn'>{e(run['error'])}</p>" if run['error'] else ''
    return f"""<section>
    <div class="heading"><h1>{e(run['mode'])}耗时</h1><span>{e(run['time'])}　/　第 {run['frame']} 帧</span></div>
    <p class="file">{e(run['target'])}　·　{e(run['image'])}</p>{error}
    <div class="stats"><article>总耗时<strong>{duration(total)}</strong></article>
    <article>最慢阶段<strong>{e(top['label'])}</strong></article>
    <article>场景更新<strong>{run['updates']} 次</strong></article></div>
    <div class="grid"><article><h2>阶段明细</h2>{''.join(rows)}</article>
    <aside><article><h2>场景更新来源</h2><p>更新用时已从各阶段扣除</p><ul>{sources or '无显式更新'}</ul></article>
    <article><details open><summary>未执行 · {len(skipped)} 项</summary><ul>{''.join(skipped)}</ul></details></article></aside></div>
    </section>"""


STYLE="""
*{box-sizing:border-box}body{margin:0;background:#10151c;color:#e8eef5;font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:34px 32px}header,.heading,li{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{border-bottom:1px solid #303946;padding-bottom:20px}header b{font-size:19px;letter-spacing:.4px}
header b:before{content:"";display:inline-block;width:13px;height:13px;border:3px solid #65ddc4;border-radius:6px;margin-right:10px;vertical-align:-2px}
span,p,footer{color:#a3b1c3}h1{font-size:30px;margin:0}h2,summary{font-size:16px;color:#edf5ff;margin:0 0 12px;font-weight:600}
p{font-size:12px;margin:3px 0 0}p:empty{display:none}.file{font-size:14px;overflow-wrap:anywhere}
.stats,.grid{display:grid;gap:16px;margin:20px 0}.stats{grid-template-columns:repeat(3,1fr)}.grid{grid-template-columns:1.8fr 1fr;align-items:start}
article{border-radius:14px;background:#19212c;border:1px solid #2a3544;padding:20px 24px}.stats article{color:#afbdd0}
strong{font-size:25px;color:#fff;display:block;margin-top:5px}.stats article:first-child{background:#173334;border-color:#285450}.stats article:first-child strong,.ok{color:#6ee3c8}
aside article+article{margin-top:16px}ul{list-style:none;padding:0;margin:0}li,.stage{border-top:1px solid #2d3745;padding:13px 0}li span{text-align:right;font-size:13px}li b{flex-shrink:0}
.stage{display:grid;grid-template-columns:1.35fr 1fr 112px;gap:14px;align-items:center}.num{text-align:right;font-weight:600}.num p{font-weight:400}
.track{background:#303c4d;height:7px;border-radius:10px}.track i{display:block;height:100%;background:#89a9ff;border-radius:inherit;min-width:2px}.stage:first-of-type i{background:#62ddc4}
small{display:inline-block;color:#afbdd0;font-size:11px;background:#253244;padding:2px 6px;border-radius:5px;margin-left:5px}.warn{color:#ffc378}
input,section{display:none}label,summary{cursor:pointer}label{display:inline-block;margin:18px 6px 22px 0;padding:7px 13px;color:#b2bfd0;border:1px solid #344153;border-radius:8px}
label:hover{background:#253244}input:checked+label{background:#234640;color:#91f0d9;border-color:#437367}
footer{font-size:12px;padding:10px 0 30px}
@media(max-width:800px){main{padding:18px 12px}.grid{grid-template-columns:1fr}.stats,.grid{gap:8px}article{padding:15px}strong{font-size:17px}.stage{grid-template-columns:1fr 85px}.track{display:none}label{margin:10px 4px 10px 0}.stats article{padding:10px}}
"""


def render(records):
    tabs=[]
    css=[]
    pages=[]
    for i,run in enumerate(records[:5]):
        checked='checked' if not i else ''
        tabs.append(f'<input type="radio" id="r{i}" name="run" {checked}><label for="r{i}">{e(run["mode"])}　{e(run["time"])}</label>')
        css.append(f'#r{i}:checked ~ #p{i}'+'{display:block}')
        pages.append(panel(run).replace('<section>',f'<section id="p{i}">',1))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <title>Screenshot Pose · 性能诊断</title><style>{STYLE}{''.join(css)}</style>
    <main><header><b>Screenshot Pose</b><span>性能诊断　/　本地快照</span></header>
    {''.join(tabs)}{''.join(pages)}
    <footer>仅统计姿势应用，不含图片识别、撤销栈和视口绘制。多次调用显示合计用时。要查看新记录，请在插件中重新打开报告。</footer></main></html>"""
