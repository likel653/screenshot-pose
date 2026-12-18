"""Wall-clock timings scoped to a single still-pose application."""
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
import json
from time import perf_counter_ns

_ACTIVE=ContextVar('screenshot_pose_timing',default=None)
LABELS=dict(cache='预览校验',local='局部重算',render='角色轮廓反向优化',prepare='读取与准备',body='骨架重定向',native='完整骨架旋转',hidden='遮挡复核',
            fit='相机与身体拟合',mix='四肢择优',feet='脚部与接地',orient='头部与掌向',
            fingers='逐节手指',anatomy='ManoTorch 精修',skin='手指表面检查',contact='手脚接触',
            whole='全身协调',reach='肩带补偿',mesh='手部与身体网格',scene='场景更新',
            preview='临时预览',key='写入关键帧',other='其他处理')
REASONS=dict(within_reach='无需额外伸展',weak_torso='躯干置信度不足',insufficient_evidence='候选证据不足',
             no_reach_gain='没有改善',keep='原姿势更合适',fk_rollback='角色验证未通过',
             no_controls='无可用控制骨',projection_guard='投影保护',source_guard='源姿势保护',
             elbow_guard='肘部保护',body_guard='身体保护',no_clear_gain='收益不足',
             unavailable='数据或求解环境不可用',locked_controls='控制器受限')


def record_batch(saved, fallback):
    timer = _ACTIVE.get()
    if timer is not None:
        timer.inputs['batched_updates'] = timer.inputs.get('batched_updates',0) + saved
        timer.inputs['batch_fallbacks'] = timer.inputs.get('batch_fallbacks',0) + int(fallback)


def reuse_label(mode):
    return {'FULL':'完整求解','HIT':'复用预览','HAND_L':'仅更新左手','HAND_R':'仅更新右手',
            'LEG_L':'仅更新左腿','LEG_R':'仅更新右腿'}.get(mode,'未使用缓存')


class Timer:
    def __init__(self,clock=perf_counter_ns):
        self.clock=clock
        self.start=clock()
        self.stack=[]
        self.rows={}
        self.parents=[]
        self.updates={}
        self.inputs={}

    def call(self,key,fn,*args,**kwargs):
        row=self.rows.setdefault(key,dict(ns=0,calls=0,errors=0))
        row['calls']+=1
        self.stack.append(0)
        self.parents.append(key)
        start=self.clock()
        try:
            return fn(*args,**kwargs)
        except Exception:
            row['errors']+=1
            raise
        finally:
            duration=self.clock()-start
            row['ns']+=duration-self.stack.pop()
            self.parents.pop()
            if key=='scene':
                parent=self.parents[-1] if self.parents else 'other'
                entry=self.updates.setdefault(parent,dict(label=LABELS[parent],calls=0,ms=0.))
                entry['calls']+=1
                entry['ms']+=duration/1e6
            if self.stack:
                self.stack[-1]+=duration

    def finish(self,settings,frame,keyframe,result,exception=''):
        total=self.clock()-self.start
        self.rows['other']=dict(ns=total-sum(r['ns'] for r in self.rows.values()),calls=1,errors=0)
        rows=[]
        for key,label in LABELS.items():
            r=self.rows.get(key,{})
            status,note=describe(key,r,settings,result,self.inputs,exception)
            rows.append(dict(key=key,label=label,ms=r.get('ns',0)/1e6,calls=r.get('calls',0),
                             state=status,note=note))
        rows.sort(key=lambda row:-row['ms'])
        return dict(version=1,reuse=result.get('reuse','OFF'),time=datetime.now().strftime('%H:%M:%S'),frame=frame,
                    target=getattr(settings.target,'name','未选择'),image=self.inputs.get('image',''),
                    mode='打帧' if keyframe else '预览',total_ms=total/1e6,rows=rows,
                    scene_sources=sorted(self.updates.values(),key=lambda v:-v['ms']),
                    error=exception,updates=self.rows.get('scene',{}).get('calls',0))


def describe(key,r,s,result,inputs,exception):
    fingers=result.get('fingers') or {}
    hands=list(fingers.get('hands',{}).values())
    if r.get('errors'):
        return ('异常' if exception else '回退','步骤发生异常，详见结果提示')
    if key=='anatomy' and fingers.get('anatomy_error'):
        return '回退',fingers['anatomy_error']
    if key=='render' and r and result.get('render_fit'):
        info=result['render_fit']
        return info['state'],info['note']
    if key=='cache' and r:
        return '完成',reuse_label(result.get('reuse'))
    if not r:
        if result.get('reuse') in ('HIT','HAND_L','HAND_R','LEG_L','LEG_R') and key not in ('preview','key','cache','local'):
            return '复用','沿用预览结果'
        if exception:
            return '未执行','本次应用失败'
        if key in ('key','preview'):
            return '跳过','本次为另一种应用方式'
        if getattr(s,'strength',1)==0:
            return '跳过','应用强度为零'
        flags=dict(native='full_source_rotation',mix='limb_mix_enabled',skin='finger_surface',
                   anatomy='hand_anatomy',reach='shoulder_reach',contact='contact_enabled',
                   whole='whole_body',fingers='finger_joints')
        if key in flags and not getattr(s,flags[key],True):
            return '跳过','功能已关闭'
        if key=='mesh' and getattr(s,'mesh_contact_mode','OFF')=='OFF':
            return '跳过','网格精修已关闭'
        if key=='mix' and not inputs.get('views'):
            return '跳过','识别文件无多框候选'
        if key in ('native','hidden','reach','mix') and not inputs.get('skeleton'):
            return '跳过','识别文件无完整骨架'
        if key in ('hidden','reach','mix') and not inputs.get('precision'):
            return '跳过','无极致模式的身体数据'
        if key in ('hidden','mix') and not getattr(s,'preserve_source_pose',True):
            return '跳过','未开启源姿势保护'
        if key in ('reach','mix','hidden','skin','anatomy') and inputs.get('edited'):
            return '跳过','优先保留手动改点'
        if key in ('skin','anatomy') and not any(h.get('joints')==15 for h in hands):
            return '跳过','无完整的自动逐指结果'
        if key=='anatomy' and not inputs.get('mano'):
            return '跳过','无原生 MANO 数据'
        if key=='fit' and not getattr(s,'fit_projection',False):
            return '跳过','未启用投影或自动适配'
        if key=='whole' and (result.get('fit') or {}).get('source_guard'):
            return '跳过','源姿势保护优先'
        if key in ('native','mix','hidden','reach') and getattr(s,'strength',1)!=1 and key!='native':
            return '跳过','需要 100% 应用强度'
        return '跳过',dict(anatomy='未满足自动精修条件',skin='当前手势或权重不适用',
            feet='未启用脚向或接地，或下肢被裁切',orient='未启用头部或手掌方向',
            fingers='未启用自动手指或无手动编辑',reach='当前姿势无需补偿或不满足条件',
            whole='未启用有效投影或无可用支撑').get(key,'当前求解路径无需此步骤')
    if exception:
        return '已运行','本次应用失败，未确认结果'
    if key=='scene':
        note = f"显式更新 {r['calls']} 次，已从各阶段扣除"
        if inputs.get('batched_updates'):
            note += f" · 合并省去 {inputs['batched_updates']} 次"
        if inputs.get('batch_fallbacks'):
            note += f" · 逐骨回退 {inputs['batch_fallbacks']} 组"
        return '完成',note
    if key=='other':
        return '完成','状态备份、候选比较和其他未单列开销'
    if key=='skin':
        checks=list({**result.get('finger_surface',{}),**fingers.get('finger_surface',{})}.values())
        valid=[v for v in checks if 'after' in v]
        if not valid:
            return '跳过',next((v['skipped'] for v in checks if 'skipped' in v),'没有完整蒙皮')
        a,b=[sum(v[k]['crossings'] for v in valid) for k in ('before','after')]
        return ('采用' if any(v['touched'] for v in valid) else '保留'),f'相交面片对 {a} → {b}'
    if key=='anatomy':
        audits=[h['anatomy'] for h in hands if h.get('anatomy')]
        n=sum(len(h['accepted']) for h in audits)
        return ('采用' if n else '保留'),f'复核 {len(audits)} 只手，修正 {n} 指'
    if key=='fingers':
        n=sum(h.get('joints',0) for h in hands)
        return ('采用' if n else '保留'),f'写入 {n} 个指节' if n else '无可靠手点、未启用掌向或手势预设优先'
    if key=='hidden':
        applied=(result.get('hidden_arm') or {}).get('applied',{})
        return ('采用' if applied else '保留'),('、'.join('左手' if k=='L' else '右手' for k in applied) or '没有采用遮挡假设')
    entry=result.get(dict(native='full_rig',mix='limb_mix',orient='orientation',mesh='mesh_contact',contact='contacts').get(key,key)) or {}
    if key=='reach':
        entry=entry or (result.get('contacts') or {}).get('reach',{})
    if key=='whole':
        entry=(result.get('fit') or {}).get('whole_body') or {}
    if key=='fit' and entry.get('camera'):
        return '采用','相机与关节' if entry.get('touched') else '仅相机'
    if key in ('mix','reach','whole','mesh','contact','native','orient','feet'):
        used=bool(entry.get('accepted',entry.get('touched'))) or (key=='feet' and bool(result.get('contact')))
        note=REASONS.get(entry.get('reason'),'')
        if key=='mix' and entry.get('tested'):
            note=f"比较 {entry['tested']} 种组合"
        return ('采用' if used else '保留'),note
    return '完成',''


def call(key,fn,*args,**kwargs):
    timer=_ACTIVE.get()
    return timer.call(key,fn,*args,**kwargs) if timer else fn(*args,**kwargs)


def observe(data):
    timer=_ACTIVE.get()
    if timer and not timer.inputs:
        timer.inputs=dict(image=str(data.get('image',{}).get('path','')).replace(chr(92),'/').split('/')[-1],
            views=bool(data.get('limb_views')),skeleton=bool(data.get('full_skeleton')),
            precision=bool(data.get('precision_body')),edited=bool(data.get('edited_indices')),
            mano=any(h.get('native_source')=='MANO' for h in data.get('orientation',{}).get('hands',{}).values()))


def profile(fn):
    @wraps(fn)
    def wrapped(context,settings):
        if _ACTIVE.get() or not hasattr(settings,'performance_log'):
            return fn(context,settings)
        frame=context.scene.frame_current
        keyframe=settings.keyframe
        timer=Timer()
        token=_ACTIVE.set(timer)
        error=''
        result={}
        try:
            result=fn(context,settings)
            return result
        except Exception as exc:
            error=str(exc)[:180] or type(exc).__name__
            raise
        finally:
            _ACTIVE.reset(token)
            try:
                log=timer.finish(settings,frame,keyframe,result or {},error)
                records=history(settings)
                settings.performance_log=json.dumps([log]+records[:4],ensure_ascii=False)
            except Exception as exc:
                print('Screenshot Pose timing unavailable',exc)
    return wrapped


def history(settings):
    try:
        rows=json.loads(settings.performance_log or '[]')
        return [r for r in rows if isinstance(r,dict) and r.get('version')==1 and r.get('rows')] if isinstance(rows,list) else []
    except (TypeError,ValueError,AttributeError):
        return []


def duration(ms):
    return f'{ms/1000:.2f} 秒' if ms>=1000 else (f'{ms:.1f} ms' if ms>=.1 else '<0.1 ms')
