"""Independent 2D evidence + original-space consensus. Never splice MHR frames."""
import numpy as np

IDS = [11,12,13,14,15,16,23,24,25,26,27,28]
MHR = [5,6,7,8,62,41,9,10,11,12,13,14]
LINKS = [(0,2),(2,4),(1,3),(3,5),(6,8),(8,10),(7,9),(9,11)]
SWAP = np.arange(12)^1


def evidence(raw, names, width, mirror=False):
    pixels = np.array(raw['keypoints_pixels'][0][MHR],float)
    xyz = np.array(raw['joints'][0][[names.index(n) for n in (
        'l_uparm','r_uparm','l_lowarm','r_lowarm','l_wrist','r_wrist',
        'l_upleg','r_upleg','l_lowleg','r_lowleg','l_foot','r_foot')]],float)
    if mirror:
        pixels = pixels[SWAP]
        pixels[:,0] = width-1-pixels[:,0]
        xyz = xyz[SWAP]
        xyz[:,0] *= -1
    links = np.array([xyz[b]-xyz[a] for a,b in LINKS])
    lengths = np.linalg.norm(links,axis=1)
    if not np.isfinite(pixels).all() or not np.isfinite(lengths).all() or lengths.min()<1e-6:
        raise ValueError('无效关节投影或骨长')
    return pixels, links/lengths[:,None]


def link_guard(directions, key, base='original', depth_axis=2):
    """Flag large changes per bone. A low whole-body mean can hide a flipped arm."""
    v = directions[key]
    others = np.stack([u for k,u in directions.items() if k!=key])
    angles = np.degrees(np.arccos(np.clip((others*v).sum(axis=-1),-1,1)))
    z = v[:,depth_axis]
    other_z = others[:,:,depth_axis]
    opposite = (z*other_z<0)&(abs(z)>.2)&(abs(other_z)>.2)
    conflict = opposite.any(axis=0)|(angles.max(axis=0)>45)
    original = directions[base]
    delta = np.degrees(np.arccos(np.clip((original*v).sum(axis=-1),-1,1)))
    support = (angles<=30).sum(axis=0)
    # Do not anchor to the original if it is itself an isolated prediction.
    near_base = np.stack([u for k,u in directions.items() if k!=base])
    base_support = ((near_base*original).sum(axis=-1)>=np.cos(np.radians(30))).sum(axis=0)
    isolated = (support==0)&(base_support*2>=len(directions)-1)
    # Two nearly identical crops can still represent only one depth hypothesis.
    split = ((angles<=15).sum(axis=0)>0)&((angles>45).sum(axis=0)*2>=len(directions))
    # If the base has no nearby peer,
    # the pair may be correcting an unreliable base.
    base_near = ((near_base*original).sum(axis=-1)>np.cos(np.radians(45))).any(axis=0)
    unsupported = (delta>45)&(isolated|(split&base_near))
    # With just two predictions, an opposite depth has no corroboration.
    if len(directions)==2 and key!=base:
        unsupported |= opposite[0] | (delta>45)
    return np.flatnonzero(unsupported).tolist(), np.flatnonzero(conflict).tolist()


def choose_body(rows, reference, size, box):
    w,h = size
    lm = [reference['landmarks'][i] for i in IDS]
    target = np.array([[p['x']*w,p['y']*h] for p in lm])
    weights = np.array([0 if p.get('outside_frame') else min(p['visibility'],p['presence']) for p in lm])
    whole=reference.get('wholebody',[])
    if len(whole)==133:
        weights=np.minimum(weights,[p.get('confidence',0) for p in whole[5:17]])
    weights[weights<.45] = 0
    scale = max(box[2]-box[0],box[3]-box[1],1.)
    report = dict(selected='original', candidates={}, metric='cross_model_pixels_and_link_consensus',
                  reliable_joints=int((weights>0).sum()), reason='insufficient_evidence')
    if len(rows)<2 or report['reliable_joints']<6 or reference.get('reference_2d_source')!='rtmw_384x288':
        return report
    original = rows['original'][0]
    valid = {}
    for key,(xy,links) in rows.items():
        shift = np.linalg.norm(xy-original,axis=1)/scale
        # A crop enlarged around a bystander must not change identities.
        if np.median(shift)>.055 or shift[[0,1,6,7]].max()>.12:
            report['candidates'][key] = dict(rejected='identity_or_side_shift')
            continue
        valid[key] = (xy,links)
    directions = {k:v for k,(_,v) in valid.items()}
    for key,(xy,links) in valid.items():
        errors = np.linalg.norm(xy-target,axis=1)
        angles = [np.degrees(np.arccos(np.clip(np.sum(links*v,axis=1),-1,1)))
                  for k,(_,v) in valid.items() if k!=key]
        disagreement = float(np.median(angles,axis=0).mean()) if angles else 0.
        blocked, conflicts = link_guard(directions,key) if angles else ([],[])
        px = float(np.average(np.minimum(errors,.12*scale),weights=weights))
        report['candidates'][key] = dict(error_px=px, consensus_deg=disagreement,
            blocked_links=blocked, conflict_links=conflicts,
            score=float(px/scale+.0005*min(disagreement,30)), evidence_only=key=='mirror')
    costs = report['candidates']
    best = min((k for k in valid if k!='mirror' and not costs[k]['blocked_links']),key=lambda k:costs[k]['score'])
    before,after = costs['original'],costs[best]
    report['reason']='keep_original'
    if (best!='original' and after['score'] < before['score']-.0003
            and after['error_px'] <= before['error_px']+.0005*scale
            and after['consensus_deg'] <= before['consensus_deg']+1):
        report.update(selected=best,reason='independent_evidence_gain')
    parts = ('ARM_L','ARM_R','LEG_L','LEG_R')
    report['review_parts'] = sorted({parts[i//2] for i in costs[report['selected']]['conflict_links']})
    return report


def choose_deep_body(rows,reference,size,box):
    """Compare offset crops against the unshifted review before using their votes."""
    standard = {k:v for k,v in rows.items() if not k.startswith('shift_')}
    prior = choose_body(standard,reference,size,box)
    report = choose_body(rows,reference,size,box)
    base = prior['selected']
    costs = report['candidates']
    if base not in costs or 'rejected' in costs[base]:
        return prior
    # A strongly foreshortened or occluded link can point in a completely
    # different direction in the independent detector. Do not amplify that
    # disagreement by counting four correlated shifts as additional votes.
    points = rows[base][0]
    lm = [reference['landmarks'][i] for i in IDS]
    uv = np.array([[p['x'],p['y']] for p in lm])*size
    for a,b in LINKS:
        v,w = points[b]-points[a],uv[b]-uv[a]
        if min(np.linalg.norm(v),np.linalg.norm(w))<5:
            continue
        if v@w < np.cos(np.radians(30))*np.linalg.norm(v)*np.linalg.norm(w):
            prior['offset_fallback']='projection_conflict'
            return prior
    best = report['selected']
    old,new = costs[base],costs[best]
    span = max(box[2]-box[0],box[3]-box[1])
    if best!=base and not old['blocked_links'] and (
            new['score']>=old['score'] or (new['consensus_deg']>=old['consensus_deg']
            and new['error_px']>old['error_px']-.001*span)):
        report.update(selected=base,reason='keep_standard_crop')
        parts = ('ARM_L','ARM_R','LEG_L','LEG_R')
        report['review_parts']=sorted({parts[i//2] for i in old['conflict_links']})
    report['offset_review']=True
    return report


def review_body(raw, reference, rgb, box, camera, command, env, output, stage, depth_views=None, deep=False):
    import json,struct
    from pathlib import Path
    try:
        from . import worker_sam,inference_session
    except ImportError:
        import worker_sam,inference_session
    h,w = rgb.shape[:2]
    names = json.loads(Path(__file__).with_name('sam_geometry.json').read_text(encoding='utf8'))['names']
    results = {'original':raw}
    rows = {'original':evidence(raw,names,w)}
    root = output.with_suffix('.precision')
    root.mkdir()
    box = np.array(box,dtype=float)
    center = (box[:2]+box[2:])*.5
    failures = {}
    engine = inference_session.NativeWorker(command,env,root/'sam.log')
    try:
        crops = [('tight',.94),('wide',1.10),('context',1.22),('mirror',1.)]
        offsets = dict(shift_l=(-1,0),shift_r=(1,0),shift_u=(0,-1),shift_d=(0,1))
        if deep:
            crops.extend((key,1.04) for key in offsets)
        for key,scale in crops:
            stage('身体复核 · '+dict(tight='紧框',wide='扩框',context='环境框',mirror='镜像交叉检查',
                shift_l='左移',shift_r='右移',shift_u='上移',shift_d='下移')[key])
            rect = (box-np.tile(center,2))*scale+np.tile(center,2)
            if key in offsets:
                rect += np.tile(offsets[key],2)*.035*max(box[2:]-box[:2])
            image = rgb
            if key=='mirror':
                rect[[0,2]]=w-rect[[2,0]]
                image=rgb[:,::-1]
            wire=root/(key+'.input')
            binary=root/(key+'.bin')
            try:
                wire.write_bytes(b'S3DIMG01'+struct.pack('<III',w,h,w*3)+struct.pack('<4f',*rect)
                                 +struct.pack('<4f',*camera)+image.tobytes())
                engine.infer(wire,binary)
                candidate=worker_sam.read_result(binary)
                rows[key]=evidence(candidate,names,w,key=='mirror')
                results[key]=candidate
            except (ValueError,RuntimeError,OSError,IndexError,KeyError) as exc:
                failures[key]=str(exc)[:180]
                if isinstance(exc,RuntimeError):
                    break
            finally:
                wire.unlink(missing_ok=True)
    finally:
        engine.close()
    report=(choose_deep_body if deep else choose_body)(rows,reference,(w,h),box)
    report.update(failures=failures,completed=list(rows),directory=str(root))
    if depth_views is not None and report['reason']!='insufficient_evidence':
        try:from . import depth_search
        except ImportError:import depth_search
        for key,item in report['candidates'].items():
            if 'rejected' not in item:
                depth_views.append(depth_search.sam_view(results[key],names,key=='mirror'))
    return results[report['selected']],report


def rank_hands(candidates, loc):
    """Score each hand separately, with reference points in one common pixel space."""
    score = {}
    if not candidates:
        return None,score
    span = max(loc['span'],12.)
    refs = loc.get('refs')
    pixels = np.array([loc['width'],loc['height']])
    directions,frames = {},{}
    for key,hand in candidates.items():
        p = np.asarray(hand['world'],float)
        frame = np.asarray(hand['frame'],float)
        v = np.diff(p[1:].reshape(5,4,3),axis=1).reshape(-1,3)@frame
        directions[key] = v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
        frames[key] = frame
    for key,hand in candidates.items():
        xy = np.array(hand['landmarks'])*pixels
        errors = []
        if refs is not None:
            dist = np.linalg.norm(xy-np.asarray(refs),axis=1)/span
            confidence = np.asarray(loc['scores'])
            for ids in ([0,5,9,13,17],[1,2,3,4,6,7,8,10,11,12,14,15,16,18,19,20]):
                ok = [i for i in ids if confidence[i]>=.45]
                if len(ok)>=3:
                    errors.append(float(np.average(np.minimum(dist[ok],.5),weights=confidence[ok])))
        peers = [k for k in candidates if k!=key]
        palm = [np.degrees(np.arccos(np.clip((np.trace(frames[key].T@frames[k])-1)/2,-1,1))) for k in peers]
        fingers = [np.degrees(np.arccos(np.clip((directions[key]*directions[k]).sum(axis=1),-1,1))).mean() for k in peers]
        # Texture augmentation shares the HaMeR estimator. Give each family
        # one vote and require a compatible normal across families when available.
        independent = [i for i,k in enumerate(peers) if (k=='WILOR')!=(key=='WILOR')]
        check = independent or list(range(len(peers)))
        normals = [float(frames[key][:,2]@frames[k][:,2]) for k in peers]
        supported = any(normals[i]>.5 and palm[i]<=65 and fingers[i]<=45 for i in check)
        pa = float(np.mean([palm[i] for i in check])) if check else 0.
        fi = float(np.mean([fingers[i] for i in check])) if check else 0.
        error = float(np.mean(errors)) if errors else None
        cost = (error or 0.)+.0005*min(pa,90)+.001*min(fi,60)
        score[key]=dict(reference_error=error,palm_disagreement_deg=pa,
                        independent_peer=bool(independent),supported=bool(supported),
                        finger_disagreement_deg=fi,score=cost)
    eligible = [k for k,v in score.items() if v['supported']]
    if not eligible:
        return None,score
    best=min(eligible,key=lambda k:score[k]['score'])
    if 'HAMER_TEXTURE' in eligible and score[best]['score']+.01>=score['HAMER_TEXTURE']['score']:
        best='HAMER_TEXTURE'
    return best,score


def anatomy_peers(chosen,candidates,best,scores):
    return {key:{field:alt[field] for field in ('frame','source_rest_palm','bone_frames','world')}
                for key,alt in candidates.items() if key!=best and alt.get('native_source')=='MANO'
                and scores[key]['supported'] and np.dot(np.asarray(chosen['frame'])[:,2],np.asarray(alt['frame'])[:,2])>.7}


def joint_crops(candidates, banks, loc):
    """Compare intact MANO predictions to the other family across crop scales."""
    import copy
    proposed = dict(candidates)
    details = {}
    for mode, hand in candidates.items():
        options = banks.get(mode, [])
        peers = [(k, rows) for k, rows in banks.items() if k in candidates and rows
                 and (k=='WILOR') != (mode=='WILOR')]
        selection = hand.get('crop_selection')
        if len(options)<2 or not peers or not selection:
            continue
        def cost(option):
            # Median within each model prevents a single lucky crop from winning.
            values = []
            for key,rows in peers:
                scores = [rank_hands({mode:option,key:other},loc)[1][mode] for _,other in rows]
                if sum(v['supported'] for v in scores)*2 <= len(rows):
                    continue
                if scores[0]['reference_error'] is None:
                    continue
                values.append(float(np.median([v['score'] for v in scores])))
            return float(np.mean(values)) if values else None
        costs = {i:cost(option) for i,option in options}
        current = selection['chosen']
        valid = [i for i,v in costs.items() if v is not None]
        details[mode] = dict(start=current,costs=costs,chosen=current)
        if not valid:
            continue
        best = min(valid,key=costs.get)
        if best==current or (costs.get(current) is not None and costs[best]+max(.005,.03*costs[current])>=costs[current]):
            continue
        # Whole-body landmarks can be displaced by occlusion. Require a
        # measurable gain on reliable, non-overlapping fingertips as well.
        records = selection['candidates']
        before = records[current].get('reference')
        after = records[best].get('reference')
        if not before or not after or before['error']-after['error'] < .005:
            continue
        candidate = copy.deepcopy(dict(options)[best])
        candidate['crop_selection'] = dict(selection,chosen=best,reason='cross_family_crop_consensus')
        proposed[mode] = candidate
        details[mode]['chosen'] = best
    old, before = rank_hands(candidates,loc)
    new, after = rank_hands(proposed,loc)
    # Keep the original model group when the joint result loses support.
    if old is None or new is None or after[new]['score']>before[old]['score']+.002:
        return candidates,dict(applied=False,models=details)
    return proposed,dict(applied=any(proposed[k] is not h for k,h in candidates.items()),models=details)


def review_hands(base,runtime,stage,session_factory=None,deep=False):
    import copy
    try:from . import hand3d
    except ImportError:import hand3d
    result=copy.deepcopy(base)
    models={}
    banks={}
    for mode in ('HAMER','HAMER_TEXTURE','WILOR'):
        stage('双手多尺度复核 · '+mode)
        session=None
        try:
            state=hand3d.readiness(runtime,mode)
            if not state['ready']:
                raise ValueError('缺少：'+'、'.join(state['missing']))
            session=(session_factory or hand3d.Session)(runtime,screenshot_precision=True)
            if deep:session.review_variants=banks.setdefault(mode,{})
            session.original_image=base['image'].get('original_path')
            models[mode]=hand3d.refine(base,mode,session)
        except Exception as exc:
            models[mode]=(None,{side:dict(adopted=False,reason=str(exc)[:200]) for side in 'LR'})
        finally:
            if session:session.close()
    reports={}
    for side in 'LR':
        candidates={}
        diagnostics={}
        for mode,(doc,rows) in models.items():
            info=rows.get(side,{})
            if info.get('adopted'):
                candidates[mode]=doc['orientation']['hands'][side]
            else:
                diagnostics[mode]=dict(rejected=info.get('reason','缺少有效结果'))
        if not candidates:
            reports[side]=dict(adopted=False,backend='MULTI',reason='没有通过检查的手部候选',candidates=diagnostics)
            continue
        loc=hand3d.hand_box(base,side)
        if deep:
            candidates,review=joint_crops(candidates,{k:v.get(side,[]) for k,v in banks.items()},loc)
            for mode,hand in candidates.items():
                doc,rows=models[mode]
                doc['orientation']['hands'][side]=hand
                rows[side].update(crop_selection=hand.get('crop_selection'),confidence=hand['confidence'],
                                  localization=hand['localization'],deep_review=review,
                                  reprojection_error=hand.get('reprojection_error'))
        best,scores=rank_hands(candidates,loc)
        diagnostics.update(scores)
        if best is None:
            reports[side]=dict(adopted=False,backend='MULTI',attempted=True,needs_review=True,
                reason='仅一个模型可用或模型分歧过大，保留原观测。可手动选用候选',candidates=diagnostics)
            continue
        chosen=copy.deepcopy(candidates[best])
        if chosen.get('native_source')=='MANO':
            chosen['anatomy_peers']=anatomy_peers(chosen,candidates,best,scores)
        result.setdefault('orientation',{}).setdefault('hands',{})[side]=chosen
        reports[side]=dict(models[best][1][side],candidates=diagnostics,attempted=True,
            needs_review=not scores[best]["independent_peer"] or scores[best]['palm_disagreement_deg']>35 or
                         scores[best]['finger_disagreement_deg']>25 or scores[best]['reference_error'] is None or scores[best]['reference_error']>.25)
    return result,reports,models


def save_choices(result,models,report,output):
    """Keep reviewed alternatives compatible with the existing component picker."""
    import copy
    try:from . import worker,worker_hand3d
    except ImportError:import worker,worker_hand3d
    directory=output.with_suffix('.hands')
    directory.mkdir()
    documents={}
    details={}
    paths={}
    for mode,(doc,rows) in models.items():
        if not doc or not any(info.get('adopted') for info in rows.values()):
            continue
        candidate=copy.deepcopy(result)
        for side,info in rows.items():
            if info.get('adopted'):
                candidate['orientation']['hands'][side]=doc['orientation']['hands'][side]
        candidate['hand_refinement']=dict(backend=mode,hands=rows,body_preserved=True)
        path=directory/(mode.lower()+'.json')
        worker.write_json(path,candidate)
        documents[mode]=candidate
        details[mode]=rows
        paths[mode]=str(path)
    if paths:
        report['candidates']=paths
        html=directory/'compare.html'
        worker_hand3d.preview(result,documents,details,html)
        report['comparison_html']=str(html)
        result['precision_report']['comparison_html']=str(html)
