"""Fit stage-wise analytic surrogates for flow_prox and evaluate frozen replacements."""
import argparse,json,time,hashlib
from pathlib import Path
from dataclasses import fields,asdict
import torch
import torch.nn.functional as F
from dun_tilt.model import (DUNTilt,DUNTiltConfig,FLOW_DIRECTION,load_dun_tilt_state_dict_compatible,
    btc_to_bcthw,bcthw_to_btc,bounded_positive_scale,bounded_pixel_update)
from dun_tilt.losses import ssim
from aligned_analysis_data import AlignedAnalysisDataset
from initializer_analytic_rule import dump_csv,vector_scores


def basis(features,alpha):
    z=bcthw_to_btc(features)
    # Exact bundled model feature layout: Y3,Yhat3,cycle3,residual3,gx1,gy1,Fdc2,...
    flow=z[:,:,14:16];shape=flow.shape
    smooth=F.avg_pool2d(F.pad(flow.reshape(-1,2,*shape[-2:]),(2,2,2,2),mode='replicate'),5,1).reshape(shape)
    residual=z[:,:,9:12].mean(2,keepdim=True);gx=z[:,:,12:13];gy=z[:,:,13:14]
    photo=-torch.cat((gx,gy),2)*residual/(alpha**2+gx.square()+gy.square())
    photo=photo.clamp(-4,4)
    temporal=flow.mean(1,keepdim=True)-flow
    bx=torch.zeros_like(flow);bx[:,:,0]=1
    by=torch.zeros_like(flow);by[:,:,1]=1
    return torch.stack((bx,by,smooth-flow,-flow,photo,temporal),-1)


def proposal(features,coeff,alpha):
    b=basis(features,alpha)
    raw=(b*b.new_tensor(coeff)).sum(-1)
    return btc_to_bcthw(raw)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['fit','evaluate'],default='evaluate')
    p.add_argument('--checkpoint',type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt'));
    p.add_argument('--data_list',type=Path,default=Path("/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/test.txt"))
    p.add_argument('--rule',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Ablation_study/Display/rule.json'))
    p.add_argument('--output_dir',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Ablation_study/Display'))
    p.add_argument('--weights',choices=['auto','model','ema'],default='auto');p.add_argument('--device',default='auto')
    p.add_argument('--clip_len',type=int,default=5);p.add_argument('--crop_size',type=int,default=256)
    p.add_argument('--max_samples',type=int,default=100000);p.add_argument('--sample_start',type=int,default=0)
    p.add_argument('--list_format',choices=['auto','clean_degraded','clean_degraded_flow'],default='auto')
    p.add_argument('--path_prefix_old',default='');p.add_argument('--path_prefix_new',default='')
    p.add_argument('--fit_stride',type=int,default=8);p.add_argument('--ridge',type=float,default=1e-4)
    p.add_argument('--photo_alpha',type=float,default=.05);p.add_argument('--log_every',type=int,default=5)
    p.add_argument('--cpu_threads',type=int,default=4)
    a=p.parse_args()
    if min(a.clip_len,a.fit_stride,a.log_every,a.cpu_threads)<1 or a.photo_alpha<=0 or a.ridge<0 or min(a.max_samples,a.sample_start,a.crop_size)<0:p.error('Invalid parameters')
    torch.set_num_threads(a.cpu_threads)
    device=torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    try:ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    except TypeError:ck=torch.load(a.checkpoint,map_location='cpu')
    if ck.get('flow_direction')!=FLOW_DIRECTION:raise ValueError('Flow direction mismatch')
    args=ck.get('args',{});args=args if isinstance(args,dict) else vars(args)
    saved=ck.get('model_config',{});saved=saved if isinstance(saved,dict) else vars(saved)
    cfg=DUNTiltConfig(**{f.name:saved.get(f.name,args.get(f.name,f.default)) for f in fields(DUNTiltConfig)})
    ema=a.weights=='ema' or (a.weights=='auto' and ck.get('ema_model') is not None)
    state=ck.get('ema_model') if ema else ck.get('model')
    if state is None:raise ValueError('Requested weights unavailable')
    model=DUNTilt(cfg).to(device).eval();load_dun_tilt_state_dict_compatible(model,state)
    digest=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):digest.update(name.encode());digest.update(t.cpu().contiguous().numpy().tobytes())
    fingerprint=digest.hexdigest()
    ds=AlignedAnalysisDataset(str(a.data_list),clip_len=a.clip_len,crop_size=a.crop_size,list_format=a.list_format,
        path_prefix_old=a.path_prefix_old,path_prefix_new=a.path_prefix_new,sample_start=a.sample_start,max_samples=a.max_samples)
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    ds.save_manifest(out/f'{a.mode}_selected_samples.json','all')
    manifest=json.loads((out/f'{a.mode}_selected_samples.json').read_text(encoding='utf-8'))
    paths=sorted({str(Path(v).as_posix()) for r in manifest for v in r['degraded_paths']})
    rule=None
    if a.mode=='evaluate':
        rule=json.loads(a.rule.read_text(encoding='utf-8'))
        if rule['model_sha256']!=fingerprint:raise ValueError('Rule/checkpoint mismatch')
        if a.clip_len!=rule['clip_len'] or a.crop_size!=rule['crop_size']:raise ValueError('Calibration clip/crop settings differ')
        if set(paths)&set(rule['fit_degraded_paths']):raise ValueError('Calibration/evaluation frames overlap')
        alpha=rule['photo_alpha']
    else:alpha=a.photo_alpha
    gram=[torch.zeros(6,6,device=device,dtype=torch.float64) for _ in range(cfg.stages)]
    rhs=[torch.zeros(6,device=device,dtype=torch.float64) for _ in range(cfg.stages)]
    rows=[];comparison=[];started=time.perf_counter()
    with torch.inference_mode():
        for i in range(len(ds)):
            sample=ds[i];y=sample['degraded'][None].to(device)
            gt=sample['clean'][None].to(device);fg=sample['flow'][None].to(device)
            variants=['original'] if a.mode=='fit' else ['original','physics_only','bias_only','analytic']
            for variant in variants:
                counter=[0]
                def hook(module,inputs,output):
                    k=counter[0];counter[0]+=1
                    if inputs[0].shape[1]!=28:raise ValueError('Unexpected flow feature layout')
                    if a.mode=='fit':
                        st=a.fit_stride
                        mat=basis(inputs[0],alpha)[...,::st,::st,:].reshape(-1,6).double()
                        target=bcthw_to_btc(output)[...,::st,::st].reshape(-1).double()
                        gram[k].add_(mat.T@mat);rhs[k].add_(mat.T@target)
                        return None
                    coeff=rule['coefficients'][k]
                    raw=proposal(inputs[0],coeff,alpha)
                    if variant=='original':
                        scale=bounded_positive_scale(model.raw_flow_prox_scale[k],cfg.unfolding_log_scale)
                        pred=bounded_pixel_update(bcthw_to_btc(raw)*scale,cfg.max_flow_update)
                        teacher=bounded_pixel_update(bcthw_to_btc(output)*scale,cfg.max_flow_update)
                        r=dict(sample_id=sample['sample_id'],stage=k+1)
                        r.update(vector_scores(pred,teacher));comparison.append(r)
                        return None
                    if variant=='physics_only':return torch.zeros_like(output)
                    if variant=='bias_only':
                        bias=output.new_tensor(coeff[:2]).view(1,2,1,1,1)
                        return bias.expand_as(output)
                    return raw
                handles=[m.register_forward_hook(hook) for m in model.flow_prox]
                try:result=model(y,return_all=True)
                finally:
                    for handle in handles:handle.remove()
                if counter[0]!=cfg.stages:raise RuntimeError('Unexpected stage call count')
                if a.mode=='evaluate':
                    for k,(image,flow) in enumerate(zip(result['restored_stages'],result['flow_stages'])):
                        mse=(image-gt).square().mean((2,3,4))
                        rows.append(dict(sample_id=sample['sample_id'],variant=variant,stage=k+1,
                            psnr_db=float((-10*torch.log10(mse.clamp_min(1e-12))).mean()),
                            ssim_window7=float(ssim(image,gt)),epe_px=vector_scores(flow,fg)['flow_distance_px']))
            if a.mode=='evaluate':dump_csv(out/'replacement_metrics.csv',rows);dump_csv(out/'teacher_correction_metrics.csv',comparison)
            if i==0 or (i+1)%a.log_every==0 or i+1==len(ds):print(f'{a.mode} {i+1}/{len(ds)} elapsed={time.perf_counter()-started:.1f}s',flush=True)
    if a.mode=='fit':
        coefficients=[]
        for g,b in zip(gram,rhs):
            scale=g.diag().clamp_min(1e-12).sqrt()
            reg=torch.diag(g.new_tensor([0,0,a.ridge,a.ridge,a.ridge,a.ridge]))
            coef=torch.linalg.solve(g/(scale[:,None]*scale[None,:])+reg+torch.eye(6,device=device,dtype=torch.float64)*1e-12,b/scale)/scale
            coefficients.append(coef.cpu().tolist())
        rule=dict(coefficients=coefficients,basis=['bias_x','bias_y','box5(Fdc)-Fdc','-Fdc','normalized_photometric','temporal_mean(Fdc)-Fdc'],
            photo_alpha=alpha,model_sha256=fingerprint,clip_len=a.clip_len,crop_size=a.crop_size,
            fit_degraded_paths=paths,args=vars(a),model_config=asdict(cfg),weights='ema' if ema else 'model',
            target='raw flow_prox output BEFORE learned scaling and tanh bound; evaluation compares bounded actual corrections on original states')
        a.rule.parent.mkdir(parents=True,exist_ok=True);a.rule.write_text(json.dumps(rule,indent=2,default=str),encoding='utf-8')
        print(f'Rule saved: {a.rule.resolve()}',flush=True)
    else:
        def aggregate(items,keys):
            groups={}
            for r in items:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
            result=[]
            for group,items in groups.items():
                r=dict(zip(keys,group));r['samples']=len(items)
                for key in items[0]:
                    if key in keys or key=='sample_id':continue
                    values=[v[key] for v in items if v[key] is not None]
                    r[key]=sum(values)/len(values) if values else None
                result.append(r)
            return result
        summary=aggregate(rows,['variant','stage']);behavior=aggregate(comparison,['stage'])
        dump_csv(out/'replacement_summary.csv',summary);dump_csv(out/'teacher_correction_summary.csv',behavior)
        (out/'summary.json').write_text(json.dumps(dict(args=vars(a),rule=rule,results=summary,teacher_behavior=behavior,
            protocol='Frozen weights; full crop all frames, sample macro averages; behavior on ORIGINAL trajectory, replacement rolls out all stages; no LPIPS'),indent=2,default=str),encoding='utf-8')
    print('Done',flush=True)

if __name__=='__main__':main()
