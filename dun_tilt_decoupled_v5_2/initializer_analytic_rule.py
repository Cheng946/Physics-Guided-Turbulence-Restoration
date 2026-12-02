"""Fit an interpretable initializer surrogate, then replace flow_init at inference."""
import argparse,csv,json,math,hashlib,time
from pathlib import Path
from dataclasses import fields,asdict
import torch
import torch.nn.functional as F
from dun_tilt.model import (DUNTilt,DUNTiltConfig,FLOW_DIRECTION,
    load_dun_tilt_state_dict_compatible,warp_sequence,spatial_gradients)
from dun_tilt.losses import ssim
from aligned_analysis_data import AlignedAnalysisDataset


def blur(x):
    shape=x.shape
    return F.avg_pool2d(F.pad(x.reshape(-1,2,*shape[-2:]),(2,2,2,2),mode='replicate'),5,1).reshape(shape)


def registration(y,iterations=12,alpha=0.05,max_flow=24.):
    """Coarse-to-fine linearized brightness registration to temporal median.
    Direction: degraded pixel q samples reference at q+F(q).
    Fixed Horn-Schunck-style incremental iterations; no learned weights.
    """
    b,t,c,h,w=y.shape
    ref=y.median(dim=1,keepdim=True).values.mean(2,keepdim=True).expand(b,t,1,h,w)
    obs=y.mean(2,keepdim=True)
    flow=None
    for factor in (0.25,0.5,1.):
        hh=max(8,round(h*factor)); ww=max(8,round(w*factor))
        def resize(z):return F.interpolate(z.reshape(b*t,z.shape[2],h,w),size=(hh,ww),mode='bilinear',align_corners=False).reshape(b,t,z.shape[2],hh,ww)
        r,im=resize(ref),resize(obs)
        if flow is None:flow=y.new_zeros(b,t,2,hh,ww)
        else:
            oh,ow=flow.shape[-2:]
            flow=F.interpolate(flow.reshape(b*t,2,oh,ow),size=(hh,ww),mode='bilinear',align_corners=False).reshape(b,t,2,hh,ww)
            flow=flow*flow.new_tensor([ww/ow,hh/oh]).view(1,1,2,1,1)
        # Re-linearize at each outer warp; regularize incremental field by local averaging.
        for _ in range(3):
            gx,gy=spatial_gradients(r)
            ix,iy=warp_sequence(gx,flow),warp_sequence(gy,flow)
            residual=warp_sequence(r,flow)-im
            delta=torch.zeros_like(flow)
            for _ in range(iterations):
                shape=delta.shape
                avg=F.avg_pool2d(F.pad(delta.reshape(b*t,2,hh,ww),(1,1,1,1),mode='replicate'),3,1).reshape(shape)
                term=(residual+ix*avg[:,:,0:1]+iy*avg[:,:,1:2])/(alpha**2+ix.square()+iy.square())
                delta=torch.cat((avg[:,:,0:1]-ix*term,avg[:,:,1:2]-iy*term),2)
            flow=(flow+delta.clamp(-2,2)).clamp(-max_flow,max_flow)
    return flow


def surrogate(y,rule,max_flow):
    reg=registration(y,rule['iterations'],rule['alpha'],max_flow)
    smooth=blur(reg)
    coef=rule['coefficients']
    raw=y.new_tensor(coef[:2]).view(1,1,2,1,1)+coef[2]*reg+coef[3]*smooth
    return raw.clamp(-max_flow,max_flow),reg,smooth


def design(reg,smooth):
    # Four scalar coefficients: bx, by, shared registration a, shared smoothing c.
    r=reg.permute(0,1,3,4,2).reshape(-1,2).double()
    s=smooth.permute(0,1,3,4,2).reshape(-1,2).double()
    a=torch.zeros((r.numel(),4),device=r.device,dtype=torch.float64)
    a[0::2,0]=1;a[1::2,1]=1
    a[:,2]=r.reshape(-1);a[:,3]=s.reshape(-1)
    return a


def dump_csv(path,rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def vector_scores(pred,target):
    e=(pred-target).square().sum(2).sqrt()
    pm=pred.mean((-2,-1));tm=target.mean((-2,-1))
    local=pred-pm[...,None,None];tl=target-tm[...,None,None]
    dot=(pred*target).sum(2); norms=pred.square().sum(2).sqrt()*target.square().sum(2).sqrt()
    valid=norms>1e-8
    return dict(flow_distance_px=float(e.mean()),
        uniform_distance_px=float((pm-tm).square().sum(2).sqrt().mean()),
        local_distance_px=float((local-tl).square().sum(2).sqrt().mean()),
        local_relative_l2=float((local-tl).double().square().sum().sqrt()/tl.double().square().sum().sqrt().clamp_min(1e-12)),
        relative_l2=float((pred-target).double().square().sum().sqrt()/target.double().square().sum().sqrt().clamp_min(1e-12)),
        cosine=float((dot[valid]/norms[valid]).mean()) if valid.any() else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['fit','evaluate'],default='evaluate')
    p.add_argument('--checkpoint',type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt'))
    # p.add_argument('--data_list',type=Path,default=Path("/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/train.txt"),help='fit: training/calibration list; evaluate: held-out validation/test list')
    p.add_argument('--data_list', type=Path, default=Path("/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/test.txt"),
                   help='fit: training/calibration list; evaluate: held-out validation/test list')
    p.add_argument('--rule',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Ablation_study/Init/rule.json'))
    p.add_argument('--output_dir',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Ablation_study/Init'))
    p.add_argument('--weights',choices=['auto','model','ema'],default='ema')
    p.add_argument('--device',default='auto')
    p.add_argument('--clip_len',type=int,default=5);p.add_argument('--crop_size',type=int,default=256)
    p.add_argument('--max_samples',type=int,default=100000);p.add_argument('--sample_start',type=int,default=0)
    p.add_argument('--list_format',choices=['auto','clean_degraded','clean_degraded_flow'],default='auto')
    p.add_argument('--path_prefix_old',default='');p.add_argument('--path_prefix_new',default='')
    p.add_argument('--iterations',type=int,default=12);p.add_argument('--alpha',type=float,default=.05)
    p.add_argument('--ridge',type=float,default=1e-4);p.add_argument('--fit_stride',type=int,default=8)
    p.add_argument('--log_every',type=int,default=5);p.add_argument('--cpu_threads',type=int,default=4)
    a=p.parse_args()
    if min(a.clip_len,a.iterations,a.fit_stride,a.log_every,a.cpu_threads)<1 or a.alpha<=0 or a.ridge<0 or min(a.sample_start,a.max_samples,a.crop_size)<0:p.error('Invalid sizes/solver parameters')
    torch.set_num_threads(a.cpu_threads)
    device=torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    try:ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    except TypeError:ck=torch.load(a.checkpoint,map_location='cpu')
    if ck.get('flow_direction')!=FLOW_DIRECTION:raise ValueError('Checkpoint flow direction mismatch')
    saved=ck.get('model_config',{});saved=saved if isinstance(saved,dict) else vars(saved)
    args=ck.get('args',{});args=args if isinstance(args,dict) else vars(args)
    cfg=DUNTiltConfig(**{f.name:saved.get(f.name,args.get(f.name,f.default)) for f in fields(DUNTiltConfig)})
    ema=a.weights=='ema' or (a.weights=='auto' and ck.get('ema_model') is not None)
    state=ck.get('ema_model') if ema else ck.get('model')
    if state is None:raise ValueError('Weights unavailable')
    model=DUNTilt(cfg).to(device).eval();load_dun_tilt_state_dict_compatible(model,state)
    # Fingerprint initializer weights, not machine-specific checkpoint path.
    digest=hashlib.sha256()
    for name,tensor in sorted(model.flow_init.state_dict().items()):
        digest.update(name.encode());digest.update(tensor.cpu().contiguous().numpy().tobytes())
    fingerprint=digest.hexdigest()
    ds=AlignedAnalysisDataset(str(a.data_list),clip_len=a.clip_len,crop_size=a.crop_size,list_format=a.list_format,
        path_prefix_old=a.path_prefix_old,path_prefix_new=a.path_prefix_new,sample_start=a.sample_start,max_samples=a.max_samples)
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    ds.save_manifest(out/f'{a.mode}_selected_samples.json','all')
    manifest=json.loads((out/f'{a.mode}_selected_samples.json').read_text(encoding='utf-8'))
    paths=sorted({str(Path(path).as_posix()) for r in manifest for path in r['degraded_paths']})
    if a.mode=='evaluate':
        rule=json.loads(a.rule.read_text(encoding='utf-8'))
        if fingerprint!=rule['initializer_sha256']:raise ValueError('Rule was fitted to different initializer weights')
        if a.clip_len!=rule['clip_len'] or a.crop_size!=rule['crop_size']:raise ValueError('Use same clip_len/crop_size as calibration')
        if set(paths)&set(rule['fit_degraded_paths']):raise ValueError('Calibration/evaluation frame overlap: use held-out sequences')
    else:rule=dict(iterations=a.iterations,alpha=a.alpha,coefficients=[0.,0.,1.,0.])
    gram=torch.zeros(4,4,device=device,dtype=torch.float64);rhs=torch.zeros(4,device=device,dtype=torch.float64)
    sums=torch.zeros(2,device=device,dtype=torch.float64);count=0;rows=[];start=time.perf_counter()
    with torch.inference_mode():
        for i in range(len(ds)):
            item=ds[i];y=item['degraded'][None].to(device);teacher=model.flow_init(y)
            analytic,reg,smooth=surrogate(y,rule,cfg.max_flow)
            if not torch.isfinite(reg).all():raise ValueError('Nonfinite registration')
            if a.mode=='fit':
                st=a.fit_stride
                mat=design(reg[...,::st,::st],smooth[...,::st,::st])
                target=teacher[...,::st,::st].permute(0,1,3,4,2).reshape(-1).double()
                gram+=mat.T@mat;rhs+=mat.T@target
                sums+=teacher.double().sum((0,1,3,4));count+=teacher.shape[0]*teacher.shape[1]*teacher.shape[3]*teacher.shape[4]
            else:
                gt=item['flow'][None].to(device);clean=item['clean'][None].to(device)
                bias=y.new_tensor(rule['bias_only']).view(1,1,2,1,1).expand_as(teacher)
                for name,f0 in [('original',teacher),('zero',torch.zeros_like(teacher)),('bias_only',bias),('analytic',analytic)]:
                    r=dict(sample_id=item['sample_id'],variant=name)
                    r.update({'teacher_'+k:v for k,v in vector_scores(f0,teacher).items()})
                    r['initial_epe_px']=vector_scores(f0,gt)['flow_distance_px']
                    initial=warp_sequence(y,model._invert(f0))
                    r['initial_psnr_db']=float((-10*torch.log10((initial-clean).square().mean((2,3,4)).clamp_min(1e-12))).mean())
                    # Replace only initializer output. Original inverse/image initialization and six stages stay intact.
                    hook=model.flow_init.register_forward_hook(lambda module,inputs,output,f=f0:f)
                    try:result=model(y,return_all=False)
                    finally:hook.remove()
                    image=result['restored']
                    r['final_psnr_db']=float((-10*torch.log10((image-clean).square().mean((2,3,4)).clamp_min(1e-12))).mean())
                    r['final_ssim_window7']=float(ssim(image,clean))
                    r['final_epe_px']=vector_scores(result['flow'],gt)['flow_distance_px'];rows.append(r)
                dump_csv(out/'replacement_metrics.csv',rows)
            if i==0 or (i+1)%a.log_every==0 or i+1==len(ds):print(f'{a.mode} {i+1}/{len(ds)}; elapsed={time.perf_counter()-start:.1f}s',flush=True)
    if a.mode=='fit':
        scale=gram.diag().clamp_min(1e-12).sqrt()
        normalized=gram/(scale[:,None]*scale[None,:])
        reg_matrix=torch.diag(gram.new_tensor([0.,0.,a.ridge,a.ridge]))
        coefficients=torch.linalg.solve(normalized+reg_matrix+torch.eye(4,device=device,dtype=torch.float64)*1e-12,rhs/scale)/scale
        rule.update(coefficients=coefficients.cpu().tolist(),bias_only=(sums/count).cpu().tolist(),
            initializer_sha256=fingerprint,clip_len=a.clip_len,crop_size=a.crop_size,fit_degraded_paths=paths,
            fit_args=vars(a),model_config=asdict(cfg),weights='ema' if ema else 'model',
            formula='clamp(b_xy + a*registration + c*box5(registration), -max_flow,+max_flow)',
            fitting='least squares to teacher outputs BEFORE final clamp, normalized-column ridge; inspect held-out error AFTER clamp; no GT used for fitting')
        a.rule.parent.mkdir(parents=True,exist_ok=True);a.rule.write_text(json.dumps(rule,indent=2,default=str),encoding='utf-8')
        print(f'Rule saved: {a.rule.resolve()}; [bx,by,a,c]={rule["coefficients"]}',flush=True)
    else:
        summary=[]
        for name in ['original','zero','bias_only','analytic']:
            group=[r for r in rows if r['variant']==name];r=dict(variant=name,samples=len(group))
            for key in group[0]:
                if key in ('sample_id','variant'):continue
                vals=[v[key] for v in group if v[key] is not None];r[key]=sum(vals)/len(vals) if vals else None
            summary.append(r)
        dump_csv(out/'replacement_summary.csv',summary)
        (out/'summary.json').write_text(json.dumps(dict(args=vars(a),rule=rule,results=summary,
            protocol='Frozen-network replacement; all clip frames, benchmark center crop, full-crop EPE, sample macro averages; no LPIPS; same-source disjointness requires user to supply independent sequence lists'),indent=2,default=str),encoding='utf-8')
    print('Done',flush=True)

if __name__=='__main__':main()
