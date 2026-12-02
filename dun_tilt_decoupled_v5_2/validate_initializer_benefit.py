"""Analyze every unfolding stage on supervised synthetic sequence lists."""
import argparse,csv,json,time
from dataclasses import fields,asdict
from pathlib import Path
import numpy as np
import torch
from dun_tilt.model import DUNTilt,DUNTiltConfig,FLOW_DIRECTION,load_dun_tilt_state_dict_compatible,warp_sequence
from dun_tilt.dun_tilt_test_partial import TiltTestDataset
from dun_tilt.losses import ssim
from dun_tilt.infer import save_image

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt'));
    p.add_argument('--test_list',type=Path, default=Path('/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/test.txt'))
    p.add_argument('--output_dir',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Init_analyze/benefit'))
    p.add_argument('--device',default='auto');p.add_argument('--weights',choices=['auto','model','ema'],default='auto')
    p.add_argument('--clip_len',type=int,default=5);p.add_argument('--crop_size',type=int,default=256)
    p.add_argument('--max_samples',type=int,default=1000);p.add_argument('--save_samples',type=int,default=3)
    p.add_argument('--metric_frames',choices=['all','valid'],default='all')
    p.add_argument('--path_prefix_old',default='');p.add_argument('--path_prefix_new',default='')
    p.add_argument('--log_every',type=int,default=5);p.add_argument('--skip_plots',action='store_true')
    p.add_argument('--sample_start',type=int,default=0)
    p.add_argument('--blur_sigmas',nargs='+',type=float,default=[.3,.6,1.])
    p.add_argument('--random_repeats',type=int,default=5)
    p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args()
    if a.sample_start<0 or a.random_repeats<1 or a.bootstrap<100 or any(v<=0 for v in a.blur_sigmas):p.error('Invalid control settings')
    if a.clip_len<5 or a.crop_size<0 or a.max_samples<0 or a.save_samples<0 or a.log_every<1:p.error('Invalid sizes or counts')
    device=torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    try:ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    except TypeError:ck=torch.load(a.checkpoint,map_location='cpu')
    if ck.get('flow_direction')!=FLOW_DIRECTION:raise ValueError('Checkpoint flow direction mismatch')
    args=ck.get('args',{});args=args if isinstance(args,dict) else vars(args)
    saved=ck.get('model_config',{});saved=saved if isinstance(saved,dict) else vars(saved)
    cfg=DUNTiltConfig(**{f.name:saved.get(f.name,args.get(f.name,f.default)) for f in fields(DUNTiltConfig)})
    use_ema=a.weights=='ema' or (a.weights=='auto' and ck.get('ema_model') is not None)
    if use_ema and ck.get('ema_model') is None:raise ValueError('No EMA weights')
    model=DUNTilt(cfg).to(device).eval()
    load_dun_tilt_state_dict_compatible(model,ck['ema_model'] if use_ema else ck['model'])
    ds=TiltTestDataset(str(a.test_list),clip_len=a.clip_len,crop_size=a.crop_size,
        path_prefix_old=a.path_prefix_old,path_prefix_new=a.path_prefix_new,
        sample_start=a.sample_start,max_samples=a.max_samples)
    if not len(ds):raise ValueError('Empty dataset')
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True);rows=[];times=[]
    def mean_mask(v,mask):
        mask=mask.expand_as(v);den=mask.sum()
        return float((v*mask).sum()/den) if den>0 else None
    if len(ds)<2:raise ValueError('Need at least two samples for mismatched-flow control')
    sl=slice(2,-2) if a.metric_frames=='valid' else slice(None)
    def blur(x,sigma):
        radius=max(1,int(np.ceil(4*sigma)));v=torch.arange(-radius,radius+1,device=x.device,dtype=x.dtype)
        kernel=torch.exp(-v.square()/(2*sigma*sigma));kernel/=kernel.sum()
        b,t,c,h,w=x.shape;flat=x.reshape(b*t,c,h,w)
        z=torch.nn.functional.conv2d(torch.nn.functional.pad(flat,(radius,radius,0,0),mode='replicate'),kernel[None,None,None,:].expand(c,1,1,-1),groups=c)
        z=torch.nn.functional.conv2d(torch.nn.functional.pad(z,(0,0,radius,radius),mode='replicate'),kernel[None,None,:,None].expand(c,1,-1,1),groups=c)
        return z.reshape_as(x)
    def inside(flow):
        h,w=flow.shape[-2:];yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        return ((xx+flow[:,:,0]>=0)&(xx+flow[:,:,0]<=w-1)&(yy+flow[:,:,1]>=0)&(yy+flow[:,:,1]<=h-1))[:,:,None]
    def masked_ssim(x,gt,mask):
        b,t,c,h,w=x.shape;xx=x.reshape(b*t,c,h,w);yy=gt.reshape(b*t,c,h,w)
        pool=lambda v:torch.nn.functional.avg_pool2d(v,7,1,3)
        mx,my=pool(xx),pool(yy);vx=pool(xx*xx)-mx*mx;vy=pool(yy*yy)-my*my;cov=pool(xx*yy)-mx*my
        score=((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2)+1e-8)
        # Only windows entirely inside the common mask are evaluated.
        mm=mask.reshape(b*t,1,h,w);valid_windows=pool(mm)>=1-1e-6
        return mean_mask(score,valid_windows)
    records=[];manifest=[]
    with torch.inference_mode():
        for i in range(len(ds)):
            sample=ds[i]
            if 'flow' not in sample:raise ValueError('Triplet list with GT flow required')
            y=sample['degraded'][None].to(device);gt=sample['clean'][None].to(device);fg=sample['flow'][None].to(device)
            pred=model.flow_init(y);bias=pred.mean((-2,-1),keepdim=True).expand_as(pred)
            other=ds[(i+len(ds)//2)%len(ds)]['degraded'][None].to(device)
            if other.shape!=y.shape:raise ValueError('Use identical crop sizes for mismatched control')
            mismatch=model.flow_init(other)
            flows=dict(zero=torch.zeros_like(pred),full=pred,uniform=bias,local=pred-bias,mismatched=mismatch,oracle=fg)
            # Spatially relocate the same predicted field: exact component histogram and most local smoothness retained.
            for rep in range(a.random_repeats):
                rng=np.random.default_rng(3407+i*1009+rep);h,w=pred.shape[-2:]
                dy=int(rng.integers(max(1,h//4),max(2,3*h//4)));dx=int(rng.integers(max(1,w//4),max(2,3*w//4)))
                flows[f'random_roll_{rep}']=torch.roll(pred,(dy,dx),(-2,-1))
            images={'input':y};common=torch.ones_like(y[:,:,:1])
            for name,flow in flows.items():
                inv=model._invert(flow);images[name]=warp_sequence(y,inv);common*=inside(inv)
            for sigma in a.blur_sigmas:images[f'blur_{sigma:g}']=blur(y,sigma)
            # Same interior region for all conditions; extra border covers blur kernels/SSIM windows.
            margin=max(4,int(np.ceil(4*max(a.blur_sigmas))))
            if min(y.shape[-2:])<=2*margin:raise ValueError('Crop too small')
            common[...,:margin,:]=0;common[...,-margin:,:]=0;common[...,:,:margin]=0;common[...,:,-margin:]=0
            mask=common[:,sl];truth=gt[:,sl]
            for name,x in images.items():
                xx=x[:,sl];per_frame=[]
                for t in range(xx.shape[1]):
                    mse=mean_mask((xx[:,t:t+1]-truth[:,t:t+1]).square(),mask[:,t:t+1])
                    if mse is not None:per_frame.append(-10*np.log10(max(mse,1e-10)))
                epe=None
                if name in flows:epe=mean_mask((flows[name]-fg).square().sum(2,keepdim=True).sqrt()[:,sl],torch.ones_like(mask))
                # Gradient energy is a sharpness diagnostic, not an edge-width metric or fidelity proof.
                gx=xx[...,1:]-xx[...,:-1];gy=xx[...,1:,:]-xx[...,:-1,:]
                vx=mask[...,1:]*mask[...,:-1];vy=mask[...,1:,:]*mask[...,:-1,:]
                sharp_x=mean_mask(gx.square(),vx);sharp_y=mean_mask(gy.square(),vy)
                records.append(dict(sample_id=sample['sample_id'],condition=name,
                    psnr_db=float(np.mean(per_frame)) if per_frame else None,ssim=masked_ssim(xx,truth,mask),
                    gradient_energy=sharp_x+sharp_y if sharp_x is not None and sharp_y is not None else None,
                    flow_epe_px=epe,common_valid_fraction=float(mask.mean())))
                if i<a.save_samples:
                    folder=out/'samples'/f'{i:05d}';folder.mkdir(parents=True,exist_ok=True)
                    save_image(x[0,a.clip_len//2],folder/(name+'.png'))
            original,line=ds.samples[i];cleanpaths,ypaths,fpaths=ds._parse(line);start=(len(cleanpaths)-a.clip_len)//2
            manifest.append(dict(sample_id=sample['sample_id'],dataset_index=original,clip_start=start,
                degraded_paths=ypaths[start:start+a.clip_len],crop_size=a.crop_size,metric_frames=a.metric_frames))
            if i==0 or (i+1)%a.log_every==0:print(f'{i+1}/{len(ds)} controls; common coverage={float(mask.mean()):.3f}',flush=True)
    with (out/'control_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    groups={}
    for r in records:groups.setdefault(r['sample_id'],{})[r['condition']]=r
    summary=dict(args=vars(a),weights='ema' if use_ema else 'model',samples=len(ds),conditions={},paired_comparisons={})
    for name in images:
        rr=[r for r in records if r['condition']==name];summary['conditions'][name]={}
        for metric in ('psnr_db','ssim','gradient_energy','flow_epe_px','common_valid_fraction'):
            values=[r[metric] for r in rr if r[metric] is not None and np.isfinite(r[metric])]
            summary['conditions'][name][metric]=dict(mean=float(np.mean(values)) if values else None,n=len(values))
        if name=='full':continue
        summary['paired_comparisons'][name]={}
        for metric in ('psnr_db','ssim'):
            d=np.array([g['full'][metric]-g[name][metric] for g in groups.values() if g['full'][metric] is not None and g[name][metric] is not None])
            rng=np.random.default_rng(3407);boot=[float(rng.choice(d,len(d),replace=True).mean()) for _ in range(a.bootstrap)] if len(d) else []
            summary['paired_comparisons'][name][metric]=dict(full_minus_control=float(d.mean()) if len(d) else None,
                ci95=np.quantile(boot,[.025,.975]).tolist() if boot else None,n=len(d))
    summary['notes']='Masked common-region PSNR and window7 SSIM, different from unmasked main benchmark. Bootstrap resamples selected sequence rows; correlated/overlapping rows require higher-level scene clustering. Random control rolls prediction spatially, not independent turbulence. Mismatch uses distant row, not verified different scene. Oracle is diagnostic, not guaranteed upper bound. No automatic causal verdict.'
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    (out/'selected_samples.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Saved control_metrics.csv and summary.json',flush=True)
if __name__=='__main__':main()
