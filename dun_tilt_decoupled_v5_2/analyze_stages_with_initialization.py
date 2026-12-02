"""Analyze every unfolding stage on supervised synthetic sequence lists."""
import argparse,csv,json,time
from dataclasses import fields,asdict
from pathlib import Path
import numpy as np
import torch
from dun_tilt.model import DUNTilt,DUNTiltConfig,FLOW_DIRECTION,load_dun_tilt_state_dict_compatible,warp_sequence
from aligned_analysis_data import AlignedAnalysisDataset
from dun_tilt.losses import ssim
from dun_tilt.infer import save_image

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt'));
    p.add_argument('--test_list',type=Path, default=Path('/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/test.txt'))
    p.add_argument('--output_dir',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Stage_analyze'))
    p.add_argument('--device',default='auto');p.add_argument('--weights',choices=['auto','model','ema'],default='auto')
    p.add_argument('--clip_len',type=int,default=5);
    p.add_argument('--crop_size','--test_crop_size',dest='crop_size',type=int,default=256)
    p.add_argument('--max_samples',type=int,default=100000);
    p.add_argument('--save_samples',type=int,default=3)
    p.add_argument('--metric_frames',choices=['all','valid'],default='all')
    p.add_argument('--path_prefix_old',default='');
    p.add_argument('--path_prefix_new',default='')
    p.add_argument('--log_every',type=int,default=5);
    p.add_argument('--skip_plots',action='store_true')
    p.add_argument('--sample_start',type=int,default=0)
    p.add_argument('--list_format',choices=['auto','clean_degraded','clean_degraded_flow'],default='auto')
    a=p.parse_args()
    if a.sample_start<0:p.error('sample_start must be nonnegative')
    if (a.clip_len!=0 and a.clip_len<5) or a.crop_size<0 or a.save_samples<0 or a.log_every<1:p.error('Invalid sizes or counts')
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
    if a.clip_len==0:a.clip_len=int(args.get('clip_len',5))
    if a.clip_len<5:raise ValueError('Analysis requires clip_len>=5')
    ds=AlignedAnalysisDataset(str(a.test_list),clip_len=a.clip_len,crop_size=a.crop_size,
        list_format=a.list_format,path_prefix_old=a.path_prefix_old,path_prefix_new=a.path_prefix_new,
        sample_start=a.sample_start,max_samples=a.max_samples)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    ds.save_manifest(a.output_dir/'selected_samples.json',a.metric_frames)
    if not len(ds):raise ValueError('Empty dataset')
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True);rows=[];times=[]
    def mean_mask(v,mask):
        mask=mask.expand_as(v);den=mask.sum()
        return float((v*mask).sum()/den) if den>0 else None
    with torch.inference_mode(),(out/'stage_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=None
        for i in range(len(ds)):
            sample=ds[i];y=sample['degraded'][None].to(device);gt=sample['clean'][None].to(device)
            fg=sample['flow'][None].to(device);valid=sample['valid_mask'][None].to(device)
            if device.type=='cuda':torch.cuda.synchronize(device)
            captured={}
            def capture_initial_flow(module, inputs, output):
                captured['flow']=output
            handle=model.flow_init.register_forward_hook(capture_initial_flow)
            start=time.perf_counter()
            try:
                r=model(y,return_all=True)
            finally:
                handle.remove()
            if device.type=='cuda':torch.cuda.synchronize(device)
            times.append(time.perf_counter()-start)
            initial_flow=captured['flow']
            initial_inverse=model._invert(initial_flow)
            initial_image=warp_sequence(y,initial_inverse)
            sl=slice(2,-2) if a.metric_frames=='valid' else slice(None)
            h,w=y.shape[-2:];yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
            stages=[(-1,y,None,None),(0,initial_image,initial_flow,initial_inverse)]+[(k+1,x,flow,inv) for k,(x,flow,inv) in enumerate(zip(r['restored_stages'],r['flow_stages'],r['inverse_flow_stages']))]
            for k,x,flow,inv in stages:
                if not torch.isfinite(x).all():raise ValueError('Nonfinite restored image')
                pred=x[:,sl];target=gt[:,sl];mse=(pred-target).square().mean(dim=(2,3,4))
                ps=-10*torch.log10(mse)
                row=dict(sample_id=sample['sample_id'],stage=k,psnr_db=float(ps.mean()),
                    ssim_window7=float(ssim(pred,target)),flow_epe_px=None,reprojection_mae=None,
                    reprojection_valid_fraction=None,inverse_cycle_px=None,fold_fraction=None,saturated_fraction=None)
                if flow is not None:
                    if not torch.isfinite(flow).all():raise ValueError('Nonfinite flow')
                    coords=(xx+flow[:,:,0]>=0)&(xx+flow[:,:,0]<=w-1)&(yy+flow[:,:,1]>=0)&(yy+flow[:,:,1]<=h-1)
                    mask=valid*coords[:,:,None];err=(warp_sequence(x,flow)-y).abs()
                    row['flow_epe_px']=mean_mask((flow-fg).square().sum(2,keepdim=True).sqrt()[:,sl],valid[:,sl])
                    row['reprojection_mae']=mean_mask(err[:,sl],mask[:,sl])
                    row['reprojection_valid_fraction']=float(mask[:,sl].mean())
                    invcoords=(xx+inv[:,:,0]>=0)&(xx+inv[:,:,0]<=w-1)&(yy+inv[:,:,1]>=0)&(yy+inv[:,:,1]<=h-1)
                    cycle=(inv+warp_sequence(flow,inv)).square().sum(2,keepdim=True).sqrt()
                    row['inverse_cycle_px']=mean_mask(cycle[:,sl],invcoords[:,:,None][:,sl])
                    fy,fx=torch.gradient(flow,dim=(-2,-1))
                    jac=(1+fx[:,:,0])*(1+fy[:,:,1])-fy[:,:,0]*fx[:,:,1]
                    row['fold_fraction']=float((jac[:,sl,1:-1,1:-1]<=0).float().mean())
                    row['saturated_fraction']=float((flow[:,sl].abs()>=cfg.max_flow*.99).float().mean())
                if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);f.flush();rows.append(row)
                if i<a.save_samples:
                    folder=out/'samples'/f'{i:05d}';folder.mkdir(parents=True,exist_ok=True)
                    center=a.clip_len//2;save_image(x[0,center],folder/('input.png' if k==-1 else f'stage{k:02d}.png'))
                    if flow is not None:np.save(folder/f'flow_stage{k:02d}.npy',flow[0,center].cpu().numpy())
                    if k==-1:save_image(gt[0,center],folder/'clean.png');np.save(folder/'flow_gt.npy',fg[0,center].cpu().numpy())
            if i==0 or (i+1)%a.log_every==0 or i+1==len(ds):print(f'{i+1}/{len(ds)} sequences; final PSNR={row["psnr_db"]:.3f} EPE={row["flow_epe_px"]}; forward={times[-1]:.3f}s',flush=True)
    aggregated=[]
    for k in range(-1,cfg.stages+1):
        selected=[r for r in rows if r['stage']==k];result=dict(stage=k,sequences=len(selected))
        for key in rows[0]:
            if key in ('stage','sample_id'):continue
            vals=[r[key] for r in selected if r[key] is not None]
            result[key]=float(np.mean(vals)) if vals else None
            result[key+'_n']=len(vals)
        aggregated.append(result)
    with (out/'stage_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(aggregated[0]));writer.writeheader();writer.writerows(aggregated)
    summary=dict(args=vars(a),model_config=asdict(cfg),weights='ema' if use_ema else 'model',stages=aggregated,
        parameters=sum(p.numel() for p in model.parameters()),unfolding_scalars=model.unfolding_statistics(),
        forward_seconds=times,protocol='RGB [0,1]; per-frame PSNR then mean; project window7 SSIM; masked flow/reprojection; sequence macro averages; stage -1=input; stage0=initialization; stages1..K=unfolding; initialization MAE uses warp(initial_image,initial_flow) against degraded, NOT fixed clean GT',
        timing_note='Full forward only; return_all=True retains all stages; first call includes warmup. Not deployment latency or per-stage timing.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    if not a.skip_plots:
        try:import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        except ImportError:print('matplotlib missing: CSV/JSON saved; install it or use --skip_plots');return
        fig,axes=plt.subplots(2,3,figsize=(12,7))
        for ax,key in zip(axes.flat,['psnr_db','ssim_window7','flow_epe_px','reprojection_mae','inverse_cycle_px','fold_fraction']):
            v=[r for r in aggregated if r[key] is not None];ax.plot([r['stage'] for r in v],[r[key] for r in v],'o-');ax.set(xlabel='Step (-1=input, 0=initialization)',ylabel=key);ax.grid(alpha=.3)
        fig.tight_layout();fig.savefig(out/'stage_curves.png',dpi=200);fig.savefig(out/'stage_curves.pdf');plt.close(fig)
if __name__=='__main__':main()
