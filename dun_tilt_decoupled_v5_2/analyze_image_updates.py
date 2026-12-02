"""Stage-wise decomposition of image backprojection, learned correction and clipping."""
import argparse
import csv
import json
import math
import time
from pathlib import Path
from dataclasses import fields, asdict
import torch
import torch.nn.functional as F
from dun_tilt.model import (DUNTilt,DUNTiltConfig,FLOW_DIRECTION,
    load_dun_tilt_state_dict_compatible,warp_sequence,spatial_gradients)
from dun_tilt.image_update_trace import ImageUpdateTrace
from dun_tilt.losses import ssim
from dun_tilt.infer import save_image
from aligned_analysis_data import AlignedAnalysisDataset


def masked_mean(x,mask):
    v=x[mask.expand_as(x)]
    return float(v.double().mean()) if v.numel() else None


def lowpass(x,sigma):
    radius=max(1,math.ceil(3*sigma))
    if min(x.shape[-2:])<=radius: raise ValueError('Image too small for frequency_sigma')
    axis=torch.arange(-radius,radius+1,device=x.device,dtype=x.dtype)
    g=torch.exp(-axis.square()/(2*sigma*sigma)); g=g/g.sum()
    kernel=(g[:,None]*g[None,:])[None,None].expand(x.shape[2],1,-1,-1)
    shape=x.shape
    v=x.reshape(-1,shape[2],*shape[-2:])
    return F.conv2d(F.pad(v,(radius,)*4,mode='reflect'),kernel,groups=shape[2]).reshape(shape)


def image_metrics(x,gt,sigma):
    if not torch.isfinite(x).all(): raise ValueError('Nonfinite image')
    frame_mse=(x-gt).double().square().mean(dim=(2,3,4))
    psnr=-10*torch.log10(frame_mse.clamp_min(1e-12))
    gx,gy=spatial_gradients(x); tx,ty=spatial_gradients(gt)
    lx,lg=lowpass(x,sigma),lowpass(gt,sigma)
    # Diagnostic intermediate images are intentionally NOT clipped to [0,1].
    return dict(mse=float(frame_mse.mean()),psnr_db=float(psnr.mean()),
        ssim_window7=float(ssim(x,gt)),
        gradient_mae=float(((gx-tx).abs()+(gy-ty).abs()).double().mean()),
        low_frequency_mse=float((lx-lg).double().square().mean()),
        high_frequency_mse=float(((x-lx)-(gt-lg)).double().square().mean()),
        out_of_range_fraction=float(((x<0)|(x>1)).float().mean()),
        intensity_min=float(x.min()),intensity_max=float(x.max()))


def correction_metrics(before,after,gt):
    error=gt.double()-before.double(); delta=after.double()-before.double()
    dot=(error*delta).sum(2,keepdim=True)
    e2=error.square().sum(2,keepdim=True); d2=delta.square().sum(2,keepdim=True)
    new2=(error-delta).square().sum(2,keepdim=True)
    defined=(e2.sqrt()>1e-8)&(d2.sqrt()>1e-8)
    cosine=dot/(e2.sqrt()*d2.sqrt()).clamp_min(1e-16)
    # Divide RGB vector energy by 3 to obtain intensity-sample MSE.
    margin=(2*dot-d2)/gt.shape[2]
    gain=(e2-new2)/gt.shape[2]
    return dict(mse_before=float(e2.mean()/gt.shape[2]),mse_after=float(new2.mean()/gt.shape[2]),
        mse_gain=float(gain.mean()),update_rgb_norm=float(d2.sqrt().mean()),
        update_rms_intensity=float(delta.square().mean().sqrt()),
        cosine_mean=masked_mean(cosine,defined),cosine_defined_fraction=float(defined.float().mean()),
        improved_pixel_fraction=float((new2<e2).float().mean()),
        worsened_pixel_fraction=float((new2>e2).float().mean()),
        unchanged_pixel_fraction=float((new2==e2).float().mean()),
        correction_margin_mse=float(margin.mean()),
        identity_max_abs_error=float((gain-margin).abs().max()))

def write_csv(path, rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def aggregate(rows, keys):
    groups={}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    result=[]
    for group, items in groups.items():
        r=dict(zip(keys,group)); r['samples']=len(items)
        for name in items[0]:
            if name in keys or name=='sample_id': continue
            vals=[v[name] for v in items if isinstance(v[name],(int,float)) and math.isfinite(v[name])]
            r[name]=sum(vals)/len(vals) if vals else None
            r[name+'_n']=len(vals)
        result.append(r)
    return result


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt'))
    p.add_argument('--test_list',type=Path,default=Path('/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/test.txt'))
    p.add_argument('--output_dir',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Image_Update'))
    p.add_argument('--weights',choices=['auto','model','ema'],default='auto')
    p.add_argument('--device',default='auto')
    p.add_argument('--clip_len',type=int,default=5,help='0 reads checkpoint clip_len')
    p.add_argument('--crop_size','--test_crop_size',dest='crop_size',type=int,default=256)
    p.add_argument('--max_samples',type=int,default=100000,help='0 uses all remaining samples')
    p.add_argument('--sample_start',type=int,default=0)
    p.add_argument('--metric_frames',choices=['all','valid'],default='all')
    p.add_argument('--list_format',choices=['auto','clean_degraded','clean_degraded_flow'],default='auto')
    p.add_argument('--path_prefix_old',default=''); p.add_argument('--path_prefix_new',default='')
    p.add_argument('--log_every',type=int,default=5)
    p.add_argument('--save_samples',type=int,default=0,help='Save raw images and updates for first N samples')
    p.add_argument('--cpu_threads',type=int,default=4)
    p.add_argument('--frequency_sigma',type=float,default=1.0)
    return p


def main():
    p=parser(); a=p.parse_args()
    if min(a.crop_size,a.sample_start,a.max_samples,a.save_samples)<0 or a.log_every<1 or a.cpu_threads<1:
        p.error('Counts must be nonnegative; log_every and cpu_threads must be positive')
    if a.frequency_sigma<=0: p.error('frequency_sigma must be positive')
    torch.set_num_threads(a.cpu_threads)
    device=torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    try: ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    except TypeError: ck=torch.load(a.checkpoint,map_location='cpu')
    if ck.get('flow_direction') != FLOW_DIRECTION: raise ValueError('Checkpoint flow direction mismatch')
    args=ck.get('args',{}); args=args if isinstance(args,dict) else vars(args)
    saved=ck.get('model_config',{}); saved=saved if isinstance(saved,dict) else vars(saved)
    cfg=DUNTiltConfig(**{f.name:saved.get(f.name,args.get(f.name,f.default)) for f in fields(DUNTiltConfig)})
    if a.clip_len==0: a.clip_len=int(args.get('clip_len',5))
    if a.clip_len<1 or (a.metric_frames=='valid' and a.clip_len<5): p.error('valid requires clip_len>=5')
    use_ema=a.weights=='ema' or (a.weights=='auto' and ck.get('ema_model') is not None)
    state=ck.get('ema_model') if use_ema else ck.get('model')
    if state is None: raise ValueError('Requested checkpoint weights unavailable')
    model=ImageUpdateTrace(cfg).to(device).eval()
    load_dun_tilt_state_dict_compatible(model,state)
    ds=AlignedAnalysisDataset(str(a.test_list),clip_len=a.clip_len,crop_size=a.crop_size,
        list_format=a.list_format,path_prefix_old=a.path_prefix_old,path_prefix_new=a.path_prefix_new,
        sample_start=a.sample_start,max_samples=a.max_samples)
    if not len(ds): raise ValueError('Empty test selection')
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    ds.save_manifest(out/'selected_samples.json',a.metric_frames)
    rows=[]; states=[]; parity=None; started=time.perf_counter()
    print(f'OUTPUT: {out.resolve()}\n{len(ds)} samples, {cfg.stages} image-update stages, weights={"ema" if use_ema else "model"}',flush=True)
    sl=slice(2,-2) if a.metric_frames=='valid' else slice(None)
    with torch.inference_mode():
        for i in range(len(ds)):
            sample=ds[i]; y=sample['degraded'][None].to(device)
            gt=sample['clean'][None].to(device)
            if not torch.isfinite(gt).all() or gt.min()<0 or gt.max()>1:
                raise ValueError('Clean reference must be finite RGB [0,1]')
            sample_rows=[]; sample_states=[]; snapshots={}
            def capture(stage,before,dc,preclip,after,flow):
                truth=gt[:,sl]
                paths={'before':before,'physics':dc,'preprojection':preclip,'after':after}
                h,w=flow.shape[-2:]
                yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
                mask=((xx+flow[:,:,0]>=0)&(xx+flow[:,:,0]<=w-1)&
                      (yy+flow[:,:,1]>=0)&(yy+flow[:,:,1]<=h-1))[:,:,None]
                sr={}
                for name,image in paths.items():
                    r=dict(sample_id=sample['sample_id'],stage=stage,state=name)
                    r.update(image_metrics(image[:,sl],truth,a.frequency_sigma))
                    residual=(warp_sequence(image,flow)-y).abs()
                    r['reprojection_mae_fixed_flow']=masked_mean(residual[:,sl],mask[:,sl])
                    r['reprojection_valid_fraction']=float(mask[:,sl].float().mean())
                    sample_states.append(r); sr[name]=r
                for name,b,aft,bname,aname in [
                    ('physics',before,dc,'before','physics'),
                    ('learned',dc,preclip,'physics','preprojection'),
                    ('projection',preclip,after,'preprojection','after'),
                    ('total',before,after,'before','after')]:
                    r=dict(sample_id=sample['sample_id'],stage=stage,transition=name)
                    r.update(correction_metrics(b[:,sl],aft[:,sl],truth))
                    for key in ['psnr_db','ssim_window7']:
                        r[key+'_gain']=sr[aname][key]-sr[bname][key]
                    for key in ['gradient_mae','low_frequency_mse','high_frequency_mse','reprojection_mae_fixed_flow']:
                        v0,v1=sr[bname][key],sr[aname][key]
                        r[key+'_reduction']=None if v0 is None or v1 is None else v0-v1
                    sample_rows.append(r)
                if i<a.save_samples:
                    snapshots[f'stage_{stage:02d}']={name:v[0].cpu() for name,v in paths.items()}
                    snapshots[f'stage_{stage:02d}']['physics_update']=(dc-before)[0].cpu()
                    snapshots[f'stage_{stage:02d}']['learned_update']=(preclip-dc)[0].cpu()
                    snapshots[f'stage_{stage:02d}']['projection_update']=(after-preclip)[0].cpu()
                    folder=out/'samples'/f'{i:05d}'; folder.mkdir(parents=True,exist_ok=True)
                    for name,image in paths.items():
                        save_image(image[0,image.shape[1]//2],folder/f'stage_{stage:02d}_{name}.png')
            model.image_trace_callback=capture
            result=model(y,return_all=False)
            model.image_trace_callback=None
            if i==0:
                baseline=DUNTilt(cfg).to(device).eval()
                load_dun_tilt_state_dict_compatible(baseline,state)
                reference=baseline(y,return_all=False)
                parity={key:float((result[key]-reference[key]).abs().max()) for key in ['flow','restored','inverse_flow']}
                for key in parity:
                    if not torch.allclose(result[key],reference[key],rtol=1e-5,atol=1e-6):
                        raise RuntimeError(f'Original-forward parity failed: {parity}')
                del baseline,reference
                print(f'Original-forward parity PASS: {parity}',flush=True)
            rows.extend(sample_rows); states.extend(sample_states)
            if snapshots:
                snapshots['clean']=gt[0].cpu(); snapshots['degraded']=y[0].cpu()
                folder=out/'samples'/f'{i:05d}'
                torch.save(snapshots,folder/'raw_tensors.pt')
                save_image(gt[0,gt.shape[1]//2],folder/'clean.png')
                save_image(y[0,y.shape[1]//2],folder/'degraded.png')
            write_csv(out/'image_state_metrics.csv',states)
            write_csv(out/'image_update_metrics.csv',rows)
            if i==0 or (i+1)%a.log_every==0 or i+1==len(ds):
                first=sample_states[0]; last=sample_states[-1]
                print(f'{i+1}/{len(ds)} samples; PSNR {first["psnr_db"]:.4f} -> {last["psnr_db"]:.4f}; final gradient MAE={last["gradient_mae"]:.6f}; elapsed={time.perf_counter()-started:.1f}s',flush=True)
    state_summary=aggregate(states,['stage','state'])
    update_summary=aggregate(rows,['stage','transition'])
    write_csv(out/'image_state_summary.csv',state_summary)
    write_csv(out/'image_update_summary.csv',update_summary)
    summary=dict(args=vars(a),model_config=asdict(cfg),weights='ema' if use_ema else 'model',
        original_forward_parity_max_abs=parity,state_summary=state_summary,update_summary=update_summary,
        protocol='Same benchmark reader and selection; all selected crop pixels for clean-reference metrics. Each sample pools selected frames for MSE; PSNR per frame then mean; window7 project SSIM; sample macro-average. RGB vector cosine excludes near-zero vectors. Positive *_gain / *_reduction means improvement. Reprojection uses fixed updated flow and same in-bounds mask across four image states. Intermediate states NOT clipped for metrics, including SSIM diagnostics. PNGs are clipped previews only; raw_tensors.pt preserves values. PSNR capped at 120 dB for exact/tiny MSE <=1e-12. No AMP; direction algebra float64.',
        elapsed_seconds=time.perf_counter()-started)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str,allow_nan=False),encoding='utf-8')
    print(f'Done: {out.resolve()}',flush=True)

if __name__=='__main__': main()
