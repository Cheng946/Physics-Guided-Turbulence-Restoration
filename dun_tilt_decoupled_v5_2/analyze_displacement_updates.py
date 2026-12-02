"""Analyze physical/learned/projection displacement updates on benchmark samples."""
import argparse
import csv
import json
import math
import time
from dataclasses import fields, asdict
from pathlib import Path
import torch
from dun_tilt.model import (DUNTilt, DUNTiltConfig, FLOW_DIRECTION,
    load_dun_tilt_state_dict_compatible, warp_sequence)
from dun_tilt.displacement_trace import DisplacementTrace
from aligned_analysis_data import AlignedAnalysisDataset


def mean_valid(value, mask):
    selected = value[mask.expand_as(value)]
    return float(selected.double().mean()) if selected.numel() else None


def state_metrics(flow, truth, mask):
    error2 = (truth - flow).square().sum(2, keepdim=True)
    if not torch.isfinite(flow).all():
        raise ValueError('Nonfinite displacement')
    return {'epe_px': mean_valid(error2.sqrt(), mask),
            'squared_endpoint_error_px2': mean_valid(error2, mask)}


def direction_metrics(before, after, truth, mask, eps=1e-8):
    # Use float64 here to test the exact squared-error identity accurately.
    error = truth.double() - before.double()
    delta = after.double() - before.double()
    dot = (error * delta).sum(2, keepdim=True)
    e2 = error.square().sum(2, keepdim=True)
    d2 = delta.square().sum(2, keepdim=True)
    new2 = (error-delta).square().sum(2, keepdim=True)
    cosine_mask = mask & (e2.sqrt() > eps) & (d2.sqrt() > eps)
    cosine = dot / (e2.sqrt()*d2.sqrt()).clamp_min(eps**2)
    identity = (new2-e2)-(-2*dot+d2)
    b, a = state_metrics(before, truth, mask), state_metrics(after, truth, mask)
    return dict(epe_before_px=b['epe_px'], epe_after_px=a['epe_px'],
        epe_gain_px=None if b['epe_px'] is None else b['epe_px']-a['epe_px'],
        update_norm_px=mean_valid(d2.sqrt(),mask),
        error_update_dot_px2=mean_valid(dot,mask),
        update_energy_px2=mean_valid(d2,mask),
        correction_margin_px2=mean_valid(2*dot-d2,mask),
        squared_error_gain_px2=mean_valid(e2-new2,mask),
        cosine_mean=mean_valid(cosine,cosine_mask),
        cosine_defined_fraction=mean_valid(cosine_mask.float(),mask),
        improved_pixel_fraction=mean_valid((new2 < e2).float(),mask),
        worsened_pixel_fraction=mean_valid((new2 > e2).float(),mask),
        unchanged_pixel_fraction=mean_valid((new2 == e2).float(),mask),
        identity_max_abs_error_px2=float(identity[mask].abs().max()) if mask.any() else None,
        valid_pixels=int(mask.sum()))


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
    p.add_argument('--output_dir',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Displace_Update'))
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
    p.add_argument('--save_samples',type=int,default=0,help='Save all frame displacement tensors for first N samples')
    p.add_argument('--cpu_threads',type=int,default=4)
    return p


def main():
    p=parser(); a=p.parse_args()
    if min(a.crop_size,a.sample_start,a.max_samples,a.save_samples)<0 or a.log_every<1 or a.cpu_threads<1:
        p.error('Counts must be nonnegative; log_every and cpu_threads must be positive')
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
    model=DisplacementTrace(cfg).to(device).eval()
    load_dun_tilt_state_dict_compatible(model,state)
    ds=AlignedAnalysisDataset(str(a.test_list),clip_len=a.clip_len,crop_size=a.crop_size,
        list_format=a.list_format,path_prefix_old=a.path_prefix_old,path_prefix_new=a.path_prefix_new,
        sample_start=a.sample_start,max_samples=a.max_samples)
    if not len(ds): raise ValueError('Empty test selection')
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    ds.save_manifest(out/'selected_samples.json',a.metric_frames)
    rows=[]; states=[]; parity=None; started=time.perf_counter()
    print(f'OUTPUT: {out.resolve()}\n{len(ds)} samples; {cfg.stages} stages; weights={"ema" if use_ema else "model"}; frames={a.metric_frames}',flush=True)
    sl=slice(2,-2) if a.metric_frames=='valid' else slice(None)
    with torch.inference_mode():
        for i in range(len(ds)):
            sample=ds[i]; y=sample['degraded'][None].to(device)
            gt=sample['flow'][None].to(device); mask=sample['valid_mask'][None].to(device)>0
            if not torch.isfinite(gt).all(): raise ValueError('Nonfinite ground truth')
            sample_rows=[]; sample_states=[]; snapshots={}
            def capture(stage,x,before,dc,learned,preclip,after):
                truth=gt[:,sl]; m=mask[:,sl]
                paths={'before':before,'physics':dc,'preprojection':preclip,'after':after}
                # Fixed image x for all four states: isolate flow changes from image updates.
                reprojections={}
                h,w=x.shape[-2:]
                yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
                common=mask.clone()
                for name,flow in paths.items():
                    coords=(xx+flow[:,:,0]>=0)&(xx+flow[:,:,0]<=w-1)&(yy+flow[:,:,1]>=0)&(yy+flow[:,:,1]<=h-1)
                    common &= coords[:,:,None]
                    reprojections[name]=(warp_sequence(x,flow)-y).abs()
                for name,flow in paths.items():
                    r=dict(sample_id=sample['sample_id'],stage=stage,state=name)
                    r.update(state_metrics(flow[:,sl],truth,m))
                    r['reprojection_mae_fixed_image_common_mask']=mean_valid(reprojections[name][:,sl],common[:,sl])
                    r['common_reprojection_valid_fraction']=float(common[:,sl].float().mean())
                    sample_states.append(r)
                for name,b,aft in [('physics',before,dc),('learned',dc,preclip),
                                  ('projection',preclip,after),('total',before,after)]:
                    r=dict(sample_id=sample['sample_id'],stage=stage,transition=name)
                    r.update(direction_metrics(b[:,sl],aft[:,sl],truth,m)); sample_rows.append(r)
                if i<a.save_samples:
                    snapshots[f'stage_{stage:02d}']={name:v[0].cpu() for name,v in paths.items()}
                    snapshots[f'stage_{stage:02d}']['learned_proposal']=learned[0].cpu()
            model.trace_callback=capture
            result=model(y,return_all=False)
            model.trace_callback=None
            if i==0:
                baseline=DUNTilt(cfg).to(device).eval()
                load_dun_tilt_state_dict_compatible(baseline,state)
                reference=baseline(y,return_all=False)
                parity={k:float((result[k]-reference[k]).abs().max()) for k in ('flow','restored','inverse_flow')}
                for k in parity:
                    if not torch.allclose(result[k],reference[k],rtol=1e-5,atol=1e-6):
                        raise RuntimeError(f'Trace differs from original forward: {parity}')
                del baseline,reference
                print(f'Original-forward parity PASS: {parity}',flush=True)
            rows.extend(sample_rows); states.extend(sample_states)
            if snapshots:
                snapshots['ground_truth']=gt[0].cpu(); snapshots['valid_mask']=mask[0].cpu()
                torch.save(snapshots,out/f'flow_components_sample_{i:05d}.pt')
            # Write every sample so partial results survive interruption.
            write_csv(out/'update_metrics.csv',rows); write_csv(out/'state_metrics.csv',states)
            if i==0 or (i+1)%a.log_every==0 or i+1==len(ds):
                total=[r for r in sample_rows if r['transition']=='total']
                print(f'{i+1}/{len(ds)} samples; first-stage EPE {total[0]["epe_before_px"]:.6f} -> {total[0]["epe_after_px"]:.6f}; final EPE={total[-1]["epe_after_px"]:.6f}; elapsed={time.perf_counter()-started:.1f}s',flush=True)
    update_summary=aggregate(rows,['stage','transition']); state_summary=aggregate(states,['stage','state'])
    write_csv(out/'update_summary.csv',update_summary); write_csv(out/'state_summary.csv',state_summary)
    summary=dict(args=vars(a),model_config=asdict(cfg),weights='ema' if use_ema else 'model',
        original_forward_parity_max_abs=parity,update_summary=update_summary,state_summary=state_summary,
        protocol='Exact benchmark reader and saved selection; EPE uses identical GT mask at all states. Within each sample pool evaluated frames/pixels, then macro-average samples. Direction cosine excludes zero error/update vectors. Learned transition excludes projection. Positive epe_gain_px means improvement. Squared-error identity is not the EPE identity. Reprojection freezes the stage input image and uses intersection of in-bounds masks of all four states. No AMP. No retraining or intervention.',
        elapsed_seconds=time.perf_counter()-started)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str,allow_nan=False),encoding='utf-8')
    print(f'Done: {out.resolve()}',flush=True)

if __name__=='__main__': main()
