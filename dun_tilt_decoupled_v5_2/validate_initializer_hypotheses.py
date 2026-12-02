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
    p.add_argument('--checkpoint',type=Path, default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/last.pt'));
    p.add_argument('--test_list',type=Path, default=Path('/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/test.txt'))
    p.add_argument('--output_dir',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Init_analyze'))
    p.add_argument('--device',default='auto');p.add_argument('--weights',choices=['auto','model','ema'],default='auto')
    p.add_argument('--clip_len',type=int,default=5);p.add_argument('--crop_size','--test_crop_size',dest='crop_size',type=int,default=256)
    p.add_argument('--max_samples',type=int,default=1000);p.add_argument('--save_samples',type=int,default=3)
    p.add_argument('--metric_frames',choices=['all','valid'],default='all')
    p.add_argument('--path_prefix_old',default='');p.add_argument('--path_prefix_new',default='')
    p.add_argument('--log_every',type=int,default=5);p.add_argument('--skip_plots',action='store_true')
    p.add_argument('--amplitudes',type=float,nargs='+',default=[0,.5,1,1.5])
    p.add_argument('--brightness_offset',type=float,default=.03)
    p.add_argument('--sample_start',type=int,default=0)
    p.add_argument('--list_format',choices=['auto','clean_degraded','clean_degraded_flow'],default='auto')
    a=p.parse_args()
    if a.sample_start<0:p.error('sample_start must be nonnegative')
    if any(v<0 for v in a.amplitudes) or not 0<=a.brightness_offset<=.2:p.error('Invalid perturbations')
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
    records=[];sl=slice(2,-2) if a.metric_frames=='valid' else slice(None)
    def valid_coords(flow):
        h,w=flow.shape[-2:];yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        return ((xx+flow[:,:,0]>=0)&(xx+flow[:,:,0]<=w-1)&(yy+flow[:,:,1]>=0)&(yy+flow[:,:,1]<=h-1))[:,:,None]
    def magnitude(flow,mask):return mean_mask(flow.square().sum(2,keepdim=True).sqrt()[:,sl],mask[:,sl])
    with torch.inference_mode():
        for i in range(len(ds)):
            sample=ds[i];y=sample['degraded'][None].to(device);clean=sample['clean'][None].to(device)
            fg=sample['flow'][None].to(device);valid=sample['valid_mask'][None].to(device)
            original=model.flow_init(y);center=y.shape[1]//2
            # Input intervention tests score center only, which is held fixed.
            def record(name,inp,truth,mask,baseline,details='',center_only=False):
                pred=model.flow_init(inp)
                if center_only:
                    pp=pred[:,center:center+1];tt=truth[:,center:center+1];mm=mask[:,center:center+1];bb=baseline[:,center:center+1]
                    e=mean_mask((pp-tt).square().sum(2,keepdim=True).sqrt(),mm)
                    zero=mean_mask(tt.square().sum(2,keepdim=True).sqrt(),mm)
                    change=mean_mask((pp-bb).square().sum(2,keepdim=True).sqrt(),mm)
                    pm=mean_mask(pp.square().sum(2,keepdim=True).sqrt(),mm)
                    dot=mean_mask((pp*tt).sum(2,keepdim=True),mm)
                else:
                    e=mean_mask((pred-truth).square().sum(2,keepdim=True).sqrt()[:,sl],mask[:,sl]);zero=magnitude(truth,mask)
                    change=magnitude(pred-baseline,mask);pm=magnitude(pred,mask)
                    dot=mean_mask((pred*truth).sum(2,keepdim=True)[:,sl],mask[:,sl])
                records.append(dict(sample_id=sample['sample_id'],condition=name,details=details,
                    center_only=center_only,epe_px=e,zero_epe_px=zero,epe_gain_vs_zero=zero-e if e is not None else None,
                    prediction_change_px=change,predicted_magnitude_px=pm,truth_magnitude_px=zero,
                    mean_dot=dot,valid_fraction=float(mask.mean())))
                return pred
            record('baseline',y,fg,valid,original,center_only=True)
            repeated=y[:,center:center+1].expand_as(y).clone()
            record('repeat_center',repeated,fg,valid,original,'Center held fixed; neighbors replaced, statistics recomputed',True)
            reverse=y.flip(1)
            if y.shape[1]%2==1:
                record('reverse_time',reverse,fg,valid,original,'Odd clip: center unchanged; temporal mean/median unchanged',True)
            shuffled=y.clone();others=[t for t in range(y.shape[1]) if t!=center]
            generator=torch.Generator().manual_seed(3407+i)
            order=torch.randperm(len(others),generator=generator).tolist()
            shuffled[:,others]=y[:,[others[j] for j in order]]
            record('shuffle_neighbors',shuffled,fg,valid,original,'Center and temporal statistics unchanged; order disrupted',True)
            # Replace other frames by a different scene. Recompute statistics naturally.
            other=ds[(i+1)%len(ds)]['degraded'][None].to(device)
            if other.shape==y.shape and len(ds)>1:
                mixed=other.clone();mixed[:,center]=y[:,center]
                record('replace_neighbors',mixed,fg,valid,original,'Neighbor scene changed; center fixed. Out-of-distribution diagnostic',True)
            # Contrast/brightness controlled for intensity clipping, not geometry.
            changed=(y+a.brightness_offset).clamp(0,1)
            photomask=valid*((y+a.brightness_offset<=1).all(2,keepdim=True))
            record('brightness',changed,fg,photomask,original,'Additive intensity perturbation; saturated pixels excluded',True)
            # Known supervised amplitude sweep; target changes with the synthesized observations.
            for amp in a.amplitudes:
                truth=fg*amp;inp=warp_sequence(clean,truth);mask=valid*valid_coords(truth)
                pred=record('amplitude',inp,truth,mask,original,f'alpha={amp}')
                if i<a.save_samples:
                    folder=out/'samples'/f'{i:05d}';folder.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(folder/f'alpha_{amp:g}.npz',prediction=pred[0].cpu().numpy(),truth=truth[0].cpu().numpy(),mask=mask[0].cpu().numpy())
            if i==0 or (i+1)%a.log_every==0 or i+1==len(ds):print(f'{i+1}/{len(ds)} hypothesis tests completed',flush=True)
    with (out/'hypothesis_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    results=[]
    for condition,details in dict.fromkeys((r['condition'],r['details']) for r in records):
        rr=[r for r in records if (r['condition'],r['details'])==(condition,details)];row=dict(condition=condition,details=details)
        for key in ('epe_px','zero_epe_px','epe_gain_vs_zero','prediction_change_px','predicted_magnitude_px','truth_magnitude_px','mean_dot','valid_fraction'):
            vals=[r[key] for r in rr if r[key] is not None];row[key]=float(np.mean(vals)) if vals else None;row[key+'_n']=len(vals)
        results.append(row)
    with (out/'condition_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    summary=dict(args=vars(a),samples=len(ds),weights='ema' if use_ema else 'model',conditions=results,
        hypotheses={'single_frame':'Small response to neighbor changes is consistent with weak context dependence, not proof of absence.',
        'temporal_order':'Order changes preserve center and mean/median; measure directional temporal sensitivity.',
        'statistical_reference':'Repeat/replace changes context AND references; cannot isolate their separate causal roles.',
        'conservative_prior':'Compare amplitude-dependent predicted magnitude, EPE and zero-flow baseline. Small predictions alone do not identify a mechanism.'},
        limitations='Frozen-checkpoint sensitivity, not retrained ablation. Some interventions are OOD. No automated hypothesis winner; inspect paired per-sample changes and repeat across scenes/seeds. Amplitude1 may differ from original file due to interpolation/quantization. Center interventions and amplitude sweep use different frame sets when metric_frames=all.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    print(json.dumps(summary,indent=2,default=str))
if __name__=='__main__':main()
