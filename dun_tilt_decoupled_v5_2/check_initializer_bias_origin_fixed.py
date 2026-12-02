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
    p.add_argument('--output_dir',type=Path,default=Path('/media/aiofm/F/2026_09_03_UnfoldingNet_Train_Test/Init_analyze/bias'))
    p.add_argument('--device',default='auto');p.add_argument('--weights',choices=['auto','model','ema'],default='auto')
    p.add_argument('--clip_len',type=int,default=5);p.add_argument('--crop_size',type=int,default=256)
    p.add_argument('--max_samples',type=int,default=1000);p.add_argument('--save_samples',type=int,default=3)
    p.add_argument('--metric_frames',choices=['all','valid'],default='all')
    p.add_argument('--path_prefix_old',default='');p.add_argument('--path_prefix_new',default='')
    p.add_argument('--log_every',type=int,default=5);p.add_argument('--skip_plots',action='store_true')
    p.add_argument('--extra_test_lists',type=Path, default=Path('/media/aiofm/F/2026OnlyTiltFlow/15e-16/Input_25/val.txt'))
    p.add_argument('--sample_start',type=int,default=0)
    a=p.parse_args()
    if a.sample_start<0:p.error('sample_start must be nonnegative')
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
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    # Accept argparse nargs lists as well as a user-specified scalar Path/string default.
    extra=a.extra_test_lists
    if extra is None:
        extra=[]
    elif isinstance(extra,(str,Path)):
        extra=[extra] if str(extra).strip() else []
    elif not isinstance(extra,(list,tuple)):
        raise TypeError('extra_test_lists must be a path or a list of paths')
    lists=[]
    for item in [a.test_list]+list(extra):
        path=str(item).strip()
        if not path:continue
        resolved=str(Path(path).resolve())
        if resolved not in [str(Path(v).resolve()) for v in lists]:
            lists.append(path)
        else:
            print(f'Skipping duplicate dataset list: {path}',flush=True)
    if not lists:raise ValueError('No test lists provided')
    rows=[];constant=[]
    if len(set(str(Path(v).resolve()) for v in lists))!=len(lists):raise ValueError('Duplicate dataset lists')
    head=model.flow_init.net.out_proj;bias=head.bias.detach().clone() if head.bias is not None else None
    sl=slice(2,-2) if a.metric_frames=='valid' else slice(None)
    def predict(x,zero=False):
        if not zero or bias is None:return model.flow_init(x)
        head.bias.zero_()
        try:return model.flow_init(x)
        finally:head.bias.copy_(bias)
    def stats(pred):
        f=pred[:,sl];b=f.mean((-2,-1),keepdim=True);local=f-b;total=f.square().sum()
        return dict(bias_x=float(b[:,:,0].mean()),bias_y=float(b[:,:,1].mean()),
            bias_magnitude=float(b.square().sum(2).sqrt().mean()),local_rms=float(local.square().sum(2).mean().sqrt()),
            bias_energy_fraction=float(1-local.square().sum()/total) if total>1e-16 else None)
    with torch.inference_mode():
        for d,path in enumerate(lists):
            ds=TiltTestDataset(path,clip_len=a.clip_len,crop_size=a.crop_size,path_prefix_old=a.path_prefix_old,
                path_prefix_new=a.path_prefix_new,sample_start=a.sample_start,max_samples=a.max_samples)
            for i in range(len(ds)):
                sample=ds[i];x=sample['degraded'][None].to(device);gt=sample.get('flow');gt=gt[None].to(device) if gt is not None else None
                original=predict(x);horizontal=predict(x.flip(-1)).flip(-1).clone();horizontal[:,:,0]*=-1
                vertical=predict(x.flip(-2)).flip(-2).clone();vertical[:,:,1]*=-1
                cases={'original':original,'head_bias_zero':predict(x,True),'horizontal_equiv':horizontal,'vertical_equiv':vertical}
                for name,pred in cases.items():
                    rows.append(dict(dataset=d,sample_id=sample['sample_id'],condition=name,**stats(pred),
                        gt_bias_x=float(gt[:,sl,0].mean()) if gt is not None else None,
                        gt_bias_y=float(gt[:,sl,1].mean()) if gt is not None else None,
                        epe_px=float((pred-gt)[:,sl].square().sum(2).sqrt().mean()) if gt is not None else None,
                        zero_epe_px=float(gt[:,sl].square().sum(2).sqrt().mean()) if gt is not None else None,
                        prediction_change_px=float((pred-original)[:,sl].square().sum(2).sqrt().mean()),
                        input_mean=float(x.mean()),input_std=float(x.std(unbiased=False))))
                if i==0:
                    for value in (0.,.25,.5,.75,1.):
                        for zero in (False,True):constant.append(dict(dataset=d,intensity=value,head_bias_zero=zero,**stats(predict(torch.full_like(x,value),zero))))
                if i==0 or (i+1)%a.log_every==0:print(f'dataset{d} {i+1}/{len(ds)} checked',flush=True)
    with (out/'bias_origin_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(args=vars(a),dataset_lists=lists,weights='ema' if use_ema else 'model',
        head_bias_before_tanh=bias.cpu().tolist() if bias is not None else None,groups=[])
    for d in range(len(lists)):
        for name in cases:
            rr=[r for r in rows if r['dataset']==d and r['condition']==name];g=dict(dataset=d,condition=name,metrics={},gt_bias_correlations={})
            for key in rows[0]:
                if key in ('dataset','sample_id','condition'):continue
                v=np.array([r[key] for r in rr if r[key] is not None],dtype=float)
                g['metrics'][key]=dict(mean=float(v.mean()) if len(v) else None,std=float(v.std(ddof=1)) if len(v)>1 else None,n=len(v))
            for axis in ('x','y'):
                pairs=[(r['bias_'+axis],r['gt_bias_'+axis]) for r in rr if r['gt_bias_'+axis] is not None]
                if len(pairs)>1:
                    xx,yy=np.array(pairs).T;value=float(np.corrcoef(xx,yy)[0,1]) if xx.std()>1e-10 and yy.std()>1e-10 else None
                else:value=None
                g['gt_bias_correlations'][axis]=value
            summary['groups'].append(g)
    summary['limitations']='Not a causal verdict: one test set insufficient. Final conv bias removal does not remove feature/GN offsets. Constant images are OOD. Mirror inconsistency can reflect training distribution. GT means may have low variance. Use distinct scenes and multiple checkpoints; inference cannot distinguish architecture bias from training-induced bias.'
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    (out/'constant_controls.json').write_text(json.dumps(constant,indent=2),encoding='utf-8')
    print('Saved bias_origin_metrics.csv, summary.json, constant_controls.json')
if __name__=='__main__':main()
