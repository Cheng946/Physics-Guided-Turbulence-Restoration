import torch

def crop_metric_border(tensor,border):
    if border<0: raise ValueError('metric_border must be >= 0')
    if border==0: return tensor
    if 2*border>=min(tensor.shape[-2:]): raise ValueError('metric_border too large')
    return tensor[...,border:-border,border:-border]

class LPIPSMetric:
    def __init__(self,device,net='alex',backbone_weights='',linear_weights=''):
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError('LPIPS requires lpips==0.1.4. Install it in this Python environment, or explicitly use --skip_lpips.') from exc
        options=dict(net=net,version='0.1',spatial=False,pnet_tune=False)
        if linear_weights: options['model_path']=linear_weights
        if backbone_weights: options['pnet_rand']=True
        self.model=lpips.LPIPS(**options).to(device).eval()
        if backbone_weights:
            def load_file(path):
                try: return torch.load(path,map_location='cpu',weights_only=True)
                except TypeError: return torch.load(path,map_location='cpu')
            import re
            source=load_file(backbone_weights); source=source.get('state_dict',source)
            source={k.removeprefix('module.'):v for k,v in source.items()}
            mapped={}
            for key in self.model.net.state_dict():
                match=re.fullmatch(r'slice\d+\.(\d+)\.(weight|bias)',key)
                if not match: raise ValueError('Unsupported LPIPS backbone key: '+key)
                original='features.'+match.group(1)+'.'+match.group(2)
                if original not in source: raise ValueError('Missing pretrained backbone tensor '+original)
                mapped[key]=source[original]
            self.model.net.load_state_dict(mapped,strict=True)
        self.model.requires_grad_(False)
    @torch.no_grad()
    def __call__(self,pred,target,border=0):
        pred=crop_metric_border(pred.float().clamp(0,1),border); target=crop_metric_border(target.float().clamp(0,1),border)
        if pred.shape[1]==1: pred=pred.repeat(1,3,1,1); target=target.repeat(1,3,1,1)
        if min(pred.shape[-2:])<32: raise ValueError('LPIPS requires dimensions>=32 in this evaluator')
        values=self.model(pred*2-1,target*2-1).flatten()
        if not torch.isfinite(values).all(): raise FloatingPointError('Nonfinite LPIPS score')
        return values


@torch.no_grad()
def lpips_per_frame(metric,pred,target,border=0,space='gray',microbatch=1):
    """[B,T,3,H,W] RGB [0,1] -> [B,T]; same grayscale weights as TSRWGAN."""
    if pred.shape!=target.shape or pred.ndim!=5 or pred.shape[2]!=3:
        raise ValueError('LPIPS expects matching [B,T,3,H,W] tensors')
    if microbatch<1: raise ValueError('lpips_batch_size must be >= 1')
    b,t,c,h,w=pred.shape
    pred=pred.float().clamp(0,1).reshape(b*t,c,h,w)
    target=target.float().clamp(0,1).reshape(b*t,c,h,w)
    if space=='gray':
        weights=pred.new_tensor([.299,.587,.114])[None,:,None,None]
        pred=(pred*weights).sum(1,keepdim=True)
        target=(target*weights).sum(1,keepdim=True)
    elif space!='rgb': raise ValueError('lpips_space must be gray or rgb')
    scores=[metric(pred[i:i+microbatch],target[i:i+microbatch],border) for i in range(0,b*t,microbatch)]
    return torch.cat(scores).reshape(b,t)
