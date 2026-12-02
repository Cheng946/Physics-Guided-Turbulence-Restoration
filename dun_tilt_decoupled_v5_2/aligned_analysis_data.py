"""Reuse the exact benchmark test reader; no alternate list parsing/cropping."""
import json
from pathlib import Path
import torch
from dun_tilt.dun_tilt_test_partial import TiltTestDataset

class AlignedAnalysisDataset(TiltTestDataset):
    def __getitem__(self,index):
        item=super().__getitem__(index)
        if 'flow' not in item:
            raise ValueError('Analysis requires clean_degraded_flow lists with GT .npy fields')
        # Benchmark EPE evaluates the whole selected crop, without training metadata masks.
        item['valid_mask']=torch.ones_like(item['flow'][:,:1])
        return item

    def save_manifest(self,path,metric_frames):
        records=[]
        for original,line in self.samples:
            clean,degraded,flow=self._parse(line)
            if flow is None:raise ValueError('GT flow required for analysis')
            start=max((len(clean)-self.clip_len)//2,0)
            ids=list(range(start,start+self.clip_len))
            evaluated=ids[2:-2] if metric_frames=='valid' else ids
            records.append(dict(dataset_index=original,sample_id=f'{Path(self.list_file).stem}:{original}',
                clip_start=start,clip_len=self.clip_len,crop_size=self.crop_size,crop_rule='deterministic center crop, identical to TiltTestDataset',
                clean_paths=[clean[j] for j in ids],degraded_paths=[degraded[j] for j in ids],flow_paths=[flow[j] for j in ids],
                evaluated_source_frame_indices=evaluated,center_source_frame_index=ids[len(ids)//2]))
        Path(path).write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf-8')
