"""Packed observations for the CPU policy, schema version 2."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Frames:
    global_state: torch.Tensor
    options: torch.Tensor
    history: torch.Tensor
    stage: torch.Tensor
    features: torch.Tensor
    zone: torch.Tensor
    identity: torch.Tensor
    lengths: torch.Tensor

    @classmethod
    def parse(cls, view, seats=None):
        def grab(name, dtype):
            return torch.as_tensor(view[name],dtype=dtype,device='cpu')
        lens=grab("counts",torch.long)
        if lens.ndim!=1 or not len(lens) or lens.min()<0 or lens.max()>144:
            raise ValueError('invalid item counts')
        total=int(lens.sum())
        rows=len(lens)
        def field(name, shape, dtype=torch.long):
            value=grab(name,dtype)
            if value.shape!=shape:
                raise ValueError((name,value.shape,shape))
            return value
        per_game=(field('global',(rows,594),torch.float32),field('offered',(rows,290),torch.bool),
                  field('came',(rows,2)),field('place',(rows,)))
        objects=(field('items',(total,170),torch.float32),field('areas',(total,)),field('ids',(total,)))
        if seats is not None:
            order=torch.as_tensor(seats,dtype=torch.long,device='cpu')
            if order.ndim!=1 or not len(order) or order.min()<0 or order.max()>=rows:
                raise ValueError('invalid seat list')
            start=lens.cumsum(0)-lens
            lens=lens[order]
            delta=start[order]-(lens.cumsum(0)-lens)
            idx=delta.repeat_interleave(lens)+torch.arange(int(lens.sum()))
            objects=tuple(x.index_select(0,idx) for x in objects)
            per_game=tuple(x.index_select(0,order) for x in per_game)
        if lens.min()==0 or not per_game[1].any(1).all():
            raise ValueError('select only active seats')
        return cls(*per_game,*objects,lens)

    def positions(self):
        n=len(self.lengths)
        game=torch.arange(n).repeat_interleave(self.lengths,output_size=len(self.zone))
        offset=(self.lengths.cumsum(0)-self.lengths)[game]
        return game,torch.arange(len(self.zone))-offset

    def decisions(self, scores):
        chosen=scores.argmax(1)
        if not self.options.gather(1,chosen[:,None]).all():
            raise ValueError('invalid decision')
        return chosen

