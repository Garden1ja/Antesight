"""Stateless FP32 evaluator for the averaged fa3 model. CPU only."""
from pathlib import Path
import hashlib
import torch
import torch.nn.functional as F
from .fields import Frames
from .actions import resolve

WEIGHTS='d35484d52ef8cbf26aa92a1b281773bbb4d589e148e44bfb991f61d3899446c9'

class Policy:
    def __init__(self, filename):
        with Path(filename).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=WEIGHTS:
                raise ValueError("Expected the locked fa3 weights")
            f.seek(0)
            data=torch.load(f,map_location='cpu',weights_only=True)
        if data['inputs']!=2 or data['shape']!={'width':256,'layers':4,'heads':8,'spread':3}:
            raise ValueError('unsupported model format')
        self.params=data['net_average']
        self.estimates=data['estimate']
        self.visible=torch.ones(132)
        self.visible[22]=0
        self.steps=torch.arange(24)

    def project(self, label, x):
        return F.linear(x,self.params[label+'.weight'],self.params.get(label+'.bias'))

    def normalize(self, label, x):
        return F.layer_norm(x,(256,),self.params[label+'.weight'],self.params[label+'.bias'])

    def tokens(self, f):
        def encode(tag, x):
            hidden=F.silu(self.project(tag+'.0',x))
            return self.project(tag+'.2',hidden)
        catalogue=self.params['id.weight']
        context=encode('world',f.global_state)
        event=self.params['came.weight'][f.history[:,0]]+catalogue[f.history[:,1]]
        objects=catalogue[f.identity]+self.params['area.weight'][f.zone]
        objects+=encode('item',f.features[:,:132]*self.visible)
        return torch.cat((context[:,:256],context[:,256:]+event,objects))

    def transform(self, f, game, ordinal):
        # Only the attention calculation needs padding. All dense layers use packed rows.
        x=self.tokens(f)
        size=len(f.lengths)
        # Padding changes the CPU attention kernel's rounding. Preserve the trained
        # evaluator's 50th/80th-percentile buckets, including ties at the cutoffs.
        order=torch.argsort(f.lengths)
        splits=(size//2,size*4//5,size) if size>=64 else (size,)
        address=torch.empty_like(f.lengths)
        runs=[]
        stop=start=0
        for cut in splits:
            members=order[start:cut]
            span=int(f.lengths[members[-1]])+2
            address[members]=stop+torch.arange(cut-start)*span
            mask=torch.arange(span)<(f.lengths[members,None]+2)
            end=stop+mask.numel()
            runs.append((slice(stop,end),mask[:,None,None,:],span))
            start,stop=cut,end
        slots=torch.cat((address,address+1,address[game]+ordinal+2))
        work=x.new_empty(stop,768)
        combined=x.new_empty(stop,256)
        for i in range(4):
            layer=f'blocks.{i}.'
            qkv=self.project(layer+'qkv',self.normalize(layer+'pre',x))
            work.zero_().index_copy_(0,slots,qkv)
            # 8 heads with 32 coordinates per head, three 256-wide projections.
            for region,valid,span in runs:
                heads=work[region].reshape(-1,span,3,8,32).transpose(1,3)
                att=F.scaled_dot_product_attention(*heads.unbind(2),attn_mask=valid)
                combined[region]=att.transpose(1,2).reshape(-1,256)
            messages=combined.index_select(0,slots)
            x=x+self.project(layer+'out',messages)
            gate=self.project(layer+'up',self.normalize(layer+'mid',x))
            x=x+self.project(layer+'down',gate[:,:768]*F.silu(gate[:,768:]))
        return self.normalize('norm',x).split((size,size,len(game)))

    def forecast(self, f, summary):
        index=(self.steps-f.stage[:,None]).clamp(0,5)
        prior=f.global_state[:,83:89].gather(1,index)
        gain=self.params['follow'][index]+self.project('trust',summary)
        return self.project('passing',summary)+gain*prior

    def price(self, features, zones, ids, summary, item):
        # Each object supports two possible actions with 19 effects each.
        effects=features[:,132:].reshape(-1,2,19)
        amount=features[:,22]
        special=(zones>=9).float()
        extra=(amount*(1-special))[:,None,None].expand(-1,2,1)
        changes=self.project('change',torch.cat((effects,extra),2))
        state=self.project('scene',summary)[ids]+self.project('thing',item)
        nonlinear=self.project('rate',F.silu(state.unsqueeze(1)+changes))
        score=self.project('acts',item)+nonlinear.diagonal(dim1=1,dim2=2)
        score+=(effects*self.project('weigh',summary)[ids,None]).sum(2)
        boost=amount*10*special*self.project('agree',summary).exp()[ids,0]
        score[:,0]+=boost
        return score

    def actions(self, f, game, ordinal, summary, objects):
        # Action 0 and 1 apply to the whole state. The remaining actions address objects.
        row=game*144+ordinal
        enabled=f.options[:,2:].reshape(-1,2)[row].any(1)
        bid=objects.new_zeros(len(objects),2)
        if enabled.any():
            bid[enabled]=self.price(f.features[enabled],f.zone[enabled],game[enabled],
                                    summary,objects[enabled])
        skip=f.zone==7
        bid[skip]=self.project('skip',objects)[skip].expand(-1,2)
        values=objects.new_zeros(f.options.shape)
        values[:,:2]=self.project('verbs',summary)
        idx=(row//144)*145+(row%144)+1
        values.view(-1,2)[idx]=bid
        values.masked_fill_(~f.options,-torch.inf)
        if skip.any():
            tag=torch.zeros_like(f.options)
            tag.view(-1,2)[idx[skip]]=True
            total=values.masked_fill(tag,-torch.inf).logsumexp(1,keepdim=True)
            values=torch.where(tag,values+total,values)
        return values

    @torch.inference_mode()
    def evaluate(self, f):
        with torch.autocast('cpu',enabled=False):
            game,ordinal=f.positions()
            main,future,objects=self.transform(f,game,ordinal)
            return self.actions(f,game,ordinal,main,objects),self.forecast(f,future)

    def __call__(self, view, seats=None):
        return self.evaluate(Frames.parse(view,seats))

    @torch.inference_mode()
    def search(self, view, seats=None):
        frames=Frames.parse(view,seats)
        scores,forecast=self.evaluate(frames)
        probabilities=forecast.sigmoid()
        probabilities[self.steps<frames.stage[:,None]]=1.
        return scores,probabilities.cumprod(1)

    def choose(self, view, seats=None):
        f=Frames.parse(view,seats)
        scores,_=self.evaluate(f)
        return f.decisions(scores)

    def plan(self, view, legal, seat=0):
        f=Frames.parse(view,[seat])
        scores,_=self.evaluate(f)
        index=int(f.decisions(scores)[0])
        return index,resolve(index, legal, f.options[0])

