"""CPU FP32 evaluation of the 88-input blind model stored in the fa3 checkpoint."""
import math
from functools import lru_cache
import numpy as np
from .state import SUITS
F=np.float32
SPECIAL='hook arm eye mouth psychic fish house mark wheel serpent pillar final_heart final_bell final_acorn'.split()
BARS=np.array([1,.7,.5,.35,.25,.17,.1,.05],dtype='f')
LOCAL=[11,12,*range(15,31),*range(55,67),83,84]
ORDER=[j for j in range(88) if j not in LOCAL]+LOCAL

def sigmoid(x):
    return 1/(1+np.exp(np.clip(-x,-85,85)))

def logodds(x):
    p=np.clip(np.asarray(x,'f'),F(.0001),F(.9999))
    return np.log(p/(1-p))/6

class Estimate:
    def __init__(self,weights):
        if hasattr(weights,'detach'):weights=weights.detach().cpu().numpy()
        w=np.asarray(weights,'f').ravel()
        if len(w)!=13298 or not np.isfinite(w).all():raise ValueError(('fa3 estimate',w.shape))
        self.weights=np.ascontiguousarray(w)

    def run(self,x):
        from .ranking import forward
        return forward(x,self.weights,ORDER)

@lru_cache(192)
def tails(n):
    # Hypergeometric distribution for seeing at least t successes.
    N=min(96,n)
    z=np.ones((29,27,6),'f')
    for d in range(29):
        k=min(N,d)
        denom=math.comb(N,k)
        for h in range(27):
            hits=min(h,N)
            above=denom
            for t in range(1,6):
                if t-1<=k:above-=math.comb(hits,t-1)*math.comb(N-hits,k-t+1)
                z[d,h,t]=above/denom
    return z

def card_counts(cards,keys,visible=True):
    a=np.zeros((len(cards),18),np.int32)
    for i,c in enumerate(cards):
        if visible and c['facing']!='front':continue
        if c['key']=='m_stone':
            a[i,0]=1
            continue
        a[i,c['rank']-1]=1
        if c['key']=='m_wild' and not c['debuff']:a[i,14:]=1
        else:
            j=SUITS.index(c['suit'])
            a[i,14+j]=1
            if 'j_smeared' in keys:a[i,14+(j^2)]=1
    return a

class Draw:
    def __init__(self,cards,keys,power):
        self.keys=keys
        self.n=len(cards)
        self.deck=card_counts(cards,keys,False).sum(axis=0)
        self.tails=tails(self.n)
        self.power=power
        self.size=4 if 'j_four_fingers' in keys else 5
        self.levels=power.levels(self.deck[1:14])

    def fresh(self,count,discards,need,serpent=False):
        """Evaluate a fresh hand without constructing the held-card paths."""
        samples=np.column_stack((count,count+discards*np.where(serpent,3,5))).clip(0,28).astype(int)
        cap=self.deck.clip(0,26)
        rank=self.tails[samples[:,:,None],cap[None,None,1:14],1:5]
        bar=np.asarray(need,'f')[:,None]*BARS
        meets=self.power.kinds.T[None,:,:,None]>=bar[:,None,None,:]
        first=meets.argmax(axis=2)
        prob=np.take_along_axis(rank,first[:,None,:,:],axis=-1)
        rest=np.cumprod(np.where(meets.any(axis=2)[:,None,:,:],1-prob,F(1)),axis=2)[:,:,-1,:]
        def combine(value,p):
            rest[:]*=1-p[:,:,None]*(value>=bar)[:,None,:]
        twos=rank[:,:,:,1].cumsum(2)[:,:,-1]
        two=np.exp(-twos)
        combine(self.power.twopair,1-two*(1+twos))
        combine(self.power.house,(1-np.exp(-rank[:,:,:,2].cumsum(2)[:,:,-1]))*(1-two)*F(.5))
        for strength,suit in zip(self.power.flush,cap[14:]):
            combine(strength,self.tails[samples,suit,self.size])
        # From an empty hand, every straight needs four or five distinct ranks.
        runs=np.lib.stride_tricks.sliding_window_view(cap[[13,*range(1,14)]],5)
        high=np.sort(runs,axis=1)[:,::-1][:,:self.size]
        hit=self.tails[samples[:,:,None,None],high,1].cumprod(axis=3)[:,:,:,-1]
        combine(self.power.straight,1-(1-hit).cumprod(axis=2)[:,:,-1])
        return (1-rest).reshape(len(count),16)

    def chances(self,kept,count,discards,need,made,serpent=False):
        # Each row describes a subset left in hand. Two horizons share the same thresholds.
        rows=len(kept)
        near=np.broadcast_to(count,(rows,))
        draws=np.column_stack((near,near+np.asarray(discards)*(3 if serpent else 5))).clip(0,28).astype(int)
        ranks=kept[:,1:14]
        cap=self.deck.clip(0,26)
        threshold=np.asarray(need,'f').reshape(-1,1)*BARS
        miss=np.broadcast_to((np.asarray(made).reshape(-1,1)<threshold)[:,None,:],(rows,2,8)).astype('f',order='C')
        def want(value,prob):
            miss[:]*=1-prob[:,:,None]*(value>=threshold)[:,None,:]
        from .ranking import events
        two,three,empty=events(ranks,cap[1:14],draws,self.tails,self.power.kinds,threshold,miss,self.size)
        pairs=(ranks>=2).sum(1)[:,None]
        trips=(ranks>=3).any(1)[:,None]
        p=np.exp(-two)
        want(self.power.twopair,np.where(pairs>=2,1,np.where(pairs>0,1-p,1-p*(1+two))))
        want(self.power.house,np.where(trips,1,1-np.exp(-three))*np.where(pairs>=2,1,1-p)*np.where(pairs==0,F(.5),F(1)))
        for j in range(4):
            short=(self.size-kept[:,14+j]).clip(0,5)
            want(self.power.flush[j],self.tails[draws,cap[14+j],short[:,None]])
        want(self.power.straight,1-empty)
        return (1-miss).reshape(rows,16)

    def encode(self,hands,discards,need,size,boss,kept=None,near=None,made=0):
        n=len(need)
        hands,discards,size=np.broadcast_arrays(hands,discards,size,np.asarray(need))[0:3]
        boss=np.broadcast_to(boss,(n,))
        ind=np.arange(n)
        bar=np.maximum(np.asarray(need,'f'),1)
        x=np.zeros((n,88),'f')
        x[ind,hands.astype(int).clip(1,5)-1]=1
        x[ind,5+discards.astype(int).clip(0,5)]=1
        x[:,13]=self.n/52
        x[:,14]=size/8
        x[:,47:55]=np.clip((self.levels[None,:]-np.log2(bar[:,None]))/4,-2,1)
        for j,key in enumerate(SPECIAL):x[:,67+j]=boss=='bl_'+key
        x[:,81:83]=np.clip(self.power.situational/2,-1,1)
        if kept is None:
            x[:,31:47]=self.fresh(size,discards,bar,boss=='bl_serpent')
        else:
            unique,back=np.unique(np.column_stack([size,discards,bar,boss=='bl_serpent']),axis=0,return_inverse=True)
            full=self.fresh(unique[:,0],unique[:,1],unique[:,2],unique[:,3].astype(bool))
            x[:,31:47]=full[back.ravel()]
        if kept is None:
            kept=np.zeros((n,18),int);near=np.minimum(size,self.n)
            x[:,15:31]=x[:,31:47]
        else:
            x[:,15:31]=self.chances(kept,near,discards,bar,made,np.all(boss=='bl_serpent'))
        x[:,11]=near/8
        x[:,12]=kept[:,:14].sum(1)/8
        x[:,55]=np.clip(np.log2(np.maximum(F(1),made)/bar)/4,-2,1)
        ranks=kept[:,1:14]
        x[:,56]=(ranks==2).sum(1)/3
        x[:,57]=(ranks==3).sum(1)
        x[:,58]=(ranks>=4).sum(1)
        x[ind,57+kept[:,14:].max(1).clip(2,5)]=1
        present=ranks[:,[-1,*range(13)]]>0
        runs=np.lib.stride_tricks.sliding_window_view(present,5,axis=1).sum(2).max(1)
        x[ind,61+runs.clip(2,5)]=1
        x[:,83]=x[:,12]==0
        x[:,84]=kept[:,0]/4
        return x

