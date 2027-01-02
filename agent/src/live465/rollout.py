"""Evaluate independent futures. All branching and scoring use the supplied game instance."""
import numpy as np
import time

class Exhausted(Exception):
    pass

def share_finish(view,finished,results,seen):
    """Give identical blind-end inputs one FP32 value within this comparison."""
    if not len(finished):return
    ends=np.cumsum(view['counts'])
    for i in finished:
        end=ends[i]
        objects=slice(end-view['counts'][i],end)
        key=tuple(view[k][i].tobytes() for k in ('global','place','came','offered'))+tuple(
            view[k][objects].tobytes() for k in ('ids','areas','items'))
        results[i]=seen.setdefault(key,results[i])

class Search:
    def __init__(self, policy, level, *, start=None, limit=None, record=None):
        self.policy=policy
        self.level=level
        self.choices=[]
        self.trace=record
        self.calls=self.positions=self.branches=self.checks=0
        self.limit=limit
        self.deadline=(time.monotonic() if start is None else start)+(4.45 if level=='light' else 19.15)
        self.H=self
        self.root=None
        self.stage='root'
        self.delta={}

    def check(self):
        self.checks+=1
        if self.limit is not None:
            expired=self.checks==self.limit
        else:
            expired=time.monotonic()>=self.deadline
        if self.choices and expired:
            raise Exhausted()

    def commit(self,point,choice):
        self.check()
        self.choices.append((point,int(choice)))

    def evaluate(self,v,seats):
        answer=self.policy.search(v,seats)
        self.calls+=1
        self.positions+=len(seats)
        if self.trace is not None:self.trace(*answer)
        return answer

    def ask(self,policy,v,seats):
        self.check()
        if self.level=='medium' and len(seats)>=8:
            from .rules.share42 import reduce_rows
            take,back=reduce_rows(v,seats)
        else:
            take,back=seats,None
        if back is None:
            result=self.evaluate(v,seats)
        else:
            import torch
            if len(take)<4:take=np.pad(take,(0,4-len(take)),mode='edge')
            result=tuple(x.index_select(0,torch.from_numpy(back)) for x in self.evaluate(v,take))
        if self.root is None:
            self.root=result
            self.commit('raw',result[0][0].argmax().item())
        self.check()
        return result

    def play_out(self,policy,t,seats,actions,deals):
        self.branches+=len(seats)
        fork,event=t.branch(seats,actions,deals,True)
        remaining=np.ones(len(actions),bool)
        result=np.empty(len(actions),np.float32)
        # Medium deduplicates each forward pass. Different pass sizes can
        # otherwise turn exactly equal outcomes at different depths into wins.
        seen={} if self.level=='medium' else None
        for _ in range(4096):
            done=remaining & event['over']
            result[done]=event['won'][done]
            remaining[done]=False
            live=np.flatnonzero(remaining)
            if not len(live):return result
            view=fork.observe()
            y,chance=self.ask(policy,view,live)
            reached=event['fought'][live].astype(bool)
            finished=live[reached]
            result[finished]=chance[:,-1].numpy()[reached]
            if seen is not None and (seen or not reached.all()):
                share_finish(view,finished,result,seen)
            remaining[finished]=False
            if reached.all():return result
            step=np.zeros(len(actions),np.int64)
            step[live[~reached]]=y.argmax(1).numpy()[~reached]
            event=fork.step(step)
        raise RuntimeError('simulation did not reach a blind boundary')

    def _first_deals(self,policy,t,seats,actions,samples):
        # A single expensive deal can otherwise consume the entire clock.
        # Compare all actions on identical deals. Only completed columns
        # may replace the fallback. Never eliminate an action mid-round.
        values=np.empty((len(actions),len(samples)),np.float32)
        for k,deal in enumerate(samples):
            values[:,k]=self.play_out(policy,t,seats,actions,np.full_like(actions,deal))
            self.check()
            if k+1<len(samples):
                gains=(values[:,:k+1]-values[:1,:k+1]).sum(1)
                # Keep the policy choice on a numerical tie.
                best=int(np.argmax(gains)) if gains.max()>1e-6*(k+1) else 0
                self.commit('deal',actions[best])
        return values

    def outcomes(self,policy,t,seats,moves,samples):
        valid=moves>=0
        group,slot=np.nonzero(valid)
        width=len(samples)
        if (self.limit is None and self.stage=='light' and getattr(t,'all_down',False)
                and len(seats)==1 and width==8 and samples[0]==0 and valid[0,0]):
            batch=self._first_deals(policy,t,seats[group],moves[group,slot],samples)
        else:
            batch=self.play_out(policy,t,np.repeat(seats[group],width),
                                np.repeat(moves[group,slot],width),np.tile(samples,len(group)))
        scores=np.full((*moves.shape,width),np.nan,dtype=np.float32)
        scores[valid]=batch.reshape(-1,width)
        self.check()
        if self.stage=='light':
            changes=(scores[0]-scores[0,0]).sum(1)
            for slot,a in enumerate(moves[0]):
                if a>=0:self.delta[int(a)]=self.delta.get(int(a),0.)+float(changes[slot])
            self.commit('batch',max((int(a) for a in moves[0] if a>=0),key=self.delta.get))
        return scores

    def paired(self,net,t,seat,moves,start,size):
        a=self.outcomes(net,t,np.asarray([seat],dtype=np.int64),
                        np.asarray([moves],dtype=np.int64),np.arange(start,start+size,dtype=np.int64))[0]
        if not np.isfinite(a).all():raise ValueError('invalid score')
        return a

    def light(self,table):
        logits,forecast=self.root
        probs=logits.softmax(-1)[0]
        raw=int(logits[0].argmax())
        tie_break=logits[0].clone()
        tie_break[raw]=float('inf')
        keys=tie_break.topk(8).indices
        top=probs[keys]
        if forecast[0,-1]>=.98 or top[0]>=.998 or top[1]<=.0005:return raw
        actions=np.where(top.numpy()>.0005,keys.numpy(),-1).astype('i8')
        # Per-round gains are rounded in FP32. Accumulate rounds without re-rounding.
        total=np.zeros(8,np.float64)
        self.stage='light'
        for start in (0,8,16):
            values=self.outcomes(self.policy,table,np.array([0],'i8'),actions[None],
                                 np.arange(start,start+8,dtype='i8'))[0]
            gains=(values-values[0]).sum(1)
            total+=gains
            actions[1:][~(total[1:]>0)]=-1
            if (actions[1:]<0).all():return int(actions[0])
        return int(actions[np.argmax(np.where(actions>=0,total,-np.inf))])

