"""One search session per game. Never share clocks, history or a policy namespace between sessions."""
from copy import deepcopy
from types import SimpleNamespace
from dataclasses import dataclass,field
import torch
import numpy as np
from fa3.actions import resolve
from .rollout import Search,Exhausted
from .rules import (boss92,early99,fall41,steady82,duel156,policy as tactics,
    runner,criterion,upgrade,options32,horizons,batch_levels31)

class Review:
    flags=frozenset(('three','middle','balanced','trade','drop','share'))
    def suggest(self,*args):return []
    def scores(self,v,live,p,log):return p

def alternatives(names,weights,first):
    def category(k):
        parts=names[k].split()
        if parts[0]=='copy':return ('use','pick')[int(parts[1])]
        return parts[0]
    order=sorted(names,key=lambda k:(-float(weights[k]),k))
    strong=[k for k in order[:8] if weights[k]>.0005]
    selected=list(dict.fromkeys([first]+strong))
    verbs={category(k) for k in selected}
    for i in order:
        if len(selected)>=len(strong)+4:break
        if category(i) not in verbs:
            verbs.add(category(i))
            selected.append(i)
    for i in order:
        if len(selected)>=len(strong)+4:break
        if i not in selected:selected.append(i)
    return selected

def vote(trace):
    return criterion.choose([(ids,n,{k:q/n for k,q in zip(ids,[0.]+diff,strict=True)}) for ids,n,diff in trace])

def contest(step,t,names,base,place):
    y,w=step.root
    p=y[0].softmax(-1).numpy()
    win=float(w[0,-1]);raw=int(y[0].argmax())
    if win>=.955 or p.max()>=.998 or len(names)<2:return base,None
    active=alternatives(names,p,base)
    sums=dict.fromkeys(active,0.)
    history=[]
    result=base
    def draw(start,n):
        values=step.play_out(step.policy,t,np.zeros(n*len(active),'i8'),
                             np.repeat(active,n).astype('i8'),np.tile(np.arange(start,start+n,dtype='i8'),len(active)))
        # The medium evaluator converts each simulation to double before pairing.
        values=values.reshape(len(active),n)
        return (values[1:]-values[0]).astype(float).sum(1).tolist()
    for index,(start,n,keep) in enumerate(((64,8,4),(72,16,2),(88,48,0))):
        if len(active)==1:break
        if index==2 and runner.leader374(history,active):n=24
        delta=draw(start,n)
        if n==24 and vote(history+[(active,n,delta)])!=active[1]:
            delta=[a+b for a,b in zip(delta,draw(112,24),strict=True)]
            n=48
        history.append((active,n,delta))
        if not keep:
            result=vote(history)
            break
        for move,score in zip(active[1:],delta,strict=True):sums[move]+=score
        ordered=sorted(active[1:],key=lambda a:-sums[a])[:keep]
        active=[base]+[a for a in ordered if sums[a]>0]
        if len(active)>1 and runner.cut303(history,0,step.root,place,'agree24'):break
    note=dict(mid=result,light=base,place=place,raw=raw,w=win,trace=history,challenge=None)
    return result,note

@dataclass
class Memory:
    upgrade:dict=field(default_factory=upgrade.initial)
    trade:set=field(default_factory=set)
    fall:set=field(default_factory=set)
    steady:set=field(default_factory=set)
    early:set=field(default_factory=set)
    boss:set=field(default_factory=set)
    duel:set=field(default_factory=set)
    rescued:bool=False

class GameSearch:
    def __init__(self,policy,level,stream):
        if level not in ('none','light','medium') or not 0<=stream<512:raise ValueError('invalid search configuration')
        self.level=level
        self.policy=policy
        self.stream=stream
        self.history=[]
        self.memory=Memory()

    def decide(self,table,*,start=None,limit=None,trace=None):
        # Passing a check index replays a fixed amount of computation, 0 runs to completion.
        op=Search(self.policy,self.level,start=start,limit=limit,record=trace)
        op.review=Review()
        if hasattr(table,'budget'):table.budget(op)
        v=table.observe()
        names=dict(table.deeds()[0][0])
        place=int(v['place'][0])
        i,k=self.stream,len(self.history)
        memory=deepcopy(self.memory)
        forced=options32.followup(self.history,names,place)
        if forced is not None:
            row=dict(k=k,a=forced,forced=True,place=place,extra=dict(base=forced,final=self.history[-1]['extra']['final']))
        else:
            try:
                row=self.search(op,memory,table,names,v,i,k,place)
                op.check()
            except Exhausted:
                choice=op.choices[-1][1]
                w=op.root[1]
                row=dict(k=k,a=choice,place=place,timeout=True,extra=dict(base=choice,place=place,tests=[],
                    final=float(w[0,-1]),survive=float(w[0,place])))
                memory=self.memory
        a=int(row['a'])
        row['name']=names[a]
        plan=resolve(a,list(names.items()),torch.from_numpy(v['offered'][0]))
        self.memory=memory
        self.history.append(row)
        return plan,row,op

    def search(self,op,m,t,names,v,i,k,place):
        net=self.policy
        y,w=op.ask(net,v,np.array([0],dtype='i8'))
        if self.level=='none':
            a=int(y[0].argmax())
            return dict(k=k,place=place,a=a,extra={'base':a,'final':float(w[0,-1])})
        choice=op.light(t)
        op.commit('light',choice)
        op.stage='middle'
        detail=None
        middle=self.level=='medium'
        if middle:choice,detail=contest(op,t,names,choice,place)
        op.commit('middle',choice)
        op.stage='extras'
        initial=choice
        if detail and detail['light']!=choice:
            choice=runner.fallback336(detail,choice,float(w[0,-1]),float(w[0,place]),names)
        choice,note=upgrade.additions(op,net,t,v,self.level,i,k,choice,detail,y,w,m.upgrade)
        if middle:note['orig336']=initial
        op.commit('upgraded',choice)
        third=None
        if not m.rescued:
            third=tactics.decide(t,v,0,choice,tactics.offset(i,k),lambda *args:op.paired(net,*args))
            if third:
                m.rescued=third['pick']!=choice
                choice=third['pick']
        op.commit('tactical',choice)
        row=dict(k=k,place=place,third=third,extra=note,detail=detail,aim=None,addon=None,drop=None,opening=None)
        if middle:
            op.stage='shop'
            addon=options32.decide(op.review.flags,t,op,net,v,i,k,choice,op.root,detail,m.trade)
            row['addon']=addon
            if addon:choice=addon['action']
            op.stage='review'
            drop=None if addon else fall41.decide(op,net,t,op.root,i,k,place,choice,self.history,m.fall)
            if drop:choice=drop['pick']
            steady=None
            if not (drop or addon) and v['global'][0,235]==1 and v['counts'][0]>=2:
                steady=steady82.decide(op,net,t,op.root,i,k,place,choice,self.history,m.steady,16)
                if steady:choice=steady['pick']
            early,choice=early99.decide(op,net,t,v,op.root,i,k,choice,note,self.history,m.early,drop or addon or steady)
            if not addon:op.commit('review',choice)
            op.stage='boss'
            boss,choice=boss92.decide(op,net,t,v,op.root,i,k,choice,note,self.history,m.boss,early or drop or addon or steady)
            row.update(a=choice,drop=drop,steady=steady,early99=early,boss92=boss,name=names[choice])
            api=SimpleNamespace(h=horizons,bat=batch_levels31)
            duel=duel156.decide(api,op,net,t,v,op.root,i,k,row,m.duel)
            row['duel156']=duel
            if duel:choice=duel['pick']
        row['a']=choice
        return row

