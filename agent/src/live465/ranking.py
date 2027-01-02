"""Rank candidates consistently even at a tie on the shortlist boundary."""
from pathlib import Path
import ctypes,hashlib
import numpy as np

_LIB=Path(__file__).with_name('ranking560.dll').resolve()
_SHA='81ad554d0762327d4b01b6ff88a7cc7bf05f1b0728f2b1f9071060a66da391e3'
def _load():
    if hashlib.sha256(_LIB.read_bytes()).hexdigest()!=_SHA:
        raise RuntimeError('Candidate sort binary does not match this build')
    rank=ctypes.CDLL(str(_LIB)).rank_candidates
    rank.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    rank.restype=None
    return rank

_sort=_load()
def ranked(indices,worth,points=None):
    if len(indices)<2:return indices
    rows=np.empty((len(indices),3),np.float32)
    rows.view(np.uint32)[:,0]=indices
    rows[:,1]=worth[indices]
    rows[:,2]=0 if points is None else points[indices]
    _sort(rows.ctypes.data,len(indices))
    return rows.view(np.uint32)[:,0].tolist()


# The acceleration library consumes only local numeric arrays.
def _kernels():
    path=Path(__file__).with_name('blind678.dll').resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest()!='8a98c28297647fe8de014dcf3718df2c6b7f28e572c9d80e668f934594202147':
        raise RuntimeError('Unexpected evaluator library')
    lib=ctypes.CDLL(str(path))
    lib.blind_eval.argtypes=[ctypes.c_size_t]+[ctypes.c_void_p]*4
    lib.draws.argtypes=[ctypes.c_size_t]*2+[ctypes.c_void_p]*8
    lib.blind_eval.restype=lib.draws.restype=None
    return lib
_fast=_kernels()

def _array(a,dtype,shape):
    a=np.require(a,dtype=dtype,requirements=['C','A'])
    if a.shape!=shape:raise ValueError('invalid evaluator shape')
    return a

def forward(x,w,order):
    n=len(x)
    x=_array(x,'f',(n,88))
    w=_array(w,'f',(13298,))
    order=_array(order,'u1',(88,))
    dst=np.empty((n,2),'f')
    if n:_fast.blind_eval(n,x.ctypes.data,w.ctypes.data,order.ctypes.data,dst.ctypes.data)
    return dst

def events(ranks,cap,horizons,table,kinds,bar,miss,width):
    n=len(ranks)
    if width not in (4,5) or miss is not _array(miss,'f',(n,2,8)) or not miss.flags.writeable:
        raise ValueError('invalid draw arguments')
    out=np.empty((3,n,2),'f')
    args=(_array(ranks,'u1',(n,13)),_array(cap,'u1',(13,)),_array(horizons,'u1',(n,2)),
          _array(table,'f',(29,27,6)),_array(kinds,'f',(4,13)),_array(bar,'f',(n,8)),miss,out)
    if n:_fast.draws(n,width,*(a.ctypes.data for a in args))
    return out
