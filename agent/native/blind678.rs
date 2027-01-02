// Small fixed-width kernels for the fa3 CPU evaluator. Use separate f32
// operations in training feature order, even for non-contiguous batches.
use std::slice::{from_raw_parts as read,from_raw_parts_mut as write};
#[inline(always)]
fn affine<const N:usize>(x:&[f32],w:&[f32],order:&[u8],out:&mut [f32;N]) {
    let (w,b)=w.split_at(x.len()*N);
    if N>2 {out.copy_from_slice(b)}
    for h in 0..x.len(){
        let k=if order.is_empty(){h}else{order[h] as usize};
        let z=x[k];
        if z==0.0 {continue}
        for (v,&c) in out.iter_mut().zip(&w[k*N..(k+1)*N]){*v+=z*c}
    }
    for (y,&c) in out.iter_mut().zip(b){
        if N==2 {*y+=c} else {*y=y.max(0.)}
    }
}
// Python validates all strides, extents and scalar types before entering.
#[no_mangle]
pub unsafe extern "C" fn blind_eval(n:usize,x:*const f32,w:*const f32,order:*const u8,y:*mut f32){
    let (w1,w)=read(w,13298).split_at(89*96);
    let (w2,w3)=w.split_at(97*48);
    let ord=read(order,88);
    for (row,dst) in read(x,n*88).chunks_exact(88).zip(write(y,n*2).chunks_exact_mut(2)){
        let (mut a,mut b,mut z)=([0.;96],[0.;48],[0.;2]);
        affine(row,w1,ord,&mut a);
        affine(&a,w2,&[],&mut b);
        affine(&b,w3,&[],&mut z);
        dst.copy_from_slice(&z);
    }
}
// Independently accumulate rank, pair, trip and straight probabilities.
// NumPy retains the exponential and final suit/hand combination.
#[no_mangle]
pub unsafe extern "C" fn draws(n:usize,width:usize, kept:*const u8,cap:*const u8,
        draws:*const u8,tails:*const f32,kinds:*const f32,th:*const f32,
        miss:*mut f32, extra:*mut f32){
    let counts=read(kept,n*13);
    let deck=read(cap,13);
    let steps=read(draws,n*2);
    let table=read(tails,29*27*6);
    let power=read(kinds,52);
    let threshold=read(th,n*8);
    let dst=write(miss,n*16);
    let more=write(extra,n*6);
    for i in 0..n {
        let hand=&counts[i*13..][..13];
        for t in 0..2 {
            let j=i*2+t;
            let row=&mut dst[j*8..][..8];
            let bar=&threshold[i*8..][..8];
            let odds=&table[steps[j] as usize*162..][..162];
            let (mut two,mut three)=(0f32,0f32);
            for r in 0..13 {
                let have=hand[r] as usize;
                let p=&odds[deck[r] as usize*6..][..6];
                let mut found=[0f32;8];
                if have<2{two+=p[2-have]}
                if have<3{three+=p[3-have]}
                for size in have.max(1)..=4 {
                    let strength=power[(size-1)*13+r];
                    let pr=p[size-have];
                    if strength<=0. || pr==0. {continue}
                    for h in 0..8 {
                        if found[h]==0. && strength>=bar[h] {found[h]=pr}
                    }
                }
                for h in 0..8 {row[h]*=1.-found[h]}
            }
            let mut none=1f32;
            let one=|m:usize| odds[m.min(26)*6+1];
            for low in 0..10 {
                let mut missing=[0usize;5];
                let mut len=0;
                for k in 0..5{
                    let r=(low+12+k)%13;
                    if hand[r]==0{missing[len]=deck[r] as usize;len+=1}
                }
                let size=(len+width).saturating_sub(5);
                missing.sort_unstable_by(|a,b| b.cmp(a));
                let [a,b,c,d,e]=missing;
                let chance=match size{
                    0=>1.,
                    1=>one(a),
                    2=>one(a)+one(b)-one(a+b),
                    3=>one(a)+one(b)+one(c)-one(a+b)-one(a+c)-one(b+c)+one(a+b+c),
                    4=>one(a)*one(b)*one(c)*one(d),
                    _=>one(a)*one(b)*one(c)*one(d)*one(e),
                };
                none*=1.-chance;
            }
            more[j]=two;
            more[j+2*n]=three;
            more[j+4*n]=none;
        }
    }
}
