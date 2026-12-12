#!/usr/bin/env python3
"""Check shared GPU sequence formulas against independent scalar derivatives.

This compiles the actual CUDA scalar bodies as host C++, without CUDA/ROCm or
an accelerator. It validates their arithmetic, not device execution or launch
behavior. Vulkan/OpenCL use these same bodies through the portable generator.
"""
from pathlib import Path
import os
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def source_bodies():
    recurrent = (ROOT / 'src/runtimes/cuda/CudaRecurrentOps.cuh').read_text()
    recurrent = recurrent[recurrent.index('struct SequenceArena'):recurrent.index('__global__ void recurrent_kernel')]
    attention = (ROOT / 'src/runtimes/cuda/CudaAttentionOps.cuh').read_text()
    attention = attention[attention.index('__global__ void attention_add_bias'):attention.index('inline bool attention(')]
    return (recurrent + attention).replace('__device__', '').replace('__global__', '').replace('__shared__', '')


HARNESS = r'''
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include "LayerTypes.hpp"
#include "sequence_formula_reference.hpp"
namespace CudaOperationGeometry {
struct Attention {
 int ed=0,ked=0,heads=0,q=0,k=0; bool cross=false,causal=false;
 int qbias=-1,obias=-1; size_t mainParameters=0,output=0;
};
}
namespace CudaNativeOps {
struct Index { int x=0; } blockIdx, threadIdx, blockDim;
constexpr int threads=1;
float reduce_sum(float x,float*) { return x; }
float reduce_max(float x,float*) { return x; }
float rsqrtf(float x) { return 1.f/std::sqrt(x); }
@@SOURCE@@
}
using FormulaReference::recurrent_reference;
using FormulaReference::attention_reference;
using Vec=std::vector<double>;
using FVec=std::vector<float>;
using G=CudaOperationGeometry::Attention;
size_t checks=0;
void check(double got,double want,const std::string& label,double tol=4e-5) {
 ++checks;
 if(!std::isfinite(got) || std::abs(got-want)>tol*(1.+std::abs(want))) {
  std::cerr<<label<<": got "<<got<<", expected "<<want<<'\n'; std::exit(1);
 }
}
Vec values(size_t n,double scale,double phase) {
 Vec v(n); for(size_t i=0;i<n;++i)v[i]=scale*std::sin(.71*i+phase); return v;
}
FVec floats(const Vec& v) { return FVec(v.begin(),v.end()); }
double dot(const Vec& a,const Vec& b) {
 double s=0; for(size_t i=0;i<a.size();++i)s+=a[i]*b[i]; return s;
}
double sigmoid(double x) { return 1./(1.+std::exp(-x)); }

template<class Loss> void gradient_check(Vec& vars,const FVec& got,Loss loss,const std::string& label) {
 if(vars.size()!=got.size()) { std::cerr<<label<<" size\n";std::exit(1); }
 const double eps=1e-5;
 for(size_t i=0;i<vars.size();++i) {
  double saved=vars[i];vars[i]=saved+eps;double plus=loss();
  vars[i]=saved-eps;double minus=loss();vars[i]=saved;
  check(got[i],(plus-minus)/(2*eps),label+"["+std::to_string(i)+"]");
 }
}
void recurrent_case(LayerType type,bool bias) {
 using namespace CudaNativeOps;
 const int T=3,I=2,H=3,gates=type==LayerType::RNN?1:(type==LayerType::GRU?3:4);
 Vec x=values(T*I,.6,.3),w=values(gates*H*(I+H+(bias?2:0)),.38,.8),dy=values(T*H,.7,.2);
 FVec xf=floats(x),wf=floats(w),dyf=floats(dy),y(T*H),dx(T*I),dw(w.size());
 FVec storage(12*T*H+8*H);
 SequenceArena arena{storage.data(),0,storage.size()};
 SequenceLayer layer{type,T,I,H,bias,wf.data(),wf.size(),SequenceVector(dw.data(),dw.size())};
 SequenceVector xv(xf.data(),xf.size()),yv(y.data(),y.size()),gv(dyf.data(),dyf.size()),dxv(dx.data(),dx.size());
 if(!recurrent_forward_reference(xv,&yv,layer,arena))std::exit(2);
 Vec expected=recurrent_reference(type,T,I,H,bias,x,w);
 for(size_t i=0;i<y.size();++i)check(y[i],expected[i],"recurrent forward",2e-6);
 arena.used=0;const SequenceVector* in[]={&xv};const SequenceVector* go[]={&gv};
 if(!recurrent_backward_reference(in,go,&dxv,layer,arena))std::exit(3);
 auto loss=[&](){return dot(recurrent_reference(type,T,I,H,bias,x,w),dy);};
 gradient_check(x,dx,loss,"recurrent dx");gradient_check(w,dw,loss,"recurrent dw");
}

template<class Fn> void launch(int count,Fn fn) {
 CudaNativeOps::blockDim.x=1;CudaNativeOps::threadIdx.x=0;
 for(int i=0;i<count;++i) {CudaNativeOps::blockIdx.x=i;fn();}
}
void attention_case(bool cross,int bias_blocks,bool causal) {
 using namespace CudaNativeOps;
 G g;g.ed=4;g.ked=4;g.heads=2;g.q=cross?2:3;g.k=3;g.cross=cross;g.causal=causal;
 g.mainParameters=4*g.ed*g.ed;g.output=g.q*g.ed;
 if(bias_blocks==4)g.qbias=g.mainParameters;
 if(bias_blocks)g.obias=g.mainParameters+(bias_blocks-1)*g.ed;
 Vec x=values(g.q*g.ed,.6,.2),kv=values(g.k*g.ked,.7,.5),w=values(g.mainParameters+bias_blocks*g.ed,.3,.7),dy=values(g.q*g.ed,.6,.8);
 FVec xf=floats(x),kvf=floats(kv),wf=floats(w),dyf=floats(dy);
 const int nq=g.q*g.ed,nk=g.k*g.ed,np=g.heads*g.q*g.k;
 FVec q(nq),k(nk),v(nk),p(np),ctx(nq),y(nq),dc(nq),ds(np),dq(nq),dk(nk),dv(nk),dx(nq),dkv(kvf.size()),dw(w.size());
 for(int part=0;part<3;++part) {
  int n=part?nk:nq;float* result=part==0?q.data():(part==1?k.data():v.data());
  launch(n,[&](){attention_project(cross && part?kvf.data():xf.data(),wf.data(),result,g,part,false,n);});
 }
 launch(g.heads*g.q,[&](){attention_probabilities(q.data(),k.data(),p.data(),g);});
 launch(nq,[&](){attention_context(p.data(),v.data(),ctx.data(),g,nq);});
 launch(nq,[&](){attention_output(ctx.data(),wf.data(),nullptr,y.data(),g,nq);});
 Vec expected=attention_reference(g,x,kv,w);
 for(size_t i=0;i<y.size();++i)check(y[i],expected[i],"attention forward",2e-6);
 // The backward pass reconstructs Q/K/V with the backward argument enabled.
 for(int part=0;part<3;++part) {
  int n=part?nk:nq;float* result=part==0?q.data():(part==1?k.data():v.data());
  launch(n,[&](){attention_project(cross && part?kvf.data():xf.data(),wf.data(),result,g,part,true,n);});
 }
 launch(g.heads*g.q,[&](){attention_probabilities(q.data(),k.data(),p.data(),g);});
 launch(nq,[&](){attention_context(p.data(),v.data(),ctx.data(),g,nq);});
 launch(nq,[&](){attention_output(ctx.data(),wf.data(),dyf.data(),dc.data(),g,nq);});
 launch(g.heads*g.q,[&](){attention_score_grad(p.data(),v.data(),dc.data(),ds.data(),g);});
 for(int part=0;part<3;++part) {
  int n=part?nk:nq;float* result=part==0?dq.data():(part==1?dk.data():dv.data());
  launch(n,[&](){attention_projected_grad(q.data(),k.data(),dc.data(),p.data(),ds.data(),result,g,part,n);});
 }
 launch(dw.size(),[&](){attention_weight_grad(xf.data(),kvf.data(),ctx.data(),dyf.data(),dq.data(),dk.data(),dv.data(),dw.data(),g,dw.size());});
 launch(nq,[&](){attention_input_grad(wf.data(),dq.data(),dk.data(),dv.data(),dx.data(),g,false,nq);});
 if(cross)launch(dkv.size(),[&](){attention_input_grad(wf.data(),dq.data(),dk.data(),dv.data(),dkv.data(),g,true,dkv.size());});
 auto loss=[&](){return dot(attention_reference(g,x,kv,w),dy);};
 gradient_check(x,dx,loss,"attention dx");gradient_check(w,dw,loss,"attention dw");
 if(cross)gradient_check(kv,dkv,loss,"attention dkv");
}
void attention_extreme_case(bool causal,float key_scale) {
 using namespace CudaNativeOps;
 G g;g.ed=g.ked=g.heads=1;g.q=g.k=2;g.causal=causal;g.mainParameters=4;
 FVec q{1,2},k{key_scale,2*key_scale},v{1,2},p(4),ctx(2);
 launch(2,[&](){attention_probabilities(q.data(),k.data(),p.data(),g);});
 launch(2,[&](){attention_context(p.data(),v.data(),ctx.data(),g,2);});
 for(float value:ctx)check(value,1.,"attention negative logits/causal mask");
}
int main() {
 for(auto type:{LayerType::RNN,LayerType::GRU,LayerType::LSTM})for(bool bias:{false,true})recurrent_case(type,bias);
 for(bool causal:{false,true}) {
  for(int blocks:{0,1,4})attention_case(false,blocks,causal);
  for(int blocks:{0,1})attention_case(true,blocks,causal);
  for(float key_scale:{-1e10f,-1e31f})attention_extreme_case(causal,key_scale);
 }
 std::cout<<"GPU_SEQUENCE_FORMULAS_HOST_OK "<<checks<<" checks (source bodies; no device execution)\n";
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix='mimir-gpu-sequence-formulas-') as tmp:
        source = Path(tmp) / 'sequence.cpp'
        binary = Path(tmp) / 'sequence'
        source.write_text(HARNESS.replace('@@SOURCE@@', source_bodies()))
        compiler = shlex.split(os.environ.get('CXX', 'c++'))
        subprocess.run(compiler + ['-std=c++17', '-O1', '-I', str(ROOT / 'src'), '-I', str(ROOT / 'Tests'), str(source), '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == '__main__':
    main()
