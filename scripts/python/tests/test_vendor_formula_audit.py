#!/usr/bin/env python3
"""Finite-difference checks of actual CUDA/HIP scalar source, compiled as host C++.

This does not validate accelerator execution, memory transfers or workgroup
scheduling. One serial thread executes each reduction; independent double
formulas supply the oracle. No external machine-learning framework is used.
"""
from pathlib import Path
import os
import re
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def definition(source, name, enum=False):
    pattern = (r"(?m)^enum class " + name + r"\b" if enum else
               r"(?m)^[^\n]*\b" + name + r"\s*\(")
    match = re.search(pattern, source)
    if match is None:
        raise RuntimeError(f"missing source definition: {name}")
    start = match.start()
    opening = source.index("{", match.end())
    depth = 1
    end = opening + 1
    while depth:
        if source[end] == "{":
            depth += 1
        elif source[end] == "}":
            depth -= 1
        end += 1
    return source[start:end] + (";" if enum else "")


def source_bodies():
    cuda = (ROOT / 'src/runtimes/cuda/CudaRuntime.cpp').read_text()
    native = (ROOT / 'src/runtimes/cuda/CudaNativeOps.cuh').read_text()
    training = (ROOT / 'src/runtimes/cuda/CudaTrainingOps.cuh').read_text()
    fusion = (ROOT / 'src/runtimes/PointwiseFusionKernels.cuh').read_text()
    hybrid = (ROOT / 'src/runtimes/cuda/HybridAttentionKernels.cuh').read_text()
    parts = [definition(cuda, 'CudaUnaryOp', True), definition(cuda, 'CudaBinaryOp', True)]
    for name in ('cuda_unary_kernel', 'cuda_unary_backward_kernel',
                 'cuda_binary_kernel', 'cuda_binary_backward_kernel'):
        parts.append(definition(cuda, name))
    for name in ('fusion_value', 'fusion_derivative'):
        parts.append(definition(fusion, name))
    for name in ('causal_mask', 'softmax_kernel', 'row_norm_kernel', 'row_norm_grad', 'row_norm', 'geglu_kernel'):
        body = definition(native, name)
        body = body.replace('row_norm_kernel<<<rows,threads>>>(', 'launch_blocks(rows,row_norm_kernel,')
        body = body.replace('row_norm_grad<<<(width+threads-1)/threads,threads>>>(',
                            'launch_blocks((width+threads-1)/threads,row_norm_grad,')
        parts.append(body)
    for name in ('dropout_kernel', 'reparameterize_kernel', 'batch_norm_kernel'):
        parts.append(definition(training, name))
    for name in ('hy_sig', 'hy_softplus', 'hy_decay_hazard', 'hy_decay_step_ratio',
                 'hy_delta', 'hy_delta_backward', 'hy_delta_reduce_qk',
                 'hy_delta_reduce_ab', 'hy_delta_reduce_params'):
        parts.append(definition(hybrid, name))
    return '\n'.join(parts).replace('__device__', '').replace('__global__', '').replace('__shared__', '')


HARNESS = r'''
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
using F=std::vector<float>;
using D=std::vector<double>;
enum class LayerType { LayerNorm, RMSNorm };
struct Layer {
 int in_features=0; bool affine=true,use_bias=true; float eps=1e-5f;
 LayerType type_enum=LayerType::LayerNorm; F weights;
 const float* getWeights() const { return weights.empty()?nullptr:weights.data(); }
 size_t getWeightsSize() const { return weights.size(); }
};
namespace CudaOperationGeometry {
struct BatchNorm { int channels=0,spatial=1,batch=0;bool affine=false,bias=false,running=false; };
}
struct Index { int x=0; } blockIdx,threadIdx,blockDim;
constexpr int threads=1;
float reduce_sum(float value,float*) { return value; }
float reduce_max(float value,float*) { return value; }
float rsqrtf(float value) { return 1.f/std::sqrt(value); }
struct Buffer {
 F data;float* ptr=nullptr;
 bool alloc(size_t n) { data.resize(n);ptr=data.data();return n>0; }
 bool upload(const float* from,size_t n) { std::copy_n(from,n,ptr);return true; }
 bool download(float* to,size_t n) const { std::copy_n(ptr,n,to);return true; }
};
bool finished() { return true; }
template<class Kernel,class... Args> void launch_blocks(int count,Kernel kernel,Args... args) {
 for(int block=0;block<count;++block) {blockIdx.x=block;threadIdx.x=0;blockDim.x=1;kernel(args...);}
}
@@SOURCE@@
size_t checks=0;
void check(double got,double want,const std::string& label,double tolerance=5e-5) {
 ++checks;
 if(!std::isfinite(got) || std::abs(got-want)>tolerance*(1.+std::abs(want))) {
  std::cerr<<label<<": got "<<got<<", expected "<<want<<'\n';std::exit(1);
 }
}
void require(bool ok,const std::string& label) {if(!ok) {std::cerr<<label<<'\n';std::exit(1);}}
F floats(const D& values) {return F(values.begin(),values.end());}
double dot(const D& a,const D& b) {double sum=0;for(size_t i=0;i<a.size();++i)sum+=a[i]*b[i];return sum;}
template<class Loss> void gradcheck(D& x,const F& dx,Loss loss,const std::string& label) {
 require(x.size()==dx.size(),label+" size");
 for(size_t i=0;i<x.size();++i) {
  const double saved=x[i],h=1e-5;x[i]=saved+h;const double plus=loss();
  x[i]=saved-h;const double minus=loss();x[i]=saved;
  check(dx[i],(plus-minus)/(2*h),label+"["+std::to_string(i)+"]");
 }
}
double activation(double x,int op) {
 const double sigmoid=1./(1.+std::exp(-x));
 switch(op) {
  case 0:return std::max(0.,x);case 1:return x>0?x:.13*x;
  case 2:return sigmoid;case 3:return std::tanh(x);case 4:return x*sigmoid;
  case 5:return .5*x*(1.+std::tanh(std::sqrt(2./std::acos(-1.))*(x+.044715*x*x*x)));
  case 6:return std::log1p(std::exp(x));case 7:return x*std::tanh(std::log1p(std::exp(x)));
  case 8:return std::clamp((x+3.)/6.,0.,1.);case 9:return x*std::clamp((x+3.)/6.,0.,1.);
 }
 return x;
}
void activations() {
 for(int op=0;op<10;++op)for(float x:{-6.f,-2.1f,-.2f,.4f,1.7f,5.f}) {
  float value=0,gradient=0,upstream=.73f;
  launch_blocks(1,cuda_unary_kernel,&x,&value,1,op,.13f);
  launch_blocks(1,cuda_unary_backward_kernel,&x,&upstream,&gradient,1,op,.13f);
  double h=1e-5,want=(activation(x+h,op)-activation(x-h,op))/(2*h);
  check(value,activation(x,op),"activation forward");check(gradient,upstream*want,"activation backward");
  check(fusion_value(x,op,.13f),activation(x,op),"fusion forward");
  check(fusion_derivative(x,op,.13f),want,"fusion derivative");
 }
 for(float x:{-1e20f,1e20f}) {
  float g=1,result=0;launch_blocks(1,cuda_unary_backward_kernel,&x,&g,&result,1,5,.13f);
  check(result,x>0?1:0,"GELU saturated derivative",0);
  check(fusion_derivative(x,5,.13f),x>0?1:0,"fusion GELU saturated derivative",0);
  F gate={2.f,x},dx(2);launch_blocks(1,geglu_kernel,gate.data(),&g,dx.data(),1,1);
  check(dx[0],x>0?double(x):0.,"GEGLU saturated value");
  check(dx[1],x>0?2:0,"GEGLU saturated derivative",0);
 }
}
void binary() {
 for(int op=0;op<4;++op)for(float b:{-2.f,-5e-9f,0.f,5e-9f,2.f}) {
  float a=.7f,y=0,ga=0,gb=0,g=.4f;
  launch_blocks(1,cuda_binary_kernel,&a,&b,&y,1,op);
  launch_blocks(1,cuda_binary_backward_kernel,&a,&b,&g,&ga,&gb,1,op);
  double d=std::abs(b)<1e-8f?(b>=0?double(1e-8f):-double(1e-8f)):b;
  double value=op==0?a+b:op==1?a-b:op==2?a*b:a/d;
  double da=op<2?g:op==2?g*b:g/d;
  double db=op==0?g:op==1?-g:op==2?g*a:std::abs(b)<1e-8f?0:-(g*(a/d))/d;
  check(y,value,"binary forward");check(ga,da,"binary da");check(gb,db,"binary db");
 }
 float a=1e20f,b=a,g=1,ga=0,gb=0;
 launch_blocks(1,cuda_binary_backward_kernel,&a,&b,&g,&ga,&gb,1,3);
 require(gb!=0,"Divide gradient underflowed after avoidable b*b overflow");
 check(gb/double(-1e-20f),1,"Divide large denominator gradient");
}
D soft_reference(const D& x,int width,int inner,bool logarithmic) {
 D y(x.size());int rows=x.size()/width;
 for(int row=0;row<rows;++row) {
  int base=row/inner*width*inner+row%inner;double largest=-INFINITY,total=0;
  for(int c=0;c<width;++c)largest=std::max(largest,x[base+c*inner]);
  for(int c=0;c<width;++c)total+=std::exp(x[base+c*inner]-largest);
  for(int c=0;c<width;++c)y[base+c*inner]=logarithmic?x[base+c*inner]-largest-std::log(total):std::exp(x[base+c*inner]-largest)/total;
 }
 return y;
}
void softmax_checks() {
 D x={.2,-.8,1.1,.4,-1.3,1.7,.6,-.2,.9,1.5,-.4,-1.1};
 D dy={.3,-.4,.8,.7,-.2,.1,-.9,.5,.4,-.6,.2,.9};
 for(bool logarithmic:{false,true})for(int inner:{1,2}) {
  F fx=floats(x),fg=floats(dy),y(x.size()),dx(x.size());
  launch_blocks(x.size()/3,softmax_kernel,fx.data(),static_cast<const float*>(nullptr),y.data(),3,inner,logarithmic);
  launch_blocks(x.size()/3,softmax_kernel,fx.data(),fg.data(),dx.data(),3,inner,logarithmic);
  D want=soft_reference(x,3,inner,logarithmic);
  for(size_t i=0;i<x.size();++i)check(y[i],want[i],"softmax forward");
  gradcheck(x,dx,[&]{return dot(soft_reference(x,3,inner,logarithmic),dy);},"softmax gradient");
 }
 F scores={-1e10f,0.f,-1e10f,-1e10f},probabilities(4);
 launch_blocks(4,causal_mask,scores.data(),2,2);
 launch_blocks(2,softmax_kernel,scores.data(),static_cast<const float*>(nullptr),probabilities.data(),2,1,false);
 check(probabilities[0],1,"causal valid score below previous finite mask",0);
 check(probabilities[1],0,"causal future probability",0);
}
D norm_reference(const D& x,const D& weight,int width,bool rms) {
 D y(x.size());for(size_t base=0;base<x.size();base+=width) {
  double mean=0,var=0;if(!rms)for(int c=0;c<width;++c)mean+=x[base+c]/width;
  for(int c=0;c<width;++c)var+=(x[base+c]-mean)*(x[base+c]-mean)/width;
  for(int c=0;c<width;++c)y[base+c]=(x[base+c]-mean)/std::sqrt(var+double(1e-5f))*weight[c]+(rms?0:weight[width+c]);
 }return y;
}
void row_norm_checks() {
 D x={.2,-.9,1.3,.8,.4,-.7},w={1.2,.7,-.9,.1,.4,-.3},dy={.3,-.2,.9,-.6,.8,.5};
 for(bool rms:{false,true}) {
  Layer layer;layer.in_features=3;layer.type_enum=rms?LayerType::RMSNorm:LayerType::LayerNorm;layer.weights=floats(w);
  F fx=floats(x),fg=floats(dy),y,dx,dw,db;
  require(row_norm(fx,layer,y),"row norm forward");
  require(row_norm(fx,layer,dx,&fg,&dw,&db),"row norm backward");
  D want=norm_reference(x,w,3,rms);for(size_t i=0;i<x.size();++i)check(y[i],want[i],"row norm forward value");
  gradcheck(x,dx,[&]{return dot(norm_reference(x,w,3,rms),dy);},"row norm input gradient");
  if(rms)require(db.empty(),"RMSNorm generated a bias derivative although forward ignores beta");
  F packed=dw;packed.resize(w.size(),0);if(!rms)std::copy(db.begin(),db.end(),packed.begin()+3);
  gradcheck(w,packed,[&]{return dot(norm_reference(x,w,3,rms),dy);},"row norm parameter gradient");
 }
}
void batch_norm_checks() {
 CudaOperationGeometry::BatchNorm geom;geom.channels=2;geom.spatial=2;geom.batch=2;geom.affine=true;geom.bias=true;geom.running=true;
 D x={.2,-.9,1.3,.8,.4,-.7,1.1,-.3},w={1.2,.7,.1,-.3},dy={.3,-.2,.9,-.6,.8,.5,-.4,.2};
 F fx=floats(x),fw=floats(w),fg=floats(dy),running={.6f,-.4f,1.7f,.8f};
 for(bool training:{false,true}) {
  auto reference=[&]() {D y(x.size());for(int c=0;c<2;++c) {
   double mean=running[c],var=running[2+c];if(training) {
    mean=0;for(int n=0;n<2;++n)for(int s=0;s<2;++s)mean+=x[(n*2+c)*2+s]/4;
    var=0;for(int n=0;n<2;++n)for(int s=0;s<2;++s){double z=x[(n*2+c)*2+s]-mean;var+=z*z/4;}
   }
   for(int n=0;n<2;++n)for(int s=0;s<2;++s){int i=(n*2+c)*2+s;y[i]=(x[i]-mean)/std::sqrt(var+double(1e-5f))*w[c]+w[2+c];}
  }return y;};
  F y(x.size()),dx(x.size()),dw(w.size());
  launch_blocks(2,batch_norm_kernel,fx.data(),fw.data(),running.data(),static_cast<const float*>(nullptr),y.data(),static_cast<float*>(nullptr),geom,1e-5f,training);
  launch_blocks(2,batch_norm_kernel,fx.data(),fw.data(),running.data(),fg.data(),dx.data(),dw.data(),geom,1e-5f,training);
  D want=reference();for(size_t i=0;i<y.size();++i)check(y[i],want[i],"BatchNorm forward");
  gradcheck(x,dx,[&]{return dot(reference(),dy);},"BatchNorm input gradient");
  gradcheck(w,dw,[&]{return dot(reference(),dy);},"BatchNorm parameter gradient");
 }
}
void stochastic_checks() {
 F x={0.f,-.7f,1.2f},mask={1,0,1},g={.3f,-.8f,.9f},y(3),dx(3);
 for(bool alpha:{false,true})for(bool active:{false,true})for(float p:{0.f,.3f,1.f}) {
  launch_blocks(3,dropout_kernel,x.data(),mask.data(),y.data(),3,p,alpha,false,active);
  launch_blocks(3,dropout_kernel,g.data(),mask.data(),dx.data(),3,p,alpha,true,active);
  const double ap=-1.6732632423543772848*1.0507009873554804934;
  const double scale=p<1?(alpha?1/std::sqrt((1-p)*(1+p*ap*ap)):1/(1-double(p))):0;
  for(int i=0;i<3;++i) {
   double value=!active || p==0?x[i]:p==1?0:alpha?scale*(mask[i]?x[i]:ap)-scale*ap*p:mask[i]?x[i]*scale:0;
   double gradient=!active || p==0?g[i]:p==1?0:mask[i]?g[i]*scale:0;
   check(y[i],value,"dropout forward");check(dx[i],gradient,"dropout gradient including retained zero");
  }
 }
 F mu={.2f,-.7f,.4f},lv={-.4f,.8f,25.f},noise={.3f,-.9f,.2f},z(3),dm(3),dv(3);
 launch_blocks(3,reparameterize_kernel,mu.data(),lv.data(),noise.data(),static_cast<const float*>(nullptr),z.data(),static_cast<float*>(nullptr),3,true);
 launch_blocks(3,reparameterize_kernel,mu.data(),lv.data(),z.data(),g.data(),dm.data(),dv.data(),3,true);
 for(int i=0;i<3;++i) {
  double sigma=std::exp(.5*std::clamp(double(lv[i]),-20.,20.));
  check(z[i],mu[i]+sigma*noise[i],"reparameterize forward");check(dm[i],g[i],"reparameterize mu gradient");
  check(dv[i],std::abs(lv[i])>20?0:g[i]*.5*sigma*noise[i],"reparameterize log variance gradient");
 }
}
void hybrid_decay_checks() {
 const int T=3,H=2,K=1,DIM=2,V=2,S=H*DIM*V;
 D q={.2,-.4,.7,.1,-.3,.5},k={.5,.1,-.2,.6,.4,-.3};
 D v={.2,-.7,.3,.8,-.4,.6,.9,-.2,.5,.1,-.6,.4};
 D a={-.3,.2,.4,-.1,.5,-.4},b={.3,-.4,.1,.7,-.2,.5};
 D al={-.6,.2},dt={.2,-.1},dc={.3,-.2,.1,.5,-.7,.4,.6,-.3,.2,.8,-.4,.1};
 auto reference=[&]() {
  D history(T*S),core(T*H*V);
  for(int t=0;t<T;++t)for(int h=0;h<H;++h)for(int j=0;j<V;++j) {
   const double step=a[t*H+h]+dt[h],sp=std::max(step,0.)+std::log1p(std::exp(-std::abs(step)));
   const double rate=std::exp(-std::exp(al[h])*sp),beta=1./(1.+std::exp(-b[t*H+h]));
   double memory=0,sum=0;
   for(int d=0;d<DIM;++d)memory+=k[t*DIM+d]*rate*(t?history[(t-1)*S+(h*DIM+d)*V+j]:0.);
   double delta=beta*(v[(t*H+h)*V+j]-memory);
   for(int d=0;d<DIM;++d) {
    int index=(h*DIM+d)*V+j;double updated=rate*(t?history[(t-1)*S+index]:0.)+k[t*DIM+d]*delta;
    history[t*S+index]=updated;sum+=q[t*DIM+d]*updated;
   }
   core[(t*H+h)*V+j]=sum/std::sqrt(double(DIM));
  }
  return core;
 };
 for(int mode=0;mode<3;++mode) {
  if(mode) {al.assign(H,100.);dt.assign(H,0.);a.assign(T*H,mode==1?-100.:0.);}
  F fq=floats(q),fk=floats(k),fv=floats(v),fa=floats(a),fb=floats(b),fal=floats(al),fdt=floats(dt),fg=floats(dc);
  F history(T*S),core(T*H*V),ds(S),qp(T*S),kp(T*S),dv(T*H*V),bp(T*H*V),ap(T*H*V),alp(T*H*V);
  launch_blocks(H*V,hy_delta,fq.data(),fk.data(),fv.data(),fa.data(),fb.data(),fal.data(),fdt.data(),history.data(),core.data(),T,H,K,DIM,V);
  launch_blocks(H*V,hy_delta_backward,fq.data(),fk.data(),fv.data(),fa.data(),fb.data(),fal.data(),fdt.data(),history.data(),fg.data(),ds.data(),qp.data(),kp.data(),dv.data(),bp.data(),ap.data(),alp.data(),T,H,K,DIM,V);
  F dq(T*K*DIM),dk(T*K*DIM),da(T*H),db(T*H),dal(H),ddt(H);
  launch_blocks(T*K*DIM,hy_delta_reduce_qk,qp.data(),kp.data(),dq.data(),dk.data(),T,H,K,DIM,V);
  launch_blocks(T*H,hy_delta_reduce_ab,bp.data(),ap.data(),db.data(),da.data(),T,H,V);
  launch_blocks(H,hy_delta_reduce_params,ap.data(),alp.data(),ddt.data(),dal.data(),T,H,V);
  D want=reference();for(size_t i=0;i<core.size();++i)check(core[i],want[i],"hybrid decay forward");
  auto loss=[&]{return dot(reference(),dc);};
  gradcheck(q,dq,loss,"hybrid dq");gradcheck(k,dk,loss,"hybrid dk");gradcheck(v,dv,loss,"hybrid dv");
  gradcheck(a,da,loss,"hybrid da");gradcheck(b,db,loss,"hybrid db");
  gradcheck(al,dal,loss,"hybrid dlog_decay");gradcheck(dt,ddt,loss,"hybrid ddt");
 }
}
int main() {
 activations();binary();softmax_checks();row_norm_checks();batch_norm_checks();stochastic_checks();hybrid_decay_checks();
 std::cout<<"VENDOR_SCALAR_FORMULAS_HOST_OK "<<checks<<" checks (no accelerator execution)\n";
}
'''


def main():
    source = HARNESS.replace('@@SOURCE@@', source_bodies())
    with tempfile.TemporaryDirectory(prefix='mimir-vendor-formulas-') as directory:
        cpp = Path(directory) / 'formulas.cpp'
        executable = Path(directory) / 'formulas'
        cpp.write_text(source)
        compiler = shlex.split(os.environ.get('CXX', 'c++'))
        subprocess.run(compiler + ['-std=c++17', '-O1', str(cpp), '-o', str(executable)], check=True)
        subprocess.run([str(executable)], check=True)


if __name__ == '__main__':
    main()
