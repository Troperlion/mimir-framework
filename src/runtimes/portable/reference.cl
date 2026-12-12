#ifndef specializedOperation
#define specializedOperation -1
#endif
#define truth(v) ((v)!=0)
typedef struct { int rows; int columns; int values; } GPrimerTriangle;
typedef struct { int outer; int axis_size; int inner; int values; int outputs; } GPrimerReduction;
typedef struct { int steps; int channels; int taps; int dilation; int values; int weights; int parameters; bool bias; } GCausalSequence;
typedef struct { int batch; int ic; int oc; int ig; int og; int i0; int i1; int i2; int i3; int o0; int o1; int o2; int o3; int k0; int k1; int k2; int k3; int s0; int s1; int s2; int s3; int p0; int p1; int p2; int p3; int d0; int d1; int d2; int d3; int input_spatial; int output_spatial; int kernel_spatial; int parameters; bool bias; } GConvND;
typedef struct { int steps; int input_value; int hidden; int gates; int parameters; int workspace; } GRecurrent;
typedef struct { int ed; int ked; int heads; int q; int k; bool cross; bool causal; int qbias; int obias; int mainParameters; int output_value; } GAttention;
typedef struct { int channels; int spatial; int batch; bool affine; bool bias; bool running; } GBatchNorm;
typedef struct { int mode; int ic; int oc; int h; int w; int kh; int kw; int stride; int pad; int oh; int ow; int parameters; bool bias; } GExtendedConv;
typedef struct { int mode; int dim; int vocab; int pad; int rows; int ids; int features; int second; int prefix; int output_value; int parameters; bool bias; } GProjection;
typedef struct { int c; int h; int w; int kh; int kw; int sh; int sw; int ph; int pw; int oh; int ow; bool maximum; bool token; } GPool;
typedef struct { int c; int ih; int iw; int oh; int ow; int sh; int sw; } GResize;

typedef struct { int values; int count; } SequenceVector;
typedef struct { int data; int used; int capacity; } SequenceArena;
typedef struct { int type_enum; int seq_len; int in_features; int out_features; bool use_bias; int weights; int weights_size; SequenceVector grad_weights; } SequenceLayer;
SequenceVector sequence_new(SequenceArena* arena,int n,float value,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 SequenceVector result=(SequenceVector){(*arena).data+(*arena).used,n};(*arena).used+=n;
 for(int i=0;i<n;++i)memory[result.values+i]=value;return result;
}
void sequence_assign(SequenceVector* v,int n,float value,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){for(int i=0;i<n;++i)memory[(*v).values+i]=value;(*v).count=n;}
void sequence_swap(SequenceVector* a,SequenceVector* b,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){SequenceVector c=(*a);(*a)=(*b);(*b)=c;}
void sequence_copy(int first,int last,int output_value,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){while(first!=last){memory[output_value++]=memory[first++];}}
float sequence_dot(int w,int x,int n,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){float s=0;for(int i=0;i<n;++i)s+=memory[w+i]*memory[x+i];return s;}
float reduce_sum(float value,int scratch,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return value;}
float parallel_sum(float value,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 normScratch[(int)(get_local_id(0))]=value;barrier(CLK_LOCAL_MEM_FENCE);
 for(int stride=128;stride>0;stride/=2){if((int)(get_local_id(0))<stride)normScratch[(int)(get_local_id(0))]+=normScratch[(int)(get_local_id(0))+stride];barrier(CLK_LOCAL_MEM_FENCE);}
 float result=normScratch[0];barrier(CLK_LOCAL_MEM_FENCE);return result;
}
float reduce_max(float value,int scratch,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return value;}
float parallel_max(float value,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 normScratch[(int)(get_local_id(0))]=value;barrier(CLK_LOCAL_MEM_FENCE);
 for(int stride=128;stride>0;stride/=2){if((int)(get_local_id(0))<stride)normScratch[(int)(get_local_id(0))]=max(normScratch[(int)(get_local_id(0))],normScratch[(int)(get_local_id(0))+stride]);barrier(CLK_LOCAL_MEM_FENCE);}
 float result=normScratch[0];barrier(CLK_LOCAL_MEM_FENCE);return result;
}
void atomicAdd(int at,float value,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){volatile __global uint* address=(volatile __global uint*)(memory+at);uint old=atomic_cmpxchg(address,0u,0u);for(;;){uint expected=old;old=atomic_cmpxchg(address,expected,as_uint(as_float(expected)+value));if(old==expected)return;}}
float round_away(float v,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return v>=0.0f?floor(v+0.5f):ceil(v-0.5f);}
float rsqrtf(float v,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return rsqrt(v);}
float log1pf(float v,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return log(1.0f+v);}
bool finite_value(float x,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return !isnan(x) && !isinf(x);}
void norm_forward(int x,int weights,int y,int normalized,int invstd,int group_size,int spatial,int channels,float eps,bool bias,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int scratch=0;
    int base = blockIdx_x * group_size;
    float sum = 0;
    for (int i = threadIdx_x; i < group_size; i +=blockDim_x) sum += memory[x+(base + i)];
    float mean = parallel_sum(sum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) / group_size;
    float variance = 0;
    for (int i = threadIdx_x; i < group_size; i +=blockDim_x) {
        float d = memory[x+(base + i)] - mean;
        variance += d * d;
    }
    float inv = rsqrtf(parallel_sum(variance,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) / group_size + eps,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    if (threadIdx_x == 0 && invstd!=0) memory[invstd+(blockIdx_x)] = inv;
    for (int i = threadIdx_x; i < group_size; i +=blockDim_x) {
        int index = base + i;
        int channel = (index / spatial) % channels;
        float value = (memory[x+(index)] - mean) * inv;
        if(truth(normalized)) memory[normalized+(index)] = value;
        memory[y+(index)] = weights!=0 ? value * memory[weights+(channel)] + ( truth(bias) ? memory[weights+(channels + channel)] : 0.f) : value;
    }
}
void norm_backward(int xhat,int invstd,int dy,int weights,int dx,int group_size,int spatial,int channels,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int scratch=0;
    int base = blockIdx_x * group_size;
    float sum = 0, product = 0;
    for (int i = threadIdx_x; i < group_size; i +=blockDim_x) {
        int index = base + i;
        float g = memory[dy+(index)] * (weights!=0 ? memory[weights+((index / spatial) % channels)] : 1.f);
        sum += g;
        product += g * memory[xhat+(index)];
    }
    float s1 = parallel_sum(sum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    float s2 = parallel_sum(product,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    for (int i = threadIdx_x; i < group_size; i +=blockDim_x) {
        int index = base + i;
        float g = memory[dy+(index)] * (weights!=0 ? memory[weights+((index / spatial) % channels)] : 1.f);
        memory[dx+(index)] = memory[invstd+(blockIdx_x)] * (g - s1 / group_size - memory[xhat+(index)] * s2 / group_size);
    }
}
void channel_gradient(int dy,int xhat,int dw,int db,int spatial,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int scratch=0;
    int channel = blockIdx_x;
    float sum = 0, product = 0;
    for (int s = threadIdx_x; s < spatial; s +=blockDim_x) {
        int index = channel * spatial + s;
        sum += memory[dy+(index)];
        if(truth(xhat)) product += memory[dy+(index)] * memory[xhat+(index)];
    }
    float bias = parallel_sum(sum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    float gamma = parallel_sum(product,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    if (threadIdx_x == 0) {
        if(truth(dw)) memory[dw+(channel)] = gamma;
        if(truth(db)) memory[db+(channel)] = bias;
    }
}
void resize_forward(int x,int y,int count,int ih,int iw,int oh,int ow,int sh,int sw,bool bilinear,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= count) return;
    int c = i / (oh * ow), h = (i / ow) % oh, w = i % ow;
    if (!truth(bilinear)) { memory[y+(i)] = memory[x+((c * ih + h / sh) * iw + w / sw)]; return; }
    float hf = h * ((float)(ih) / oh), wf = w * ((float)(iw) / ow);
    int h0 = (int)(floor(hf)), w0 = (int)(floor(wf));
    int h1 = min(h0 + 1, ih - 1), w1 = min(w0 + 1, iw - 1);
    float dh = hf - h0, dd = wf - w0;
    int base = c * ih * iw;
    memory[y+(i)] = memory[x+(base + h0 * iw + w0)] * (1-dh) * (1-dd) + memory[x+(base + h0 * iw + w1)] * (1-dh) * dd
         + memory[x+(base + h1 * iw + w0)] * dh * (1-dd) + memory[x+(base + h1 * iw + w1)] * dh * dd;
}
void nearest_backward(int dy,int dx,int count,int ih,int iw,int sh,int sw,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= count) return;
    int c = i / (ih * iw), h = (i / iw) % ih, w = i % iw;
    float sum = 0;
    for (int y = 0; y < sh; ++y) for (int x = 0; x < sw; ++x)
        sum += memory[dy+((c * ih * sh + h * sh + y) * iw * sw + w * sw + x)];
    memory[dx+(i)] = sum;
}
void bilinear_backward(int dy,int dx,int count,int ih,int iw,int oh,int ow,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= count) return;
    int c = i / (oh * ow), h = (i / ow) % oh, w = i % ow;
    float hf = h * ((float)(ih) / oh), wf = w * ((float)(iw) / ow);
    int h0 = (int)(floor(hf)), w0 = (int)(floor(wf));
    int h1 = min(h0+1, ih-1), w1 = min(w0+1, iw-1);
    float dh = hf-h0, dd = wf-w0, g = memory[dy+(i)];
    int base = c*ih*iw;
    atomicAdd(dx+base+h0*iw+w0,g*(1-dh)*(1-dd),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    atomicAdd(dx+base+h0*iw+w1,g*(1-dh)*dd,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    atomicAdd(dx+base+h1*iw+w0,g*dh*(1-dd),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    atomicAdd(dx+base+h1*iw+w1,g*dh*dd,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
}
void causal_mask(int scores,int rows,int columns,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i<rows*columns && i%columns>i/columns)memory[scores+(i)]=-as_float(0x7f800000u);
}
void softmax_kernel(int x,int dy,int y,int axis_size,int inner,bool logarithmic,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int scratch=0;
    int row = blockIdx_x;
    int base = (row / inner) * axis_size * inner + row % inner;
    float maximum = -as_float(0x7f800000u);
    for (int a = threadIdx_x; a < axis_size; a +=blockDim_x) maximum = max(maximum, memory[x+(base+a*inner)]);
    maximum = parallel_max(maximum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    float sum = 0;
    for (int a = threadIdx_x; a < axis_size; a +=blockDim_x) sum += exp(memory[x+(base+a*inner)]-maximum);
    sum = parallel_sum(sum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    float reduction = 0;
    if(truth(dy)) {
        for (int a = threadIdx_x; a < axis_size; a +=blockDim_x)
            reduction += memory[dy+(base+a*inner)] * ( truth(logarithmic) ? 1.f : exp(memory[x+(base+a*inner)]-maximum)/sum);
        reduction = parallel_sum(reduction,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    }
    for (int a = threadIdx_x; a < axis_size; a +=blockDim_x) {
        int i = base+a*inner;
        float probability = exp(memory[x+(i)]-maximum)/sum;
        // d log_softmax(x) = dy - softmax(x) * sum(dy).
        memory[y+(i)] = dy!=0 ? ( truth(logarithmic) ? memory[dy+(i)]-probability*reduction : probability*(memory[dy+(i)]-reduction))
                  : ( truth(logarithmic) ? memory[x+(i)]-maximum-log(sum) : probability);
    }
}
void im2col(int x,int col,int count,int h,int w,int k,int stride,int pad,int dilation,int oh,int ow,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= count) return;
    int s=i%(oh*ow), row=i/(oh*ow), c=row/(k*k), kh=(row/k)%k, kw=row%k;
    int ih=(s/ow)*stride+kh*dilation-pad, iw=(s%ow)*stride+kw*dilation-pad;
    memory[col+(i)] = ih>=0 && ih<h && iw>=0 && iw<w ? memory[x+((c*h+ih)*w+iw)] : 0.f;
}
void col2im(int col,int dx,int count,int h,int w,int k,int stride,int pad,int dilation,int oh,int ow,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i >= count) return;
    int c=i/(h*w), ih=(i/w)%h, iw=i%w;
    float sum=0;
    for (int kh=0; kh<k; ++kh) for (int kw=0; kw<k; ++kw) {
        int yh=ih+pad-kh*dilation, yw=iw+pad-kw*dilation;
        if (yh<0 || yw<0 || yh%stride!=0 || yw%stride!=0) continue;
        int y=yh/stride, x=yw/stride;
        if (y<oh && x<ow) sum += memory[col+(((c*k+kh)*k+kw)*oh*ow+y*ow+x)];
    }
    memory[dx+(i)]=sum;
}
void row_norm_kernel(int x,int w,int dy,int y,int xhat,int width,float eps,bool rms,bool bias,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int scratch=0;int base=blockIdx_x*width;float sum=0;
    if(!truth(rms))for(int i=threadIdx_x;i<width;i+=blockDim_x)sum+=memory[x+(base+i)];
    float mean=truth(rms) ?0.f:parallel_sum(sum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)/width;float variance=0;
    for(int i=threadIdx_x;i<width;i+=blockDim_x){float d=memory[x+(base+i)]-mean;variance+=d*d;}
    float inv=rsqrtf(parallel_sum(variance,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)/width+eps,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    if(!truth(dy)){for(int i=threadIdx_x;i<width;i+=blockDim_x){float v=(memory[x+(base+i)]-mean)*inv;memory[y+(base+i)]=v*(w!=0 ?memory[w+(i)]:1.f)+( truth(bias) ?memory[w+(width+i)]:0.f);}return;}
    float sg=0,sgx=0;
    for(int i=threadIdx_x;i<width;i+=blockDim_x){float v=(memory[x+(base+i)]-mean)*inv;float g=memory[dy+(base+i)]*(w!=0 ?memory[w+(i)]:1.f);memory[xhat+(base+i)]=v;sg+=g;sgx+=g*v;}
    float a=parallel_sum(sg,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)/width,b=parallel_sum(sgx,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)/width;
    for(int i=threadIdx_x;i<width;i+=blockDim_x){float g=memory[dy+(base+i)]*(w!=0 ?memory[w+(i)]:1.f);memory[y+(base+i)]=inv*(g-( truth(rms) ?0.f:a)-memory[xhat+(base+i)]*b);}
}
void row_norm_grad(int dy,int xhat,int dw,int db,int rows,int width,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=width)return;float a=0,b=0;
    for(int r=0;r<rows;++r){int j=r*width+i;a+=memory[dy+(j)]*memory[xhat+(j)];b+=memory[dy+(j)];}memory[dw+(i)]=a;if(truth(db))memory[db+(i)]=b;
}
void projection_kernel(int a,int b,int w,int dy,int y,int da,int db,int dw,GProjection g,int offset_count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int o=blockIdx_x*blockDim_x+threadIdx_x;if(o>=g.output_value)return;
    if(g.mode==3 && o<g.prefix){if(truth(dy))memory[da+(o)]=memory[dy+(o)];else memory[y+(o)]=memory[a+(o)];return;}
    int d=(o-(g.mode==3?g.prefix:0))%g.dim,r=(o-(g.mode==3?g.prefix:0))/g.dim;
    float grad=truth(dy) ?memory[dy+(o)]:0.f;float value=0;
    if(g.mode<=2){
        int start=g.mode==1?r:0,end=g.mode==1?r+1:g.ids;
        if(g.mode==2 && offset_count!=0){start=max(0,min((int)(round_away((float)(memory[b+(r)]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)),g.ids));end=max(start,min((int)(round_away((float)(memory[b+(r+1)]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)),g.ids));}
        for(int i=start;i<end;++i){int id=(int)(round_away((float)(memory[a+(i)]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch));if(id<0 || id>=g.vocab || id==g.pad)continue;
            int j=id*g.dim+d;if(truth(dy))atomicAdd(dw+j,grad,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);else value+=memory[w+(j)];}
    }else if(g.mode==3){
        float inv=rsqrtf((float)(g.features),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);int base=g.prefix+r*g.features;
        if(truth(dy))atomicAdd(dw+g.features*g.dim+d,grad,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);else value=memory[w+(g.features*g.dim+d)];
        for(int k=0;k<g.features;++k){int j=k*g.dim+d;if(truth(dy)){atomicAdd(da+base+k,grad*memory[w+(j)]*inv,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);atomicAdd(dw+j,grad*memory[a+(base+k)]*inv,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);}else value+=(memory[a+(base+k)]*inv)*memory[w+(j)];}
    }else{
        int base=d*g.features*g.second;
        if(truth(g.bias)){if(truth(dy))atomicAdd(dw+g.dim*g.features*g.second+d,grad,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);else value=memory[w+(g.dim*g.features*g.second+d)];}
        for(int i=0;i<g.features;++i)for(int j=0;j<g.second;++j){int wi=base+i*g.second+j,ai=r*g.features+i,bi=r*g.second+j;
            if(truth(dy)){atomicAdd(da+ai,grad*memory[w+(wi)]*memory[b+(bi)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);atomicAdd(db+bi,grad*memory[w+(wi)]*memory[a+(ai)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);atomicAdd(dw+wi,grad*memory[a+(ai)]*memory[b+(bi)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);}else value+=memory[a+(ai)]*memory[w+(wi)]*memory[b+(bi)];}
    }
    if(!truth(dy))memory[y+(o)]=value;
}
void geglu_kernel(int x,int dy,int y,int width,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int o=blockIdx_x*blockDim_x+threadIdx_x;if(o>=count)return;int a=(o/width)*2*width+o%width,b=a+width;
    float z=memory[x+(b)],th=tanh(.7978845608028654f*(z+.044715f*z*z*z)),gelu=z*.5f*(1+th);
    if(!truth(dy))memory[y+(o)]=memory[x+(a)]*gelu;else{
        float derivative=th==1.f?1.f:th==-1.f?0.f:
            .5f*(1+th)+.5f*z*(1-th*th)*.7978845608028654f*(1+3*.044715f*z*z);
        memory[y+(a)]=memory[dy+(o)]*gelu;memory[y+(b)]=memory[dy+(o)]*memory[x+(a)]*derivative;
    }
}
float cubic(float x,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){x=fabs(x);float a=-.75f;if(x<=1)return ((a+2)*x-(a+3))*x*x+1;if(x<2)return (((a*x-5*a)*x+8*a)*x)-4*a;return 0;}
void bicubic_kernel(int x,int dy,int y,GResize g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int o=blockIdx_x*blockDim_x+threadIdx_x;if(o>=count)return;int c=o/(g.oh*g.ow),oy=(o/g.ow)%g.oh,ox=o%g.ow;
    float sy=(oy+.5f)*((float)(g.ih)/g.oh)-.5f,sx=(ox+.5f)*((float)(g.iw)/g.ow)-.5f;
    int iy=(int)(floor(sy)),ix=(int)(floor(sx));float sum=0,wsum=0;
    for(int h=-1;h<=2;++h)for(int w=-1;w<=2;++w){float weight=cubic(sy-(iy+h),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)*cubic(sx-(ix+w),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);wsum+=weight;if(!truth(dy))sum+=weight*memory[x+((c*g.ih+max(0,min(iy+h,g.ih-1)))*g.iw+max(0,min(ix+w,g.iw-1)))];}
    if(!truth(dy)){memory[y+(o)]=truth(wsum) ?sum/wsum:0.f;return;}if(!truth(wsum))return;
    for(int h=-1;h<=2;++h)for(int w=-1;w<=2;++w){float weight=cubic(sy-(iy+h),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)*cubic(sx-(ix+w),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);int i=(c*g.ih+max(0,min(iy+h,g.ih-1)))*g.iw+max(0,min(ix+w,g.iw-1));atomicAdd(y+i,memory[dy+(o)]*(weight/wsum),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);}
}
void pool_kernel(int x,int dy,int y,int dx,GPool g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int o=blockIdx_x;if(o>=count)return;
 int c=o/(g.oh*g.ow),oy=(o/g.ow)%g.oh,ox=o%g.ow;
 float value=g.maximum?-as_float(0x7f800000u):0.f;int valid=0,best=-1;
 for(int k=threadIdx_x;k<g.kh*g.kw;k+=blockDim_x){
  int iy=oy*g.sh+k/g.kw-g.ph,ix=ox*g.sw+k%g.kw-g.pw;
  if(iy<0 || iy>=g.h || ix<0 || ix>=g.w)continue;
  int i=g.token?iy*g.c+c:(c*g.h+iy)*g.w+ix;
  ++valid;if(g.maximum){if(memory[x+i]>value){value=memory[x+i];best=i;}}else value+=memory[x+i];
 }
 float reduced=g.maximum?parallel_max(value,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch):parallel_sum(value,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
 float valid_count=parallel_sum((float)(valid),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
 float winner=g.maximum?-parallel_max(-(best>=0 && value==reduced?(float)(best):1e30f),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch):0.f;
 if(dy==0){if(threadIdx_x==0)memory[y+o]=g.maximum?reduced:(valid_count>0.f?reduced/valid_count:0.f);return;}
 if(g.maximum){if(threadIdx_x==0 && winner<1e30f)atomicAdd(dx+(int)(winner),memory[dy+o],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}
 if(valid_count==0.f)return;
 float gradient=memory[dy+o]/valid_count;
 for(int k=threadIdx_x;k<g.kh*g.kw;k+=blockDim_x){
  int iy=oy*g.sh+k/g.kw-g.ph,ix=ox*g.sw+k%g.kw-g.pw;
  if(iy>=0 && iy<g.h && ix>=0 && ix<g.w)atomicAdd(dx+(g.token?iy*g.c+c:(c*g.h+iy)*g.w+ix),gradient,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
 }
}
void permute_kernel(int x,int y,int out_shape,int in_stride,int rank,int count,bool backward,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int o=blockIdx_x*blockDim_x+threadIdx_x;if(o>=count)return;int tmp=o,i=0;
    for(int d=rank-1;d>=0;--d){i+=(tmp%as_int(memory[out_shape+(d)]))*as_int(memory[in_stride+(d)]);tmp/=as_int(memory[out_shape+(d)]);}
    if(truth(backward))memory[y+(i)]=memory[x+(o)];else memory[y+(o)]=memory[x+(i)];
}
void spatial_move(int x,int y,int count,int c,int h,int w,int oh,int ow,int ph,int pw,int r,int padding,bool backward,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int o=blockIdx_x*blockDim_x+threadIdx_x;if(o>=count)return;
    int ch=o/(oh*ow),oy=(o/ow)%oh,ox=o%ow;int i=-1;
    if(truth(r)) {int ic=ch*r*r+(oy%r)*r+ox%r;i=(ic*h+oy/r)*w+ox/r;}
    else {
        int iy=oy-ph,ix=ox-pw;
        if(padding==2){if(iy<0)iy=-iy;if(iy>=h)iy=2*h-iy-2;if(ix<0)ix=-ix;if(ix>=w)ix=2*w-ix-2;}
        if(padding!=1){iy=max(0,min(iy,h-1));ix=max(0,min(ix,w-1));}
        if(iy>=0 && iy<h && ix>=0 && ix<w)i=(ch*h+iy)*w+ix;
    }
    if(truth(backward)){if(i>=0)atomicAdd(y+i,memory[x+(o)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);}else memory[y+(o)]=i>=0?memory[x+(i)]:0.f;
}
void extended_conv_kernel(int x,int weights,int dy,int y,int dx,int dw,GExtendedConv g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int o=blockIdx_x*blockDim_x+threadIdx_x;if(o>=count)return;
    int oc=o/(g.oh*g.ow),oy=(o/g.ow)%g.oh,ox=o%g.ow;
    float value=g.bias?memory[weights+(g.parameters+oc)]:0.f;
    float grad=truth(dy) ?memory[dy+(o)]:0.f;
    if(dy!=0 && truth(g.bias))atomicAdd(dw+g.parameters+oc,grad,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    int first=g.mode==2?oc:0,last=g.mode==2?oc+1:g.ic;
    for(int ic=first;ic<last;++ic)for(int kh=0;kh<g.kh;++kh)for(int kw=0;kw<g.kw;++kw){
        int iy=oy*g.stride+kh-g.pad,ix=g.mode==1?0:ox*g.stride+kw-g.pad;
        if(g.mode==3){iy=oy+g.pad-kh;ix=ox+g.pad-kw;if(iy<0 || ix<0 || iy%g.stride!=0 || ix%g.stride!=0)continue;iy/=g.stride;ix/=g.stride;}
        if(iy<0 || iy>=g.h || ix<0 || ix>=g.w)continue;
        int i=(ic*g.h+iy)*g.w+ix;
        int wi=((oc*(g.mode==2?1:g.ic)+(g.mode==2?0:ic))*g.kh+kh)*g.kw+kw;
        if(truth(dy)){atomicAdd(dx+i,grad*memory[weights+(wi)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);atomicAdd(dw+wi,grad*memory[x+(i)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);}else value+=memory[x+(i)]*memory[weights+(wi)];
    }
    if(!truth(dy))memory[y+(o)]=value;
}
void dropout_kernel(int x,int mask,int y,int n,float p,bool alpha,bool backward,bool active_value,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=n)return;
    if(!truth(active_value) || p==0.f){memory[y+(i)]=memory[x+(i)];return;}if(p==1.f){memory[y+(i)]=0;return;}
    float ap=-1.6732632423543772848f*1.0507009873554804934f;
    float scale=truth(alpha) ?rsqrtf((1-p)*(1+p*ap*ap),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch):1.f/(1-p);
    if(truth(backward))memory[y+(i)]=truth(memory[mask+(i)])?memory[x+(i)]*scale:0.f;
    else memory[y+(i)]=truth(alpha) ?scale*(truth(memory[mask+(i)])?memory[x+(i)]:ap)-scale*ap*p:(truth(memory[mask+(i)])?memory[x+(i)]*scale:0.f);
}
void reparameterize_kernel(int mu,int lv,int noise,int dy,int a,int b,int n,bool training,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=n)return;float sigma=exp(.5f*max(-20.f,min(20.f,memory[lv+(i)])));
    if(!truth(dy)){memory[a+(i)]=truth(training) ?memory[mu+(i)]+sigma*memory[noise+(i)]:memory[mu+(i)];return;}
    memory[a+(i)]=memory[dy+(i)];memory[b+(i)]=0.f;
    if(noise!=0 && memory[lv+(i)]>=-20.f && memory[lv+(i)]<=20.f){float inv=sigma>1e-12f?1.f/sigma:0.f;memory[b+(i)]=memory[dy+(i)]*.5f*sigma*((memory[noise+(i)]-memory[mu+(i)])*inv);}
}
void batch_norm_kernel(int x,int w,int running,int dy,int y,int dw,GBatchNorm g,float eps,bool training,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int scratch=0;int c=blockIdx_x,N=g.batch*g.spatial;float sum=0;
    bool estimate=truth(training) || !truth(g.running);
    if(truth(estimate))for(int j=threadIdx_x;j<N;j+=blockDim_x)sum+=memory[x+((j/g.spatial*g.channels+c)*g.spatial+j%g.spatial)];
    float mean=truth(estimate) ?parallel_sum(sum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)/N:memory[running+(c)];float variance=0;
    if(truth(estimate))for(int j=threadIdx_x;j<N;j+=blockDim_x){float d=memory[x+((j/g.spatial*g.channels+c)*g.spatial+j%g.spatial)]-mean;variance+=d*d;}
    float var=truth(estimate) ?parallel_sum(variance,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)/N:memory[running+(g.channels+c)],inv=rsqrtf(var+eps,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    float gamma=g.affine?memory[w+(c)]:1.f,beta=g.bias?memory[w+(g.channels+c)]:0.f;
    if(!truth(dy)){for(int j=threadIdx_x;j<N;j+=blockDim_x){int i=(j/g.spatial*g.channels+c)*g.spatial+j%g.spatial;memory[y+(i)]=(memory[x+(i)]-mean)*inv*gamma+beta;}return;}
    float s1=0,s2=0;
    for(int j=threadIdx_x;j<N;j+=blockDim_x){int i=(j/g.spatial*g.channels+c)*g.spatial+j%g.spatial;s1+=memory[dy+(i)];s2+=memory[dy+(i)]*(memory[x+(i)]-mean)*inv;}
    s1=parallel_sum(s1,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);s2=parallel_sum(s2,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    if(threadIdx_x==0 && truth(g.affine)){memory[dw+(c)]=s2;if(truth(g.bias))memory[dw+(g.channels+c)]=s1;}
    for(int j=threadIdx_x;j<N;j+=blockDim_x){int i=(j/g.spatial*g.channels+c)*g.spatial+j%g.spatial;float xhat=(memory[x+(i)]-mean)*inv;memory[y+(i)]=truth(estimate) ?inv*gamma*(memory[dy+(i)]-s1/N-xhat*s2/N):inv*gamma*memory[dy+(i)];}
}
void attention_add_bias(int y,int w,int n,int width,int offset,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i<n && offset>=0)memory[y+(i)]+=memory[w+(offset+i%width)];
}
void attention_project(int input_value,int w,int result,GAttention g,int part,bool backward,int n,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=n)return;int t=i/g.ed,d=i%g.ed;
    int features=truth(part) && g.cross?g.ked:g.ed;float value=0;
    if(!truth(g.cross) && g.qbias>=0)value=memory[w+(g.qbias+part*g.ed+d)];
    for(int f=0;f<features;++f){
        int wi=!truth(g.cross)?(part*g.ed+d)*g.ed+f:(part!=0 ?g.ed*g.ed+f*2*g.ed+(part-1)*g.ed+d:f*g.ed+d);
        value+=memory[input_value+(t*features+f)]*memory[w+(wi)];
    }memory[result+(i)]=value;
}
void attention_probabilities(int q,int k,int p,GAttention g,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int scratch=0;int h=blockIdx_x/g.q,t=blockIdx_x%g.q,width=g.ed/g.heads,base=(h*g.q+t)*g.k;
    float scale=rsqrtf((float)(width),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);float maximum=-as_float(0x7f800000u);
    for(int j=threadIdx_x;j<g.k;j+=blockDim_x){float score=-as_float(0x7f800000u);if(!truth(g.causal) || j<=t){score=0;for(int d=0;d<width;++d)score+=memory[q+(t*g.ed+h*width+d)]*memory[k+(j*g.ed+h*width+d)];score*=scale;}memory[p+(base+j)]=score;maximum=max(maximum,score);}
    maximum=parallel_max(maximum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);float sum=0;
    for(int j=threadIdx_x;j<g.k;j+=blockDim_x){float v=exp(memory[p+(base+j)]-maximum);memory[p+(base+j)]=v;sum+=v;}
    float inv=1.f/(parallel_sum(sum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)+1e-9f);for(int j=threadIdx_x;j<g.k;j+=blockDim_x)memory[p+(base+j)]*=inv;
}
void attention_context(int p,int v,int ctx,GAttention g,int n,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=n)return;int t=i/g.ed,d=i%g.ed,h=d/(g.ed/g.heads);float sum=0;
    for(int j=0;j<g.k;++j)sum+=memory[p+((h*g.q+t)*g.k+j)]*memory[v+(j*g.ed+d)];memory[ctx+(i)]=sum;
}
void attention_output(int ctx,int w,int dy,int y,GAttention g,int n,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=n)return;int t=i/g.ed,d=i%g.ed,offset=g.mainParameters-g.ed*g.ed;float sum=0;
    if(!truth(dy) && g.obias>=0)sum=memory[w+(g.obias+d)];
    for(int f=0;f<g.ed;++f)sum+=truth(dy) ?memory[dy+(t*g.ed+f)]*memory[w+(offset+d*g.ed+f)]:memory[ctx+(t*g.ed+f)]*memory[w+(offset+f*g.ed+d)];memory[y+(i)]=sum;
}
void attention_score_grad(int p,int v,int dc,int ds,GAttention g,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int scratch=0;int h=blockIdx_x/g.q,t=blockIdx_x%g.q,width=g.ed/g.heads,base=(h*g.q+t)*g.k;float dot=0;
    for(int j=threadIdx_x;j<g.k;j+=blockDim_x){float dp=0;for(int f=0;f<width;++f)dp+=memory[dc+(t*g.ed+h*width+f)]*memory[v+(j*g.ed+h*width+f)];memory[ds+(base+j)]=dp;dot+=dp*memory[p+(base+j)];}
    dot=parallel_sum(dot,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);for(int j=threadIdx_x;j<g.k;j+=blockDim_x)memory[ds+(base+j)]=g.causal && j>t?0.f:(memory[ds+(base+j)]-dot)*memory[p+(base+j)];
}
void attention_projected_grad(int q,int k,int dc,int p,int ds,int result,GAttention g,int part,int n,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=n)return;int t=i/g.ed,d=i%g.ed,h=d/(g.ed/g.heads);float sum=0;
    if(part==0)for(int j=0;j<g.k;++j)sum+=memory[ds+((h*g.q+t)*g.k+j)]*memory[k+(j*g.ed+d)];
    else if(part==1)for(int j=0;j<g.q;++j)sum+=memory[ds+((h*g.q+j)*g.k+t)]*memory[q+(j*g.ed+d)];
    else for(int j=0;j<g.q;++j)sum+=memory[p+((h*g.q+j)*g.k+t)]*memory[dc+(j*g.ed+d)];
    memory[result+(i)]=part==2?sum:sum*rsqrtf((float)(g.ed/g.heads),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
}
void attention_weight_grad(int x,int kv,int ctx,int dy,int dq,int dk,int dv,int dw,GAttention g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int wi=blockIdx_x*blockDim_x+threadIdx_x;if(wi>=count)return;float sum=0;int output_offset=g.mainParameters-g.ed*g.ed;
    if(wi>=g.mainParameters){
        if(g.qbias>=0 && wi>=g.qbias && wi<g.qbias+3*g.ed){
            int part=(wi-g.qbias)/g.ed,d=(wi-g.qbias)%g.ed;
            int grad=part==0?dq:(part==1?dk:dv);
            for(int t=0;t<g.q;++t)sum+=memory[grad+(t*g.ed+d)];
        }else if(g.obias>=0 && wi>=g.obias && wi<g.obias+g.ed){
            int d=wi-g.obias;for(int t=0;t<g.q;++t)sum+=memory[dy+(t*g.ed+d)];
        }
        memory[dw+(wi)]=sum;return;
    }
    if(wi>=output_offset){int r=(wi-output_offset)/g.ed,d=(wi-output_offset)%g.ed;for(int t=0;t<g.q;++t)sum+=memory[ctx+(t*g.ed+r)]*memory[dy+(t*g.ed+d)];}
    else if(!truth(g.cross)){int part=(wi/g.ed)/g.ed,d=(wi/g.ed)%g.ed,f=wi%g.ed;int grad=part==0?dq:(part==1?dk:dv);for(int t=0;t<g.q;++t)sum+=memory[x+(t*g.ed+f)]*memory[grad+(t*g.ed+d)];}
    else if(wi<g.ed*g.ed){int f=wi/g.ed,d=wi%g.ed;for(int t=0;t<g.q;++t)sum+=memory[x+(t*g.ed+f)]*memory[dq+(t*g.ed+d)];}
    else{int off=wi-g.ed*g.ed,f=off/(2*g.ed),col=off%(2*g.ed),d=col%g.ed;int grad=col<g.ed?dk:dv;for(int t=0;t<g.k;++t)sum+=memory[kv+(t*g.ked+f)]*memory[grad+(t*g.ed+d)];}
    memory[dw+(wi)]=sum;
}
void attention_input_grad(int w,int dq,int dk,int dv,int dx,GAttention g,bool second,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=count)return;int width=truth(second) ?g.ked:g.ed,t=i/width,f=i%width;float sum=0;
    if(!truth(g.cross))for(int d=0;d<g.ed;++d)sum+=memory[dq+(t*g.ed+d)]*memory[w+(d*g.ed+f)]+memory[dk+(t*g.ed+d)]*memory[w+((g.ed+d)*g.ed+f)]+memory[dv+(t*g.ed+d)]*memory[w+((2*g.ed+d)*g.ed+f)];
    else if(!truth(second))for(int d=0;d<g.ed;++d)sum+=memory[dq+(t*g.ed+d)]*memory[w+(f*g.ed+d)];
    else for(int d=0;d<g.ed;++d)sum+=memory[dk+(t*g.ed+d)]*memory[w+(g.ed*g.ed+f*2*g.ed+d)]+memory[dv+(t*g.ed+d)]*memory[w+(g.ed*g.ed+f*2*g.ed+g.ed+d)];
    memory[dx+(i)]=sum;
}
float sigmoid_scalar(float v,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return 1.f/(1.f+exp(-v));}
bool recurrent_forward_reference(SequenceVector x,SequenceVector* outputs,SequenceLayer* layer,SequenceArena* arena,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){

                // Pour rester fonctionnel et déterministe, on réutilise l'implémentation CPU de Model (naïve).
                int T = (*layer).seq_len;
                int I = (*layer).in_features;
                int H = (*layer).out_features;
                if (T <= 0 || I <= 0 || H <= 0) return false;
                if ((int)(x.count) != T * I) return false;
                int W = (*layer).weights;
                if (!truth(W)) return false;

                

                if ((*layer).type_enum == 65) {
                    bool use_bias = (*layer).use_bias;
                    int Wih_sz = (int)(H) * (int)(I);
                    int Whh_sz = (int)(H) * (int)(H);
                    int bih_sz =truth(use_bias) ? (int)(H) : 0;
                    int bhh_sz =truth(use_bias) ? (int)(H) : 0;
                    int need = Wih_sz + Whh_sz + bih_sz + bhh_sz;
                    if ((*layer).weights_size < need) return false;

                    int Wih = W;
                    int Whh = Wih + Wih_sz;
                    int bih =truth(use_bias) ? (Whh + Whh_sz) : 0;
                    int bhh =truth(use_bias) ? (bih + bih_sz) : 0;

                    SequenceVector h_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    
                    sequence_assign(&((*outputs)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    for (int t = 0; t < T; ++t) {
                        int xt = (x.values+((int)(t) * (int)(I)));
                        int ht = ((*outputs).values+((int)(t) * (int)(H)));
                        for (int h = 0; h < H; ++h) {
                            int wih = Wih + (int)(h) * (int)(I);
                            int whh = Whh + (int)(h) * (int)(H);
                            float sum = 0.0f;
                            for (int i = 0; i < I; ++i) sum += memory[wih+((int)(i))] * memory[xt+((int)(i))];
                            for (int k = 0; k < H; ++k) sum += memory[whh+((int)(k))] * memory[h_prev.values+((int)(k))];
                            if(truth(bih)) sum += memory[bih+((int)(h))];
                            if(truth(bhh)) sum += memory[bhh+((int)(h))];
                            memory[ht+((int)(h))] = tanh(sum);
                        }
                        sequence_copy(ht,ht + H,h_prev.values,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    }
                    return true;
                }

                if ((*layer).type_enum == 64) {
                    bool use_bias = (*layer).use_bias;
                    int Wih_sz = (int)(3 * H) * (int)(I);
                    int Whh_sz = (int)(3 * H) * (int)(H);
                    int bih_sz =truth(use_bias) ? (int)(3 * H) : 0;
                    int bhh_sz =truth(use_bias) ? (int)(3 * H) : 0;
                    int need = Wih_sz + Whh_sz + bih_sz + bhh_sz;
                    if ((*layer).weights_size < need) return false;

                    int Wih = W;
                    int Whh = Wih + Wih_sz;
                    int bih =truth(use_bias) ? (Whh + Whh_sz) : 0;
                    int bhh =truth(use_bias) ? (bih + bih_sz) : 0;

                    SequenceVector h_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    SequenceVector r=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    SequenceVector z=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    SequenceVector n=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                    
                    sequence_assign(&((*outputs)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    for (int t = 0; t < T; ++t) {
                        int xt = (x.values+((int)(t) * (int)(I)));

                        for (int h = 0; h < H; ++h) {
                            int w_ir = Wih + (int)(h) * (int)(I);
                            int w_hr = Whh + (int)(h) * (int)(H);
                            float sr = 0.0f;
                            for (int i = 0; i < I; ++i) sr += memory[w_ir+((int)(i))] * memory[xt+((int)(i))];
                            for (int k = 0; k < H; ++k) sr += memory[w_hr+((int)(k))] * memory[h_prev.values+((int)(k))];
                            if(truth(bih)) sr += memory[bih+((int)(h))];
                            if(truth(bhh)) sr += memory[bhh+((int)(h))];
                            memory[r.values+((int)(h))] = sigmoid_scalar(sr,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                            int w_iz = Wih + (int)(H + h) * (int)(I);
                            int w_hz = Whh + (int)(H + h) * (int)(H);
                            float sz = 0.0f;
                            for (int i = 0; i < I; ++i) sz += memory[w_iz+((int)(i))] * memory[xt+((int)(i))];
                            for (int k = 0; k < H; ++k) sz += memory[w_hz+((int)(k))] * memory[h_prev.values+((int)(k))];
                            if(truth(bih)) sz += memory[bih+((int)(H + h))];
                            if(truth(bhh)) sz += memory[bhh+((int)(H + h))];
                            memory[z.values+((int)(h))] = sigmoid_scalar(sz,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                        }
                        // The candidate uses all reset gates, not a partially
                        // updated vector from the current channel loop.
                        for (int h = 0; h < H; ++h) {
                            int w_in = Wih + (int)(2 * H + h) * (int)(I);
                            int w_hn = Whh + (int)(2 * H + h) * (int)(H);
                            float sn = 0.0f;
                            for (int i = 0; i < I; ++i) sn += memory[w_in+((int)(i))] * memory[xt+((int)(i))];
                            for (int k = 0; k < H; ++k) sn += memory[w_hn+((int)(k))] * (memory[r.values+((int)(k))] * memory[h_prev.values+((int)(k))]);
                            if(truth(bih)) sn += memory[bih+((int)(2 * H + h))];
                            if(truth(bhh)) sn += memory[bhh+((int)(2 * H + h))];
                            memory[n.values+((int)(h))] = tanh(sn);
                        }

                        int ht = ((*outputs).values+((int)(t) * (int)(H)));
                        for (int h = 0; h < H; ++h) {
                            float zh = memory[z.values+((int)(h))];
                            float nh = memory[n.values+((int)(h))];
                            float hp = memory[h_prev.values+((int)(h))];
                            memory[ht+((int)(h))] = (1.0f - zh) * nh + zh * hp;
                        }
                        sequence_copy(ht,ht + H,h_prev.values,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    }
                    return true;
                }

                // LSTM
                {
                    bool use_bias = (*layer).use_bias;
                    int Wih_sz = (int)(4 * H) * (int)(I);
                    int Whh_sz = (int)(4 * H) * (int)(H);
                    int bih_sz =truth(use_bias) ? (int)(4 * H) : 0;
                    int bhh_sz =truth(use_bias) ? (int)(4 * H) : 0;
                    int need = Wih_sz + Whh_sz + bih_sz + bhh_sz;
                    if ((*layer).weights_size < need) return false;

                    int Wih = W;
                    int Whh = Wih + Wih_sz;
                    int bih =truth(use_bias) ? (Whh + Whh_sz) : 0;
                    int bhh =truth(use_bias) ? (bih + bih_sz) : 0;

                    SequenceVector h_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    SequenceVector c_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    
                    sequence_assign(&((*outputs)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                    for (int t = 0; t < T; ++t) {
                        int xt = (x.values+((int)(t) * (int)(I)));
                        int ht = ((*outputs).values+((int)(t) * (int)(H)));

                        for (int h = 0; h < H; ++h) {
                            
                            

                            int wii = Wih + (int)(h) * (int)(I);
                            int wif = Wih + (int)(H + h) * (int)(I);
                            int wig = Wih + (int)(2 * H + h) * (int)(I);
                            int wio = Wih + (int)(3 * H + h) * (int)(I);

                            int whi = Whh + (int)(h) * (int)(H);
                            int whf = Whh + (int)(H + h) * (int)(H);
                            int whg = Whh + (int)(2 * H + h) * (int)(H);
                            int who = Whh + (int)(3 * H + h) * (int)(H);

                            float si = sequence_dot(wii,xt,I,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) + sequence_dot(whi,h_prev.values,H,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                            float sf = sequence_dot(wif,xt,I,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) + sequence_dot(whf,h_prev.values,H,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                            float sg = sequence_dot(wig,xt,I,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) + sequence_dot(whg,h_prev.values,H,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                            float so = sequence_dot(wio,xt,I,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) + sequence_dot(who,h_prev.values,H,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                            if(truth(bih)) {
                                si += memory[bih+((int)(h))];
                                sf += memory[bih+((int)(H + h))];
                                sg += memory[bih+((int)(2 * H + h))];
                                so += memory[bih+((int)(3 * H + h))];
                            }
                            if(truth(bhh)) {
                                si += memory[bhh+((int)(h))];
                                sf += memory[bhh+((int)(H + h))];
                                sg += memory[bhh+((int)(2 * H + h))];
                                so += memory[bhh+((int)(3 * H + h))];
                            }

                            float i_gate = sigmoid_scalar(si,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                            float f_gate = sigmoid_scalar(sf,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                            float g_gate = tanh(sg);
                            float o_gate = sigmoid_scalar(so,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                            float c = f_gate * memory[c_prev.values+((int)(h))] + i_gate * g_gate;
                            memory[c_prev.values+((int)(h))] = c;
                            memory[ht+((int)(h))] = o_gate * tanh(c);
                        }

                        sequence_copy(ht,ht + H,h_prev.values,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    }
                }
                return true;
            
}
bool recurrent_backward_reference(SequenceVector inputs,SequenceVector grad_outputs,SequenceVector* grad_inputs,SequenceLayer* layer,SequenceArena* arena,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    switch((*layer).type_enum){
case 63: {

                SequenceVector x = inputs;
                SequenceVector go = grad_outputs;
                int T = (*layer).seq_len;
                int I = (*layer).in_features;
                int H = (*layer).out_features;
                if (T <= 0 || I <= 0 || H <= 0) return false;
                if ((int)(x.count) != T * I) return false;
                if ((int)(go.count) != T * H) return false;
                bool use_bias = (*layer).use_bias;
                int W = (*layer).weights;
                if (!truth(W)) return false;

                int Wih_sz = (int)(4 * H) * (int)(I);
                int Whh_sz = (int)(4 * H) * (int)(H);
                int bih_sz =truth(use_bias) ? (int)(4 * H) : 0;
                int bhh_sz =truth(use_bias) ? (int)(4 * H) : 0;
                int need = Wih_sz + Whh_sz + bih_sz + bhh_sz;
                if ((*layer).weights_size < need) return false;

                int Wih = W;
                int Whh = Wih + Wih_sz;
                int bih =truth(use_bias) ? (Whh + Whh_sz) : 0;
                int bhh =truth(use_bias) ? (bih + bih_sz) : 0;

                SequenceVector i_gate=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector f_gate=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector g_gate=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector o_gate=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector c_state=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector h_state=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                SequenceVector h_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector c_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                for (int t = 0; t < T; ++t) {
                    int xt = (x.values+((int)(t) * (int)(I)));
                    for (int h = 0; h < H; ++h) {
                        
                        
                        int wii = Wih + (int)(h) * (int)(I);
                        int wif = Wih + (int)(H + h) * (int)(I);
                        int wig = Wih + (int)(2 * H + h) * (int)(I);
                        int wio = Wih + (int)(3 * H + h) * (int)(I);
                        int whi = Whh + (int)(h) * (int)(H);
                        int whf = Whh + (int)(H + h) * (int)(H);
                        int whg = Whh + (int)(2 * H + h) * (int)(H);
                        int who = Whh + (int)(3 * H + h) * (int)(H);

                        float si = sequence_dot(wii,xt,I,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) + sequence_dot(whi,h_prev.values,H,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                        float sf = sequence_dot(wif,xt,I,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) + sequence_dot(whf,h_prev.values,H,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                        float sg = sequence_dot(wig,xt,I,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) + sequence_dot(whg,h_prev.values,H,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                        float so = sequence_dot(wio,xt,I,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) + sequence_dot(who,h_prev.values,H,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                        if(truth(bih)) {
                            si += memory[bih+((int)(h))];
                            sf += memory[bih+((int)(H + h))];
                            sg += memory[bih+((int)(2 * H + h))];
                            so += memory[bih+((int)(3 * H + h))];
                        }
                        if(truth(bhh)) {
                            si += memory[bhh+((int)(h))];
                            sf += memory[bhh+((int)(H + h))];
                            sg += memory[bhh+((int)(2 * H + h))];
                            so += memory[bhh+((int)(3 * H + h))];
                        }

                        float ig = sigmoid_scalar(si,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                        float fg = sigmoid_scalar(sf,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                        float gg = tanh(sg);
                        float og = sigmoid_scalar(so,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                        float c = fg * memory[c_prev.values+((int)(h))] + ig * gg;
                        float hv = og * tanh(c);

                        memory[i_gate.values+((int)(t) * (int)(H) + (int)(h))] = ig;
                        memory[f_gate.values+((int)(t) * (int)(H) + (int)(h))] = fg;
                        memory[g_gate.values+((int)(t) * (int)(H) + (int)(h))] = gg;
                        memory[o_gate.values+((int)(t) * (int)(H) + (int)(h))] = og;
                        memory[c_state.values+((int)(t) * (int)(H) + (int)(h))] = c;
                        memory[h_state.values+((int)(t) * (int)(H) + (int)(h))] = hv;
                        memory[c_prev.values+((int)(h))] = c;
                    }
                    sequence_copy((h_state.values+((int)(t) * (int)(H))),(h_state.values+((int)(t) * (int)(H))) + H,h_prev.values,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                }

                if ((*layer).grad_weights.count != (*layer).weights_size) {
                    sequence_assign(&((*layer).grad_weights),(*layer).weights_size,0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                }
                
                sequence_assign(&((*grad_inputs)),x.count,0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                SequenceVector dh_next=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector dc_next=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                for (int t = T - 1; t >= 0; --t) {
                    int xt = (x.values+((int)(t) * (int)(I)));
                    int hprev = (t > 0) ? (h_state.values+((int)(t - 1) * (int)(H))) : 0;
                    int cprev = (t > 0) ? (c_state.values+((int)(t - 1) * (int)(H))) : 0;

                    SequenceVector dh_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    SequenceVector dc_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                    for (int h = 0; h < H; ++h) {
                        int th = (int)(t) * (int)(H) + (int)(h);
                        float ig = memory[i_gate.values+(th)];
                        float fg = memory[f_gate.values+(th)];
                        float gg = memory[g_gate.values+(th)];
                        float og = memory[o_gate.values+(th)];
                        float c = memory[c_state.values+(th)];
                        float tanh_c = tanh(c);
                        float h_prev_v = hprev!=0 ? memory[hprev+((int)(h))] : 0.0f;
                        float c_prev_v = cprev!=0 ? memory[cprev+((int)(h))] : 0.0f;

                        float dht = memory[go.values+(th)] + memory[dh_next.values+((int)(h))];
                        float do_gate = dht * tanh_c;
                        float dc = memory[dc_next.values+((int)(h))] + dht * og * (1.0f - tanh_c * tanh_c);
                        float di_gate = dc * gg;
                        float dg_gate = dc * ig;
                        float df_gate = dc * c_prev_v;
                        memory[dc_prev.values+((int)(h))] = dc * fg;

                        float dai = di_gate * ig * (1.0f - ig);
                        float daf = df_gate * fg * (1.0f - fg);
                        float dag = dg_gate * (1.0f - gg * gg);
                        float dao = do_gate * og * (1.0f - og);

                        int row_i = (int)(h);
                        int row_f = (int)(H + h);
                        int row_g = (int)(2 * H + h);
                        int row_o = (int)(3 * H + h);

                        for (int ii = 0; ii < I; ++ii) {
                            float xv = memory[xt+((int)(ii))];
                            memory[(*layer).grad_weights.values+(row_i * (int)(I) + (int)(ii))] += dai * xv;
                            memory[(*layer).grad_weights.values+(row_f * (int)(I) + (int)(ii))] += daf * xv;
                            memory[(*layer).grad_weights.values+(row_g * (int)(I) + (int)(ii))] += dag * xv;
                            memory[(*layer).grad_weights.values+(row_o * (int)(I) + (int)(ii))] += dao * xv;

                            memory[(*grad_inputs).values+((int)(t) * (int)(I) + (int)(ii))] +=
                                dai * memory[Wih+(row_i * (int)(I) + (int)(ii))] +
                                daf * memory[Wih+(row_f * (int)(I) + (int)(ii))] +
                                dag * memory[Wih+(row_g * (int)(I) + (int)(ii))] +
                                dao * memory[Wih+(row_o * (int)(I) + (int)(ii))];
                        }

                        for (int k = 0; k < H; ++k) {
                            float hp = hprev!=0 ? memory[hprev+((int)(k))] : 0.0f;
                            memory[(*layer).grad_weights.values+(Wih_sz + row_i * (int)(H) + (int)(k))] += dai * hp;
                            memory[(*layer).grad_weights.values+(Wih_sz + row_f * (int)(H) + (int)(k))] += daf * hp;
                            memory[(*layer).grad_weights.values+(Wih_sz + row_g * (int)(H) + (int)(k))] += dag * hp;
                            memory[(*layer).grad_weights.values+(Wih_sz + row_o * (int)(H) + (int)(k))] += dao * hp;

                            memory[dh_prev.values+((int)(k))] +=
                                dai * memory[Whh+(row_i * (int)(H) + (int)(k))] +
                                daf * memory[Whh+(row_f * (int)(H) + (int)(k))] +
                                dag * memory[Whh+(row_g * (int)(H) + (int)(k))] +
                                dao * memory[Whh+(row_o * (int)(H) + (int)(k))];
                        }

                        if(truth(use_bias)) {
                            int b0 = Wih_sz + Whh_sz;
                            memory[(*layer).grad_weights.values+(b0 + row_i)] += dai;
                            memory[(*layer).grad_weights.values+(b0 + row_f)] += daf;
                            memory[(*layer).grad_weights.values+(b0 + row_g)] += dag;
                            memory[(*layer).grad_weights.values+(b0 + row_o)] += dao;
                            memory[(*layer).grad_weights.values+(b0 + bih_sz + row_i)] += dai;
                            memory[(*layer).grad_weights.values+(b0 + bih_sz + row_f)] += daf;
                            memory[(*layer).grad_weights.values+(b0 + bih_sz + row_g)] += dag;
                            memory[(*layer).grad_weights.values+(b0 + bih_sz + row_o)] += dao;
                        }
                    }

                    sequence_swap(&(dh_next),&(dh_prev),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    sequence_swap(&(dc_next),&(dc_prev),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                }
                return true;
            
}
case 64: {

                SequenceVector x = inputs;
                SequenceVector go = grad_outputs;
                int T = (*layer).seq_len;
                int I = (*layer).in_features;
                int H = (*layer).out_features;
                if (T <= 0 || I <= 0 || H <= 0) return false;
                if ((int)(x.count) != T * I) return false;
                if ((int)(go.count) != T * H) return false;

                bool use_bias = (*layer).use_bias;
                int W = (*layer).weights;
                if (!truth(W)) return false;
                int Wih_sz = (int)(3 * H) * (int)(I);
                int Whh_sz = (int)(3 * H) * (int)(H);
                int bih_sz =truth(use_bias) ? (int)(3 * H) : 0;
                int bhh_sz =truth(use_bias) ? (int)(3 * H) : 0;
                int need = Wih_sz + Whh_sz + bih_sz + bhh_sz;
                if ((*layer).weights_size < need) return false;
                int Wih = W;
                int Whh = Wih + Wih_sz;
                int bih =truth(use_bias) ? (Whh + Whh_sz) : 0;
                int bhh =truth(use_bias) ? (bih + bih_sz) : 0;

                SequenceVector h_state=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector r_state=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector z_state=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector n_state=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                SequenceVector h_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                for (int t = 0; t < T; ++t) {
                    int xt = (x.values+((int)(t) * (int)(I)));
                    for (int h = 0; h < H; ++h) {
                        int w_ir = Wih + (int)(h) * (int)(I);
                        int w_hr = Whh + (int)(h) * (int)(H);
                        float sr = 0.0f;
                        for (int i = 0; i < I; ++i) sr += memory[w_ir+((int)(i))] * memory[xt+((int)(i))];
                        for (int k = 0; k < H; ++k) sr += memory[w_hr+((int)(k))] * memory[h_prev.values+((int)(k))];
                        if(truth(bih)) sr += memory[bih+((int)(h))];
                        if(truth(bhh)) sr += memory[bhh+((int)(h))];
                        float r = sigmoid_scalar(sr,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                        int w_iz = Wih + (int)(H + h) * (int)(I);
                        int w_hz = Whh + (int)(H + h) * (int)(H);
                        float sz = 0.0f;
                        for (int i = 0; i < I; ++i) sz += memory[w_iz+((int)(i))] * memory[xt+((int)(i))];
                        for (int k = 0; k < H; ++k) sz += memory[w_hz+((int)(k))] * memory[h_prev.values+((int)(k))];
                        if(truth(bih)) sz += memory[bih+((int)(H + h))];
                        if(truth(bhh)) sz += memory[bhh+((int)(H + h))];
                        float z = sigmoid_scalar(sz,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                        int th = (int)(t) * (int)(H) + (int)(h);
                        memory[r_state.values+(th)] = r;
                        memory[z_state.values+(th)] = z;
                    }
                    for (int h = 0; h < H; ++h) {
                        int th = (int)(t) * (int)(H) + (int)(h);
                        float z = memory[z_state.values+(th)];
                        int w_in = Wih + (int)(2 * H + h) * (int)(I);
                        int w_hn = Whh + (int)(2 * H + h) * (int)(H);
                        float sn = 0.0f;
                        for (int i = 0; i < I; ++i) sn += memory[w_in+((int)(i))] * memory[xt+((int)(i))];
                        for (int k = 0; k < H; ++k) sn += memory[w_hn+((int)(k))] *
                            (memory[r_state.values+((int)(t) * (int)(H) + (int)(k))] * memory[h_prev.values+((int)(k))]);
                        if(truth(bih)) sn += memory[bih+((int)(2 * H + h))];
                        if(truth(bhh)) sn += memory[bhh+((int)(2 * H + h))];
                        float n = tanh(sn);

                        float hv = (1.0f - z) * n + z * memory[h_prev.values+((int)(h))];

                        memory[n_state.values+(th)] = n;
                        memory[h_state.values+(th)] = hv;
                    }
                    for (int h = 0; h < H; ++h) {
                        memory[h_prev.values+((int)(h))] = memory[h_state.values+((int)(t) * (int)(H) + (int)(h))];
                    }
                }

                if ((*layer).grad_weights.count != (*layer).weights_size) {
                    sequence_assign(&((*layer).grad_weights),(*layer).weights_size,0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                }
                
                sequence_assign(&((*grad_inputs)),x.count,0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                SequenceVector dh_next=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                for (int t = T - 1; t >= 0; --t) {
                    int xt = (x.values+((int)(t) * (int)(I)));
                    int hprev = (t > 0) ? (h_state.values+((int)(t - 1) * (int)(H))) : 0;
                    SequenceVector dh_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                    SequenceVector da_r=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    SequenceVector da_z=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    SequenceVector da_n=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                    for (int h = 0; h < H; ++h) {
                        int th = (int)(t) * (int)(H) + (int)(h);
                        float r = memory[r_state.values+(th)];
                        float z = memory[z_state.values+(th)];
                        float n = memory[n_state.values+(th)];
                        float hp = hprev!=0 ? memory[hprev+((int)(h))] : 0.0f;
                        float dht = memory[go.values+(th)] + memory[dh_next.values+((int)(h))];
                        float dn = dht * (1.0f - z);
                        float dz = dht * (hp - n);
                        memory[dh_prev.values+((int)(h))] += dht * z;
                        memory[da_n.values+((int)(h))] = dn * (1.0f - n * n);
                        memory[da_z.values+((int)(h))] = dz * z * (1.0f - z);
                        
                    }

                    SequenceVector drh=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    for (int h = 0; h < H; ++h) {
                        int row_n = (int)(2 * H + h);
                        for (int i = 0; i < I; ++i) {
                            float xv = memory[xt+((int)(i))];
                            memory[(*layer).grad_weights.values+(row_n * (int)(I) + (int)(i))] += memory[da_n.values+((int)(h))] * xv;
                            memory[(*grad_inputs).values+((int)(t) * (int)(I) + (int)(i))] +=
                                memory[da_n.values+((int)(h))] * memory[Wih+(row_n * (int)(I) + (int)(i))];
                        }
                        for (int k = 0; k < H; ++k) {
                            float hp = hprev!=0 ? memory[hprev+((int)(k))] : 0.0f;
                            float r = memory[r_state.values+((int)(t) * (int)(H) + (int)(k))];
                            memory[(*layer).grad_weights.values+(Wih_sz + row_n * (int)(H) + (int)(k))] += memory[da_n.values+((int)(h))] * (r * hp);
                            memory[drh.values+((int)(k))] += memory[da_n.values+((int)(h))] * memory[Whh+(row_n * (int)(H) + (int)(k))];
                        }
                        if(truth(use_bias)) {
                            int b0 = Wih_sz + Whh_sz;
                            memory[(*layer).grad_weights.values+(b0 + row_n)] += memory[da_n.values+((int)(h))];
                            memory[(*layer).grad_weights.values+(b0 + bih_sz + row_n)] += memory[da_n.values+((int)(h))];
                        }
                    }

                    for (int k = 0; k < H; ++k) {
                        float hp = hprev!=0 ? memory[hprev+((int)(k))] : 0.0f;
                        float r = memory[r_state.values+((int)(t) * (int)(H) + (int)(k))];
                        float dr = memory[drh.values+((int)(k))] * hp;
                        memory[dh_prev.values+((int)(k))] += memory[drh.values+((int)(k))] * r;
                        memory[da_r.values+((int)(k))] = dr * r * (1.0f - r);
                    }

                    for (int h = 0; h < H; ++h) {
                        int row_r = (int)(h);
                        int row_z = (int)(H + h);

                        for (int i = 0; i < I; ++i) {
                            float xv = memory[xt+((int)(i))];
                            memory[(*layer).grad_weights.values+(row_r * (int)(I) + (int)(i))] += memory[da_r.values+((int)(h))] * xv;
                            memory[(*layer).grad_weights.values+(row_z * (int)(I) + (int)(i))] += memory[da_z.values+((int)(h))] * xv;
                            memory[(*grad_inputs).values+((int)(t) * (int)(I) + (int)(i))] +=
                                memory[da_r.values+((int)(h))] * memory[Wih+(row_r * (int)(I) + (int)(i))] +
                                memory[da_z.values+((int)(h))] * memory[Wih+(row_z * (int)(I) + (int)(i))];
                        }

                        for (int k = 0; k < H; ++k) {
                            float hp = hprev!=0 ? memory[hprev+((int)(k))] : 0.0f;
                            memory[(*layer).grad_weights.values+(Wih_sz + row_r * (int)(H) + (int)(k))] += memory[da_r.values+((int)(h))] * hp;
                            memory[(*layer).grad_weights.values+(Wih_sz + row_z * (int)(H) + (int)(k))] += memory[da_z.values+((int)(h))] * hp;

                            memory[dh_prev.values+((int)(k))] +=
                                memory[da_r.values+((int)(h))] * memory[Whh+(row_r * (int)(H) + (int)(k))] +
                                memory[da_z.values+((int)(h))] * memory[Whh+(row_z * (int)(H) + (int)(k))];
                        }

                        if(truth(use_bias)) {
                            int b0 = Wih_sz + Whh_sz;
                            memory[(*layer).grad_weights.values+(b0 + row_r)] += memory[da_r.values+((int)(h))];
                            memory[(*layer).grad_weights.values+(b0 + row_z)] += memory[da_z.values+((int)(h))];
                            memory[(*layer).grad_weights.values+(b0 + bih_sz + row_r)] += memory[da_r.values+((int)(h))];
                            memory[(*layer).grad_weights.values+(b0 + bih_sz + row_z)] += memory[da_z.values+((int)(h))];
                        }
                    }

                    sequence_swap(&(dh_next),&(dh_prev),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                }
                return true;
            
}
case 65: {

                SequenceVector x = inputs;
                SequenceVector go = grad_outputs;
                int T = (*layer).seq_len;
                int I = (*layer).in_features;
                int H = (*layer).out_features;
                if (T <= 0 || I <= 0 || H <= 0) return false;
                if ((int)(x.count) != T * I) return false;
                if ((int)(go.count) != T * H) return false;
                bool use_bias = (*layer).use_bias;
                int W = (*layer).weights;
                if (!truth(W)) return false;
                int Wih_sz = (int)(H) * (int)(I);
                int Whh_sz = (int)(H) * (int)(H);
                int bih_sz =truth(use_bias) ? (int)(H) : 0;
                int bhh_sz =truth(use_bias) ? (int)(H) : 0;
                int need = Wih_sz + Whh_sz + bih_sz + bhh_sz;
                if ((*layer).weights_size < need) return false;

                int Wih = W;
                int Whh = W + Wih_sz;
                int bih =truth(use_bias) ? (Whh + Whh_sz) : 0;
                int bhh =truth(use_bias) ? (bih + bih_sz) : 0;

                SequenceVector h_state=sequence_new(&((*arena)),(int)(T) * (int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector h_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                for (int t = 0; t < T; ++t) {
                    int xt = (x.values+((int)(t) * (int)(I)));
                    int ht = (h_state.values+((int)(t) * (int)(H)));
                    for (int h = 0; h < H; ++h) {
                        float sum = 0.0f;
                        int wih = Wih + (int)(h) * (int)(I);
                        int whh = Whh + (int)(h) * (int)(H);
                        for (int i = 0; i < I; ++i) sum += memory[wih+((int)(i))] * memory[xt+((int)(i))];
                        for (int k = 0; k < H; ++k) sum += memory[whh+((int)(k))] * memory[h_prev.values+((int)(k))];
                        if(truth(bih)) sum += memory[bih+((int)(h))];
                        if(truth(bhh)) sum += memory[bhh+((int)(h))];
                        memory[ht+((int)(h))] = tanh(sum);
                    }
                    for (int h = 0; h < H; ++h) memory[h_prev.values+((int)(h))] = memory[ht+((int)(h))];
                }

                if ((*layer).grad_weights.count != (*layer).weights_size) {
                    sequence_assign(&((*layer).grad_weights),(*layer).weights_size,0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                }

                
                sequence_assign(&((*grad_inputs)),x.count,0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                SequenceVector dh_next=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);

                for (int t = T - 1; t >= 0; --t) {
                    int xt = (x.values+((int)(t) * (int)(I)));
                    int hprev = (t > 0) ? (h_state.values+((int)(t - 1) * (int)(H))) : 0;
                    SequenceVector dh_prev=sequence_new(&((*arena)),(int)(H),0.0f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                    for (int h = 0; h < H; ++h) {
                        float h_t = memory[h_state.values+((int)(t) * (int)(H) + (int)(h))];
                        float dht = memory[go.values+((int)(t) * (int)(H) + (int)(h))] + memory[dh_next.values+((int)(h))];
                        float dpre = dht * (1.0f - h_t * h_t);

                        int wih = Wih + (int)(h) * (int)(I);
                        int whh = Whh + (int)(h) * (int)(H);

                        for (int i = 0; i < I; ++i) {
                            memory[(*layer).grad_weights.values+((int)(h) * (int)(I) + (int)(i))] += dpre * memory[xt+((int)(i))];
                            memory[(*grad_inputs).values+((int)(t) * (int)(I) + (int)(i))] += dpre * memory[wih+((int)(i))];
                        }
                        for (int k = 0; k < H; ++k) {
                            float hp = hprev!=0 ? memory[hprev+((int)(k))] : 0.0f;
                            memory[(*layer).grad_weights.values+(Wih_sz + (int)(h) * (int)(H) + (int)(k))] += dpre * hp;
                            memory[dh_prev.values+((int)(k))] += dpre * memory[whh+((int)(k))];
                        }
                        if(truth(use_bias)) {
                            memory[(*layer).grad_weights.values+(Wih_sz + Whh_sz + (int)(h))] += dpre;
                            memory[(*layer).grad_weights.values+(Wih_sz + Whh_sz + bih_sz + (int)(h))] += dpre;
                        }
                    }
                    sequence_swap(&(dh_next),&(dh_prev),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                }
                return true;
            
}

    default:return false;
    }
}
void recurrent_kernel(int x,int w,int dy,int y,int dw,int workspace,int status,int type,GRecurrent g,bool bias,int weights_size,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    if(blockIdx_x!=0 || threadIdx_x!=0)return;
    SequenceArena arena=(SequenceArena){workspace,0,g.workspace};SequenceVector xv=(SequenceVector){x,(int)(g.steps)*g.input_value};SequenceVector yv=(SequenceVector){y,dy!=0 ?(int)(g.steps)*g.input_value:(int)(g.steps)*g.hidden};SequenceVector gv=(SequenceVector){dy,(int)(g.steps)*g.hidden};
    SequenceLayer layer=(SequenceLayer){type,g.steps,g.input_value,g.hidden,bias,w,weights_size,(SequenceVector){dw,weights_size}};
    
    memory[status]=as_float((int)( truth(dy) ?recurrent_backward_reference(xv,gv,&(yv),&(layer),&(arena),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch):recurrent_forward_reference(xv,&(yv),&(layer),&(arena),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)));
}
float box_iou(int boxes,int a,int b,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    a*=4;b*=4;
    float aa=max(0.f,memory[boxes+(a+2)]-memory[boxes+(a)])*max(0.f,memory[boxes+(a+3)]-memory[boxes+(a+1)]);
    float ab=max(0.f,memory[boxes+(b+2)]-memory[boxes+(b)])*max(0.f,memory[boxes+(b+3)]-memory[boxes+(b+1)]);
    float iw=max(0.f,min(memory[boxes+(a+2)],memory[boxes+(b+2)])-max(memory[boxes+(a)],memory[boxes+(b)]));
    float ih=max(0.f,min(memory[boxes+(a+3)],memory[boxes+(b+3)])-max(memory[boxes+(a+1)],memory[boxes+(b+1)]));
    float intersection=iw*ih,area=aa+ab-intersection;return area>0?intersection/area:0.f;
}
void nms_kernel(int boxes,int scores,int classes,int visited,int output_value,int count,int n,float score_threshold,float iou_threshold,int maximum,bool agnostic,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    if(blockIdx_x!=0 || threadIdx_x!=0)return;memory[count]=as_float((int)(0));
    for(int i=0;i<n;++i){bool valid=finite_value(memory[scores+(i)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch) && memory[scores+(i)]>=score_threshold;
        for(int d=0;d<4;++d)valid=truth(valid) && finite_value(memory[boxes+(i*4+d)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);if(truth(classes))valid=truth(valid) && finite_value(memory[classes+(i)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);memory[visited+(i)]=truth(valid) ?0.f:1.f;}
    for(int pass=0;pass<n;++pass){
        int best=-1;for(int i=0;i<n;++i)if(!truth(memory[visited+(i)]) && (best<0 || memory[scores+(i)]>memory[scores+(best)]))best=i;
        if(best<0)break;memory[visited+(best)]=1;bool suppress=false;
        int cls=truth(classes) ?(int)(round_away((float)(memory[classes+(best)]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)):0;
        for(int j=0;j<as_int(memory[count]);++j){int accepted=(int)(memory[output_value+(j)]);
            bool same=truth(agnostic) || !truth(classes) || cls==(int)(round_away((float)(memory[classes+(accepted)]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch));
            if(same && box_iou(boxes,best,accepted,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)>iou_threshold){suppress=true;break;}}
        if(truth(suppress))continue;memory[output_value+(as_int(memory[count]))]=(float)(best);memory[count]=as_float(as_int(memory[count])+1);if(maximum>0 && as_int(memory[count])>=maximum)break;
    }
}
void nms_stop_gradient_kernel(int gradient,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    for(int i=blockIdx_x*blockDim_x+threadIdx_x;i<count;i+=blockDim_x*gridDim_x)memory[gradient+(i)]=0.f;
}
void cuda_unary_kernel(int in_value,int out_value,int n,int op,float alpha,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i = (int)(blockIdx_x * blockDim_x + threadIdx_x);
    if (i >= n) return;
    float x = memory[in_value+(i)];
    switch (op) {
        case (int)(0):
            memory[out_value+(i)] = x > 0.0f ? x : 0.0f;
            break;
        case (int)(1):
            memory[out_value+(i)] = x > 0.0f ? x : alpha * x;
            break;
        case (int)(2):
            memory[out_value+(i)] = 1.0f / (1.0f + exp(-x));
            break;
        case (int)(3):
            memory[out_value+(i)] = tanh(x);
            break;
        case (int)(4): {
            float s = 1.0f / (1.0f + exp(-x));
            memory[out_value+(i)] = x * s;
            break;
        }
        case (int)(5): {
            float c = 0.7978845608f;
            float x3 = x * x * x;
            memory[out_value+(i)] = 0.5f * x * (1.0f + tanh(c * (x + 0.044715f * x3)));
            break;
        }
        case (int)(6):
            memory[out_value+(i)] = x > 20.0f ? x : log1pf(exp(x),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
            break;
        case (int)(7): {
            float sp = x > 20.0f ? x : log1pf(exp(x),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
            memory[out_value+(i)] = x * tanh(sp);
            break;
        }
        case (int)(8): {
            float hs = (x + 3.0f) / 6.0f;
            memory[out_value+(i)] = min(1.0f, max(0.0f, hs));
            break;
        }
        case (int)(9): {
            float hs = min(1.0f, max(0.0f, (x + 3.0f) / 6.0f));
            memory[out_value+(i)] = x * hs;
            break;
        }
        default:
            memory[out_value+(i)] = x;
            break;
    }
}
void cuda_binary_kernel(int a,int b,int out_value,int n,int op,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i = (int)(blockIdx_x * blockDim_x + threadIdx_x);
    if (i >= n) return;
    switch (op) {
        case (int)(0):
            memory[out_value+(i)] = memory[a+(i)] + memory[b+(i)];
            break;
        case (int)(1):
            memory[out_value+(i)] = memory[a+(i)] - memory[b+(i)];
            break;
        case (int)(2):
            memory[out_value+(i)] = memory[a+(i)] * memory[b+(i)];
            break;
        case (int)(3): {
            float d = fabs(memory[b+(i)]) < 1e-8f ? (memory[b+(i)] >= 0.f ? 1e-8f : -1e-8f) : memory[b+(i)];
            memory[out_value+(i)] = memory[a+(i)] / d;
            break;
        }
        default:
            memory[out_value+(i)] = memory[a+(i)];
            break;
    }
}
void cuda_unary_backward_kernel(int in_value,int grad_out,int grad_in,int n,int op,float alpha,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i = (int)(blockIdx_x * blockDim_x + threadIdx_x);
    if (i >= n) return;

    float x = memory[in_value+(i)];
    float go = memory[grad_out+(i)];
    float d = 1.0f;

    switch (op) {
        case (int)(0):
            d = x > 0.0f ? 1.0f : 0.0f;
            break;
        case (int)(1):
            d = x > 0.0f ? 1.0f : alpha;
            break;
        case (int)(2): {
            float s = 1.0f / (1.0f + exp(-x));
            d = s * (1.0f - s);
            break;
        }
        case (int)(3): {
            float t = tanh(x);
            d = 1.0f - t * t;
            break;
        }
        case (int)(4): {
            float s = 1.0f / (1.0f + exp(-x));
            d = s + x * s * (1.0f - s);
            break;
        }
        case (int)(5): {
            float c = 0.7978845608f;
            float x2 = x * x;
            float x3 = x2 * x;
            float u = c * (x + 0.044715f * x3);
            float t = tanh(u);
            // In the saturated FP32 tails the tanh derivative is exactly zero.
            // Avoid forming 0 * inf when x*x has overflowed for a finite input_value.
            if (t == 1.0f) { d = 1.0f; break; }
            if (t == -1.0f) { d = 0.0f; break; }
            float sech2 = 1.0f - t * t;
            float du = c * (1.0f + 0.134145f * x2);
            d = 0.5f * (1.0f + t) + 0.5f * x * sech2 * du;
            break;
        }
        case (int)(6):
            d = 1.0f / (1.0f + exp(-x));
            break;
        case (int)(7): {
            float sp = x > 20.0f ? x : log1pf(exp(x),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
            float t = tanh(sp);
            float s = 1.0f / (1.0f + exp(-x));
            d = t + x * s * (1.0f - t * t);
            break;
        }
        case (int)(8):
            d = (x > -3.0f && x < 3.0f) ? (1.0f / 6.0f) : 0.0f;
            break;
        case (int)(9):
            if (x <= -3.0f) d = 0.0f;
            else if (x >= 3.0f) d = 1.0f;
            else d = x / 3.0f + 0.5f;
            break;
        default:
            d = 1.0f;
            break;
    }

    memory[grad_in+(i)] = go * d;
}
void cuda_binary_backward_kernel(int a,int b,int grad_out,int grad_a,int grad_b,int n,int op,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i = (int)(blockIdx_x * blockDim_x + threadIdx_x);
    if (i >= n) return;

    float av = memory[a+(i)];
    float bv = memory[b+(i)];
    float go = memory[grad_out+(i)];
    float kEps = 1e-8f;

    switch (op) {
        case (int)(0):
            memory[grad_a+(i)] = go;
            memory[grad_b+(i)] = go;
            break;
        case (int)(1):
            memory[grad_a+(i)] = go;
            memory[grad_b+(i)] = -go;
            break;
        case (int)(2):
            memory[grad_a+(i)] = go * bv;
            memory[grad_b+(i)] = go * av;
            break;
        case (int)(3): {
            bool clamped = fabs(bv) < kEps;
            float d =truth(clamped) ? (bv >= 0.f ? kEps : -kEps) : bv;
            memory[grad_a+(i)] = go / d;
            memory[grad_b+(i)] =truth(clamped) ? 0.f : -(go * (av / d)) / d;
            break;
        }
        default:
            memory[grad_a+(i)] = go;
            memory[grad_b+(i)] = 0.0f;
            break;
    }
}
void portable_copy(int source,int dest,int n,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){int i=blockIdx_x*blockDim_x+threadIdx_x;if(i<n)memory[dest+(i)]=memory[source+(i)];}
void portable_gemm(int a,int b,int c,int m,int n,int k,int lda,int ldb,int ldc,bool ta,bool tb,float alpha,float beta,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int index=blockIdx_x*blockDim_x+threadIdx_x;int i=index%m,j=index/m;if(j<n){float sum=0;for(int f=0;f<k;++f)sum+=memory[a+( truth(ta) ?f+i*lda:i+f*lda)]*memory[b+( truth(tb) ?j+f*ldb:f+j*ldb)];memory[c+(i+j*ldc)]=alpha*sum+beta*memory[c+(i+j*ldc)];}}
void portable_ger(int x,int y,int a,int m,int n,int sx,int sy,int lda,float alpha,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){int index=blockIdx_x*blockDim_x+threadIdx_x;int i=index%m,j=index/m;if(j<n)memory[a+(i+j*lda)]+=alpha*memory[x+(i*sx)]*memory[y+(j*sy)];}
void portable_sequence_constant_forward(int source,int rows,int result,int width,int base_rows,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=count)return;
 int row=i/width,c=i%width,a=(int)(memory[rows+(2*row)]),b=a+1<base_rows?a+1:base_rows-1;
 float t=memory[rows+(2*row+1)];memory[result+(i)]=(1.0f-t)*memory[source+(a*width+c)]+t*memory[source+(b*width+c)];
}
void portable_sequence_constant_backward(int source,int rows,int result,int width,int base_rows,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=count)return;
 int row=i/width,c=i%width,a=(int)(memory[rows+(2*row)]),b=a+1<base_rows?a+1:base_rows-1;
 float t=memory[rows+(2*row+1)];atomicAdd(result+a*width+c,(1.0f-t)*memory[source+(i)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);atomicAdd(result+b*width+c,t*memory[source+(i)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
}
float fusion_value(float x,int op,float alpha,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    switch (op) {
        case 0:
            return x > 0.0f ? x : 0.0f;
        case 1:
            return x > 0.0f ? x : alpha * x;
        case 2:
            return 1.0f / (1.0f + exp(-x));
        case 3:
            return tanh(x);
        case 4: {
            float s = 1.0f / (1.0f + exp(-x));
            return x * s;
        }
        case 5: {
            float c = 0.7978845608f;
            float x3 = x * x * x;
            return 0.5f * x * (1.0f + tanh(c * (x + 0.044715f * x3)));
        }
        case 6:
            return x > 20.0f ? x : log1pf(exp(x),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
        case 7: {
            float sp = x > 20.0f ? x : log1pf(exp(x),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
            return x * tanh(sp);
        }
        case 8: {
            float hs = (x + 3.0f) / 6.0f;
            return min(1.0f, max(0.0f, hs));
        }
        case 9: {
            float hs = min(1.0f, max(0.0f, (x + 3.0f) / 6.0f));
            return x * hs;
        }
        case 11: return x>0.0f?x*x:0.0f;
        case 12: return x*x;
        case 13: return sqrt(fabs(x));
        case 14: return exp(x);
        case 15: return log(fabs(x));
        case 16: return fabs(x);
        case 17: return x==0.0f?0.0f:1.0f/x;
        case 18: return x>0.0f?1.0f:(x<0.0f?-1.0f:0.0f);
        case 19: return sin(x);
        case 20: return cos(x);
        default:
            return x;
    }
}
float fusion_derivative(float x,int op,float alpha,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    float d = 1.0f;

    switch (op) {
        case 0:
            d = x > 0.0f ? 1.0f : 0.0f;
            break;
        case 1:
            d = x > 0.0f ? 1.0f : alpha;
            break;
        case 2: {
            float s = 1.0f / (1.0f + exp(-x));
            d = s * (1.0f - s);
            break;
        }
        case 3: {
            float t = tanh(x);
            d = 1.0f - t * t;
            break;
        }
        case 4: {
            float s = 1.0f / (1.0f + exp(-x));
            d = s + x * s * (1.0f - s);
            break;
        }
        case 5: {
            float c = 0.7978845608f;
            float x2 = x * x;
            float x3 = x2 * x;
            float u = c * (x + 0.044715f * x3);
            float t = tanh(u);
            if (t == 1.0f) { d = 1.0f; break; }
            if (t == -1.0f) { d = 0.0f; break; }
            float sech2 = 1.0f - t * t;
            float du = c * (1.0f + 0.134145f * x2);
            d = 0.5f * (1.0f + t) + 0.5f * x * sech2 * du;
            break;
        }
        case 6:
            d = 1.0f / (1.0f + exp(-x));
            break;
        case 7: {
            float sp = x > 20.0f ? x : log1pf(exp(x),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
            float t = tanh(sp);
            float s = 1.0f / (1.0f + exp(-x));
            d = t + x * s * (1.0f - t * t);
            break;
        }
        case 8:
            d = (x > -3.0f && x < 3.0f) ? (1.0f / 6.0f) : 0.0f;
            break;
        case 9:
            if (x <= -3.0f) d = 0.0f;
            else if (x >= 3.0f) d = 1.0f;
            else d = x / 3.0f + 0.5f;
            break;
        default:
            d = 1.0f;
            break;
    }

    return d;
}
float fusion_producer_value(int x,int s,int index,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int kind=(int)(memory[s+(0)]),weight=(int)(memory[s+(1)]);
    if(kind==22) {
        int mode=(int)(memory[s+(2)]),width=(int)(memory[s+(3)]),channels=(int)(memory[s+(4)]),spatial=(int)(memory[s+(5)]);
        int group=mode==4?(index/spatial)%channels:index/width;
        int affine=mode<=1?index%width:(index/spatial)%channels;
        int stats=(int)(memory[s+(15)])+2*group;
        float value=mode==1?memory[x+(index)]/memory[s+(stats+1)]:(memory[x+(index)]-memory[s+(stats)])*memory[s+(stats+1)];
        if(mode==3)value=(memory[x+(index)]-memory[s+(stats)])/memory[s+(stats+1)];
        if(memory[s+(7)]!=0.0f)value*=memory[s+(weight+affine)];
        if(memory[s+(8)]>=0.0f)value+=memory[s+(weight+(int)(memory[s+(8)])+affine)];
        return value;
    }
    if(kind==23) {
        int mode=(int)(memory[s+(2)]),ic=(int)(memory[s+(3)]),h=(int)(memory[s+(5)]),w=(int)(memory[s+(6)]),kh=(int)(memory[s+(7)]),kw=(int)(memory[s+(8)]);
        int stride=(int)(memory[s+(9)]),pad=(int)(memory[s+(10)]),dilation=(int)(memory[s+(11)]),oh=(int)(memory[s+(12)]),ow=(int)(memory[s+(13)]);
        int channel=index/(oh*ow),row=(index/ow)%oh,column=index%ow;
        float value=mode==3 && memory[s+(14)]>=0.0f?memory[s+(weight+(int)(memory[s+(14)])+channel)]:0.0f;
        int begin=mode==2?channel:0,end=mode==2?channel+1:ic;
        for(int c=begin;c<end;++c)for(int a=0;a<kh;++a)for(int b=0;b<kw;++b) {
            int iy=row*stride-pad+a*dilation,ix=column*stride-pad+b*dilation;
            if(mode==1)ix=0;
            if(mode==3){iy=row+pad-a;ix=column+pad-b;if(iy<0 || ix<0 || iy%stride!=0 || ix%stride!=0)continue;iy/=stride;ix/=stride;}
            if(iy>=0 && iy<h && ix>=0 && ix<w) {
                int wi=mode==2?(channel*kh+a)*kw+b:((channel*ic+c)*kh+a)*kw+b;
                if(mode==0)value=fma(memory[x+((c*h+iy)*w+ix)],memory[s+(weight+wi)],value);
                else value+=memory[x+((c*h+iy)*w+ix)]*memory[s+(weight+wi)];
            }
        }
        if(mode!=3 && memory[s+(14)]>=0.0f)value+=memory[s+(weight+(int)(memory[s+(14)])+channel)];
        return value;
    }
    int ed=(int)(memory[s+(2)]),row=index/ed,column=index%ed,base=weight+(int)(memory[s+(11)])-ed*ed,context=(int)(memory[s+(17)]);
    float value=memory[s+(10)]>=0.0f?memory[s+(weight+(int)(memory[s+(10)])+column)]:0.0f;
    for(int f=0;f<ed;++f)value+=memory[s+(context+row*ed+f)]*memory[s+(base+f*ed+column)];
    return value;
}
void pointwise_fusion_forward(int input_value,int program,int output_value,int n,int stages,bool retain,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;
    if(i>=n)return;
    float value=0.0f;
    int first=0;
    if((int)(memory[program+(0)])==21) {
        int width=(int)(memory[program+(2*stages)]),columns=(int)(memory[program+(2*stages+1)]);
        bool bias=memory[program+(2*stages+2)]!=0.0f;
        int row=i/columns,column=i%columns;
        for(int k=0;k<width;++k)
            value=fma(memory[input_value+(row*width+k)],memory[program+(2*stages+3+column*width+k)],value);
        if(truth(bias))value+=memory[program+(2*stages+3+width*columns+column)];
        if(truth(retain))memory[output_value+(i)]=value;
        first=1;
    } else if((int)(memory[program+(0)])>=22) {
        value=fusion_producer_value(input_value,program+2*stages,i,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
        if(truth(retain))memory[output_value+(i)]=value;first=1;
    } else value=memory[input_value+(i)];
    for(int j=first;j<stages;++j) {
        value=fusion_value(value,(int)(memory[program+(2*j)]),memory[program+(2*j+1)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
        if(truth(retain))memory[output_value+(j*n+i)]=value;
    }
    if(!truth(retain))memory[output_value+(i)]=value;
}
void pointwise_fusion_backward(int gradient,int snapshots,int program,int output_value,int n,int stages,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int i=blockIdx_x*blockDim_x+threadIdx_x;
    if(i>=n)return;
    float value=memory[gradient+(i)];
    for(int j=stages-1;j>=0;--j) {
        float d=fusion_derivative(memory[snapshots+(j*n+i)],(int)(memory[program+(2*j)]),memory[program+(2*j+1)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
        int op=(int)(memory[program+(2*j)]);
        float x=memory[snapshots+(j*n+i)];
        if(op==11)value=x>0.0f?value*(2.0f*x):0.0f;
        else if(op==12)value=value*(2.0f*x);
        else if(op==13)value=((0.5f*value)*(x>0.0f?1.0f:(x<0.0f?-1.0f:0.0f)))/sqrt(fabs(x));
        else if(op==14)value=value*exp(x);
        else if(op==15)value=value/x;
        else if(op==16)value=value*(x>0.0f?1.0f:(x<0.0f?-1.0f:0.0f));
        else if(op==17)value=x==0.0f?0.0f:-(value/x)/x;
        else if(op==18)value=0.0f;
        else if(op==19)value=value*cos(x);
        else if(op==20)value=(-value)*sin(x);
        else value=value*d;
        if(!finite_value(value,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)){memory[output_value+(i)]=value;return;}
    }
    memory[output_value+(i)]=value;
}
void convolution_nd_forward(int x,int w,int y,GConvND g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;if(index>=count)return;
    int spatial=index%g.output_spatial,oc=(index/g.output_spatial)%g.oc,n=index/(g.output_spatial*g.oc);
    int a0=spatial/(g.o1*g.o2*g.o3),a1=(spatial/(g.o2*g.o3))%g.o1,a2=(spatial/g.o3)%g.o2,a3=spatial%g.o3;
    int first=(oc/g.og)*g.ig;
    float sum=0.f;
    for(int c=0;c<g.ig;++c)for(int k=0;k<g.kernel_spatial;++k){
        int z0=a0*g.s0-g.p0+(k/(g.k1*g.k2*g.k3))*g.d0;
        int z1=a1*g.s1-g.p1+((k/(g.k2*g.k3))%g.k1)*g.d1;
        int z2=a2*g.s2-g.p2+((k/g.k3)%g.k2)*g.d2;
        int z3=a3*g.s3-g.p3+(k%g.k3)*g.d3;
        if(z0<0 || z0>=g.i0 || z1<0 || z1>=g.i1 || z2<0 || z2>=g.i2 || z3<0 || z3>=g.i3)continue;
        int source=(n*g.ic+first+c)*g.input_spatial+((z0*g.i1+z1)*g.i2+z2)*g.i3+z3;
        sum=fma(memory[x+(source)],memory[w+((oc*g.ig+c)*g.kernel_spatial+k)],sum);
    }
    memory[y+(index)]=sum+( truth(g.bias) ?memory[w+(g.parameters+oc)]:0.f);
}
void convolution_nd_input_grad(int w,int dy,int dx,GConvND g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;if(index>=count)return;
    int spatial=index%g.input_spatial,ic=(index/g.input_spatial)%g.ic,n=index/(g.input_spatial*g.ic);
    int a0=spatial/(g.i1*g.i2*g.i3),a1=(spatial/(g.i2*g.i3))%g.i1,a2=(spatial/g.i3)%g.i2,a3=spatial%g.i3;
    int first=(ic/g.ig)*g.og,channel=ic%g.ig;
    float sum=0.f;
    for(int oc=first;oc<first+g.og;++oc)for(int k=0;k<g.kernel_spatial;++k){
        int z0=a0+g.p0-(k/(g.k1*g.k2*g.k3))*g.d0;
        int z1=a1+g.p1-((k/(g.k2*g.k3))%g.k1)*g.d1;
        int z2=a2+g.p2-((k/g.k3)%g.k2)*g.d2;
        int z3=a3+g.p3-(k%g.k3)*g.d3;
        if(z0<0 || z1<0 || z2<0 || z3<0 || z0%g.s0!=0 || z1%g.s1!=0 || z2%g.s2!=0 || z3%g.s3!=0)continue;
        int b0=z0/g.s0,b1=z1/g.s1,b2=z2/g.s2,b3=z3/g.s3;
        if(b0>=g.o0 || b1>=g.o1 || b2>=g.o2 || b3>=g.o3)continue;
        int dest=(n*g.oc+oc)*g.output_spatial+((b0*g.o1+b1)*g.o2+b2)*g.o3+b3;
        sum=fma(memory[dy+(dest)],memory[w+((oc*g.ig+channel)*g.kernel_spatial+k)],sum);
    }
    memory[dx+(index)]=sum;
}
void convolution_nd_weight_grad(int x,int dy,int dw,GConvND g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;if(index>=count)return;
    bool bias=index>=g.parameters;
    int oc=truth(bias) ?index-g.parameters:index/(g.ig*g.kernel_spatial);
    int channel=truth(bias) ?0:(index/g.kernel_spatial)%g.ig,k=truth(bias) ?0:index%g.kernel_spatial;
    int ic=(oc/g.og)*g.ig+channel;
    float sum=0.f;
    for(int n=0;n<g.batch;++n)for(int o=0;o<g.output_spatial;++o){
        int dest=(n*g.oc+oc)*g.output_spatial+o;
        if(truth(bias)){sum+=memory[dy+(dest)];continue;}
        int z0=(o/(g.o1*g.o2*g.o3))*g.s0-g.p0+(k/(g.k1*g.k2*g.k3))*g.d0;
        int z1=((o/(g.o2*g.o3))%g.o1)*g.s1-g.p1+((k/(g.k2*g.k3))%g.k1)*g.d1;
        int z2=((o/g.o3)%g.o2)*g.s2-g.p2+((k/g.k3)%g.k2)*g.d2;
        int z3=(o%g.o3)*g.s3-g.p3+(k%g.k3)*g.d3;
        if(z0<0 || z0>=g.i0 || z1<0 || z1>=g.i1 || z2<0 || z2>=g.i2 || z3<0 || z3>=g.i3)continue;
        int source=(n*g.ic+ic)*g.input_spatial+((z0*g.i1+z1)*g.i2+z2)*g.i3+z3;
        sum=fma(memory[dy+(dest)],memory[x+(source)],sum);
    }
    memory[dw+(index)]=sum;
}
void causal_depthwise_forward(int x,int w,int y,GCausalSequence g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    int t=index/g.channels,c=index%g.channels;
    int last=min(g.taps-1,t/g.dilation);
    float sum=0.f;
    for(int i=0;i<=last;++i)
        sum=fma(memory[w+(c*g.taps+i)],memory[x+((t-i*g.dilation)*g.channels+c)],sum);
    memory[y+(index)]=sum+( truth(g.bias) ?memory[w+(g.weights+c)]:0.f);
}
void causal_depthwise_input_grad(int w,int dy,int dx,GCausalSequence g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    int t=index/g.channels,c=index%g.channels;
    int last=min(g.taps-1,(g.steps-1-t)/g.dilation);
    float sum=0.f;
    for(int i=0;i<=last;++i)
        sum=fma(memory[w+(c*g.taps+i)],memory[dy+((t+i*g.dilation)*g.channels+c)],sum);
    memory[dx+(index)]=sum;
}
void causal_depthwise_weight_grad(int x,int dy,int dw,GCausalSequence g,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    bool is_bias=index>=g.weights;
    int c=truth(is_bias) ?index-g.weights:index/g.taps;
    int i=truth(is_bias) ?0:index%g.taps;
    float sum=0.f;
    // Division before multiplication keeps even very large dilations safe.
    if(!truth(is_bias) && i>(g.steps-1)/g.dilation){memory[dw+(index)]=0.f;return;}
    int first=truth(is_bias) ?0:i*g.dilation;
    for(int t=first;t<g.steps;++t){
        if(truth(is_bias))sum+=memory[dy+(t*g.channels+c)];
        else sum=fma(memory[dy+(t*g.channels+c)],memory[x+((t-first)*g.channels+c)],sum);
    }
    memory[dw+(index)]=sum;
}
float causal_sequence_sigmoid(float gate,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    if(gate>=0.f)return 1.f/(1.f+exp(-gate));
    float exponential=exp(gate);
    return exponential/(1.f+exponential);
}
void swiglu_forward(int gate,int value,int output_value,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    float sig=causal_sequence_sigmoid(memory[gate+(index)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    memory[output_value+(index)]=(memory[gate+(index)]*sig)*memory[value+(index)];
}
void swiglu_backward(int gate,int value,int dy,int dgate,int dvalue,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    float g=memory[gate+(index)],sig=causal_sequence_sigmoid(g,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    float silu=g*sig,derivative=sig+g*sig*(1.f-sig);
    memory[dgate+(index)]=(memory[dy+(index)]*memory[value+(index)])*derivative;
    memory[dvalue+(index)]=memory[dy+(index)]*silu;
}
float primer_quiet_nan(__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    return as_float(0x7fc00000);
}
float primer_zero_guard(float result,bool expected_nonzero,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    return result==0.f && expected_nonzero?primer_quiet_nan(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch):result;
}
void primer_unary_forward(int x,int y,int count,int op,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    float value=memory[x+(index)];
    float result=0.f;
    switch(op){
        case 0:if(value>0.f)result=value*value;break;
        case 1:result=value*value;break;
        case 2:result=sqrt(fabs(value));break;
        case 3:result=exp(value);break;
        case 4:result=log(fabs(value));break;
        case 5:result=fabs(value);break;
        case 6:if(value!=0.f)result=1.f/value;break;
        case 7:result=value>0.f?1.f:value<0.f?-1.f:0.f;break;
        case 8:result=sin(value);break;
        case 9:result=cos(value);break;
    }
    bool expected_nonzero=value!=0.f;
    if(op==0)expected_nonzero=value>0.f;
    else if(op==3 || op==9)expected_nonzero=true;
    else if(op==4)expected_nonzero=fabs(value)!=1.f;
    memory[y+(index)]=primer_zero_guard(result,expected_nonzero,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
}
void primer_unary_backward(int x,int dy,int dx,int count,int op,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    float value=memory[x+(index)],grad=memory[dy+(index)];
    float result=0.f;
    switch(op){
        case 0:if(value>0.f)result=grad*(2.f*value);break;
        case 1:result=grad*(2.f*value);break;
        case 2:result=((0.5f*grad)*(value>0.f?1.f:-1.f))/sqrt(fabs(value));break;
        case 3:result=grad*exp(value);break;
        case 4:result=grad/value;break;
        case 5:result=grad*(value>0.f?1.f:value<0.f?-1.f:0.f);break;
        case 6:if(value!=0.f)result=-(grad/value)/value;break;
        case 7:break;
        case 8:result=grad*cos(value);break;
        case 9:result=(-grad)*sin(value);break;
    }
    bool expected_nonzero=grad!=0.f;
    if(op==7)expected_nonzero=false;
    else if(op==0)expected_nonzero=grad!=0.f && value>0.f;
    else if(op==1 || op==5 || op==6 || op==9)expected_nonzero=grad!=0.f && value!=0.f;
    memory[dx+(index)]=primer_zero_guard(result,expected_nonzero,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
}
float primer_binary_gradient(float a,float b,float gradient,int op,bool first,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    if(a==b)return primer_zero_guard(gradient*0.5f,gradient!=0.f,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    bool select_first=op==0?a>b:a<b;
    return select_first==first?gradient:0.f;
}
void primer_binary_forward(int a,int b,int y,int na,int nb,int count,int op,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    float av=memory[a+(na==1?0:index)],bv=memory[b+(nb==1?0:index)];
    memory[y+(index)]=op==0?(av>=bv?av:bv):(av<=bv?av:bv);
}
void primer_binary_backward(int a,int b,int dy,int da,int db,int na,int nb,int count,int op,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    if(index<na){
        float sum=0.f;
        bool any_nonzero=false;
        if(na==1){
            for(int j=0;j<count;++j){
                float contribution=primer_binary_gradient(memory[a+(0)],memory[b+(nb==1?0:j)],memory[dy+(j)],op,true,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                any_nonzero=truth(any_nonzero) || contribution!=0.f;
                sum+=contribution;
            }
        }else{
            float contribution=primer_binary_gradient(memory[a+(index)],memory[b+(nb==1?0:index)],memory[dy+(index)],op,true,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
            any_nonzero=contribution!=0.f;
            sum+=contribution;
        }
        memory[da+(index)]=primer_zero_guard(sum,any_nonzero,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    }
    if(index<nb){
        float sum=0.f;
        bool any_nonzero=false;
        if(nb==1){
            for(int j=0;j<count;++j){
                float contribution=primer_binary_gradient(memory[a+(na==1?0:j)],memory[b+(0)],memory[dy+(j)],op,false,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
                any_nonzero=truth(any_nonzero) || contribution!=0.f;
                sum+=contribution;
            }
        }else{
            float contribution=primer_binary_gradient(memory[a+(na==1?0:index)],memory[b+(index)],memory[dy+(index)],op,false,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
            any_nonzero=contribution!=0.f;
            sum+=contribution;
        }
        memory[db+(index)]=primer_zero_guard(sum,any_nonzero,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
    }
}
void primer_reduce_forward(int x,int y,GPrimerReduction g,int op,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=g.outputs)return;
    int base=(index/g.inner)*g.axis_size*g.inner+index%g.inner;
    float result=op==4?1.f:0.f;
    bool any_nonzero=false,zero_factor=false;
    if(op==2 || op==3)result=memory[x+(base)];
    for(int a=0;a<g.axis_size;++a){
        float value=memory[x+(base+a*g.inner)];
        any_nonzero=truth(any_nonzero) || value!=0.f;
        zero_factor=truth(zero_factor) || value==0.f;
        if(op==0 || op==1)result+=value;
        else if(op==2){if(value<result)result=value;}
        else if(op==3){if(value>result)result=value;}
        else result*=value;
    }
    if(op==1)result/=(float)(g.axis_size);
    bool expected_nonzero=op==4?!truth(zero_factor):(op<=1 && truth(any_nonzero));
    memory[y+(index)]=primer_zero_guard(result,expected_nonzero,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
}
void primer_reduce_backward(int x,int dy,int dx,GPrimerReduction g,int op,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=g.values)return;
    int axis=(index/g.inner)%g.axis_size;
    int group=(index/(g.axis_size*g.inner))*g.inner+index%g.inner;
    int base=(group/g.inner)*g.axis_size*g.inner+group%g.inner;
    float result=memory[dy+(group)];
    bool expected_nonzero=result!=0.f;
    if(op==1)result/=(float)(g.axis_size);
    else if(op==2 || op==3){
        float extreme=memory[x+(base)];
        for(int a=1;a<g.axis_size;++a){
            float value=memory[x+(base+a*g.inner)];
            if(op==2?value<extreme:value>extreme)extreme=value;
        }
        int ties=0;
        for(int a=0;a<g.axis_size;++a)if(memory[x+(base+a*g.inner)]==extreme)++ties;
        result=memory[x+(index)]==extreme?result/(float)(ties):0.f;
        expected_nonzero=memory[x+(index)]==extreme && memory[dy+(group)]!=0.f;
    }else if(op==4){
        // Recompute every other factor, preserving zero and underflow behavior.
        float product=1.f;
        bool zero_factor=false;
        for(int a=0;a<g.axis_size;++a)if(a!=axis){
            float value=memory[x+(base+a*g.inner)];
            zero_factor=truth(zero_factor) || value==0.f;
            product*=value;
        }
        result*=product;
        expected_nonzero=memory[dy+(group)]!=0.f && !truth(zero_factor);
    }
    memory[dx+(index)]=primer_zero_guard(result,expected_nonzero,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
}
void primer_triangle(int x,int y,int rows,int columns,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;
    if(index>=count)return;
    int row=(index/columns)%rows,column=index%columns;
    memory[y+(index)]=column<=row?memory[x+(index)]:0.f;
}
float hy_sig(float x,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return x>=0.f?1.f/(1.f+exp(-x)):exp(x)/(1.f+exp(x));}
float hy_softplus(float x,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return max(x,0.f)+log1pf(exp(-fabs(x)),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);}
float hy_decay_hazard(float log_decay,float step,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 return exp(log_decay+(step<-20.f?step:log(hy_softplus(step,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch))));
}
float hy_decay_step_ratio(float step,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 return step<-20.f?1.f:hy_sig(step,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)/hy_softplus(step,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
}
void hy_project(int x,int w,int y,int rows,int input_value,int width,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=rows*width)return;
 int t=i/width,c=i%width;float sum=0.f;for(int d=0;d<input_value;++d)sum+=memory[x+(t*input_value+d)]*memory[w+(c*input_value+d)];memory[y+(i)]=sum;
}
void hy_project_dx(int dy,int w,int dx,int rows,int input_value,int width,bool add,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=rows*input_value)return;
 int t=i/input_value,d=i%input_value;float sum=0.f;for(int c=0;c<width;++c)sum+=memory[dy+(t*width+c)]*memory[w+(c*input_value+d)];memory[dx+(i)]=sum+( truth(add) ?memory[dx+(i)]:0.f);
}
void hy_project_dw(int x,int dy,int dw,int rows,int input_value,int width,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=width*input_value)return;
 int c=i/input_value,d=i%input_value;float sum=0.f;for(int t=0;t<rows;++t)sum+=memory[dy+(t*width+c)]*memory[x+(t*input_value+d)];memory[dw+(i)]=sum;
}
void hy_slice(int x,int y,int rows,int stride,int offset,int width,bool scatter,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=rows*width)return;
 int at=(i/width)*stride+offset+i%width;if(truth(scatter))memory[y+(at)]=memory[x+(i)];else memory[y+(i)]=memory[x+(at)];
}
void hy_norm(int x,int gamma,int y,int rows,int width,float eps,bool rms,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=rows*width)return;
 int base=(i/width)*width;float sum=0.f;for(int d=0;d<width;++d)sum+=memory[x+(base+d)]*memory[x+(base+d)];
 float inv=rsqrtf(sum*( truth(rms) ?1.f/(float)(width):1.f)+eps,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);memory[y+(i)]=memory[x+(i)]*inv*(gamma!=0 ?memory[gamma+(i%width)]:1.f);
}
void hy_norm_dx(int x,int dy,int gamma,int dx,int rows,int width,float eps,bool rms,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=rows*width)return;
 int base=(i/width)*width;float square=0.f,dot=0.f;
 for(int d=0;d<width;++d){square+=memory[x+(base+d)]*memory[x+(base+d)];dot+=memory[x+(base+d)]*memory[dy+(base+d)]*(gamma!=0 ?memory[gamma+(d)]:1.f);}
 float factor=truth(rms) ?1.f/(float)(width):1.f,inv=rsqrtf(square*factor+eps,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
 memory[dx+(i)]=inv*(memory[dy+(i)]*(gamma!=0 ?memory[gamma+(i%width)]:1.f)-memory[x+(i)]*dot*factor*inv*inv);
}
void hy_norm_dw(int x,int dy,int dw,int rows,int width,float eps,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int d=blockIdx_x*blockDim_x+threadIdx_x;if(d>=width)return;float sum=0.f;
 for(int r=0;r<rows;++r){float sq=0.f;for(int c=0;c<width;++c)sq+=memory[x+(r*width+c)]*memory[x+(r*width+c)];sum+=memory[dy+(r*width+d)]*memory[x+(r*width+d)]*rsqrtf(sq/(float)(width)+eps,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);}memory[dw+(d)]=sum;
}
void hy_rope(int x,int y,int steps,int heads,int width,int rotated,float theta,bool inverse,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=steps*heads*width)return;
 int d=i%width,t=i/(heads*width);float v=memory[x+(i)];
 if(d<rotated){int f=d%(rotated/2),other=d<rotated/2?i+rotated/2:i-rotated/2;
 float angle=(float)(t)/pow(theta,2.f*(float)(f)/(float)(rotated)),s=sin(angle)*( truth(inverse) ?-1.f:1.f);
 v=memory[x+(i)]*cos(angle)+(d<rotated/2?-s:s)*memory[x+(other)];}memory[y+(i)]=v;
}
void hy_gate(int x,int z,int y,int count,bool silu,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=count)return;float s=hy_sig(memory[z+(i)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);memory[y+(i)]=memory[x+(i)]*s*( truth(silu) ?memory[z+(i)]:1.f);
}
void hy_gate_backward(int x,int z,int dy,int dx,int dz,int count,bool silu,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=count)return;float s=hy_sig(memory[z+(i)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
 memory[dx+(i)]=memory[dy+(i)]*s*( truth(silu) ?memory[z+(i)]:1.f);memory[dz+(i)]=memory[dy+(i)]*memory[x+(i)]*( truth(silu) ?s*(1.f+memory[z+(i)]*(1.f-s)):s*(1.f-s));
}
void hy_conv(int x,int w,int pre,int y,int steps,int channels,int taps,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=steps*channels)return;
 int t=i/channels,c=i%channels;float sum=0.f;for(int lag=0;lag<taps && lag<=t;++lag)sum+=memory[x+((t-lag)*channels+c)]*memory[w+(c*taps+lag)];
 memory[pre+(i)]=sum;memory[y+(i)]=sum*hy_sig(sum,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
}
void hy_silu_backward(int pre,int dy,int dx,int count,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=count)return;float s=hy_sig(memory[pre+(i)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);memory[dx+(i)]=memory[dy+(i)]*s*(1.f+memory[pre+(i)]*(1.f-s));
}
void hy_conv_dx(int dy,int w,int dx,int steps,int channels,int taps,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=steps*channels)return;int t=i/channels,c=i%channels;float sum=0.f;
 for(int lag=0;lag<taps && lag<steps-t;++lag)sum+=memory[dy+((t+lag)*channels+c)]*memory[w+(c*taps+lag)];memory[dx+(i)]=sum;
}
void hy_conv_dw(int x,int dy,int dw,int steps,int channels,int taps,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=channels*taps)return;int c=i/taps,lag=i%taps;float sum=0.f;
 for(int t=lag;t<steps;++t)sum+=memory[dy+(t*channels+c)]*memory[x+((t-lag)*channels+c)];memory[dw+(i)]=sum;
}
void hy_prob(int q,int k,int p,int steps,int heads,int kv,int hd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=heads*steps)return;int h=i/steps,t=i%steps,kh=h/(heads/kv);float mx=-3.402823466e38f;
 for(int s=0;s<steps;++s){float score=0.f;if(s<=t)for(int d=0;d<hd;++d)score+=memory[q+((t*heads+h)*hd+d)]*memory[k+((s*kv+kh)*hd+d)];
 score*=rsqrtf((float)(hd),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);memory[p+(i*steps+s)]=score;if(s<=t)mx=max(mx,score);}
 float sum=0.f;for(int s=0;s<=t;++s){float e=exp(memory[p+(i*steps+s)]-mx);memory[p+(i*steps+s)]=e;sum+=e;}
 for(int s=0;s<steps;++s)memory[p+(i*steps+s)]=s<=t?memory[p+(i*steps+s)]/sum:0.f;
}
void hy_context(int p,int v,int y,int steps,int heads,int kv,int hd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=steps*heads*hd)return;int d=i%hd,h=(i/hd)%heads,t=i/(heads*hd),kh=h/(heads/kv);float sum=0.f;
 for(int s=0;s<=t;++s)sum+=memory[p+((h*steps+t)*steps+s)]*memory[v+((s*kv+kh)*hd+d)];memory[y+(i)]=sum;
}
void hy_dp(int dc,int v,int dp,int steps,int heads,int kv,int hd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=heads*steps*steps)return;int s=i%steps,t=(i/steps)%steps,h=i/(steps*steps),kh=h/(heads/kv);float sum=0.f;
 if(s<=t)for(int d=0;d<hd;++d)sum+=memory[dc+((t*heads+h)*hd+d)]*memory[v+((s*kv+kh)*hd+d)];memory[dp+(i)]=sum;
}
void hy_softmax_backward(int p,int dp,int ds,int steps,int heads,int hd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=heads*steps)return;int t=i%steps,base=i*steps;float dot=0.f;
 for(int j=0;j<=t;++j)dot+=memory[p+(base+j)]*memory[dp+(base+j)];
 for(int s=0;s<steps;++s)memory[ds+(base+s)]=s<=t?memory[p+(base+s)]*(memory[dp+(base+s)]-dot)*rsqrtf((float)(hd),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch):0.f;
}
void hy_attention_dq(int ds,int k,int dq,int steps,int heads,int kv,int hd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=steps*heads*hd)return;int d=i%hd,h=(i/hd)%heads,t=i/(heads*hd),kh=h/(heads/kv);float sum=0.f;
 for(int s=0;s<=t;++s)sum+=memory[ds+((h*steps+t)*steps+s)]*memory[k+((s*kv+kh)*hd+d)];memory[dq+(i)]=sum;
}
void hy_attention_dkv(int ds,int p,int q,int dc,int dk,int dv,int steps,int heads,int kv,int hd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=steps*kv*hd)return;int d=i%hd,kh=(i/hd)%kv,s=i/(kv*hd);float a=0.f,b=0.f;
 for(int h=kh*(heads/kv);h<(kh+1)*(heads/kv);++h)for(int t=s;t<steps;++t){a+=memory[ds+((h*steps+t)*steps+s)]*memory[q+((t*heads+h)*hd+d)];b+=memory[p+((h*steps+t)*steps+s)]*memory[dc+((t*heads+h)*hd+d)];}memory[dk+(i)]=a;memory[dv+(i)]=b;
}
void hy_delta(int q,int k,int v,int a,int b,int al,int dt,int history,int core,int steps,int heads,int kv,int hd,int vd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int lane=blockIdx_x*blockDim_x+threadIdx_x;if(lane>=heads*vd)return;int h=lane/vd,j=lane%vd,kh=h/(heads/kv),state=heads*hd*vd;
 for(int t=0;t<steps;++t){int at=t*heads+h,qi=(t*kv+kh)*hd;float rate=exp(-hy_decay_hazard(memory[al+(h)],memory[a+(at)]+memory[dt+(h)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)),beta=hy_sig(memory[b+(at)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch),mem=0.f;
 for(int d=0;d<hd;++d){int index=(h*hd+d)*vd+j;float old=t>0?memory[history+((t-1)*state+index)]:0.f;mem+=memory[k+(qi+d)]*rate*old;}
 float delta=beta*(memory[v+(t*heads*vd+lane)]-mem),sum=0.f;
 for(int d=0;d<hd;++d){int index=(h*hd+d)*vd+j;float old=t>0?memory[history+((t-1)*state+index)]:0.f;float updated=rate*old+memory[k+(qi+d)]*delta;memory[history+(t*state+index)]=updated;sum+=memory[q+(qi+d)]*updated;}
 memory[core+(t*heads*vd+lane)]=sum*rsqrtf((float)(hd),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);}
}
void hy_delta_backward(int q,int k,int v,int a,int b,int al,int dt,int history,int dc,int stategrad,int qp,int kp,int dv,int bp,int ap,int alp,int steps,int heads,int kv,int hd,int vd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int lane=blockIdx_x*blockDim_x+threadIdx_x;if(lane>=heads*vd)return;int h=lane/vd,j=lane%vd,kh=h/(heads/kv),state=heads*hd*vd;
 for(int d=0;d<hd;++d)memory[stategrad+((h*hd+d)*vd+j)]=0.f;
 for(int rev=0;rev<steps;++rev){int t=steps-1-rev,at=t*heads+h,qi=(t*kv+kh)*hd;float step=memory[a+(at)]+memory[dt+(h)],hazard=hy_decay_hazard(memory[al+(h)],step,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch),rate=exp(-hazard),beta=hy_sig(memory[b+(at)],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch),mem=0.f,dd=0.f,grad=memory[dc+(t*heads*vd+lane)]*rsqrtf((float)(hd),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);
 for(int d=0;d<hd;++d){int index=(h*hd+d)*vd+j;float old=t>0?memory[history+((t-1)*state+index)]:0.f;mem+=memory[k+(qi+d)]*rate*old;memory[stategrad+(index)]+=memory[q+(qi+d)]*grad;dd+=memory[k+(qi+d)]*memory[stategrad+(index)];memory[qp+(t*state+index)]=grad*memory[history+(t*state+index)];}
 float delta=beta*(memory[v+(t*heads*vd+lane)]-mem),dr=0.f;
 for(int d=0;d<hd;++d){int index=(h*hd+d)*vd+j;float old=t>0?memory[history+((t-1)*state+index)]:0.f,dm=-beta*dd,decayed=memory[stategrad+(index)]+memory[k+(qi+d)]*dm;
 memory[kp+(t*state+index)]=memory[stategrad+(index)]*delta+rate*old*dm;dr+=decayed*old;memory[stategrad+(index)]=rate*decayed;}
 memory[dv+(t*heads*vd+lane)]=beta*dd;memory[bp+(t*heads*vd+lane)]=dd*(memory[v+(t*heads*vd+lane)]-mem)*beta*(1.f-beta);
 float dlog=rate==0.f?0.f:dr*rate*hazard;
 memory[ap+(t*heads*vd+lane)]=-dlog*hy_decay_step_ratio(step,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);memory[alp+(t*heads*vd+lane)]=-dlog;}
}
void hy_delta_reduce_qk(int qp,int kp,int dq,int dk,int steps,int heads,int kv,int hd,int vd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=steps*kv*hd)return;int d=i%hd,kh=(i/hd)%kv,t=i/(kv*hd),state=heads*hd*vd;float a=0.f,b=0.f;
 for(int h=kh*(heads/kv);h<(kh+1)*(heads/kv);++h)for(int j=0;j<vd;++j){int index=t*state+(h*hd+d)*vd+j;a+=memory[qp+(index)];b+=memory[kp+(index)];}memory[dq+(i)]=a;memory[dk+(i)]=b;
}
void hy_delta_reduce_ab(int bp,int ap,int db,int da,int steps,int heads,int vd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int i=blockIdx_x*blockDim_x+threadIdx_x;if(i>=steps*heads)return;float a=0.f,b=0.f;for(int j=0;j<vd;++j){a+=memory[ap+(i*vd+j)];b+=memory[bp+(i*vd+j)];}memory[da+(i)]=a;memory[db+(i)]=b;
}
void hy_delta_reduce_params(int ap,int alp,int ddt,int dal,int steps,int heads,int vd,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int h=blockIdx_x*blockDim_x+threadIdx_x;if(h>=heads)return;float a=0.f,b=0.f;
 for(int t=0;t<steps;++t)for(int j=0;j<vd;++j){int i=(t*heads+h)*vd+j;a+=memory[ap+(i)];b+=memory[alp+(i)];}memory[ddt+(h)]=a;memory[dal+(h)]=b;
}
void fusion_norm_statistics(int x,int program,int stages,int count,int work,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int group=blockIdx_x*blockDim_x+threadIdx_x;if(group>=count)return;
    int s=program+2*stages;int mode=(int)(memory[s+(2)]),width=(int)(memory[s+(3)]),channels=(int)(memory[s+(4)]),spatial=(int)(memory[s+(5)]);
    float mean=0.0f,variance=0.0f;
    if(memory[s+(10)]!=0.0f){mean=memory[s+((int)(memory[s+(11)])+group)];variance=memory[s+((int)(memory[s+(12)])+group)];}
    else {
        if(mode!=1){for(int i=0;i<width;++i){int at=mode==4?((i/spatial)*channels+group)*spatial+i%spatial:group*width+i;mean+=memory[x+(at)];}mean/=(float)(width);}
        for(int i=0;i<width;++i){int at=mode==4?((i/spatial)*channels+group)*spatial+i%spatial:group*width+i;float delta=memory[x+(at)]-mean;variance+=delta*delta;}
        variance/=(float)(width);
    }
    int offset=(int)(memory[s+(15)])+2*group;float deviation=sqrt(variance+memory[s+(9)]);
    memory[s+(offset)]=mean;memory[s+(offset+1)]=(mode==1 || mode==3)?deviation:1.0f/deviation;
}
void fusion_attention_project(int x,int program,int stages,int count,int work,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;if(index>=count)return;
    int s=program+2*stages;int ed=(int)(memory[s+(2)]),ked=(int)(memory[s+(3)]),q=(int)(memory[s+(5)]),k=(int)(memory[s+(6)]),weight=(int)(memory[s+(1)]);bool cross=memory[s+(7)]!=0.0f;
    int part=index<q*ed?0:index<(q+k)*ed?1:2;
    int local_value=index-(part==0?0:part==1?q*ed:(q+k)*ed),row=local_value/ed,column=local_value%ed;
    int width=truth(cross) && part!=0?ked:ed;
    float value=!truth(cross) && memory[s+(9)]>=0.0f?memory[s+(weight+(int)(memory[s+(9)])+part*ed+column)]:0.0f;
    for(int f=0;f<width;++f) {
        float input_value=truth(cross) && part!=0?memory[s+((int)(memory[s+(12)])+row*width+f)]:memory[x+(row*width+f)];
        int wi=!truth(cross)?(part*ed+column)*ed+f:part!=0?ed*ed+f*2*ed+(part-1)*ed+column:f*ed+column;
        value+=input_value*memory[s+(weight+wi)];
    }
    memory[s+((int)(memory[s+(13+part)])+local_value)]=value;
}
void fusion_attention_probabilities(int x,int program,int stages,int count,int work,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;if(index>=count)return;
    int s=program+2*stages;int ed=(int)(memory[s+(2)]),heads=(int)(memory[s+(4)]),q=(int)(memory[s+(5)]),k=(int)(memory[s+(6)]),width=ed/heads;
    int head=index/q,row=index%q,base=(int)(memory[s+(16)])+index*k;float maximum=-as_float(0x7f800000u);
    for(int j=0;j<k;++j) {
        float score=-as_float(0x7f800000u);
        if(memory[s+(8)]==0.0f || j<=row){score=0.0f;for(int f=0;f<width;++f)score+=memory[s+((int)(memory[s+(13)])+row*ed+head*width+f)]*memory[s+((int)(memory[s+(14)])+j*ed+head*width+f)];score*=1.0f/sqrt((float)(width));}
        memory[s+(base+j)]=score;maximum=max(maximum,score);
    }
    float total=0.0f;for(int j=0;j<k;++j){float value=exp(memory[s+(base+j)]-maximum);memory[s+(base+j)]=value;total+=value;}
    float inverse=1.0f/(total+1e-9f);for(int j=0;j<k;++j)memory[s+(base+j)]*=inverse;
}
void fusion_attention_context(int x,int program,int stages,int count,int work,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
    int index=blockIdx_x*blockDim_x+threadIdx_x;if(index>=count)return;
    int s=program+2*stages;int ed=(int)(memory[s+(2)]),heads=(int)(memory[s+(4)]),q=(int)(memory[s+(5)]),k=(int)(memory[s+(6)]);
    int row=index/ed,column=index%ed,head=column/(ed/heads);float value=0.0f;
    for(int j=0;j<k;++j)value+=memory[s+((int)(memory[s+(16)])+(head*q+row)*k+j)]*memory[s+((int)(memory[s+(15)])+j*ed+column)];
    memory[s+((int)(memory[s+(17)])+index)]=value;
}
void tiled_gemm(int a,int b,int c,int m,int n,int k,int lda,int ldb,int ldc,bool ta,bool tb,float alpha,float beta,__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){
 int local_value=(int)(get_local_id(0)),group=(int)(get_group_id(0));
 if(m<16 || n<16){
  int index=group*256+local_value;if(index>=m*n)return;
  int row=index%m,col=index/m;float sum=0.f;
  for(int f=0;f<k;++f)sum+=memory[a+(ta?f+row*lda:row+f*lda)]*memory[b+(tb?col+f*ldb:f+col*ldb)];
  memory[c+row+col*ldc]=alpha*sum+(beta==0.f?0.f:beta*memory[c+row+col*ldc]);return;
 }
 int tiles=(m+15)/16,r=local_value%16,d=local_value/16,row=(group%tiles)*16+r,col=(group/tiles)*16+d;
 float sum=0;
 for(int base=0;base<k;base+=16){
  int fa=base+d,fb=base+r;
  normScratch[local_value]=row<m && fa<k?memory[a+(ta?fa+row*lda:row+fa*lda)]:0.f;
  normScratch[256+local_value]=col<n && fb<k?memory[b+(tb?col+fb*ldb:fb+col*ldb)]:0.f;
  barrier(CLK_LOCAL_MEM_FENCE);
  for(int f=0;f<16;++f)sum+=normScratch[r+f*16]*normScratch[256+f+d*16];
  barrier(CLK_LOCAL_MEM_FENCE);
 }
 if(row<m && col<n)memory[c+row+col*ldc]=alpha*sum+(beta==0.f?0.f:beta*memory[c+row+col*ldc]);
}
int group_id(__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return (int)(get_group_id(0));}
int invocation_id(__global float* memory,int threadIdx_x,int blockIdx_x,int blockDim_x,int gridDim_x,__local float* normScratch){return (int)(get_global_id(0));}
__kernel void reference(__global float* memory,__global const int* arguments){__local float normScratch[512];int threadIdx_x=0,blockIdx_x=0,blockDim_x=1,gridDim_x=1;
 blockDim_x=arguments[1];gridDim_x=arguments[2];
 int selected=specializedOperation>=0?specializedOperation:arguments[0];if(selected==0){blockDim_x=256;blockIdx_x=group_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);threadIdx_x=(int)(get_local_id(0));norm_forward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],as_float(arguments[11]),arguments[12]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}if(selected==1){blockDim_x=256;blockIdx_x=group_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);threadIdx_x=(int)(get_local_id(0));norm_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}if(selected==2){blockDim_x=256;blockIdx_x=group_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);threadIdx_x=(int)(get_local_id(0));channel_gradient(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}if(selected==7){blockDim_x=256;blockIdx_x=group_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);threadIdx_x=(int)(get_local_id(0));softmax_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}if(selected==10){blockDim_x=256;blockIdx_x=group_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);threadIdx_x=(int)(get_local_id(0));row_norm_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],as_float(arguments[9]),arguments[10]!=0,arguments[11]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}if(selected==15){blockDim_x=256;blockIdx_x=group_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);threadIdx_x=(int)(get_local_id(0));GPool g=(GPool){arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16],arguments[17],arguments[18]!=0,arguments[19]!=0};pool_kernel(arguments[3],arguments[4],arguments[5],arguments[6],g,arguments[20],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}if(selected==21){blockDim_x=256;blockIdx_x=group_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);threadIdx_x=(int)(get_local_id(0));GBatchNorm g=(GBatchNorm){arguments[9],arguments[10],arguments[11],arguments[12]!=0,arguments[13]!=0,arguments[14]!=0};batch_norm_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],g,as_float(arguments[15]),arguments[16]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}if(selected==24){blockDim_x=256;blockIdx_x=group_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);threadIdx_x=(int)(get_local_id(0));GAttention g=(GAttention){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11]!=0,arguments[12]!=0,arguments[13],arguments[14],arguments[15],arguments[16]};attention_probabilities(arguments[3],arguments[4],arguments[5],g,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}if(selected==27){blockDim_x=256;blockIdx_x=group_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);threadIdx_x=(int)(get_local_id(0));GAttention g=(GAttention){arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12]!=0,arguments[13]!=0,arguments[14],arguments[15],arguments[16],arguments[17]};attention_score_grad(arguments[3],arguments[4],arguments[5],arguments[6],g,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}if(selected==39){tiled_gemm(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12]!=0,arguments[13]!=0,as_float(arguments[14]),as_float(arguments[15]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);return;}
 int id=selected;bool parallel=(id>=0 && id<89 && id!=31 && id!=32);int count=blockDim_x*gridDim_x;if(id==38)count=arguments[5];if(id==39 || id==40)count=arguments[6]*arguments[7];int first=parallel?invocation_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch):0;if(!parallel && invocation_id(memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch)!=0)return;for(int gid=first;gid<count;gid+=parallel?count:1){blockIdx_x=gid/blockDim_x;threadIdx_x=gid%blockDim_x;if(id>=38 && id<=40){blockIdx_x=gid;threadIdx_x=0;blockDim_x=1;}switch(selected){
case 0: {norm_forward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],as_float(arguments[11]),arguments[12]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 1: {norm_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 2: {channel_gradient(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 3: {resize_forward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 4: {nearest_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 5: {bilinear_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 6: {causal_mask(arguments[3],arguments[4],arguments[5],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 7: {softmax_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 8: {im2col(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 9: {col2im(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 10: {row_norm_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],as_float(arguments[9]),arguments[10]!=0,arguments[11]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 11: {row_norm_grad(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 12: {GProjection g=(GProjection){arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16],arguments[17],arguments[18],arguments[19],arguments[20],arguments[21],arguments[22]!=0};projection_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],g,arguments[23],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 13: {geglu_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 14: {GResize g=(GResize){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12]};bicubic_kernel(arguments[3],arguments[4],arguments[5],g,arguments[13],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 15: {GPool g=(GPool){arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16],arguments[17],arguments[18]!=0,arguments[19]!=0};pool_kernel(arguments[3],arguments[4],arguments[5],arguments[6],g,arguments[20],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 16: {permute_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 17: {spatial_move(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 18: {GExtendedConv g=(GExtendedConv){arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16],arguments[17],arguments[18],arguments[19],arguments[20],arguments[21]!=0};extended_conv_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],g,arguments[22],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 19: {dropout_kernel(arguments[3],arguments[4],arguments[5],arguments[6],as_float(arguments[7]),arguments[8]!=0,arguments[9]!=0,arguments[10]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 20: {reparameterize_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 21: {GBatchNorm g=(GBatchNorm){arguments[9],arguments[10],arguments[11],arguments[12]!=0,arguments[13]!=0,arguments[14]!=0};batch_norm_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],g,as_float(arguments[15]),arguments[16]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 22: {attention_add_bias(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 23: {GAttention g=(GAttention){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11]!=0,arguments[12]!=0,arguments[13],arguments[14],arguments[15],arguments[16]};attention_project(arguments[3],arguments[4],arguments[5],g,arguments[17],arguments[18]!=0,arguments[19],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 24: {GAttention g=(GAttention){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11]!=0,arguments[12]!=0,arguments[13],arguments[14],arguments[15],arguments[16]};attention_probabilities(arguments[3],arguments[4],arguments[5],g,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 25: {GAttention g=(GAttention){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11]!=0,arguments[12]!=0,arguments[13],arguments[14],arguments[15],arguments[16]};attention_context(arguments[3],arguments[4],arguments[5],g,arguments[17],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 26: {GAttention g=(GAttention){arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12]!=0,arguments[13]!=0,arguments[14],arguments[15],arguments[16],arguments[17]};attention_output(arguments[3],arguments[4],arguments[5],arguments[6],g,arguments[18],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 27: {GAttention g=(GAttention){arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12]!=0,arguments[13]!=0,arguments[14],arguments[15],arguments[16],arguments[17]};attention_score_grad(arguments[3],arguments[4],arguments[5],arguments[6],g,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 28: {GAttention g=(GAttention){arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14]!=0,arguments[15]!=0,arguments[16],arguments[17],arguments[18],arguments[19]};attention_projected_grad(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],g,arguments[20],arguments[21],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 29: {GAttention g=(GAttention){arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16]!=0,arguments[17]!=0,arguments[18],arguments[19],arguments[20],arguments[21]};attention_weight_grad(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],g,arguments[22],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 30: {GAttention g=(GAttention){arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13]!=0,arguments[14]!=0,arguments[15],arguments[16],arguments[17],arguments[18]};attention_input_grad(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],g,arguments[19]!=0,arguments[20],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 31: {GRecurrent g=(GRecurrent){arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16]};recurrent_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],g,arguments[17]!=0,arguments[18],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 32: {nms_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],as_float(arguments[10]),as_float(arguments[11]),arguments[12],arguments[13]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 33: {nms_stop_gradient_kernel(arguments[3],arguments[4],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 34: {cuda_unary_kernel(arguments[3],arguments[4],arguments[5],arguments[6],as_float(arguments[7]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 35: {cuda_binary_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 36: {cuda_unary_backward_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],as_float(arguments[8]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 37: {cuda_binary_backward_kernel(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 38: {portable_copy(arguments[3],arguments[4],arguments[5],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 39: {portable_gemm(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12]!=0,arguments[13]!=0,as_float(arguments[14]),as_float(arguments[15]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 40: {portable_ger(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],as_float(arguments[11]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 41: {portable_sequence_constant_forward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 42: {portable_sequence_constant_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 43: {pointwise_fusion_forward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 44: {pointwise_fusion_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 45: {GConvND g=(GConvND){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16],arguments[17],arguments[18],arguments[19],arguments[20],arguments[21],arguments[22],arguments[23],arguments[24],arguments[25],arguments[26],arguments[27],arguments[28],arguments[29],arguments[30],arguments[31],arguments[32],arguments[33],arguments[34],arguments[35],arguments[36],arguments[37],arguments[38],arguments[39]!=0};convolution_nd_forward(arguments[3],arguments[4],arguments[5],g,arguments[40],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 46: {GConvND g=(GConvND){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16],arguments[17],arguments[18],arguments[19],arguments[20],arguments[21],arguments[22],arguments[23],arguments[24],arguments[25],arguments[26],arguments[27],arguments[28],arguments[29],arguments[30],arguments[31],arguments[32],arguments[33],arguments[34],arguments[35],arguments[36],arguments[37],arguments[38],arguments[39]!=0};convolution_nd_input_grad(arguments[3],arguments[4],arguments[5],g,arguments[40],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 47: {GConvND g=(GConvND){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16],arguments[17],arguments[18],arguments[19],arguments[20],arguments[21],arguments[22],arguments[23],arguments[24],arguments[25],arguments[26],arguments[27],arguments[28],arguments[29],arguments[30],arguments[31],arguments[32],arguments[33],arguments[34],arguments[35],arguments[36],arguments[37],arguments[38],arguments[39]!=0};convolution_nd_weight_grad(arguments[3],arguments[4],arguments[5],g,arguments[40],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 48: {GCausalSequence g=(GCausalSequence){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13]!=0};causal_depthwise_forward(arguments[3],arguments[4],arguments[5],g,arguments[14],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 49: {GCausalSequence g=(GCausalSequence){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13]!=0};causal_depthwise_input_grad(arguments[3],arguments[4],arguments[5],g,arguments[14],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 50: {GCausalSequence g=(GCausalSequence){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13]!=0};causal_depthwise_weight_grad(arguments[3],arguments[4],arguments[5],g,arguments[14],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 51: {swiglu_forward(arguments[3],arguments[4],arguments[5],arguments[6],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 52: {swiglu_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 53: {primer_unary_forward(arguments[3],arguments[4],arguments[5],arguments[6],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 54: {primer_unary_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 55: {primer_binary_forward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 56: {primer_binary_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 57: {GPrimerReduction g=(GPrimerReduction){arguments[5],arguments[6],arguments[7],arguments[8],arguments[9]};primer_reduce_forward(arguments[3],arguments[4],g,arguments[10],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 58: {GPrimerReduction g=(GPrimerReduction){arguments[6],arguments[7],arguments[8],arguments[9],arguments[10]};primer_reduce_backward(arguments[3],arguments[4],arguments[5],g,arguments[11],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 59: {primer_triangle(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 60: {hy_project(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 61: {hy_project_dx(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 62: {hy_project_dw(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 63: {hy_slice(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 64: {hy_norm(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],as_float(arguments[8]),arguments[9]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 65: {hy_norm_dx(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],as_float(arguments[9]),arguments[10]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 66: {hy_norm_dw(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],as_float(arguments[8]),memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 67: {hy_rope(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],as_float(arguments[9]),arguments[10]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 68: {hy_gate(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 69: {hy_gate_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9]!=0,memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 70: {hy_conv(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 71: {hy_silu_backward(arguments[3],arguments[4],arguments[5],arguments[6],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 72: {hy_conv_dx(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 73: {hy_conv_dw(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 74: {hy_prob(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 75: {hy_context(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 76: {hy_dp(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 77: {hy_softmax_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 78: {hy_attention_dq(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 79: {hy_attention_dkv(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 80: {hy_delta(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 81: {hy_delta_backward(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],arguments[16],arguments[17],arguments[18],arguments[19],arguments[20],arguments[21],arguments[22],arguments[23],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 82: {hy_delta_reduce_qk(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],arguments[10],arguments[11],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 83: {hy_delta_reduce_ab(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 84: {hy_delta_reduce_params(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],arguments[8],arguments[9],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 85: {fusion_norm_statistics(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 86: {fusion_attention_project(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 87: {fusion_attention_probabilities(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
case 88: {fusion_attention_context(arguments[3],arguments[4],arguments[5],arguments[6],arguments[7],memory,threadIdx_x,blockIdx_x,blockDim_x,gridDim_x,normScratch);break;}
default:break;}}}
