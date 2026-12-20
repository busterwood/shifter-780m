// Experimental on-demand SHI4 cache. Test harness only, exclusive to one sequence.
#include "vk_fit.hpp"
#include <ggml.h>
#include <random>
#include <cstring>
#include <cstdio>
#include <memory>
#include <algorithm>
#include <array>
struct Quant {
    uint64_t x, signs, ci, sel, map, tok, out;
    uint32_t k, stride, base, step, pitch;
    float beta, lb;
};
struct Gemv {
    uint64_t q, r, a8, co, out, sel;
    uint32_t k, n, pitch, stride;
};
constexpr uint32_t slots=192, maxjobs=160, h=2560, f=640;
uint16_t bf(float v) {
    uint32_t u;
    memcpy(&u,&v,4);
    return (u+0x7fff+((u>>16)&1))>>16;
}
struct Matrix {
    vk::Gpu &gpu;
    const uint32_t k,n;
    vk::Buffer q,r,co,ci;
    Matrix(vk::Gpu &g,uint32_t k,uint32_t n):gpu(g),k(k),n(n),
        q(g.alloc_host(size_t(k)*n*slots/2,"codes")),
        r(g.alloc_host(size_t(k)*n*slots/16,"correction")),
        co(g.alloc_host(n*slots*2,"scale out")),ci(g.alloc_host(k*slots*2,"scale in")) {}
    ~Matrix(){for(auto b:{&q,&r,&co,&ci})gpu.free(*b);}
    void install(unsigned slot,const fit::Result &v,unsigned m) {
        size_t elements=size_t(n)*k;
        memcpy((char*)q.map+slot*elements/2,v.q.data()+m*elements/8,elements/2);
        auto dst=(uint8_t*)r.map+slot*elements/16;
        auto src=v.r.data()+m*elements/8;
        for(size_t i=0;i<elements/16;i++) dst[i]=(src[i*2]&15)|((src[i*2+1]&15)<<4);
        for(unsigned i=0;i<n;i++) ((uint16_t*)co.map)[slot*n+i]=bf(v.co[m*n+i]);
        for(unsigned i=0;i<k;i++) ((uint16_t*)ci.map)[slot*k+i]=bf(v.ci[m*k+i]);
    }
};
struct Layer {
    Matrix gu,down;
    std::array<int,slots> expert;
    std::array<uint64_t,slots> age{};
    explicit Layer(vk::Gpu &g):gu(g,h,2*f),down(g,f,h){expert.fill(-1);}
};
struct Runtime {
    vk::Gpu gpu;
    fit::VkFitter fitter;
    std::array<std::unique_ptr<Layer>,48> layers;
    uint64_t tick=0,misses=0;
    vk::Buffer sel=gpu.alloc_host(4*maxjobs,"selection"),tok=gpu.alloc_host(4*maxjobs,"tokens"),
        input=gpu.alloc_host(4*16*h,"x"),a8=gpu.alloc_host(maxjobs*(512+h),"a8"),
        tmp=gpu.alloc_host(8*f*maxjobs,"gate/up"),out=gpu.alloc_host(4*h*maxjobs,"y");
    std::vector<float> signs[2];
    vk::Buffer sg[2];
    vk::Pipeline quant[2],gemv[2];
    Runtime(std::filesystem::path dir):fitter(gpu,dir){
        for(unsigned i=0;i<2;i++){
            unsigned k=i?f:h;
            std::mt19937_64 rng(0x9E3779B97F4A7C15ull+k);
            sg[i]=gpu.alloc_host(2*k,"signs");
            for(unsigned j=0;j<k;j++){
                signs[i].push_back((rng()&1)?1.f:-1.f);
                ((uint16_t*)sg[i].map)[j]=bf(signs[i].back());
            }
            quant[i]=gpu.pipeline(dir/"quant.spv",sizeof(Quant),{160u,i,0u,i?128u:512u,1u});
            gemv[i]=gpu.pipeline(dir/"gemv_shi4.spv",sizeof(Gemv),{i?16u:32u});
        }
    }
    ~Runtime(){for(auto b:{&sel,&tok,&input,&a8,&tmp,&out,&sg[0],&sg[1]})gpu.free(*b);}
    void fill(Layer &l,const int *types,const char *const *src,const std::vector<unsigned>& missing){
        for(unsigned i=0;i<2;i++){
            Matrix &a=i?l.down:l.gu;
            for(size_t j=0;j<missing.size();j+=8){
                unsigned m=std::min<size_t>(8,missing.size()-j);
                std::vector<uint16_t> data(size_t(m)*a.n*a.k);
                std::vector<float> row(h*f);
                for(unsigned z=0;z<m;z++){
                    int e=l.expert.at(missing[j+z]);
                    for(unsigned t=i?2:0;t<(i?3:2);t++){
                        auto type=ggml_type(types[t]);
                        auto bytes=ggml_row_size(type,a.k)*(i?h:f);
                        ggml_get_type_traits(type)->to_float(src[t]+bytes*e,row.data(),h*f);
                        std::transform(row.begin(),row.end(),data.begin()+size_t(z)*a.k*a.n+(i?0:t*h*f),bf);
                    }
                }
                auto v=fitter.fit(data.data(),m,a.n,a.k,signs[i],0,i?128:512);
                for(unsigned z=0;z<m;z++)a.install(missing[j+z],v,z);
            }
        }
        misses+=missing.size();
    }
    void run(unsigned layer,const int *types,const char *const *src,const int *ids,
             const float *x,float *y,unsigned tokens){
        auto &ptr=layers.at(layer);
        if(!ptr)ptr=std::make_unique<Layer>(gpu);
        auto &l=*ptr;
        std::vector<unsigned> missing;
        unsigned jobs=tokens*10;
        if(!tokens || tokens>16)throw std::runtime_error("bad token count");
        for(unsigned i=0;i<jobs;i++){
            if(ids[i]<0 || ids[i]>=512)throw std::runtime_error("bad expert");
            unsigned s=std::find(l.expert.begin(),l.expert.end(),ids[i])-l.expert.begin();
            if(s==slots){
                s=std::min_element(l.age.begin(),l.age.end())-l.age.begin();
                l.expert[s]=ids[i]; missing.push_back(s);
            }
            l.age[s]=++tick;
            ((uint32_t*)sel.map)[i]=s; ((uint32_t*)tok.map)[i]=i/10;
        }
        fill(l,types,src,missing);
        memcpy(input.map,x,tokens*h*4);
        gpu.begin();
        for(unsigned i=0;i<2;i++){
            auto &a=i?l.down:l.gu;
            Quant qa{i?tmp.address:input.address,sg[i].address,a.ci.address,sel.address,0,
                     i?0:tok.address,a8.address,a.k,i?2*f:h,0,1,512+a.k,0,0};
            Gemv ga{a.q.address,a.r.address,a8.address,a.co.address,i?out.address:tmp.address,
                    sel.address,a.k,a.n,512+a.k,a.n};
            gpu.dispatch(quant[i],qa,jobs);gpu.barrier();
            gpu.dispatch(gemv[i],ga,a.n/(i?8:4),jobs);
            if(!i)gpu.barrier();
        }
        gpu.host_barrier();gpu.submit_wait();
        memcpy(y,out.map,jobs*h*4);
    }
};
static std::unique_ptr<Runtime> rt;
extern "C" int shi_run(int layer,const int *types,const char *const *src,const int *ids,
                       const float *x,float *y,unsigned tokens){
    try{
        if(!rt)rt=std::make_unique<Runtime>("build/shi");
        rt->run(layer,types,src,ids,x,y,tokens);
        return int(rt->misses);
    }catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return -1;}
}
