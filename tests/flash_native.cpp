// Measure Shifter SHI4-G8 fitted weights with the production protected-A8 shader.
#include "vk_fit.hpp"
#include <random>
#include <cstring>
#include <chrono>
#include <cmath>
#include <cstdio>
struct Quant {
    uint64_t x, signs, ci, sel, map, tok, out;
    uint32_t k, stride, base, step, pitch;
    float beta, lb;
};
struct Gemv {
    uint64_t q, r, a8, co, out, sel;
    uint32_t k, n, pitch, stride;
};
using Clock=std::chrono::steady_clock;
int main(int argc,char **argv) {
    if (argc!=5) return 2;
    uint32_t k=std::stoul(argv[2]), n=std::stoul(argv[3]), m=std::stoul(argv[4]);
    if ((k!=640 && k!=2560) || !n || n%8 || n>2560 || !m || m>16) return 2;
    uint32_t h=k==640 ? 128:512;
    std::vector<uint16_t> bf(size_t(m)*n*k);
    std::vector<float> x(m*k);
    if(fread(bf.data(),2,bf.size(),stdin)!=bf.size() || fread(x.data(),4,x.size(),stdin)!=x.size()) return 3;
    std::mt19937_64 rng(0x9E3779B97F4A7C15ull+k);
    std::vector<float> sign(k);
    for(auto &s:sign) s=rng()&1 ? 1.f:-1.f;
    vk::Gpu gpu;
    fit::VkFitter fitter(gpu,argv[1]);
    auto start=Clock::now();
    auto res=fitter.fit(bf.data(),m,n,k,sign,4,h);
    double seconds=std::chrono::duration<double>(Clock::now()-start).count();
    auto buffer=[&](size_t bytes){return gpu.alloc_host(bytes,"shi4");};
    auto bf16=[&](const std::vector<float>&v){
        auto b=buffer(2*v.size());
        for(size_t i=0;i<v.size();i++){
            uint32_t bits;
            memcpy(&bits,&v[i],4);
            static_cast<uint16_t*>(b.map)[i]=bits>>16;
        }
        return b;
    };
    auto signs=bf16(sign), ci=bf16(res.ci), co=bf16(res.co);
    auto q=buffer(res.q.size()*4), r=buffer(res.r.size()/2);
    memcpy(q.map,res.q.data(),res.q.size()*4);
    for(size_t i=0;i<res.r.size();i+=2)
        static_cast<uint8_t*>(r.map)[i/2]=(res.r[i]&15)|((res.r[i+1]&15)<<4);
    uint32_t pitch=512+k;
    auto input=buffer(x.size()*4),a8=buffer(m*pitch),out=buffer(m*n*4);
    memcpy(input.map,x.data(),x.size()*4);
    std::filesystem::path dir=argv[1];
    auto quant=gpu.pipeline(dir/"quant.spv",sizeof(Quant),{160u,0u,0u,h,1u});
    auto proj=gpu.pipeline(dir/"gemv_shi4.spv",sizeof(Gemv),{k==640?16u:32u});
    Quant qa{input.address,signs.address,ci.address,0,0,0,a8.address,k,k,0,1,pitch,0,0};
    Gemv ga{q.address,r.address,a8.address,co.address,out.address,0,k,n,pitch,n};
    double elapsed=0;
    for(int rep=0;rep<21;rep++){
        start=Clock::now();
        gpu.begin(); gpu.dispatch(quant,qa,m);gpu.barrier();
        gpu.dispatch(proj,ga,k==640?n/8:n/4,m);
        gpu.host_barrier();gpu.submit_wait();
        if(rep) elapsed+=std::chrono::duration<double>(Clock::now()-start).count();
    }
    fprintf(stderr,"%.6f %.6f %.6f\n",seconds,elapsed*50,sqrt(res.loss[0]/res.norm[0]));
    fwrite(out.map,4,m*n,stdout);
    for(auto b:{&q,&r,&signs,&ci,&co,&input,&a8,&out})gpu.free(*b);
}
