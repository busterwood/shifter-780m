// Feed BF16 weights in row-major order. Same signs and optimizer as the Qwen4 packer.
#include "vk_fit.hpp"
#include <cmath>
#include <cstdio>
#include <random>
int main(int argc,char **argv) {
    if (argc!=5) return 2;
    const unsigned k=std::stoul(argv[2]), n=std::stoul(argv[3]), block=std::stoul(argv[4]);
    std::vector<uint16_t> bf16(size_t(k)*n);
    if (fread(bf16.data(),sizeof(uint16_t),bf16.size(),stdin)!=bf16.size()) return 3;
    std::mt19937_64 rng(0x9E3779B97F4A7C15ull+k);
    std::vector<float> signs(k);
    for(auto &sign:signs) sign=(rng()&1) ? 1.f : -1.f;
    vk::Gpu gpu;
    fit::VkFitter fitter(gpu,argv[1]);
    auto result=fitter.fit(bf16.data(),1,n,k,signs,4,block);
    std::printf("%.9g\n",std::sqrt(result.loss[0]/result.norm[0]));
}
