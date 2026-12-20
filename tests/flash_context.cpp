// Feed a single continuous sequence, reserving 3 x 32 ordinary decode
// steps at the end of each context window. No draft, no prefix reuse.
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    constexpr int limit=262144, chunk=4096, steps=32, reps=3;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=999;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto model=llama_model_load_from_file(argv[1],mp);
    if (!model) return 3;
    auto cp=llama_context_default_params();
    cp.n_ctx=limit; cp.n_batch=chunk; cp.n_ubatch=1024;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads=8; cp.n_threads_batch=16;
    auto ctx=llama_init_from_model(model,cp);
    if (!ctx || llama_n_ctx(ctx)<limit) return 4;
    auto vocab=llama_model_get_vocab(model);
    int nv=llama_vocab_n_tokens(vocab);
    std::ifstream in(argv[2]);
    std::string text((std::istreambuf_iterator<char>(in)),{});
    std::vector<llama_token> ids;
    int n=llama_tokenize(vocab,text.data(),text.size(),nullptr,0,false,false);
    if(n>=0 || -n<limit) return 5;
    ids.resize(-n);
    if(llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),false,false)<limit) return 6;
    std::ofstream("ids.bin",std::ios::binary).write(reinterpret_cast<char*>(ids.data()),limit*sizeof(ids[0]));
    std::ofstream logits("reference.bin",std::ios::binary);
    auto capture=[&](){
        float *y=llama_get_logits_ith(ctx,-1);
        logits.write(reinterpret_cast<char*>(y),nv*sizeof(float)).flush();
        if (!logits) throw std::runtime_error("writing reference logits failed");
        return std::max_element(y,y+nv)-y;
    };
    int pos=0, pp=0;
    double elapsed=0;
    auto run=[&](int size) {
        auto b=llama_batch_get_one(ids.data()+pos,size);
        auto start=Clock::now();
        if(llama_decode(ctx,b)) throw std::runtime_error("llama_decode");
        llama_synchronize(ctx);
        pos+=size;
        return std::chrono::duration<double>(Clock::now()-start).count();
    };
    for(int end=32768;end<=limit;end*=2) {
        int base=pos, target=end-steps*reps;
        double segment=0;
        while(pos<target) {
            int cnt=std::min(chunk,target-pos);
            double s=run(cnt);
            elapsed+=s; pp+=cnt; segment+=s;
            std::cout<<"chunk "<<pos<<" "<<cnt/s<<std::endl;
        }
        std::cout<<"pp "<<pos<<" "<<pp/elapsed<<" "<<(pos-base)/segment<<" top "<<capture()<<std::endl;
        for(int i=0;i<reps;++i) {
            double dt=0;
            for(int j=0;j<steps;++j) dt+=run(1);
            std::cout<<"tg "<<pos<<" "<<steps/dt<<" top "<<capture()<<std::endl;
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
