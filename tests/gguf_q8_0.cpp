// Feed a GGUF Q8_0 row slice and row-major FP32 activations via stdin.
#include "vk.hpp"
#include <cstdio>


struct Args {
    uint64_t weights, input, output;
    uint32_t columns, rows;
};

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    uint32_t k = std::stoul(argv[2]), n = std::stoul(argv[3]), t = std::stoul(argv[4]);
    if (!k || k % 32 || !n || !t) return 2;
    vk::Gpu gpu;
    const size_t weight_bytes = size_t(k / 32) * 34 * n;
    const size_t input_bytes = size_t(k) * t * 4;
    const size_t output_bytes = size_t(n) * t * 4;
    auto w = gpu.alloc_host(weight_bytes, "weights");
    auto x = gpu.alloc_host(input_bytes, "input");
    auto y = gpu.alloc_host(output_bytes, "output");
    if (fread(w.map, 1, weight_bytes, stdin) != weight_bytes ||
        fread(x.map, 1, input_bytes, stdin) != input_bytes) return 3;
    auto pipe = gpu.pipeline(argv[1], sizeof(Args));
    Args args{w.address, x.address, y.address, k, n};
    gpu.begin();
    gpu.dispatch(pipe, args, (n + 3) / 4, t);
    gpu.host_barrier();
    gpu.submit_wait();
    const bool written = fwrite(y.map, 1, output_bytes, stdout) == output_bytes;
    gpu.free(y);
    gpu.free(x);
    gpu.free(w);
    return written ? 0 : 4;
}
