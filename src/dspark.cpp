// DSpark 3-layer dense block drafter + recurrent Markov head on Vulkan.
#include "dspark.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace eng {

namespace {
using json = nlohmann::json;

struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct GemvI8Push { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rows, a8Stride, outStride; };
struct GemvI8BPush { uint64_t w, a8, scaleOut, out_; uint32_t K, rows, a8Stride, outStride; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct OutlierUnionPush { uint64_t a8, ucols; uint32_t T, K; };
struct OutlierGatherPush { uint64_t w, ucols, wu; uint32_t K, row0, rows; };
struct NormPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct CombineNormPush { uint64_t x, add, w, y; uint32_t n, offset; float eps; };
struct Bf16BPush { uint64_t w, x, y, yBias; uint32_t K, wStride, xStride, rows, yStride; };
struct MixNormPush { uint64_t t0, t1, t2, t3, weight, out_; uint32_t H, srcOffFloats; float a0, a1, a2, a3, eps; };
struct PrepKvPush { uint64_t x, qNorm, kNorm, qOut, kOut, vOut; uint32_t nh, nkv, pos0, strideOut, xStride, T; float eps, theta; };
struct AttnPush { uint64_t q, kCache, vCache, kBlk, vBlk, part, out_; uint32_t nh, nkv, kvStart, ctxLen, capacity, T, chunks; };
struct AttnMergePush { uint64_t part, out_; uint32_t nh, T, chunks; };
struct MarkovStepPush { uint64_t w1, rnnProj, rnnBias, fixedBuf, stateBuf, prevTokBuf, a8Out; uint32_t step, anchorTok, rank, rnnStride; };
struct FoldArgmaxPush { uint64_t w, a8, scaleOut, base, foldBias, logitsOut, wgVal, wgSum, wgIdx; uint32_t K, vocabRows, needPeak; float softcap; };
struct ArgmaxPush { uint64_t wgVal, wgSum, wgIdx, shortlist, draftOut, peaksOut, prevTokBuf, indBuf; uint32_t numWg, step, needPeak, adaptiveStop; };

constexpr uint32_t Rec2k = 4608;
constexpr uint32_t Rec9k = 9728;
constexpr uint32_t AttnChunk = 128;
constexpr uint32_t CtxChunk = 512;

struct Cursor {
  const uint8_t *p, *end;
  template <class T> T get() {
    if (p + sizeof(T) > end) throw sq::Error("truncated DSpark GGUF");
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
  std::string str() {
    auto n = get<uint64_t>();
    if (p + n > end) throw sq::Error("truncated DSpark GGUF string");
    std::string s(reinterpret_cast<const char *>(p), n);
    p += n;
    return s;
  }
  void skip_value(uint32_t kind) {
    static const int sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (kind == 8) str();
    else if (kind == 9) {
      auto sub = get<uint32_t>();
      auto n = get<uint64_t>();
      for (uint64_t i = 0; i < n; ++i) skip_value(sub);
    } else if (kind < 13) p += sizes[kind];
    else throw sq::Error("unknown GGUF value type");
  }
};

uint64_t dtype_elem_bytes(const std::string &dt) {
  if (dt == "f32" || dt == "u32") return 4;
  if (dt == "bf16") return 2;
  if (dt == "i8") return 1;
  throw sq::Error("unsupported DSpark dtype: " + dt);
}
} // namespace

DsparkEngine::DsparkEngine(const std::filesystem::path &ggufPath, const std::filesystem::path &spvDir,
                           vk::Gpu &gpu, const sq::Checkpoint &targetCk, uint64_t targetLmCoreAddr,
                           uint64_t targetLmScaleAddr, uint64_t targetTokNormAddr, uint32_t capacity,
                           uint32_t mtpVocab, uint32_t maxPrefillChunk, bool verbose)
    : gpu_(gpu), capacity_(capacity), targetTokNormAddr_(targetTokNormAddr) {
  int fd = ::open(ggufPath.c_str(), O_RDONLY);
  if (fd < 0) throw sq::Error("cannot open DSpark draft: " + ggufPath.string());
  struct stat st {};
  fstat(fd, &st);
  std::size_t fsz = std::size_t(st.st_size);
  void *mapped = mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0);
  if (mapped == MAP_FAILED) {
    ::close(fd);
    throw sq::Error("mmap failed for " + ggufPath.string());
  }
  const uint8_t *base = static_cast<const uint8_t *>(mapped);
  struct Unmap {
    void *m;
    std::size_t sz;
    int fd;
    ~Unmap() {
      if (m && m != MAP_FAILED) munmap(m, sz);
      if (fd >= 0) ::close(fd);
    }
  } guard{mapped, fsz, fd};

  Cursor cur{base, base + fsz};
  if (std::memcmp(cur.p, "GGUF", 4) != 0) throw sq::Error("not a GGUF file: " + ggufPath.string());
  cur.p += 4;
  if (cur.get<uint32_t>() != 3) throw sq::Error("DSpark GGUF version must be 3");
  uint64_t nt = cur.get<uint64_t>(), nf = cur.get<uint64_t>();
  std::string schema, profile, mapJson;
  for (uint64_t i = 0; i < nf; ++i) {
    std::string k = cur.str();
    uint32_t kind = cur.get<uint32_t>();
    if (kind == 8 && (k == "shifter.schema" || k == "shifter.profile" || k == "shifter.dspark_map")) {
      std::string v = cur.str();
      if (k == "shifter.schema") schema = std::move(v);
      else if (k == "shifter.profile") profile = std::move(v);
      else mapJson = std::move(v);
    } else {
      cur.skip_value(kind);
    }
  }
  if (schema != "shifter-ggml-0.1" || profile != "inkling2-dspark-0.1" || mapJson.empty())
    throw sq::Error("unsupported DSpark GGUF metadata in " + ggufPath.string());

  std::map<std::string, uint64_t> table;
  for (uint64_t i = 0; i < nt; ++i) {
    std::string name = cur.str();
    uint32_t rank = cur.get<uint32_t>();
    for (uint32_t r = 0; r < rank; ++r) cur.get<uint64_t>();
    cur.get<uint32_t>();
    table[name] = cur.get<uint64_t>();
  }
  uint64_t dataStart = (uint64_t(cur.p - base) + 31ull) & ~31ull;

  json dm = json::parse(mapJson);
  const json &jc = dm["config"];
  cfg_.hidden = jc["hidden_size"];
  cfg_.intermediate = jc["intermediate_size"];
  cfg_.layers = jc["num_hidden_layers"];
  cfg_.heads = jc["num_attention_heads"];
  cfg_.kvHeads = jc["num_key_value_heads"];
  cfg_.headDim = jc["head_dim"];
  cfg_.blockSize = jc["block_size"];
  cfg_.markovRank = jc["markov_rank"];
  cfg_.swaWindow = jc["sliding_window_size"];
  cfg_.vocab = jc["vocab_size"];
  cfg_.unpaddedVocab = jc["unpadded_vocab_size"];
  cfg_.eps = jc["rms_norm_eps"].get<float>();
  cfg_.ropeTheta = jc["rope_theta"].get<float>();
  cfg_.logitSoftcap = jc["final_logit_softcapping"].get<float>();
  cfg_.isLocal.assign(cfg_.layers, false);
  for (auto &id : jc["local_layer_ids"]) {
    uint32_t lid = id.get<uint32_t>();
    if (lid < cfg_.layers) cfg_.isLocal[lid] = true;
  }

  std::map<std::string, TensorEntry> entries;
  for (auto &[name, info] : dm["tensors"].items()) {
    auto it = table.find(name);
    if (it == table.end()) throw sq::Error("missing DSpark tensor: " + name);
    TensorEntry te;
    te.dtype = info["dtype"].get<std::string>();
    te.shape = info["shape"].get<std::vector<uint64_t>>();
    uint64_t ne = 1;
    for (uint64_t d : te.shape) ne *= d;
    te.bytes = ne * dtype_elem_bytes(te.dtype);
    te.offset = dataStart + it->second;
    if (te.offset + te.bytes > fsz) throw sq::Error("DSpark tensor OOB: " + name);
    entries[name] = std::move(te);
  }

  // Copy softmaxed fuse_alpha[4][4] to host.
  {
    const auto &fa = entries.at("fuse_alpha");
    if (fa.bytes != sizeof(fuseAlpha_)) throw sq::Error("bad fuse_alpha size");
    std::memcpy(fuseAlpha_, base + fa.offset, sizeof(fuseAlpha_));
  }

  // Extract shortlist if present and requested.
  std::vector<uint32_t> rawShort;
  if (entries.count("shortlist_ids")) {
    const auto &sl = entries.at("shortlist_ids");
    rawShort.resize(sl.bytes / 4);
    std::memcpy(rawShort.data(), base + sl.offset, sl.bytes);
  }
  const bool useShort = (mtpVocab > 0 && mtpVocab < cfg_.unpaddedVocab && !rawShort.empty());
  if (useShort) {
    uint32_t n = std::min<uint32_t>(mtpVocab, uint32_t(rawShort.size()));
    vocabRows_ = n;
    shortlistIds_.assign(rawShort.begin(), rawShort.begin() + n);
  } else {
    vocabRows_ = cfg_.unpaddedVocab;
  }

  // Build pipelines needed by DSpark.
  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spvDir / (std::string(name) + ".spv"), push, std::move(spec));
  };
  // Pipelines built from cooperative-matrix/WMMA shaders (RDNA3 only).
  const bool hasCoop = gpu_.info().cooperativeMatrix;
  pipe_["quant_2304"] = mk("quant", sizeof(QuantPush), {2304u / 12u, 0u, 0u, 128u, 3u});
  pipe_["quant_3072"] = mk("quant", sizeof(QuantPush), {3072u / 12u, 0u, 0u, 128u, 3u});
  pipe_["quant_swiglu_9216"] = mk("quant", sizeof(QuantPush), {9216u / 12u, 1u, 0u, 128u, 3u});
  pipe_["gemv_i8"] = mk("gemv_i8", sizeof(GemvI8Push));
  pipe_["gemv_i8_16"] = mk("gemv_i8", sizeof(GemvI8Push), {16u});
  pipe_["outlier_union"] = mk("outlier_union", sizeof(OutlierUnionPush));
  pipe_["outlier_gather"] = mk("outlier_gather", sizeof(OutlierGatherPush));
  if (hasCoop) {
    pipe_["gemm_i8_128"] = mk("gemm_i8", sizeof(GemmPush), {2u, 0u});
    pipe_["gemm8_32"] = mk("gemm", sizeof(GemmPush), {8u, 32u, 0u});
  }
  for (uint32_t bt = 2; bt <= 8; ++bt) {
    pipe_["gemv_i8_b" + std::to_string(bt)] = mk("gemv_i8_b", sizeof(GemvI8BPush), {bt});
    pipe_["gemv_i8_bt" + std::to_string(bt)] = mk("gemv_i8_b_tile", sizeof(GemvI8BPush), {bt});
  }
  for (uint32_t bt = 1; bt <= 8; ++bt)
    pipe_["gemv_bf16_b" + std::to_string(bt)] = mk("gemv_bf16_b", sizeof(Bf16BPush), {bt});
  pipe_["rmsnorm_f32"] = mk("rmsnorm", sizeof(NormPush), {1u});
  pipe_["combine_norm_f32"] = mk("combine_norm", sizeof(CombineNormPush), {0u, 1u});
  pipe_["dspark_mix_norm"] = mk("dspark_mix_norm", sizeof(MixNormPush));
  pipe_["dspark_prep_kv_blk"] = mk("dspark_prep_kv", sizeof(PrepKvPush), {0u});
  pipe_["dspark_prep_kv_ctx"] = mk("dspark_prep_kv", sizeof(PrepKvPush), {1u});
  if (hasCoop)
    pipe_["dspark_attn"] = mk("dspark_attn", sizeof(AttnPush));
  pipe_["dspark_attn_merge"] = mk("dspark_attn_merge", sizeof(AttnMergePush));
  pipe_["dspark_markov_step"] = mk("dspark_markov_step", sizeof(MarkovStepPush));
  pipe_["dspark_fold_argmax"] = mk("dspark_fold_argmax", sizeof(FoldArgmaxPush));
  pipe_["dspark_argmax"] = mk("dspark_argmax", sizeof(ArgmaxPush));

  // Pack all draft tensors except huge full fold weights when using shortlist (and skip shortlist_ids / fuse_alpha).
  std::vector<std::string> uploadNames;
  for (auto &[name, te] : entries) {
    if (name == "fuse_alpha" || name == "shortlist_ids") continue;
    if (useShort && (name == "markov.fold.weight" || name == "markov.fold.scale" || name == "markov.fold_bias"))
      continue;
    uploadNames.push_back(name);
  }
  std::stable_sort(uploadNames.begin(), uploadNames.end(),
                   [&](const std::string &a, const std::string &b) { return entries[a].bytes > entries[b].bytes; });

  const uint64_t arenaCap = 1ull << 30;
  std::vector<uint64_t> used;
  for (auto &n : uploadNames) {
    uint64_t sz = (entries[n].bytes + 64ull + 255ull) & ~255ull;
    uint32_t a = 0;
    while (a < used.size() && used[a] + sz > arenaCap) ++a;
    if (a == used.size()) used.push_back(0);
    placed_[n] = {a, used[a], entries[n].bytes};
    used[a] += sz;
  }
  for (std::size_t a = 0; a < used.size(); ++a)
    arenas_.push_back(gpu_.alloc(used[a], "dspark weights"));
  for (auto &n : uploadNames) {
    const Placed &pl = placed_[n];
    gpu_.upload(arenas_[pl.arena], pl.off, base + entries[n].offset, entries[n].bytes);
  }

  if (useShort) {
    // Gather shortlist rows contiguously from target lm_head and draft markov.fold.*
    const auto &lmW = targetCk.weight("lm_head");
    sq::Bytes lmCoreBytes = targetCk.tensor(lmW.core);
    sq::Bytes lmScaleBytes = targetCk.tensor(lmW.outputScale);
    const auto &fw = entries.at("markov.fold.weight");
    const auto &fs = entries.at("markov.fold.scale");
    const auto &fb = entries.at("markov.fold_bias");

    const uint32_t H = cfg_.hidden, R = cfg_.markovRank;
    std::vector<uint8_t> hLmC(uint64_t(vocabRows_) * H);
    std::vector<uint16_t> hLmS(vocabRows_);
    std::vector<uint8_t> hFc(uint64_t(vocabRows_) * R);
    std::vector<uint16_t> hFs(vocabRows_);
    std::vector<float> hFb(vocabRows_);

    const uint16_t *srcLmS = reinterpret_cast<const uint16_t *>(lmScaleBytes.data);
    const uint8_t *srcFc = base + fw.offset;
    const uint16_t *srcFs = reinterpret_cast<const uint16_t *>(base + fs.offset);
    const float *srcFb = reinterpret_cast<const float *>(base + fb.offset);
    for (uint32_t r = 0; r < vocabRows_; ++r) {
      uint32_t id = shortlistIds_[r];
      std::memcpy(hLmC.data() + uint64_t(r) * H, lmCoreBytes.data + uint64_t(id) * H, H);
      hLmS[r] = srcLmS[id];
      std::memcpy(hFc.data() + uint64_t(r) * R, srcFc + uint64_t(id) * R, R);
      hFs[r] = srcFs[id];
      hFb[r] = srcFb[id];
    }
    lmShortCore_ = gpu_.alloc(hLmC.size(), "dspark shortlist lm core");
    lmShortScale_ = gpu_.alloc(hLmS.size() * 2, "dspark shortlist lm scale");
    foldShortCore_ = gpu_.alloc(hFc.size(), "dspark shortlist fold core");
    foldShortScale_ = gpu_.alloc(hFs.size() * 2, "dspark shortlist fold scale");
    foldShortBias_ = gpu_.alloc(hFb.size() * 4, "dspark shortlist fold bias");
    shortlistBuf_ = gpu_.alloc(uint64_t(vocabRows_) * 4, "dspark shortlist ids");

    gpu_.upload(lmShortCore_, 0, hLmC.data(), hLmC.size());
    gpu_.upload(lmShortScale_, 0, hLmS.data(), hLmS.size() * 2);
    gpu_.upload(foldShortCore_, 0, hFc.data(), hFc.size());
    gpu_.upload(foldShortScale_, 0, hFs.data(), hFs.size() * 2);
    gpu_.upload(foldShortBias_, 0, hFb.data(), hFb.size() * 4);
    gpu_.upload(shortlistBuf_, 0, shortlistIds_.data(), uint64_t(vocabRows_) * 4);

    lmCoreAddr_ = lmShortCore_.address;
    lmScaleAddr_ = lmShortScale_.address;
    foldCoreAddr_ = foldShortCore_.address;
    foldScaleAddr_ = foldShortScale_.address;
    foldBiasAddr_ = foldShortBias_.address;
    shortlistAddr_ = shortlistBuf_.address;
  } else {
    lmCoreAddr_ = targetLmCoreAddr;
    lmScaleAddr_ = targetLmScaleAddr;
    foldCoreAddr_ = addr("markov.fold.weight");
    foldScaleAddr_ = addr("markov.fold.scale");
    foldBiasAddr_ = addr("markov.fold_bias");
    shortlistAddr_ = 0;
  }

  // Allocate KV cache and scratch/work buffers.
  const uint32_t H = cfg_.hidden, B = cfg_.blockSize, R = cfg_.markovRank;
  const uint32_t qDim = cfg_.heads * cfg_.headDim;
  const uint32_t kvDim = cfg_.kvHeads * cfg_.headDim;
  const uint32_t maxChunks = (capacity_ + B + AttnChunk - 1u) / AttnChunk;

  const uint64_t kvTotalBytes = uint64_t(cfg_.layers) * 2ull * cfg_.kvHeads * capacity_ * cfg_.headDim * 2ull;
  const uint64_t sliceStride = uint64_t(capacity_) * cfg_.headDim * 2ull;
  const uint64_t slabBytes = 1024ull * cfg_.headDim * 2ull;
  if (gpu_.info().sparseBuffer && !std::getenv("ENGINE_EAGER_KV")) {
    vk::Buffer sp = gpu_.alloc_sparse(kvTotalBytes, "dspark kv");
    if (sp.sparseAlign > 0 && (sliceStride % sp.sparseAlign) == 0 &&
        (slabBytes % sp.sparseAlign) == 0) {
      kvCache_ = std::move(sp);
      kvCommitted_ = 0;
    } else {
      gpu_.free(sp);
      kvCache_ = gpu_.alloc(kvTotalBytes, "dspark kv");
      kvCommitted_ = capacity_;
    }
  } else {
    kvCache_ = gpu_.alloc(kvTotalBytes, "dspark kv");
    kvCommitted_ = capacity_;
  }
  lastTaps_ = gpu_.alloc(4ull * H * 4ull, "dspark last taps");
  stepTaps_ = gpu_.alloc(4ull * H * 4ull, "dspark step taps");
  prefillTaps_ = gpu_.alloc(4ull * std::max<uint32_t>(maxPrefillChunk, B) * H * 4ull, "dspark prefill taps");

  uint64_t at = 0;
  auto reg = [&](const char *n, uint64_t bytes) {
    woff_[n] = at;
    at += (bytes + 255ull) & ~255ull;
  };
  reg("x", uint64_t(B) * H * 4);
  reg("xn", uint64_t(B) * H * 4);
  reg("o", uint64_t(B) * H * 4);
  reg("qkv", uint64_t(B) * (qDim + 2u * kvDim) * 4);
  reg("q", uint64_t(B) * qDim * 2);
  reg("kblk", uint64_t(B) * kvDim * 2);
  reg("vblk", uint64_t(B) * kvDim * 2);
  reg("part", uint64_t(B) * cfg_.heads * maxChunks * 130ull * 4);
  reg("attno", uint64_t(B) * qDim * 4);
  reg("gu", uint64_t(B) * 2u * cfg_.intermediate * 4);
  reg("a8", uint64_t(B) * Rec9k);
  reg("ctxMix", uint64_t(CtxChunk) * H * 4);
  reg("ctxKv", uint64_t(CtxChunk) * 2u * kvDim * 4);
  reg("ctxA8", uint64_t(CtxChunk) * Rec2k);
  reg("ctxUcols", 4097ull * 4ull);
  reg("ctxWu", uint64_t(2u * kvDim) * H);
  reg("fRnn", uint64_t(H) * 4);
  reg("fOut", uint64_t(3u * R) * 4);
  reg("fixedOut", uint64_t(B - 1u) * 3u * R * 4);
  reg("mState", uint64_t(R) * 4);
  reg("a8Lat", Rec2k);
  reg("prevTok", 64);
  reg("indCmd", 64);
  uint32_t numWg = (vocabRows_ + 15u) / 16u;
  reg("draftOut", 64);
  reg("peaksOut", 64);
  reg("wgVal", uint64_t(numWg) * 4ull);
  reg("wgSum", uint64_t(numWg) * 4ull);
  reg("wgIdx", uint64_t(numWg) * 4ull);
  reg("baseLog", uint64_t(B - 1u) * vocabRows_ * 4);
  reg("stepLog", uint64_t(B - 1u) * vocabRows_ * 4);
  work_ = gpu_.alloc(at, "dspark work");

  hostIo_ = gpu_.alloc_host(std::max<uint64_t>(H * 4, uint64_t(B) * 8 + uint64_t(B - 1u) * vocabRows_ * 4),
                            "dspark host io");

  if (verbose)
    std::fprintf(stderr, "dspark: %u layers, block=%u, rank=%u, vocab=%u%s, kv=%.1f MiB (%u pos%s)\n",
                 cfg_.layers, cfg_.blockSize, cfg_.markovRank, vocabRows_,
                 useShort ? " (shortlist)" : " (full)", kvCache_.size / 1048576.0, capacity_,
                 kvCache_.sparse ? ", sparse paged" : "");
}

DsparkEngine::~DsparkEngine() {
  for (auto &a : arenas_) gpu_.free(a);
  gpu_.free(kvCache_);
  gpu_.free(lastTaps_);
  gpu_.free(stepTaps_);
  gpu_.free(prefillTaps_);
  gpu_.free(work_);
  gpu_.free(hostIo_);
  gpu_.free(shortlistBuf_);
  gpu_.free(lmShortCore_);
  gpu_.free(lmShortScale_);
  gpu_.free(foldShortCore_);
  gpu_.free(foldShortScale_);
  gpu_.free(foldShortBias_);
}

uint64_t DsparkEngine::addr(const std::string &name) const {
  auto it = placed_.find(name);
  if (it == placed_.end()) throw sq::Error("missing DSpark tensor address: " + name);
  return arenas_[it->second.arena].address + it->second.off;
}

void DsparkEngine::save_last_taps(std::vector<float> &out) const {
  const uint64_t bytes = 4ull * cfg_.hidden * 4;
  out.resize(bytes / 4);
  gpu_.download(lastTaps_, 0, out.data(), bytes);
}

void DsparkEngine::load_last_taps(const std::vector<float> &in) {
  const uint64_t bytes = 4ull * cfg_.hidden * 4;
  if (in.size() * 4 != bytes) return;
  gpu_.upload(lastTaps_, 0, in.data(), bytes);
}

uint64_t DsparkEngine::kv_snapshot_bytes(uint32_t pos) const {
  return uint64_t(cfg_.layers) * 2ull * cfg_.kvHeads * pos * cfg_.headDim * 2ull;
}

void DsparkEngine::ensure_kv(uint32_t needPositions) {
  if (!kvCache_.sparse || needPositions <= kvCommitted_) return;
  constexpr uint32_t SlabTokens = 1024;
  uint32_t target = ((needPositions + SlabTokens - 1u) / SlabTokens) * SlabTokens;
  if (target > capacity_) target = capacity_;
  if (target <= kvCommitted_) return;
  const uint32_t elemBytes = cfg_.headDim * 2u;
  const uint32_t nSlices = cfg_.layers * 2u * cfg_.kvHeads;
  const uint64_t sliceStride = uint64_t(capacity_) * elemBytes;
  gpu_.bind_sparse_slices(kvCache_, nSlices, sliceStride,
                          uint64_t(kvCommitted_) * elemBytes, uint64_t(target) * elemBytes,
                          "dspark kv slab");
  kvCommitted_ = target;
}

void DsparkEngine::record_snapshot_kv(uint32_t pos, const vk::Buffer &dst) const {
  if (pos == 0u) return;
  const uint32_t nSlices = cfg_.layers * 2u * cfg_.kvHeads;
  const uint64_t sliceStride = uint64_t(capacity_) * cfg_.headDim * 2ull;
  const uint64_t sliceBytes = uint64_t(pos) * cfg_.headDim * 2ull;
  for (uint32_t s = 0; s < nSlices; ++s)
    gpu_.copy(kvCache_, uint64_t(s) * sliceStride, dst, uint64_t(s) * sliceBytes, sliceBytes);
}

void DsparkEngine::record_restore_kv(uint32_t pos, const vk::Buffer &src) {
  if (pos == 0u) return;
  const uint32_t nSlices = cfg_.layers * 2u * cfg_.kvHeads;
  const uint64_t sliceStride = uint64_t(capacity_) * cfg_.headDim * 2ull;
  const uint64_t sliceBytes = uint64_t(pos) * cfg_.headDim * 2ull;
  for (uint32_t s = 0; s < nSlices; ++s)
    gpu_.copy(src, uint64_t(s) * sliceBytes, kvCache_, uint64_t(s) * sliceStride, sliceBytes);
}

void DsparkEngine::stamp(const char *what) {
  if (!timing_) return;
  gpu_.write_ts(uint32_t(stamps_.size()));
  stamps_.push_back(what);
}

void DsparkEngine::linear_i8_b(const std::string &prefix, uint64_t inAddr, uint32_t T, uint32_t K,
                               uint32_t N, uint64_t outAddr, bool swiglu, const char *stage) {
  const uint32_t a8Stride = (K == 9216u) ? Rec9k : Rec2k;
  const uint32_t xStride = swiglu ? (2u * K) : K;
  std::string qname = swiglu ? ("quant_swiglu_" + std::to_string(K)) : ("quant_" + std::to_string(K));
  QuantPush qp{inAddr, 0, 0, 0, 0, 0, work_.address + woff_["a8"], K, xStride, 0, 0, a8Stride, 0.f, 0.f};
  gpu_.dispatch(pipe_.at(qname), qp, T);
  gpu_.barrier();
  if (stage) stamp("blk.quant");
  if (T == 1u) {
    GemvI8Push gp{addr(prefix + ".weight"), work_.address + woff_["a8"], addr(prefix + ".scale"),
                  outAddr, 0, K, N, a8Stride, N};
    gpu_.dispatch(pipe_.at("gemv_i8"), gp, (N + 3u) / 4u, 1u);
  } else {
    GemvI8BPush gp{addr(prefix + ".weight"), work_.address + woff_["a8"], addr(prefix + ".scale"),
                   outAddr, K, N, a8Stride, N};
    if (T >= 4u && N >= 3072u)
      gpu_.dispatch(pipe_.at("gemv_i8_bt" + std::to_string(T)), gp, (N + 7u) / 8u);
    else
      gpu_.dispatch(pipe_.at("gemv_i8_b" + std::to_string(T)), gp, (N + 3u) / 4u);
  }
  gpu_.barrier();
  if (stage) stamp(stage);
}

void DsparkEngine::store_context_kv(uint32_t T, uint32_t pos0, const vk::Buffer &tapBuf,
                                    uint64_t tapBaseOff, uint64_t tapPlaneStrideFloats, bool submitNow) {
  if (T == 0) return;
  const uint32_t H = cfg_.hidden, kvDim = cfg_.kvHeads * cfg_.headDim;
  const uint64_t planeBytes = tapPlaneStrideFloats * 4ull;
  const uint64_t tapAddr = tapBuf.address + tapBaseOff;
  const uint64_t W = work_.address;
  const uint64_t kvLayerBytes = 2ull * cfg_.kvHeads * capacity_ * cfg_.headDim * 2ull;

  if (submitNow) {
    ensure_kv(pos0 + T);
    gpu_.begin();
  }

  // Save the last committed token's 4 taps into lastTaps_ for Markov f_rnn.
  for (uint32_t k = 0; k < 4u; ++k) {
    gpu_.copy(tapBuf, tapBaseOff + uint64_t(k) * planeBytes + uint64_t(T - 1u) * H * 4ull,
              lastTaps_, uint64_t(k) * H * 4ull, uint64_t(H) * 4ull);
  }

  for (uint32_t sub0 = 0; sub0 < T; sub0 += CtxChunk) {
    uint32_t cnt = std::min(CtxChunk, T - sub0);
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
      std::string lp = "layers." + std::to_string(i) + ".";
      MixNormPush mp{tapAddr + 0ull * planeBytes, tapAddr + 1ull * planeBytes,
                     tapAddr + 2ull * planeBytes, tapAddr + 3ull * planeBytes,
                     addr(lp + "dflare_norm"), W + woff_["ctxMix"], H, sub0 * H,
                     fuseAlpha_[i][0], fuseAlpha_[i][1], fuseAlpha_[i][2], fuseAlpha_[i][3], cfg_.eps};
      gpu_.dispatch(pipe_["dspark_mix_norm"], mp, cnt);
      gpu_.barrier();

      QuantPush qp{W + woff_["ctxMix"], 0, 0, 0, 0, 0, W + woff_["ctxA8"], H, H, 0, 0, Rec2k, 0.f, 0.f};
      gpu_.dispatch(pipe_["quant_2304"], qp, cnt);
      gpu_.barrier();

      // Project cnt tokens to ctxKv [cnt, 2*kvDim]: WMMA GEMM for batches >= 16, batched GEMV for small T.
      if (cnt >= 16u && gpu_.info().cooperativeMatrix) {
        gpu_.dispatch(pipe_["outlier_union"],
                      OutlierUnionPush{W + woff_["ctxA8"], W + woff_["ctxUcols"], cnt, H}, 1u);
        gpu_.barrier();
        gpu_.dispatch(pipe_["outlier_gather"],
                      OutlierGatherPush{addr(lp + "kv_proj_ctx.weight"), W + woff_["ctxUcols"],
                                        W + woff_["ctxWu"], H, 0u, 2u * kvDim},
                      (2u * kvDim + 31u) / 32u, H / 32u);
        gpu_.barrier();
        GemmPush gp{addr(lp + "kv_proj_ctx.weight"), W + woff_["ctxA8"], addr(lp + "kv_proj_ctx.scale"),
                    W + woff_["ctxKv"], 0, 0, W + woff_["ctxWu"], 0,
                    H, 2u * kvDim, 0, 0, cnt, 2u * kvDim, 0, 2u * kvDim, 0};
        if (cnt >= 128u)
          gpu_.dispatch(pipe_["gemm_i8_128"], gp, (2u * kvDim + 127u) / 128u, (cnt + 127u) / 128u, 1u);
        else
          gpu_.dispatch(pipe_["gemm8_32"], gp, (2u * kvDim + 127u) / 128u, (cnt + 63u) / 64u, 1u);
      } else {
        for (uint32_t off = 0; off < cnt; off += 8u) {
          uint32_t bt = std::min(8u, cnt - off);
          uint64_t a8Addr = W + woff_["ctxA8"] + uint64_t(off) * Rec2k;
          uint64_t outAddr = W + woff_["ctxKv"] + uint64_t(off) * (2u * kvDim) * 4ull;
          if (bt == 1u) {
            GemvI8Push gp{addr(lp + "kv_proj_ctx.weight"), a8Addr, addr(lp + "kv_proj_ctx.scale"),
                          outAddr, 0, H, 2u * kvDim, Rec2k, 2u * kvDim};
            gpu_.dispatch(pipe_["gemv_i8"], gp, (2u * kvDim + 3u) / 4u, 1u);
          } else {
            GemvI8BPush gp{addr(lp + "kv_proj_ctx.weight"), a8Addr, addr(lp + "kv_proj_ctx.scale"),
                           outAddr, H, 2u * kvDim, Rec2k, 2u * kvDim};
            gpu_.dispatch(pipe_.at("gemv_i8_b" + std::to_string(bt)), gp, (2u * kvDim + 3u) / 4u);
          }
        }
      }
      gpu_.barrier();

      uint64_t kc = kvCache_.address + uint64_t(i) * kvLayerBytes;
      uint64_t vc = kc + kvLayerBytes / 2ull;
      PrepKvPush pkv{W + woff_["ctxKv"], 0, addr(lp + "k_norm_ctx"), 0, kc, vc,
                     cfg_.heads, cfg_.kvHeads, pos0 + sub0, capacity_, 2u * kvDim, cnt,
                     cfg_.eps, cfg_.ropeTheta};
      gpu_.dispatch(pipe_["dspark_prep_kv_ctx"], pkv, cfg_.kvHeads, cnt);
      gpu_.barrier();
    }
  }

  if (submitNow) gpu_.submit_wait();
}

std::vector<uint32_t> DsparkEngine::draft_block(uint32_t anchorTok, const float *anchorEmb, uint32_t pos0,
                                                uint32_t K, std::vector<std::vector<float>> *outLogits,
                                                bool adaptive) {
  const uint32_t B = cfg_.blockSize, H = cfg_.hidden, R = cfg_.markovRank;
  const uint32_t qDim = cfg_.heads * cfg_.headDim, kvDim = cfg_.kvHeads * cfg_.headDim;
  if (K == 0 || K >= B) throw sq::Error("dspark draft K must be in [1, 7]");
  if (pos0 == 0) throw sq::Error("dspark requires pos0 > 0");

  ensure_kv(pos0);
  std::memcpy(hostIo_.map, anchorEmb, uint64_t(H) * 4ull);
  const uint64_t W = work_.address;
  const uint64_t kvLayerBytes = 2ull * cfg_.kvHeads * capacity_ * cfg_.headDim * 2ull;
  const auto &maskPl = placed_.at("mask_embed");

  gpu_.begin();
  stamps_.clear();
  stamp("start");
  gpu_.copy(hostIo_, 0, work_, woff_["o"], uint64_t(H) * 4ull);
  for (uint32_t t = 1; t < B; ++t)
    gpu_.copy(arenas_[maskPl.arena], maskPl.off, work_, woff_["x"] + uint64_t(t) * H * 4ull, uint64_t(H) * 4ull);
  gpu_.barrier();
  gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{W + woff_["o"], targetTokNormAddr_, W + woff_["x"], 0, H, 0u, cfg_.eps}, 1);
  gpu_.barrier();
  stamp("embed");

  // 3 dense block layers (T = 8).
  for (uint32_t i = 0; i < cfg_.layers; ++i) {
    std::string lp = "layers." + std::to_string(i) + ".";
    if (i == 0u) {
      gpu_.dispatch(pipe_["rmsnorm_f32"],
                    NormPush{W + woff_["x"], addr(lp + "input_layernorm"), W + woff_["xn"], 0, H, 0u, cfg_.eps}, B);
      gpu_.barrier();
      stamp("blk.norm");
    }

    linear_i8_b(lp + "qkv_proj", W + woff_["xn"], B, H, qDim + 2u * kvDim, W + woff_["qkv"], false, "blk.qkv");

    gpu_.dispatch(pipe_["dspark_prep_kv_blk"],
                  PrepKvPush{W + woff_["qkv"], addr(lp + "q_norm"), addr(lp + "k_norm"),
                             W + woff_["q"], W + woff_["kblk"], W + woff_["vblk"],
                             cfg_.heads, cfg_.kvHeads, pos0, B, qDim + 2u * kvDim, B, cfg_.eps, cfg_.ropeTheta},
                  cfg_.heads + cfg_.kvHeads, B);
    gpu_.barrier();
    stamp("blk.prep");

    uint32_t kvStart = (cfg_.isLocal[i] && pos0 > cfg_.swaWindow) ? (pos0 - cfg_.swaWindow) : 0u;
    uint32_t ctxLen = pos0 - kvStart;
    uint32_t totalKeys = ctxLen + B;
    uint32_t chunks = (totalKeys + AttnChunk - 1u) / AttnChunk;
    uint64_t kc = kvCache_.address + uint64_t(i) * kvLayerBytes;
    uint64_t vc = kc + kvLayerBytes / 2ull;
    gpu_.dispatch(pipe_["dspark_attn"],
                  AttnPush{W + woff_["q"], kc, vc, W + woff_["kblk"], W + woff_["vblk"],
                           W + woff_["part"], W + woff_["attno"],
                           cfg_.heads, cfg_.kvHeads, kvStart, ctxLen, capacity_, B, chunks},
                  cfg_.kvHeads, chunks);
    gpu_.barrier();
    stamp("blk.attn");
    if (chunks > 1u) {
      gpu_.dispatch(pipe_["dspark_attn_merge"],
                    AttnMergePush{W + woff_["part"], W + woff_["attno"], cfg_.heads, B, chunks},
                    cfg_.heads, B);
      gpu_.barrier();
      stamp("blk.attn_m");
    }

    linear_i8_b(lp + "o_proj", W + woff_["attno"], B, qDim, H, W + woff_["o"], false, "blk.o");

    gpu_.dispatch(pipe_["combine_norm_f32"],
                  CombineNormPush{W + woff_["x"], W + woff_["o"], addr(lp + "post_attention_layernorm"),
                                  W + woff_["xn"], H, 0u, cfg_.eps},
                  B);
    gpu_.barrier();
    stamp("blk.comb1");

    linear_i8_b(lp + "gate_up_proj", W + woff_["xn"], B, H, 2u * cfg_.intermediate, W + woff_["gu"], false, "blk.mlp_gu");
    linear_i8_b(lp + "down_proj", W + woff_["gu"], B, cfg_.intermediate, H, W + woff_["o"], true, "blk.mlp_dn");

    uint64_t nextNorm = (i + 1u < cfg_.layers)
                            ? addr("layers." + std::to_string(i + 1u) + ".input_layernorm")
                            : addr("norm.weight");
    gpu_.dispatch(pipe_["combine_norm_f32"],
                  CombineNormPush{W + woff_["x"], W + woff_["o"], nextNorm, W + woff_["xn"], H, 0u, cfg_.eps},
                  B);
    gpu_.barrier();
    stamp("blk.comb2");
  }

  // Hidden states rows [1 .. K] -> base_logits [K, vocabRows_].
  const uint64_t rowsAddr = W + woff_["xn"] + uint64_t(H) * 4ull;
  gpu_.dispatch(pipe_["quant_2304"],
                QuantPush{rowsAddr, 0, 0, 0, 0, 0, W + woff_["a8"], H, H, 0, 0, Rec2k, 0.f, 0.f}, K);
  gpu_.barrier();
  stamp("head.quant");
  if (K == 1u) {
    gpu_.dispatch(pipe_["gemv_i8"],
                  GemvI8Push{lmCoreAddr_, W + woff_["a8"], lmScaleAddr_, W + woff_["baseLog"], 0, H, vocabRows_,
                             Rec2k, vocabRows_},
                  (vocabRows_ + 3u) / 4u, 1u);
  } else {
    GemvI8BPush gp{lmCoreAddr_, W + woff_["a8"], lmScaleAddr_, W + woff_["baseLog"], H, vocabRows_, Rec2k,
                   vocabRows_};
    if (K >= 4u)
      gpu_.dispatch(pipe_.at("gemv_i8_bt" + std::to_string(K)), gp, (vocabRows_ + 7u) / 8u);
    else
      gpu_.dispatch(pipe_.at("gemv_i8_b" + std::to_string(K)), gp, (vocabRows_ + 3u) / 4u);
  }
  gpu_.barrier();
  stamp("head.base");

  // Markov f_rnn & fixed [K, 768] (compute rhs fOut once, then batched lhs + fOut in 2 GEMVs).
  const uint64_t lt = lastTaps_.address;
  const uint64_t tapPlaneB = uint64_t(H) * 4ull;
  gpu_.dispatch(pipe_["dspark_mix_norm"],
                MixNormPush{lt + 0 * tapPlaneB, lt + 1 * tapPlaneB, lt + 2 * tapPlaneB, lt + 3 * tapPlaneB,
                            addr("markov.dflare_norm"), W + woff_["fRnn"], H, 0u,
                            fuseAlpha_[3][0], fuseAlpha_[3][1], fuseAlpha_[3][2], fuseAlpha_[3][3], cfg_.eps},
                1);
  gpu_.barrier();
  stamp("markov.mix");

  const uint64_t rnnCtxAddr = addr("markov.rnn_ctx");
  gpu_.dispatch(pipe_["gemv_bf16_b1"],
                Bf16BPush{rnnCtxAddr + uint64_t(H) * 2ull, W + woff_["fRnn"], W + woff_["fOut"], 0ull,
                          H, 2u * H, H, 3u * R, 3u * R},
                (3u * R + 3u) / 4u);
  gpu_.barrier();
  gpu_.dispatch(pipe_.at("gemv_bf16_b" + std::to_string(K)),
                Bf16BPush{rnnCtxAddr, rowsAddr, W + woff_["fixedOut"], W + woff_["fOut"],
                          H, 2u * H, H, 3u * R, 3u * R},
                (3u * R + 3u) / 4u);
  gpu_.barrier();
  stamp("markov.ctx");

  // K Markov recurrent steps in one command buffer (s >= 1 indirect-guarded by adaptiveStop).
  const uint64_t w1Addr = addr("markov.w1");
  const uint64_t rnnDynAddr = addr("markov.rnn_dyn");
  const uint64_t rnnBiasAddr = addr("markov.rnn_bias");
  const uint32_t numWg = (vocabRows_ + 15u) / 16u;
  const uint32_t adaptiveStop = (!outLogits && adaptive && K >= 3u && !std::getenv("ENGINE_DSPARK_FIXED")) ? 1u : 0u;
  const uint64_t indAddr = W + woff_["indCmd"];
  for (uint32_t s = 0; s < K; ++s) {
    const uint32_t needPeak = (outLogits != nullptr || s < 3u) ? 1u : 0u;
    MarkovStepPush msp{w1Addr, rnnDynAddr, rnnBiasAddr, W + woff_["fixedOut"],
                       W + woff_["mState"], W + woff_["prevTok"], W + woff_["a8Lat"],
                       s, anchorTok, R, 2u * R};
    if (s == 0u) gpu_.dispatch(pipe_["dspark_markov_step"], msp, 1u);
    else gpu_.dispatch_indirect(pipe_["dspark_markov_step"], msp, work_, woff_["indCmd"] + 0ull);
    gpu_.barrier();
    stamp("markov.step");
    uint64_t lOut = outLogits ? (W + woff_["stepLog"] + uint64_t(s) * vocabRows_ * 4ull) : 0ull;
    FoldArgmaxPush fap{foldCoreAddr_, W + woff_["a8Lat"], foldScaleAddr_,
                       W + woff_["baseLog"] + uint64_t(s) * vocabRows_ * 4ull,
                       foldBiasAddr_, lOut, W + woff_["wgVal"], W + woff_["wgSum"],
                       W + woff_["wgIdx"], R, vocabRows_, needPeak, cfg_.logitSoftcap};
    if (s == 0u) gpu_.dispatch(pipe_["dspark_fold_argmax"], fap, numWg);
    else gpu_.dispatch_indirect(pipe_["dspark_fold_argmax"], fap, work_, woff_["indCmd"] + 16ull);
    gpu_.barrier();
    stamp("markov.fold");
    ArgmaxPush ap{W + woff_["wgVal"], W + woff_["wgSum"], W + woff_["wgIdx"],
                  shortlistAddr_, W + woff_["draftOut"], W + woff_["peaksOut"],
                  W + woff_["prevTok"], indAddr, numWg, s, needPeak, adaptiveStop};
    if (s == 0u) gpu_.dispatch(pipe_["dspark_argmax"], ap, 1u);
    else gpu_.dispatch_indirect(pipe_["dspark_argmax"], ap, work_, woff_["indCmd"] + 32ull);
    gpu_.barrier();
    stamp("markov.argmax");
  }

  gpu_.copy(work_, woff_["draftOut"], hostIo_, 0, uint64_t(K) * 4ull);
  gpu_.copy(work_, woff_["peaksOut"], hostIo_, uint64_t(B) * 4ull, uint64_t(K) * 4ull);
  if (outLogits)
    gpu_.copy(work_, woff_["stepLog"], hostIo_, uint64_t(B) * 8ull, uint64_t(K) * vocabRows_ * 4ull);
  gpu_.host_barrier();
  stamp("copy");
  gpu_.submit_wait();
  if (timing_ && !stamps_.empty()) {
    auto ts = gpu_.read_ts(uint32_t(stamps_.size()));
    lastTiming_.clear();
    for (size_t k = 1; k < stamps_.size(); ++k)
      lastTiming_[stamps_[k]] += (ts[k] - ts[k - 1]) / 1e6;
    lastTiming_["total"] = ts.back() / 1e6;
  }

  std::vector<uint32_t> outToks(K);
  std::memcpy(outToks.data(), hostIo_.map, uint64_t(K) * 4ull);
  float peaks[8]{};
  std::memcpy(peaks, static_cast<const char *>(hostIo_.map) + uint64_t(B) * 4ull, uint64_t(K) * 4ull);
  if (outLogits) {
    outLogits->resize(K);
    const uint32_t outDim = shortlistIds_.empty() ? cfg_.vocab : vocabRows_;
    const float *src = reinterpret_cast<const float *>(static_cast<const char *>(hostIo_.map) + uint64_t(B) * 8ull);
    for (uint32_t s = 0; s < K; ++s) {
      (*outLogits)[s].assign(outDim, -1e30f);
      std::memcpy((*outLogits)[s].data(), src + uint64_t(s) * vocabRows_, uint64_t(vocabRows_) * 4ull);
    }
  } else if (adaptive && K >= 3u && !std::getenv("ENGINE_DSPARK_FIXED")) {
    float p01 = peaks[0] * peaks[1];
    uint32_t keepW = (peaks[0] < 0.28f) ? 0u
                   : (p01 < 0.25f) ? 1u
                   : ((p01 * peaks[2] >= 0.45f) ? K : 2u);
    outToks.resize(keepW);
  }
  return outToks;
}

} // namespace eng
