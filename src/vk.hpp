// Minimal Vulkan compute layer: one device, one queue, buffers addressed by
// buffer device address (shaders take 64-bit pointers in push constants, so
// there are no descriptor sets), pipelines compiled from SPIR-V files.
#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace vk {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void check(VkResult r, const char *what);

struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceAddress address = 0;
  std::size_t size = 0;
  void *map = nullptr; // host-visible buffers only
  bool sparse = false;
  uint32_t sparseMemType = 0;
  VkDeviceSize sparseAlign = 0;
  std::size_t sparseCommitted = 0;
  std::vector<VkDeviceMemory> sparseSlabs;
};

struct Pipeline {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  uint32_t push = 0;
  std::string name;
};

struct Info {
  std::string name;
  uint64_t deviceLocalBytes = 0, deviceLocalBudget = 0;
  uint64_t hostBytes = 0, hostBudget = 0;
  bool integerDot4x8Accelerated = false;
  bool cooperativeMatrix = false;
  bool sparseBuffer = false;
  uint32_t maxPush = 0;
};

class Gpu {
public:
  explicit Gpu(bool verbose = false);
  ~Gpu();
  Gpu(const Gpu &) = delete;
  Gpu &operator=(const Gpu &) = delete;

  const Info &info() const { return info_; }

  // Device-local (preferred) storage buffer; falls back to host-visible
  // memory when the device-local heap cannot hold it.
  Buffer alloc(std::size_t bytes, const char *what);
  // Device-local memory exportable as a dma-buf (for HSA interop). Throws if
  // the driver lacks VK_EXT_external_memory_dma_buf.
  Buffer alloc_exportable(std::size_t bytes, const char *what);
  int export_fd(const Buffer &b); // new dma-buf fd; caller closes
  bool can_export() const { return canExport_; }
  // Host-visible, host-coherent, persistently mapped (staging and readback).
  Buffer alloc_host(std::size_t bytes, const char *what);
  // Sparse virtual device-local buffer (commits physical pages on demand).
  Buffer alloc_sparse(std::size_t virtualBytes, const char *what);
  void bind_sparse_slices(Buffer &b, uint32_t nSlices, uint64_t sliceStride,
                          uint64_t oldOff, uint64_t newOff, const char *what);
  void free(Buffer &b);
  uint64_t allocated() const { return allocated_; }

  // Synchronous copies through a staging ring (blocking).
  void upload(const Buffer &dst, std::size_t offset, const void *src, std::size_t n);
  void download(const Buffer &src, std::size_t offset, void *dst, std::size_t n);
  void fill_zero(const Buffer &dst);
  void fill_zero_slices(const Buffer &dst, uint32_t nSlices, uint64_t sliceStride, uint64_t sliceBytes);

  Pipeline pipeline(const std::filesystem::path &spv, uint32_t pushBytes,
                    std::vector<uint32_t> specialization = {});

  // Command recording into the single command buffer.
  void begin();
  void begin_aux();  // start auxiliary cmdbuf (submitted without CPU wait via submit_aux)
  void submit_aux(); // end & submit auxiliary cmdbuf without waiting; pair with begin_cont()
  void begin_cont(); // resume recording in main cmdbuf after submit_aux() (keeps timestamps)
  void dispatch(const Pipeline &p, const void *push, uint32_t gx, uint32_t gy = 1,
                uint32_t gz = 1);
  void dispatch_indirect(const Pipeline &p, const void *push, const Buffer &buf, std::size_t off);
  void barrier(); // compute -> compute/transfer memory barrier
  void host_barrier(); // make shader/transfer writes visible to host reads
  void copy(const Buffer &src, std::size_t so, const Buffer &dst, std::size_t dof, std::size_t n);
  void submit();      // end & submit main cmdbuf with fence_ (caller must call wait())
  void wait();        // wait & reset fence_ after submit()
  void submit_wait();
  // Timestamps (GPU ticks to ns), for profiling: write_ts(i) inside a recording.
  void write_ts(uint32_t index);
  std::vector<double> read_ts(uint32_t count); // nanoseconds since slot 0

  template <class T> void dispatch(const Pipeline &p, const T &push, uint32_t gx,
                                   uint32_t gy = 1, uint32_t gz = 1) {
    // Checked before sizeof(T) != p.push: pipe_[key] default-inserts an empty
    // pipeline (push == 0), so an unavailable pipeline must fail on its own.
    if (p.pipeline == VK_NULL_HANDLE)
      throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                  p.name);
    if (sizeof(T) != p.push)
      throw Error("push constant size mismatch for " + p.name);
    dispatch(p, static_cast<const void *>(&push), gx, gy, gz);
  }
  template <class T> void dispatch_indirect(const Pipeline &p, const T &push, const Buffer &buf,
                                            std::size_t off) {
    if (p.pipeline == VK_NULL_HANDLE)
      throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                  p.name);
    if (sizeof(T) != p.push)
      throw Error("push constant size mismatch for " + p.name);
    dispatch_indirect(p, static_cast<const void *>(&push), buf, off);
  }

private:
  uint32_t find_memory(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid);
  Buffer make(std::size_t bytes, VkMemoryPropertyFlags props, uint32_t type, const char *what,
              bool exportable = false);
  bool canExport_ = false;
  PFN_vkGetMemoryFdKHR getMemoryFd_ = nullptr;
  bool hasExecProps_ = false;
  bool dumpStats_ = false;
  std::string dumpIsaFilter_;
  PFN_vkGetPipelineExecutablePropertiesKHR getExecProps_ = nullptr;
  PFN_vkGetPipelineExecutableStatisticsKHR getExecStats_ = nullptr;
  PFN_vkGetPipelineExecutableInternalRepresentationsKHR getExecIRs_ = nullptr;
  void dump_pipeline_info(VkPipeline pipe, const std::string &name,
                          const std::vector<uint32_t> &spec) const;

  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t family_ = 0;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmdMain_ = VK_NULL_HANDLE;
  VkCommandBuffer cmdAux_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  VkPipelineLayout layouts_[5] = {}; // by push size bucket
  uint32_t layoutPush_[5] = {16, 32, 64, 128, 256};
  VkQueryPool timestamps_ = VK_NULL_HANDLE;
  double tsPeriod_ = 1.0;
  VkPhysicalDeviceMemoryProperties mem_{};
  Buffer staging_;
  bool recording_ = false;
  uint64_t allocated_ = 0;
  Info info_;
  VkPipelineCache pipeCache_ = VK_NULL_HANDLE;
  std::filesystem::path pipeCachePath_;
  std::size_t pipeCacheInitSize_ = 0;
  std::vector<VkPipeline> pipelines_;
  std::vector<VkShaderModule> modules_;
};

} // namespace vk
