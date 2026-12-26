CXX ?= c++
CXXFLAGS ?= -O2 -g -Wall -Wextra -Wshadow -Wno-missing-field-initializers
CXXFLAGS += -std=c++20
LDFLAGS ?=
WITH_HSA ?= 0
BUILD := build
SRC := src
OBJS := $(BUILD)/vk.o $(BUILD)/checkpoint.o $(BUILD)/exl3_loader.o $(BUILD)/model.o $(BUILD)/prefill.o $(BUILD)/inkling.o $(BUILD)/qwen4.o $(BUILD)/vision.o $(BUILD)/dspark.o $(BUILD)/spec.o $(BUILD)/sampler.o $(BUILD)/tool_grammar.o $(BUILD)/serve.o $(BUILD)/main.o
SHADERS := $(wildcard $(SRC)/shaders/*.comp $(SRC)/shaders/*.glsl)

# ---- Optional native HIP/ROCm kernels (WITH_HSA=1) ----
# Toolchain discovery goes through hipconfig, which honors ROCM_PATH/HIP_PATH and
# works for both distro ROCm (prefix /usr) and upstream ROCm (prefix /opt/rocm).
# Every knob below is overridable (environment or command line) so a distro build
# environment can inject its own values:
#   HIPCONFIG  the hipconfig command to query
#   ROCM_PATH  ROCm root (/usr on distros, /opt/rocm upstream)
#   HIPCXX     device compiler (clang shipped with HIP)
#   GPU_LIST   space-separated --offload-arch list
# (No inline "#" comments on the assignments: make keeps the whitespace before a
#  comment as part of the value, which would corrupt the paths.)
HIPCONFIG ?= hipconfig

# The hipconfig queries below are lazy: they only run when ROCM_PATH/HIPCXX are
# actually expanded, which happens only for the HSA-enabled engine (WITH_HSA=1)
# or the HIP targets (make hip). A plain build never touches hipconfig, so
# machines without ROCm see no errors. The probe itself is silent: command -v
# prints nothing when the command is missing, and stderr is discarded.
HAVE_HIPCONFIG := $(shell command -v $(HIPCONFIG) 2>/dev/null)

ifeq ($(HAVE_HIPCONFIG),)
  # No hipconfig: the toolchain is only usable through manual overrides. Fail
  # cleanly at the point of use instead of letting empty/garbage paths leak
  # into compile and link commands.
  ROCM_PATH ?= $(error '$(HIPCONFIG)' not found in PATH: install ROCm, or set ROCM_PATH and HIPCXX manually)
  HIPCXX    ?= $(error '$(HIPCONFIG)' not found in PATH: install ROCm, or set ROCM_PATH and HIPCXX manually)
else
  ROCM_PATH ?= $(shell $(HIPCONFIG) -R)
  HIPCXX    ?= $(shell $(HIPCONFIG) -l)/clang
endif

GPU_LIST  ?= gfx1103

# Device flags, same pattern as CXXFLAGS above: any user/environment value
# comes first (so it can add defines or other knobs), then the flags device
# compilation always requires. -O3 is forced last so it always wins, matching
# the pre-hipconfig build.
HIP_FLAGS += -O3 -x hip $(addprefix --offload-arch=,$(GPU_LIST)) \
             --offload-device-only --no-gpu-bundle-output \
             -nogpulib -nogpuinc -std=c++17

# Host side: ROCr headers for src/hsa_rt.cpp. Harmless when the ROCm prefix is
# already a system include path (Fedora keeps hsa/ under /usr/include).
HIP_INC ?= -I$(ROCM_PATH)/include

# HSA runtime library, plus an opt-in rpath for when it lives off the loader's
# default search path (e.g. /opt/rocm/lib, or a locally extracted Arch package).
# Distro ROCm in /usr needs no rpath.
HIP_LIBS ?= -L$(ROCM_PATH)/lib64 -L$(ROCM_PATH)/lib -lhsa-runtime64
HIP_RPATH ?=
comma := ,
HIP_RPATH_FLAGS := $(if $(HIP_RPATH),-Wl$(comma)-rpath$(comma)$(HIP_RPATH))

# Link flags for the HIP binaries: the distro LDFLAGS plus the HIP-specific
# parts. The engine target keeps its own $(LDFLAGS) and appends only the
# HIP-specific parts through ENGINE_LIBS, so LDFLAGS is never duplicated.
HIP_LINK_FLAGS ?= $(LDFLAGS) $(HIP_LIBS) $(HIP_RPATH_FLAGS)

ENGINE_FLAGS := -Ithird_party
ENGINE_DEPS :=
ENGINE_LIBS := -lvulkan
ifeq ($(WITH_HSA),1)
  OBJS += $(BUILD)/hsa_rt.o
  ENGINE_FLAGS += -DWITH_HSA $(HIP_INC)
  ENGINE_DEPS += $(BUILD)/hip/a4.hsaco $(BUILD)/hip/gemm.hsaco
  ENGINE_LIBS += $(HIP_LIBS) $(HIP_RPATH_FLAGS)
endif

all: $(BUILD)/engine $(BUILD)/spv/.stamp $(BUILD)/bench_attn $(BUILD)/bench_kvq8 $(BUILD)/bench_kvq4 $(BUILD)/bench_router $(BUILD)/bench_bf16b $(BUILD)/bench_exl3moe $(BUILD)/bench_fa $(BUILD)/bench_gemm_vk $(BUILD)/bench_moe_vk

$(BUILD)/%.o: $(SRC)/%.cpp $(wildcard $(SRC)/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(ENGINE_FLAGS) -c $< -o $@

$(BUILD)/tool_grammar_test: tests/tool_grammar_test.cpp $(BUILD)/tool_grammar.o $(BUILD)/sampler.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/tool_grammar.o $(BUILD)/sampler.o -o $@

test-grammar: $(BUILD)/tool_grammar_test
	$(BUILD)/tool_grammar_test

$(BUILD)/vk_device_test: tests/vk_device_test.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

test-device: $(BUILD)/vk_device_test
	$(BUILD)/vk_device_test

$(BUILD)/sampler_test: tests/sampler_test.cpp $(BUILD)/sampler.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/sampler.o -o $@

test-sampler: $(BUILD)/sampler_test
	$(BUILD)/sampler_test

$(BUILD)/gdn_split_test: tests/gdn_split_test.cpp $(SRC)/gdn_split.hpp $(SRC)/checkpoint.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: test-gdn-split
test-gdn-split: $(BUILD)/gdn_split_test
	$(BUILD)/gdn_split_test

$(BUILD)/engine: $(OBJS) $(ENGINE_DEPS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(OBJS) -o $@ $(ENGINE_LIBS)

$(BUILD)/kv_layout_test: tests/kv_layout_test.cpp $(SRC)/kv_layout.hpp $(SRC)/checkpoint.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: test-kv-layout
test-kv-layout: $(BUILD)/kv_layout_test
	$(BUILD)/kv_layout_test

$(BUILD)/bench_kvq8: bench/bench_kvq8.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_kvq4: bench/bench_kvq4.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_attn: bench/bench_attn.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/test_gemv_iq: bench/test_gemv_iq.cpp src/ggml_ref.hpp src/ggml_tables.h $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan
$(BUILD)/test_ggml_kernels: bench/test_ggml_kernels.cpp src/ggml_ref.hpp src/ggml_tables.h $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan
$(BUILD)/bench_gemm_iq: bench/bench_gemm_iq.cpp bench/iq_ref_tables.h $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_router: bench/bench_router.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_bf16b: bench/bench_bf16b.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_exl3moe: bench/bench_exl3moe.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_fa: bench/bench_fa.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_gemm_vk: bench/bench_gemm_vk.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/bench_moe_vk: bench/bench_moe_vk.cpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/spv/.stamp: $(SHADERS)
	sh $(SRC)/shaders/build.sh $(BUILD)/spv
	@touch $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean hip test-grammar test-device test-sampler

$(BUILD)/hip/%.hsaco: hip/%.hip hip/hipmini.h
	@mkdir -p $(BUILD)/hip
	$(HIPCXX) $(HIP_FLAGS) -o $@ $<

$(BUILD)/hsa_rt.o: $(SRC)/hsa_rt.cpp $(SRC)/hsa_rt.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(HIP_INC) -c $< -o $@

$(BUILD)/bench_gemm: hip/bench_gemm.cpp $(BUILD)/hsa_rt.o $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) hip/bench_gemm.cpp $(BUILD)/hsa_rt.o -o $@ $(HIP_LINK_FLAGS)

$(BUILD)/shi4_fit.o: $(SRC)/shi4_fit.cpp $(SRC)/shi4_fit.hpp $(SRC)/hsa_rt.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/test_fit: hip/test_fit.cpp $(BUILD)/shi4_fit.o $(BUILD)/hsa_rt.o $(BUILD)/hip/fit.hsaco
	$(CXX) $(CXXFLAGS) hip/test_fit.cpp $(BUILD)/shi4_fit.o $(BUILD)/hsa_rt.o -o $@ $(HIP_LINK_FLAGS)

$(BUILD)/make_shi4: tools/make_shi4.cpp $(BUILD)/shi4_fit.o $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/hsa_rt.o $(BUILD)/hip/fit.hsaco $(BUILD)/spv/.stamp
	$(CXX) $(CXXFLAGS) -Ithird_party $(HIP_INC) tools/make_shi4.cpp $(BUILD)/shi4_fit.o $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/hsa_rt.o -o $@ -lvulkan $(HIP_LINK_FLAGS)

$(BUILD)/convert_inkling_shi4: tools/convert_inkling_shi4.cpp $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/spv/.stamp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -Ithird_party tools/convert_inkling_shi4.cpp $(BUILD)/vk_fit.o $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/convert_qwen4_shi4: tools/convert_qwen4_shi4.cpp $(BUILD)/vk_fit.o $(BUILD)/vk.o $(BUILD)/spv/.stamp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -Ithird_party tools/convert_qwen4_shi4.cpp $(BUILD)/vk_fit.o $(BUILD)/vk.o -o $@ -lvulkan

$(BUILD)/test_a4: hip/test_a4.cpp $(BUILD)/hsa_rt.o $(BUILD)/hip/a4.hsaco $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) hip/test_a4.cpp $(BUILD)/hsa_rt.o -o $@ $(HIP_LINK_FLAGS)

$(BUILD)/bench_moe: hip/bench_moe.cpp $(BUILD)/hsa_rt.o $(BUILD)/hip/a4.hsaco $(BUILD)/hip/gemm.hsaco
	$(CXX) $(CXXFLAGS) hip/bench_moe.cpp $(BUILD)/hsa_rt.o -o $@ $(HIP_LINK_FLAGS)

hip: $(BUILD)/bench_gemm $(BUILD)/test_fit $(BUILD)/make_shi4 $(BUILD)/test_a4 $(BUILD)/bench_moe

.PHONY: test-fa-slice test-fa-slice-gpu
$(BUILD)/fa_slice_test: tests/qwen36_fa_slice.cpp $(SRC)/fa_slice.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(SRC) $< -o $@

test-fa-slice: $(BUILD)/fa_slice_test
	$<

$(BUILD)/fa_slice_gpu: tests/qwen36_fa_slice.cpp $(SRC)/fa_slice.hpp $(BUILD)/vk.o
	$(CXX) $(CXXFLAGS) -DTEST_FA_GPU -I$(SRC) $(ENGINE_FLAGS) $< $(BUILD)/vk.o -lvulkan -o $@

test-fa-slice-gpu: $(BUILD)/fa_slice_gpu $(BUILD)/spv/.stamp
	$< $(BUILD)/spv
