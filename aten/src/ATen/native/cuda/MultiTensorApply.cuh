#pragma once
#include <ATen/ceil_div.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#if defined(USE_ROCM)
#include <ATen/record_function.h>
#endif
#include <c10/cuda/CUDAGuard.h>
#include <ATen/native/cuda/Loops.cuh>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <algorithm>
#include <vector>

namespace at::native {

namespace {

static constexpr int64_t kILP = 4;
static constexpr int64_t kChunkSize = 65536;
static constexpr int64_t kBlockSize = 512;

// TODO(crcrpar): Add `n>5` for `low prec params & their higher prec copy`
// TensorListMetadata has to fit within the CUDA kernel launch argument limit.
// While CUDA 12.1, driver version R530+ and Volta+ would work with 32KB, we
// decide to be safe and only swap for CUDA 13+ during compile time. This saves
// binary size and will guarantees 32KB kernel arg space; older versions are
// still limited to 4KB. The 32KB values leave about 250 bytes for the kernel's
// other arguments. Scalar lists are sized for 8-byte scalars at depths 1-2
// (c10::complex<double> has its own table) and for c10::complex<double> at
// depths 3-5.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000 && !defined(USE_ROCM)

static constexpr int32_t depth_to_max_tensors[5] = {1191, 794, 595, 476, 397};
static constexpr int32_t depth_to_max_blocks[5] =
    {2240, 2240, 2240, 2240, 2240};
static constexpr int32_t depth_to_max_tensors_scalarlist[5] =
    {794, 595, 397, 340, 297};
static constexpr int32_t depth_to_max_tensors_scalarlist_of_complex_double[2] =
    {595, 476};
// Fused optimizer metadata also holds state_steps addresses. It keeps the
// previous limits: filling 32KB sped up some long fused AdamW lists and slowed
// others.
static constexpr int32_t depth_to_max_tensors_fused[5] =
    {770, 448, 336, 252, 210};
using block_index_t = uint16_t;

#else

static constexpr int32_t depth_to_max_tensors[5] = {110, 64, 48, 36, 30};
static constexpr int32_t depth_to_max_blocks[5] = {320, 320, 320, 320, 320};
static constexpr int32_t depth_to_max_tensors_scalarlist[5] =
    {96, 64, 48, 36, 30};
static constexpr int32_t depth_to_max_tensors_scalarlist_of_complex_double[2] =
    {72, 60};
static constexpr int32_t depth_to_max_tensors_fused[5] = {110, 64, 48, 36, 30};
using block_index_t = unsigned char;

#endif

template <typename T>
__device__ __forceinline__ bool is_aligned(T* p) {
  return ((uint64_t)p) % (kILP * sizeof(T)) == 0;
}

template <typename T>
__device__ __forceinline__ void load_store(
    T* dst,
    T* src,
    int64_t dst_offset,
    int64_t src_offset) {
  using LT = at::native::memory::aligned_vector<T, kILP>;
  ((LT*)dst)[dst_offset] = ((LT*)src)[src_offset];
}

template <int n>
struct TensorListMetadata {
  static constexpr int32_t max_tensors_per_launch = depth_to_max_tensors[n - 1];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[n - 1];
  const void* addresses[n][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
  int32_t start_tensor_this_launch;
};

template <typename scalar_vals_t, int n>
struct TensorListScalarListMetadata {
  static constexpr int32_t max_tensors_per_launch =
      depth_to_max_tensors_scalarlist[n - 1];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[n - 1];
  const void* addresses[n][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  scalar_vals_t scalar_vals[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
};

// note(mkozuki): `n` of 1&2 violate the limit of cuda kernel argument size
// with `c10::complex<double>`
template <>
struct TensorListScalarListMetadata<c10::complex<double>, 1> {
  static constexpr int32_t max_tensors_per_launch =
      depth_to_max_tensors_scalarlist_of_complex_double[0];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[0];
  const void* addresses[1][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  c10::complex<double> scalar_vals[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
};

template <>
struct TensorListScalarListMetadata<c10::complex<double>, 2> {
  static constexpr int32_t max_tensors_per_launch =
      depth_to_max_tensors_scalarlist_of_complex_double[1];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[1];
  const void* addresses[2][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  c10::complex<double> scalar_vals[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
};

// NOTE(crcrpar): This is a conservative resolution to handle `state_steps`
// whose each element is `at::Tensor` of 1 element representing the number of
// `step`s called so far.
// We're aware this struct overflows the kernel arg limit at n=1 (4244 bytes),
// but our current fused optimizers only instantiate at n>=4 so it's not a
// concern (yet).
template <int n>
struct FusedOptimizerTensorListMetadata {
  static constexpr int32_t max_tensors_per_launch =
      depth_to_max_tensors_fused[n - 1];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[n - 1];
  const void* addresses[n][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  const void* state_steps_addresses[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
  int32_t start_tensor_this_launch;
};

template <typename T, typename U, typename... ArgTypes>
C10_LAUNCH_BOUNDS_1(kBlockSize)
__global__ void multi_tensor_apply_kernel(
    T tensorListMeta,
    U callable,
    ArgTypes... args) {
  // Hand the chunk information to the user-supplied functor to process however
  // it likes.
  callable(kChunkSize, tensorListMeta, args...);
}

inline void record_foreach_mta_launch() {
#if defined(USE_ROCM)
  RECORD_FUNCTION("aten::_foreach_mta_launch", {});
#endif
}

// A block walks its kChunkSize chunk in serial passes of kBlockSize * kILP
// elements, so a list with few chunks leaves most of the GPU idle: one
// 2^20-element tensor is 16 blocks of 32 passes. For such a list, return a
// smaller piece size that gives every SM the same number of blocks: two, or up
// to the kernel's occupancy as the list grows past 16K elements per block.
// Pieces are at least two passes, since smaller ones add host time without
// GPU gain. Callers pass each piece as its own tensor entry, so functors keep
// their compile-time chunk size. Returns kChunkSize when the list already has
// that many chunks or splitting would not change its layout.
inline int64_t multi_tensor_piece_size(
    const std::vector<at::Tensor>& tensors,
    int64_t max_entries,
    const void* kernel) {
  constexpr int64_t kPassSize = kBlockSize * kILP;
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  int64_t target_blocks = std::min<int64_t>(
      prop->multiProcessorCount *
          (prop->maxThreadsPerMultiProcessor / kBlockSize),
      max_entries);
  int64_t numel = 0;
  int64_t max_numel = 0;
  int64_t chunks = 0;
  for (const auto& t : tensors) {
    chunks += at::ceil_div(t.numel(), kChunkSize);
    if (chunks >= target_blocks) {
      return kChunkSize;
    }
    numel += t.numel();
    max_numel = std::max(max_numel, t.numel());
  }
  // Register-heavy functors fit fewer blocks per SM than the thread limit.
  int blocks_per_sm = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, kernel, kBlockSize, 0));
  const int64_t sms = prop->multiProcessorCount;
  const int64_t wave = std::min<int64_t>(sms * blocks_per_sm, max_entries);
  const int64_t target_blocks_per_sm = std::min<int64_t>(
      blocks_per_sm, std::max<int64_t>(2, numel / (sms * 16384)));
  target_blocks = std::min<int64_t>(sms * target_blocks_per_sm, wave);
  if (chunks >= target_blocks) {
    return kChunkSize;
  }
  // Tensors smaller than a piece add entries without adding work, so allow
  // 1/8 more entries than blocks before moving to uneven, larger pieces.
  const int64_t max_entries_split =
      std::min<int64_t>(target_blocks + target_blocks / 8, wave);
  // Binary search, in passes, for the smallest piece within that limit; the
  // entry count never grows with the piece size.
  int64_t lo =
      std::max<int64_t>(2, at::ceil_div(numel, target_blocks * kPassSize));
  const int64_t none = at::ceil_div(std::min(max_numel, kChunkSize), kPassSize);
  int64_t hi = none;
  while (lo < hi) {
    const int64_t mid = (lo + hi) / 2;
    int64_t entries = 0;
    for (const auto& t : tensors) {
      entries += at::ceil_div(t.numel(), mid * kPassSize);
    }
    if (entries <= max_entries_split) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo < none ? lo * kPassSize : kChunkSize;
}

// One tensor's address in each list, advanced to the start of a piece. A list
// whose tensor does not match list 0 elementwise (the 0-D tensors of
// foreach_pointwise_op_0d_tensor1) is read whole by its functor, so its
// address is not advanced.
template <int depth>
struct TensorPieceAddresses {
  const char* base[depth];
  int64_t stride[depth];

  TensorPieceAddresses(
      const std::vector<std::vector<at::Tensor>>& tensor_lists,
      size_t t,
      bool split) {
    for (int d = 0; d < depth; d++) {
      const auto& tensor = tensor_lists[d][t];
      base[d] = static_cast<const char*>(tensor.const_data_ptr());
      stride[d] = split && tensor.numel() == tensor_lists[0][t].numel()
          ? tensor.element_size()
          : 0;
    }
  }

  const void* operator()(int d, int64_t piece_start) const {
    return base[d] + piece_start * stride[d];
  }
};

} // namespace

// multi_tensor_apply enables horizontal fusion across lists of tensors.
// For example, whereas you once had a for-loop of a + b = c, where a, b,
// and c are individual tensors in lists as, bs, and cs, you can now with
// fewer kernel launches compute as + bs = cs.
//
// You can also imagine bs to be a scalar list vs a tensor list.
//
// The function below takes in tensor lists, scalars, and a callable and
// chunks up the computation to launch as few kernels as possible by iterating
// through every "chunk" in every tensor (thus the nested for loops). In the
// simplest case, everything gets bundled into just one kernel launch, but
// due to blocksize constraints, we may need to launch multiple kernels.
// Each kernel launch is defined by one tensorListMeta construct, which we
// use to track and reset the necessary metadata for each launch.
template <int depth, typename scalar_T, typename T, typename... ArgTypes>
void multi_tensor_apply(
    std::vector<std::vector<at::Tensor>>& tensor_lists,
    at::ArrayRef<Scalar> scalars,
    T callable,
    ArgTypes... args) {
  TORCH_CHECK(
      tensor_lists.size() == depth,
      "Number of tensor lists has to match the depth.");
  const size_t n_tensors = tensor_lists[0].size();
  using scalar_vals_t = typename T::opmath_t;
  using metadata_t = TensorListScalarListMetadata<scalar_vals_t, depth>;
  metadata_t tensorListMeta;

  const int64_t piece_size = multi_tensor_piece_size(
      tensor_lists[0],
      metadata_t::max_tensors_per_launch,
      reinterpret_cast<const void*>(
          &multi_tensor_apply_kernel<metadata_t, T, ArgTypes...>));
  int loc_block_info = 0;
  int loc_tensor_info = 0;
  for (size_t t = 0; t < n_tensors; t++) {
    // short-circuit to avoid adding empty tensors to tensorListMeta
    const auto tensor_numel = tensor_lists[0][t].numel();
    if (tensor_numel == 0) {
      continue;
    }
    const auto scalar = scalars[t].to<scalar_T>();
    const TensorPieceAddresses<depth> addresses(
        tensor_lists, t, piece_size < kChunkSize);
    const auto piece_numel =
        piece_size < kChunkSize ? piece_size : tensor_numel;
    for (int64_t piece_start = 0; piece_start < tensor_numel;
         piece_start += piece_numel) {
      const auto numel = std::min(piece_numel, tensor_numel - piece_start);
      tensorListMeta.scalar_vals[loc_tensor_info] = scalar;
      tensorListMeta.numel_for_tensor[loc_tensor_info] = numel;
      for (int d = 0; d < depth; d++) {
        tensorListMeta.addresses[d][loc_tensor_info] =
            addresses(d, piece_start);
      }
      loc_tensor_info++;

      // now we enter [chunking territory].
      // we will launch a kernel when EITHER the blocks get filled up OR
      // the tensors get filled up. There will always be at least one block
      // per tensor since the zero-sized ones will not enter the loop, so
      // the nested forloop within represents iterating through the chunks
      // of a single tensor.
      const auto chunks = numel / kChunkSize + (numel % kChunkSize != 0);
      for (auto chunk = 0; chunk < chunks; chunk++) {
        tensorListMeta.block_to_tensor[loc_block_info] = loc_tensor_info - 1;
        tensorListMeta.block_to_chunk[loc_block_info] = chunk;
        loc_block_info++;

        // a tensor is not considered full unless all its chunks have been
        // processed. Use the metadata struct's own capacities: the
        // c10::complex<double> specializations hold fewer tensors than
        // depth_to_max_tensors_scalarlist to stay within the kernel arg limit.
        const bool tensors_full =
            (loc_tensor_info == metadata_t::max_tensors_per_launch &&
             chunk == chunks - 1);
        const bool blocks_full =
            (loc_block_info == metadata_t::max_blocks_per_launch);

        if (tensors_full || blocks_full) {
          record_foreach_mta_launch();
          multi_tensor_apply_kernel<<<
              loc_block_info,
              kBlockSize,
              0,
              at::cuda::getCurrentCUDAStream()>>>(
              tensorListMeta, callable, args...);
          C10_CUDA_KERNEL_LAUNCH_CHECK();

          // Reset.
          loc_block_info = 0;
          // all chunks have already been handled in the kernel
          if (chunk == chunks - 1) {
            loc_tensor_info = 0;
          } else { // blocks were full and tensor chunks remain
            tensorListMeta.numel_for_tensor[0] =
                tensorListMeta.numel_for_tensor[loc_tensor_info - 1];
            tensorListMeta.scalar_vals[0] =
                tensorListMeta.scalar_vals[loc_tensor_info - 1];
            for (int d = 0; d < depth; d++) {
              tensorListMeta.addresses[d][0] =
                  tensorListMeta.addresses[d][loc_tensor_info - 1];
            }
            loc_tensor_info = 1;
          }
        }
      }
    }
  }

  // note: [finishing what we started]
  // if there's remaining work to be done but the tensors/blocks aren't full
  // yet we are at the end, submit the kernel to do the work!
  if (loc_block_info != 0) {
    record_foreach_mta_launch();
    multi_tensor_apply_kernel<<<
        loc_block_info,
        kBlockSize,
        0,
        at::cuda::getCurrentCUDAStream()>>>(tensorListMeta, callable, args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// Functors that treat an entry as a whole tensor must pass
// split_small_lists = false: the foreach reductions index per-tensor outputs by
// start_tensor_this_launch, and a split tensor takes several entries.
template <
    int depth,
    bool split_small_lists = true,
    typename T,
    typename... ArgTypes>
void multi_tensor_apply(
    std::vector<std::vector<at::Tensor>>& tensor_lists,
    T callable,
    ArgTypes... args) {
  TORCH_CHECK(
      tensor_lists.size() == depth,
      "Number of tensor lists has to match the depth.");
  const size_t n_tensors = tensor_lists[0].size();
  using metadata_t = TensorListMetadata<depth>;
  metadata_t tensorListMeta;
  tensorListMeta.start_tensor_this_launch = 0;

  const int64_t piece_size = split_small_lists
      ? multi_tensor_piece_size(
            tensor_lists[0],
            metadata_t::max_tensors_per_launch,
            reinterpret_cast<const void*>(
                &multi_tensor_apply_kernel<metadata_t, T, ArgTypes...>))
      : kChunkSize;
  int loc_block_info = 0;
  int loc_tensor_info = 0;
  int processed = 0;

  for (size_t t = 0; t < n_tensors; t++) {
    // short-circuit to avoid adding empty tensors to tensorListMeta
    const auto tensor_numel = tensor_lists[0][t].numel();
    if (tensor_numel == 0) {
      continue;
    }
    processed++;
    const TensorPieceAddresses<depth> addresses(
        tensor_lists, t, piece_size < kChunkSize);
    const auto piece_numel =
        piece_size < kChunkSize ? piece_size : tensor_numel;
    for (int64_t piece_start = 0; piece_start < tensor_numel;
         piece_start += piece_numel) {
      const auto numel = std::min(piece_numel, tensor_numel - piece_start);
      tensorListMeta.numel_for_tensor[loc_tensor_info] = numel;
      for (int d = 0; d < depth; d++) {
        tensorListMeta.addresses[d][loc_tensor_info] =
            addresses(d, piece_start);
      }
      loc_tensor_info++;

      // see note: [chunking territory].
      const auto chunks = numel / kChunkSize + (numel % kChunkSize != 0);
      for (auto chunk = 0; chunk < chunks; chunk++) {
        tensorListMeta.block_to_tensor[loc_block_info] = loc_tensor_info - 1;
        tensorListMeta.block_to_chunk[loc_block_info] = chunk;
        loc_block_info++;

        const bool tensors_full =
            (loc_tensor_info == metadata_t::max_tensors_per_launch &&
             chunk == chunks - 1);
        const bool blocks_full =
            (loc_block_info == metadata_t::max_blocks_per_launch);

        if (tensors_full || blocks_full) {
          record_foreach_mta_launch();
          multi_tensor_apply_kernel<<<
              loc_block_info,
              kBlockSize,
              0,
              at::cuda::getCurrentCUDAStream()>>>(
              tensorListMeta, callable, args...);
          C10_CUDA_KERNEL_LAUNCH_CHECK();

          // Reset.
          loc_block_info = 0;
          if (chunk == chunks - 1) {
            loc_tensor_info = 0;
            tensorListMeta.start_tensor_this_launch = processed;
          } else {
            tensorListMeta.numel_for_tensor[0] =
                tensorListMeta.numel_for_tensor[loc_tensor_info - 1];
            for (int d = 0; d < depth; d++) {
              tensorListMeta.addresses[d][0] =
                  tensorListMeta.addresses[d][loc_tensor_info - 1];
            }
            loc_tensor_info = 1;
            tensorListMeta.start_tensor_this_launch = processed - 1;
          }
        }
      }
    }
  }

  // see note: [finishing what we started]
  if (loc_block_info != 0) {
    record_foreach_mta_launch();
    multi_tensor_apply_kernel<<<
        loc_block_info,
        kBlockSize,
        0,
        at::cuda::getCurrentCUDAStream()>>>(tensorListMeta, callable, args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

template <int depth, typename T, typename... ArgTypes>
void multi_tensor_apply_for_fused_optimizer(
    std::vector<std::vector<at::Tensor>>& tensor_lists,
    at::TensorList state_steps,
    T callable,
    ArgTypes... args) {
  TORCH_CHECK(
      tensor_lists.size() == depth,
      "Number of tensor lists has to match the depth");
  const auto num_tensors = tensor_lists[0].size();
  using metadata_t = FusedOptimizerTensorListMetadata<depth>;
  metadata_t tensorListMeta;

  const int64_t piece_size = multi_tensor_piece_size(
      tensor_lists[0],
      metadata_t::max_tensors_per_launch,
      reinterpret_cast<const void*>(
          &multi_tensor_apply_kernel<metadata_t, T, ArgTypes...>));
  int loc_block_info = 0;
  int loc_tensor_info = 0;
  for (const auto& tensor_index : c10::irange(num_tensors)) {
    // short-circuit to avoid adding empty tensors to tensorListMeta
    const auto tensor_numel = tensor_lists[0][tensor_index].numel();
    if (tensor_numel == 0) {
      continue;
    }
    const auto* state_step = state_steps[tensor_index].const_data_ptr();
    const TensorPieceAddresses<depth> addresses(
        tensor_lists, tensor_index, piece_size < kChunkSize);
    const auto piece_numel =
        piece_size < kChunkSize ? piece_size : tensor_numel;
    for (int64_t piece_start = 0; piece_start < tensor_numel;
         piece_start += piece_numel) {
      const auto numel = std::min(piece_numel, tensor_numel - piece_start);
      tensorListMeta.state_steps_addresses[loc_tensor_info] = state_step;
      tensorListMeta.numel_for_tensor[loc_tensor_info] = numel;
      for (const auto& d : c10::irange(depth)) {
        tensorListMeta.addresses[d][loc_tensor_info] =
            addresses(d, piece_start);
      }
      loc_tensor_info++;

      // see above note: [chunking territory]
      const auto chunks = numel / kChunkSize + (numel % kChunkSize != 0);
      TORCH_CHECK(chunks > -1);
      for (const auto& chunk : c10::irange(chunks)) {
        tensorListMeta.block_to_tensor[loc_block_info] = loc_tensor_info - 1;
        tensorListMeta.block_to_chunk[loc_block_info] = chunk;
        loc_block_info++;

        const auto tensor_full =
            (loc_tensor_info == metadata_t::max_tensors_per_launch &&
             chunk == chunks - 1);
        const auto blocks_full =
            loc_block_info == metadata_t::max_blocks_per_launch;

        if (tensor_full || blocks_full) {
          record_foreach_mta_launch();
          multi_tensor_apply_kernel<<<
              loc_block_info,
              kBlockSize,
              0,
              at::cuda::getCurrentCUDAStream()>>>(
              tensorListMeta, callable, args...);
          C10_CUDA_KERNEL_LAUNCH_CHECK();

          // Reset.
          loc_block_info = 0;
          if (chunk == chunks - 1) {
            loc_tensor_info = 0;
          } else {
            tensorListMeta.numel_for_tensor[0] =
                tensorListMeta.numel_for_tensor[loc_tensor_info - 1];
            tensorListMeta.state_steps_addresses[0] =
                tensorListMeta.state_steps_addresses[loc_tensor_info - 1];
            for (const auto& d : c10::irange(depth)) {
              tensorListMeta.addresses[d][0] =
                  tensorListMeta.addresses[d][loc_tensor_info - 1];
            }
            loc_tensor_info = 1;
          }
        }
      }
    }
  }

  // see above note: [finishing what we've started]
  if (loc_block_info != 0) {
    record_foreach_mta_launch();
    multi_tensor_apply_kernel<<<
        loc_block_info,
        kBlockSize,
        0,
        at::cuda::getCurrentCUDAStream()>>>(tensorListMeta, callable, args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

} // namespace at::native
