#include "ops/launcher/gqa_attention_qpn_volta.h"

#ifdef NINFER_VOLTA_BUILD
#include "core/device.h"
#include "ops/kernel/gqa_attention_decode_i8_qpn_verify_volta.cuh"
#include "ops/kernel/gqa_attention_decode_i8_qpn_verify5_volta.cuh"
#include "ops/kernel/gqa_attention_decode_i8_qpn_volta.cuh"
#include "ops/kernel/gqa_attention_nvfp4_g16_codec.cuh"
#include "ops/kernel/gqa_attention_k8v4_codec.cuh"
#include "ops/launcher/kernel_attr_once.h"

namespace ninfer::ops::detail {

template <typename KvCodec>
void gqa_attention_single_qpn_volta_launch(
    const Tensor& q, const __nv_bfloat16* new_k, const __nv_bfloat16* new_v,
    const Tensor& positions, float scale, PagedKVBatchLayerView cache,
    const GqaSmallTInvocation& invocation, std::int32_t logical_capacity,
    bool long_profile, std::int32_t splits, Tensor& partial_acc, Tensor& partial_m,
    Tensor& partial_l, cudaStream_t stream) {
    const auto launch = [&]<typename Geometry, bool MultiBatch, bool Masked, typename CacheInput>(CacheInput input) {
        const auto profile = [&]<bool LongProfile>() {
            gqa_attention_single_qpn_volta_partial_i8_kernel<Geometry, MultiBatch, Masked, CacheInput, LongProfile, KvCodec>
                <<<dim3(Geometry::KVHeads, splits, invocation.batch_size), 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), input,
                    static_cast<const std::int32_t*>(positions.data),
                    static_cast<KvCodec::Code*>(cache.k_pages.data),
                    static_cast<KvCodec::Code*>(cache.v_pages.data),
                    static_cast<KvCodec::KScale*>(cache.k_scale_pages.data),
                    static_cast<KvCodec::VScale*>(cache.v_scale_pages.data),
                    static_cast<const std::int32_t*>(cache.block_tables.data),
                    invocation.valid_columns == nullptr ? nullptr
                        : static_cast<const std::int32_t*>(invocation.valid_columns->data),
                    invocation.table_rows == nullptr ? nullptr
                        : static_cast<const std::int32_t*>(invocation.table_rows->data),
                    cache.block_tables.ne[0], invocation.full_width, invocation.column_begin,
                    logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
                    static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
        };
        if (long_profile) { profile.template operator()<true>(); }
        else { profile.template operator()<false>(); }
        CUDA_CHECK(cudaGetLastError());
    };
    const auto dispatch_geometry = [&]<typename Geometry, typename CacheInput>(CacheInput input) {
        if (invocation.batch_size == 1) {
            if (invocation.valid_columns != nullptr) {
                launch.template operator()<Geometry, false, true>(input);
            } else {
                launch.template operator()<Geometry, false, false>(input);
            }
        } else if (invocation.valid_columns != nullptr) {
            launch.template operator()<Geometry, true, true>(input);
        } else {
            launch.template operator()<Geometry, true, false>(input);
        }
    };
    const auto dispatch = [&]<typename CacheInput>(CacheInput input) {
        if (q.ne[1] == Gqa27Tp4Geometry::QHeads) {
            dispatch_geometry.template operator()<Gqa27Tp4Geometry>(input);
        } else {
            dispatch_geometry.template operator()<Gqa27Tp2Geometry>(input);
        }
    };
    if (new_k != nullptr) { dispatch(GqaAppendInput{new_k, new_v}); }
    else { dispatch(GqaCachedInput{}); }
}

// QPN launch helpers, at namespace scope as ordinary function templates. nvcc (CUDA 12.8)
// deduces a by-value __global__ kernel pointer through the auto parameter of a nested generic
// lambda only for some codec kernel signatures (I8G64/Fp8G64); for KvNvfp4G16/KvK8V4 the CUDA
// frontend reports an unknown-type deduction failure, and an explicit <class> template list on
// the generic lambda is equally unreliable in this context. Ordinary function templates (deduced
// by the host compiler) are reliable for every codec.
//
// The ported verify5 kernel appends a trailing selected_column parameter that a CUDA <<<>>>
// launch does not default (the C++ default argument is not used by the launch syntax), so the
// verify5 helper carries that argument explicitly (nullptr except for the Selected
// specialization).
template <typename Geometry, typename KvCodec, typename CacheInput, typename Kernel, typename Partial>
void gqa_qpn_volta_issue_kernel(Kernel kernel, Partial* partial, int dynamic_bytes,
                               const Tensor& q, CacheInput input, const Tensor& positions,
                               float scale, PagedKVBatchLayerView cache,
                               const GqaSmallTInvocation& invocation, std::int32_t logical_capacity,
                               std::int32_t splits, Tensor& partial_m, Tensor& partial_l,
                               cudaStream_t stream) {
    if (dynamic_bytes != 0) {
        ensure_func_attr_per_device(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    dynamic_bytes);
    }
    kernel<<<dim3(Geometry::KVHeads, splits, invocation.batch_size), 256, dynamic_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), input,
        static_cast<const std::int32_t*>(positions.data),
        static_cast<KvCodec::Code*>(cache.k_pages.data),
        static_cast<KvCodec::Code*>(cache.v_pages.data),
        static_cast<KvCodec::KScale*>(cache.k_scale_pages.data),
        static_cast<KvCodec::VScale*>(cache.v_scale_pages.data),
        static_cast<const std::int32_t*>(cache.block_tables.data),
        invocation.valid_columns == nullptr ? nullptr
            : static_cast<const std::int32_t*>(invocation.valid_columns->data),
        invocation.table_rows == nullptr ? nullptr
            : static_cast<const std::int32_t*>(invocation.table_rows->data),
        cache.block_tables.ne[0], invocation.full_width, invocation.column_begin,
        logical_capacity, scale, partial,
        static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
}

template <typename Geometry, typename KvCodec, typename CacheInput, typename Kernel, typename Partial>
void gqa_qpn_volta_issue5_kernel(Kernel kernel, Partial* partial, int dynamic_bytes,
                                 const std::int32_t* selected_column, const Tensor& q,
                                 CacheInput input, const Tensor& positions, float scale,
                                 PagedKVBatchLayerView cache, const GqaSmallTInvocation& invocation,
                                 std::int32_t logical_capacity, std::int32_t splits,
                                 Tensor& partial_m, Tensor& partial_l, cudaStream_t stream) {
    if (dynamic_bytes != 0) {
        ensure_func_attr_per_device(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    dynamic_bytes);
    }
    kernel<<<dim3(Geometry::KVHeads, splits, invocation.batch_size), 256, dynamic_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), input,
        static_cast<const std::int32_t*>(positions.data),
        static_cast<KvCodec::Code*>(cache.k_pages.data),
        static_cast<KvCodec::Code*>(cache.v_pages.data),
        static_cast<KvCodec::KScale*>(cache.k_scale_pages.data),
        static_cast<KvCodec::VScale*>(cache.v_scale_pages.data),
        static_cast<const std::int32_t*>(cache.block_tables.data),
        invocation.valid_columns == nullptr ? nullptr
            : static_cast<const std::int32_t*>(invocation.valid_columns->data),
        invocation.table_rows == nullptr ? nullptr
            : static_cast<const std::int32_t*>(invocation.table_rows->data),
        cache.block_tables.ne[0], invocation.full_width, invocation.column_begin,
        logical_capacity, scale, partial,
        static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
        selected_column);
}

template <typename KvCodec>
void gqa_attention_verify_qpn_volta_launch(
    const Tensor& q, const __nv_bfloat16* new_k, const __nv_bfloat16* new_v,
    const Tensor& positions, float scale, PagedKVBatchLayerView cache,
    const GqaSmallTInvocation& invocation, std::int32_t logical_capacity,
    std::int32_t splits, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    cudaStream_t stream) {
    const auto launch = [&]<typename Geometry, bool MultiBatch, bool Masked, typename CacheInput>(CacheInput input) {
        auto* partial = static_cast<__nv_bfloat16*>(partial_acc.data);
        if (invocation.width == 5) {
            // TP4 (QHeads==6) instantiation tree: the ported upstream verify5 specialization set
            // (selected-column / long-single / short-single-tile / narrow-single / FP32-partial),
            // all on the codec-generic kernel with KvCodec=KvI8G64. TP2 (QHeads==12) keeps the
            // plain instantiation below, bit-identical to the pre-port path.
            if constexpr (Geometry::QHeads == 6 && !MultiBatch) {
                if constexpr (Masked && CacheInput::writes_cache) {
                    if (invocation.selected_column != nullptr) {
                        gqa_qpn_volta_issue5_kernel<Geometry, KvCodec, CacheInput>(
                              gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                                  Geometry, false, true, CacheInput, false, false, true, true,
                                  false, 5, false, KvCodec>,
                              partial, 0,
                              static_cast<const std::int32_t*>(invocation.selected_column->data),
                              q, input, positions, scale, cache, invocation, logical_capacity,
                              splits, partial_m, partial_l, stream);
                        CUDA_CHECK(cudaGetLastError());
                        return;
                    }
                }
                if (logical_capacity > 65536) {
                    gqa_qpn_volta_issue5_kernel<Geometry, KvCodec, CacheInput>(
                              gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                                  Geometry, false, Masked, CacheInput, false, false, true,
                                  false, false, 5, false, KvCodec>,
                          partial, 0, nullptr, q, input, positions, scale, cache, invocation,
                          logical_capacity, splits, partial_m, partial_l, stream);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
                if (logical_capacity <= 16390) {
                    if (logical_capacity <= 4096 && splits <= 128 &&
                        invocation.column_begin == 0) {
                        gqa_qpn_volta_issue5_kernel<Geometry, KvCodec, CacheInput>(
                                  gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                                      Geometry, false, Masked, CacheInput, false, true, false,
                                      false, true, 5, true, KvCodec>,
                              partial, 0, nullptr, q, input, positions, scale, cache, invocation,
                              logical_capacity, splits, partial_m, partial_l, stream);
                        CUDA_CHECK(cudaGetLastError());
                        return;
                    }
                    gqa_qpn_volta_issue5_kernel<Geometry, KvCodec, CacheInput>(
                              gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                                  Geometry, false, Masked, CacheInput, false, true, false,
                                  false, true, 5, false, KvCodec>,
                          partial, 0, nullptr, q, input, positions, scale, cache, invocation,
                          logical_capacity, splits, partial_m, partial_l, stream);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            if constexpr (Geometry::QHeads == 6 && MultiBatch) {
                if (partial_acc.dtype == DType::FP32) {
                    gqa_qpn_volta_issue5_kernel<Geometry, KvCodec, CacheInput>(
                              gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                                  Geometry, MultiBatch, Masked, CacheInput, true, true, false,
                                  false, false, 5, false, KvCodec>,
                          static_cast<float*>(partial_acc.data), 0, nullptr, q, input, positions,
                          scale, cache, invocation, logical_capacity, splits, partial_m,
                          partial_l, stream);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            gqa_qpn_volta_issue5_kernel<Geometry, KvCodec, CacheInput>(
                  gqa_attention_verify5_qpn_volta_partial_i8_kernel<Geometry, MultiBatch,
                                                                   Masked, CacheInput, false,
                                                                   false, false, false, false,
                                                                   5, false, KvCodec>,
                  partial, 0, nullptr, q, input, positions, scale, cache, invocation,
                  logical_capacity, splits, partial_m, partial_l, stream);
        } else if (invocation.width == 6) {
            if constexpr (Geometry::QHeads == 6 && !MultiBatch) {
                if (logical_capacity <= 4096) {
                    gqa_qpn_volta_issue5_kernel<Geometry, KvCodec, CacheInput>(
                              gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                                  Geometry, false, Masked, CacheInput, false, true, false,
                                  false, true, 6, false, KvCodec>,
                          partial, 0, nullptr, q, input, positions, scale, cache, invocation,
                          logical_capacity, splits, partial_m, partial_l, stream);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            gqa_qpn_volta_issue_kernel<Geometry, KvCodec, CacheInput>(
                  gqa_attention_verify_qpn_volta_partial_i8_kernel<Geometry, MultiBatch, Masked,
                                                                   CacheInput, KvCodec, 6>,
                  partial, kGqaVerifyQpnDynamicBytes<Geometry, 6>, q, input, positions, scale,
                  cache, invocation, logical_capacity, splits, partial_m, partial_l, stream);
        } else if constexpr (Geometry::QHeads == 12) {
            if (invocation.width == 7) {
                gqa_qpn_volta_issue_kernel<Geometry, KvCodec, CacheInput>(
                      gqa_attention_verify_qpn_volta_partial_i8_kernel<Geometry, MultiBatch, Masked,
                                                                       CacheInput, KvCodec, 7>,
                      partial, kGqaVerifyQpnDynamicBytes<Geometry, 7>, q, input, positions, scale,
                      cache, invocation, logical_capacity, splits, partial_m, partial_l, stream);
            } else if (invocation.width == 8) {
                gqa_qpn_volta_issue_kernel<Geometry, KvCodec, CacheInput>(
                      gqa_attention_verify_qpn_volta_partial_i8_kernel<Geometry, MultiBatch, Masked,
                                                                       CacheInput, KvCodec, 8>,
                      partial, kGqaVerifyQpnDynamicBytes<Geometry, 8>, q, input, positions, scale,
                      cache, invocation, logical_capacity, splits, partial_m, partial_l, stream);
            } else {
                throw std::invalid_argument("unsupported QPN verifier width");
            }
        } else {
            throw std::invalid_argument("unsupported QPN verifier geometry/width");
        }
        CUDA_CHECK(cudaGetLastError());
    };
    const auto dispatch_geometry = [&]<typename Geometry, typename CacheInput>(CacheInput input) {
        if (invocation.batch_size == 1) {
            if (invocation.valid_columns != nullptr) {
                launch.template operator()<Geometry, false, true>(input);
            } else {
                launch.template operator()<Geometry, false, false>(input);
            }
        } else if (invocation.valid_columns != nullptr) {
            launch.template operator()<Geometry, true, true>(input);
        } else {
            launch.template operator()<Geometry, true, false>(input);
        }
    };
    const auto dispatch = [&]<typename CacheInput>(CacheInput input) {
        if (q.ne[1] == Gqa27Tp4Geometry::QHeads) {
            dispatch_geometry.template operator()<Gqa27Tp4Geometry>(input);
        } else {
            dispatch_geometry.template operator()<Gqa27Tp2Geometry>(input);
        }
    };
    if (new_k != nullptr) {
        dispatch(GqaAppendInput{new_k, new_v});
    } else {
        dispatch(GqaCachedInput{});
    }
}

// The QPN long-context launchers are codec-generic and are called from a DIFFERENT translation
// unit (gqa_attention_decode.cu's small-T path), so their concrete specializations must be emitted
// here explicitly. INT8 and FP8 share the same kernel body, differing only in the group-64 codec
// (int8 codes vs E4M3 codes with an FP16 abs-max scale); NVFP4 uses the group-16 E2M1/E4M3 codec.
template void gqa_attention_single_qpn_volta_launch<KvI8G64>(
    const Tensor&, const __nv_bfloat16*, const __nv_bfloat16*, const Tensor&, float,
    PagedKVBatchLayerView, const GqaSmallTInvocation&, std::int32_t, bool, std::int32_t,
    Tensor&, Tensor&, Tensor&, cudaStream_t);
template void gqa_attention_single_qpn_volta_launch<KvFp8G64>(
    const Tensor&, const __nv_bfloat16*, const __nv_bfloat16*, const Tensor&, float,
    PagedKVBatchLayerView, const GqaSmallTInvocation&, std::int32_t, bool, std::int32_t,
    Tensor&, Tensor&, Tensor&, cudaStream_t);
template void gqa_attention_single_qpn_volta_launch<KvNvfp4G16>(
    const Tensor&, const __nv_bfloat16*, const __nv_bfloat16*, const Tensor&, float,
    PagedKVBatchLayerView, const GqaSmallTInvocation&, std::int32_t, bool, std::int32_t,
    Tensor&, Tensor&, Tensor&, cudaStream_t);
template void gqa_attention_single_qpn_volta_launch<KvK8V4>(
    const Tensor&, const __nv_bfloat16*, const __nv_bfloat16*, const Tensor&, float,
    PagedKVBatchLayerView, const GqaSmallTInvocation&, std::int32_t, bool, std::int32_t,
    Tensor&, Tensor&, Tensor&, cudaStream_t);
template void gqa_attention_verify_qpn_volta_launch<KvI8G64>(
    const Tensor&, const __nv_bfloat16*, const __nv_bfloat16*, const Tensor&, float,
    PagedKVBatchLayerView, const GqaSmallTInvocation&, std::int32_t, std::int32_t,
    Tensor&, Tensor&, Tensor&, cudaStream_t);
template void gqa_attention_verify_qpn_volta_launch<KvFp8G64>(
    const Tensor&, const __nv_bfloat16*, const __nv_bfloat16*, const Tensor&, float,
    PagedKVBatchLayerView, const GqaSmallTInvocation&, std::int32_t, std::int32_t,
    Tensor&, Tensor&, Tensor&, cudaStream_t);
template void gqa_attention_verify_qpn_volta_launch<KvNvfp4G16>(
    const Tensor&, const __nv_bfloat16*, const __nv_bfloat16*, const Tensor&, float,
    PagedKVBatchLayerView, const GqaSmallTInvocation&, std::int32_t, std::int32_t,
    Tensor&, Tensor&, Tensor&, cudaStream_t);
template void gqa_attention_verify_qpn_volta_launch<KvK8V4>(
    const Tensor&, const __nv_bfloat16*, const __nv_bfloat16*, const Tensor&, float,
    PagedKVBatchLayerView, const GqaSmallTInvocation&, std::int32_t, std::int32_t,
    Tensor&, Tensor&, Tensor&, cudaStream_t);

} // namespace ninfer::ops::detail
#endif
