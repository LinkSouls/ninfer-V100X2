// Qwen3.6-27B GDN *chunked* (prefill) recurrence micro-benchmark.
//
// Fills the p12b 0.3 measurement gap: every existing gdn_* bench caps at width 16 (the
// decode/MTP snapshot domain), so the prefill-scale (T=256) chunked GDN time -- which dominates
// the 48/64 GDN layers -- was unmeasured. This times ops::gated_delta_net (the single-sequence
// chunked entry used by TextContext::gdn_mix in the Prefill phase) at real 27B geometry
// (Hq=16, Hv=48, head_dim=128) across a T sweep, so the GDN-recurrence share of a prefill step
// (r) can be weighted against the batchable GEMM (2.9x) and the serial wide attention (~1.2-1.5x)
// to bound the deep-pass (batched-GEMM + serial attention/GDN) end-to-end speedup.
//
// Examples:
//   ./build/bench/ninfer_gdn_prefill_chunk_bench
//   ./build/bench/ninfer_gdn_prefill_chunk_bench --t-sweep 128,256,512,1024 --repeat 100

#include "ninfer/ops/gated_delta_net.h"
#include "core/device.h"
#include "ninfer_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace ninfer;

namespace {

// 27B GDN geometry (src/targets/qwen3_6_27b/impl/config.h).
constexpr std::int32_t kHeadDim    = 128;
constexpr std::int32_t kQkHeads    = 16;  // gdn_key_heads
constexpr std::int32_t kValueHeads = 48;  // gdn_value_heads
constexpr float kGdnScale          = 0.08838834764831845F; // 1 / sqrt(128)
constexpr std::size_t kDefaultFlushBytes = 256ULL << 20;

struct Options {
    std::vector<std::int32_t> t_sweep{128, 256, 512, 1024};
    int warmup       = 5;
    int repeat       = 100;
    std::size_t flush_bytes = kDefaultFlushBytes;
};

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto next = [&](const char* label) -> std::string_view {
            if (++i >= argc) { throw std::invalid_argument(std::string("missing ") + label); }
            return argv[i];
        };
        if (arg == "--t-sweep") {
            options.t_sweep.clear();
            std::string_view raw = next("--t-sweep value");
            std::size_t begin    = 0;
            while (begin < raw.size()) {
                const std::size_t end = raw.find(',', begin);
                const std::string token(
                    raw.substr(begin, end == std::string_view::npos ? raw.size() - begin : end - begin));
                const long value = std::stol(token);
                if (value <= 0) { throw std::invalid_argument("--t-sweep values must be positive"); }
                options.t_sweep.push_back(static_cast<std::int32_t>(value));
                if (end == std::string_view::npos) { break; }
                begin = end + 1;
            }
            if (options.t_sweep.empty()) { throw std::invalid_argument("--t-sweep must not be empty"); }
        } else if (arg == "--warmup") {
            options.warmup = std::stoi(std::string(next("--warmup value")));
        } else if (arg == "--repeat") {
            options.repeat = std::stoi(std::string(next("--repeat value")));
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    if (options.warmup < 0 || options.repeat <= 0) {
        throw std::invalid_argument("--warmup must be nonnegative and --repeat positive");
    }
    return options;
}

// One chunked-GDN recurrence for `tokens` at the 27B geometry, timed via a captured CUDA graph
// (device events bracket each replay; a 256 MiB L2 flush precedes every measured replay).
struct Case {
    DeviceBuffer q, k, v, out, g, beta, state, flush_target;
    WorkspaceArena workspace;
    explicit Case(std::int32_t max_tokens)
        : q(bench::make_bf16(static_cast<std::size_t>(kHeadDim) * kQkHeads * max_tokens)),
          k(bench::make_bf16(static_cast<std::size_t>(kHeadDim) * kQkHeads * max_tokens)),
          v(bench::make_bf16(static_cast<std::size_t>(kHeadDim) * kValueHeads * max_tokens)),
          out(bench::make_bf16(static_cast<std::size_t>(kHeadDim) * kValueHeads * max_tokens)),
          g(DeviceBuffer(static_cast<std::size_t>(kValueHeads) * max_tokens * sizeof(float))),
          beta(DeviceBuffer(static_cast<std::size_t>(kValueHeads) * max_tokens * sizeof(float))),
          state(DeviceBuffer(static_cast<std::size_t>(kHeadDim) * kHeadDim * kValueHeads *
                            sizeof(float))),
          workspace(static_cast<std::uint32_t>(ops::gated_delta_net_workspace_capacity_bytes(
              kQkHeads, kValueHeads, /*normalize_qk=*/true, 1, max_tokens))) {}

    bench::ColdTiming run(std::int32_t tokens, DeviceBuffer& flush, cudaStream_t stream,
                          int warmup, int repeat) {
        Tensor q_t(q.p, DType::BF16, {kHeadDim, kQkHeads, tokens});
        Tensor k_t(k.p, DType::BF16, {kHeadDim, kQkHeads, tokens});
        Tensor v_t(v.p, DType::BF16, {kHeadDim, kValueHeads, tokens});
        Tensor out_t(out.p, DType::BF16, {kHeadDim, kValueHeads, tokens});
        Tensor g_t(g.p, DType::FP32, {kValueHeads, tokens});
        Tensor beta_t(beta.p, DType::FP32, {kValueHeads, tokens});
        Tensor state_t(state.p, DType::FP32, {kHeadDim, kHeadDim, kValueHeads});
        const auto body = [&](cudaStream_t s) {
            ops::gated_delta_net(q_t, k_t, v_t, g_t, beta_t, kGdnScale, /*normalize_qk=*/true,
                                 workspace, state_t, out_t, s);
        };
        body(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        bench::TimedGraph graph;
        graph.capture(stream, body);
        return bench::measure_cold_graph(graph, flush, stream, warmup, repeat);
    }
};

} // namespace

int main(int argc, char** argv) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    try {
        const Options options = parse_options(argc, argv);
        const std::int32_t max_tokens =
            *std::max_element(options.t_sweep.begin(), options.t_sweep.end());
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        Case case_(max_tokens);
        DeviceBuffer flush(options.flush_bytes);
        std::printf("ninfer_gdn_prefill_chunk_bench  (27B GDN: Hq=%d Hv=%d head_dim=%d, chunked "
                    "prefill recurrence)\n",
                    kQkHeads, kValueHeads, kHeadDim);
        std::printf("%8s %14s %14s %14s\n", "T", "median_us", "min_us", "p95_us");
        for (const std::int32_t tokens : options.t_sweep) {
            const bench::ColdTiming t = case_.run(tokens, flush, stream, options.warmup, options.repeat);
            std::printf("%8d %14.3f %14.3f %14.3f\n", tokens, t.median_us, t.min_us, t.p95_us);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer_gdn_prefill_chunk_bench: %s\n", error.what());
        return 1;
    }
}