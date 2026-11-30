#include "targets/qwen3_6/impl/runtime/instance.h"
#include "targets/qwen3_6/impl/runtime/program.h"

#include "targets/qwen3_6/impl/runtime/schedule.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::qwen3_6::detail::NINFER_QWEN36_RUNTIME_NS {
namespace {

void validate_sampling(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F) {
        throw std::invalid_argument("top_p must be in [0,1]");
    }
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F) {
        throw std::invalid_argument("min_p must be in [0,1]");
    }
}

ops::SamplingConfig translate_sampling(const ResolvedSamplingParameters& source) {
    ops::SamplingConfig out;
    out.temperature       = source.temperature;
    out.top_k             = source.top_k;
    out.top_p             = source.top_p;
    out.min_p             = source.min_p;
    out.presence_penalty  = source.presence_penalty;
    out.frequency_penalty = source.frequency_penalty;
    out.seed              = source.seed;
    out.token_counts      = nullptr;
    return out;
}

std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    return 1U + (tokens - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

std::uint64_t projected_service_work(const runtime::RequestPlanSummary& summary,
                                     std::uint32_t reuse_base, std::uint32_t prefill_chunk,
                                     std::size_t prefill_splits) noexcept {
    const std::uint32_t suffix = summary.prompt_tokens - reuse_base;
    const std::uint64_t prefill_units =
        suffix == 0
            ? 1ULL
            : 1ULL + (static_cast<std::uint64_t>(suffix) - 1ULL) / prefill_chunk + prefill_splits;
    const std::uint64_t decode_units =
        summary.effective_output_tokens == 0 ? 0ULL : summary.effective_output_tokens - 1ULL;
    return prefill_units + decode_units;
}

} // namespace

RequestBasePlan
ProgramImplCore::plan_request_base(const PreparedPromptData& prompt,
                                   const runtime::ResolvedExecutionOptions& options) {
    if (prompt.token_ids.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    if (prompt.token_ids.size() > capacity) {
        throw std::invalid_argument("prompt exceeds configured context capacity");
    }
    if (prompt.token_ids.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("prompt token count exceeds uint32");
    }
    for (const TokenId id : prompt.token_ids) {
        if (id < 0 || id >= TextConfig::token_domain) {
            throw std::invalid_argument("prompt contains token outside the 248077-token domain");
        }
    }
    if (prompt.token_types.size() != prompt.token_ids.size() ||
        prompt.positions.size() != 3ULL * prompt.token_ids.size()) {
        throw std::invalid_argument("prepared prompt token metadata has an invalid shape");
    }
    if (prompt.has_media() != !prompt.media_payloads.empty() ||
        prompt.media_payloads.size() != prompt.vision_items.size()) {
        throw std::invalid_argument("prepared prompt media payload is incomplete");
    }
    for (std::size_t i = 0; i < prompt.media_payloads.size(); ++i) {
        if (!prompt.media_payloads[i] ||
            prompt.media_payloads[i]->patch_elements !=
                prompt.vision_items[i].patch_count * kPreparedVisionPatchFeatures) {
            throw std::invalid_argument("prepared prompt media item payload has an invalid shape");
        }
    }
    if (prompt.has_media() && !vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    validate_sampling(options.sampling);

    auto base                             = std::make_unique<RequestBasePlanImpl>();
    base->summary.prompt_tokens           = static_cast<std::uint32_t>(prompt.token_ids.size());
    base->summary.requested_output_tokens = options.requested_output_tokens;
    std::uint32_t request_capacity = capacity;
    const bool resident_vision = prompt.has_media() && ram_kv.gpu_tokens != 0;
    if (resident_vision) {
        // Sparse retrieval currently inverts Text1D RoPE. Keep every multimodal
        // token in the dense resident set, including temporary MTP lookahead.
        request_capacity = std::min(capacity, RamKvOptions::dense_vision_limit(prefill_chunk, draft_window));
        if (base->summary.prompt_tokens > request_capacity) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "multimodal prompt exceeds the RAM-KV dense window of " +
                                   std::to_string(request_capacity) + " tokens");
        }
    }
    const std::uint32_t capacity_output = request_capacity - base->summary.prompt_tokens + 1U;
    base->summary.effective_output_tokens =
        std::min(options.requested_output_tokens, capacity_output);
    base->summary.effective_limit_reason = options.requested_output_tokens <= capacity_output
                                               ? FinishReason::OutputLimit
                                               : FinishReason::ContextCapacity;
    base->summary.transient_alignment    = 1;
    base->summary.transient_bytes        = 0;
    base->sampling                       = translate_sampling(options.sampling);
    base->allow_prefix_reuse             = options.allow_prefix_reuse && !resident_vision;
    base->capture_prefix_checkpoints = options.allow_prefix_reuse && prompt.identity.reusable &&
        !prompt.has_media() && ram_kv.gpu_tokens == 0 &&
        speculative_backend_ != SpeculativeBackend::DFlash &&
        prefix_checkpoint_bytes() <= kPrefixCheckpointBudget / max_concurrency;
    const std::uint32_t reserved_context_tokens =
        base->summary.prompt_tokens + (base->summary.effective_output_tokens == 0
                                           ? 0U
                                           : base->summary.effective_output_tokens - 1U);
    base->text_kv_page_entitlement = pages_for_tokens(reserved_context_tokens);
    if (speculative_backend_ == SpeculativeBackend::Mtp) {
        const std::uint32_t mtp_tokens    = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            capacity, static_cast<std::uint64_t>(reserved_context_tokens) + draft_window - 1ULL));
        base->backend_kv_page_entitlement = pages_for_tokens(mtp_tokens);
    } else if (speculative_backend_ == SpeculativeBackend::DFlash && backend_kv_cache() != nullptr) {
        base->backend_kv_page_entitlement = pages_for_tokens(reserved_context_tokens);
    }
    if (ram_kv.gpu_tokens != 0) {
        base->text_kv_page_entitlement = pages_for_tokens(ram_kv.gpu_tokens);
        base->backend_kv_page_entitlement = decoder->mtp_cache() != nullptr
            ? std::min(decoder->mtp_cache()->pool().page_group_count() / max_concurrency,
                       pages_for_tokens(capacity)) : 0U;
    }
    base->summary.admission = runtime::AdmissionResources{
        .active_lanes     = 1,
        .main_kv_pages    = base->text_kv_page_entitlement,
        .backend_kv_pages = base->backend_kv_page_entitlement,
    };
    if (prompt.has_media()) {
        auto control =
            std::make_shared<qwen3_6::VisionControl>(qwen3_6::build_vision_control(prompt));
        std::size_t max_merged     = 0;
        std::uint32_t previous_end = 0;
        for (const qwen3_6::VisionItemControl& item : control->items) {
            if (item.scatter_indices.empty()) {
                throw std::invalid_argument("vision item has no Text consumer columns");
            }
            const auto first = static_cast<std::uint32_t>(item.scatter_indices.front());
            const auto last  = static_cast<std::uint32_t>(item.scatter_indices.back());
            const std::uint32_t begin =
                speculative_backend_ == SpeculativeBackend::Mtp && first != 0 ? first - 1 : first;
            const std::uint32_t end = last + 1;
            if (begin < previous_end) {
                throw std::invalid_argument("vision item consumer spans overlap");
            }
            if (end > base->summary.prompt_tokens) {
                throw std::invalid_argument("vision item consumer span exceeds prompt");
            }
            if (model.features.vision_device == VisionDevice::Gpu &&
                schedule::VisionContext::workspace_bytes(item) > work.capacity()) {
                throw std::invalid_argument("vision item exceeds the Program workspace envelope");
            }
            previous_end = end;
            max_merged   = std::max(max_merged, item.merged_count);
        }
        base->vision_transient_bytes = schedule::VisionContext::output_transient_bytes(max_merged);
        base->vision_control         = std::move(control);
    }

    if (prompt.identity.rewrite_checkpoint) {
        const RewriteCheckpointSpec candidate = *prompt.identity.rewrite_checkpoint;
        if (candidate.frontier == 0 || candidate.frontier > base->summary.prompt_tokens) {
            throw std::invalid_argument(
                "rewrite checkpoint frontier must lie at or inside the prompt frontier");
        }
        base->rewrite_checkpoint = candidate;
    }
    const std::size_t cold_prefill_splits =
        (base->capture_prefix_checkpoints ? 1ULL : 0ULL) +
        (base->vision_control != nullptr ? base->vision_control->items.size() : 0ULL) +
        (base->rewrite_checkpoint &&
                 base->rewrite_checkpoint->frontier < base->summary.prompt_tokens
             ? 1ULL
             : 0ULL);
    base->summary.service_work_quanta =
        projected_service_work(base->summary, 0, prefill_chunk, cold_prefill_splits);
    return RequestBasePlan(std::move(base));
}

RequestPlan ProgramImplCore::plan_request_for_lane(std::uint32_t lane,
                                                   const PreparedPromptData& prompt,
                                                   const RequestBasePlan& base_plan) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    reap_disk_demotions();
    const RequestControl& request = requests[lane];
    const SequenceState& sequence = sequences[lane];
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        throw std::logic_error("cannot plan a request while Program is active or pending");
    }
    if (base_plan.impl_ == nullptr) { throw std::logic_error("request base plan is empty"); }
    const RequestBasePlanImpl& base = *base_plan.impl_;

    auto plan                         = std::make_unique<RequestPlanImpl>();
    plan->summary                     = base.summary;
    plan->sampling                    = base.sampling;
    plan->text_kv_page_entitlement    = base.text_kv_page_entitlement;
    plan->backend_kv_page_entitlement = base.backend_kv_page_entitlement;
    plan->capture_prefix_checkpoints = base.capture_prefix_checkpoints;

    if (base.allow_prefix_reuse && prompt.identity.reusable && sequence.retained) {
        const bool dflash_append_ready =
            speculative_backend_ != SpeculativeBackend::DFlash ||
            sequence.dflash_context_frontier == sequence.execution_frontier;
        if (sequence.execution_frontier != 0 && dflash_append_ready &&
            qwen3_6::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                            sequence.execution_frontier)) {
            plan->reuse      = ReusePath::AppendAtFrontier;
            plan->reuse_base = sequence.execution_frontier;
        } else if (sequence.rewrite_checkpoint.valid && sequence.rewrite_checkpoint.frontier != 0 &&
                   sequence.rewrite_checkpoint.frontier <= prompt.token_ids.size() &&
                   qwen3_6::detail::prefix_matches(prompt, sequence.ledger,
                                                   sequence.prefix_identity,
                                                   sequence.rewrite_checkpoint.frontier)) {
            plan->reuse      = restore_path(sequence.rewrite_checkpoint.kind);
            plan->reuse_base = sequence.rewrite_checkpoint.frontier;
        }
        // A shorter/edited prompt can still claim any retained complete state image.
        // Prefer the longest matching frontier, not the checkpoint's original purpose.
        if (!prompt.has_media() && ram_kv.gpu_tokens == 0 &&
            speculative_backend_ != SpeculativeBackend::DFlash) {
            for (const auto& checkpoint : sequence.prefix_checkpoints) {
                if (checkpoint.frontier > plan->reuse_base &&
                    qwen3_6::detail::prefix_matches(prompt, sequence.ledger,
                                                   sequence.prefix_identity, checkpoint.frontier)) {
                    plan->reuse = ReusePath::RestorePrefixCheckpoint;
                    plan->reuse_base = checkpoint.frontier;
                }
            }
        }
    }

    if (base.capture_prefix_checkpoints && prefix_cache_tokens != 0) {
        // A completed sibling lane can seed a private continuation without sharing
        // writable GPU pages. Archive only a sibling that improves this plan.
        for (auto& sibling : sequences) {
            if (&sibling == &sequence || !sibling.retained || !sibling.history_enabled) { continue; }
            const auto matches = [&](std::uint32_t frontier) {
                return frontier > plan->reuse_base &&
                       qwen3_6::detail::prefix_matches(prompt, sibling.ledger,
                                                      sibling.prefix_identity, frontier);
            };
            if (matches(sibling.execution_frontier) ||
                std::any_of(sibling.prefix_checkpoints.begin(), sibling.prefix_checkpoints.end(),
                    [&](const auto& checkpoint) { return matches(checkpoint.frontier); })) {
                archive_prefix(sibling);
            }
        }
        for (const auto& archive : prefix_history) {
            // Disk tier: a branch carrying demoted chunks is restorable only up to the frontier
            // at which every chunk is present in the store; a checkpoint past that frontier would
            // demand pages that are gone, so it is not a valid match target.
            const bool has_demoted = std::any_of(archive->chunks.begin(), archive->chunks.end(),
                [](const auto& chunk) { return chunk->demoted.load(std::memory_order_relaxed); });
            const std::uint32_t recoverable_pages =
                (disk_kv_store != nullptr && has_demoted)
                    ? disk_recoverable_frontier(*archive, disk_kv_store.get())
                    : std::numeric_limits<std::uint32_t>::max();
            for (const auto& checkpoint : archive->checkpoints) {
                const std::uint32_t checkpoint_pages =
                    checkpoint.frontier == 0 ? 0
                                             : 1 + (checkpoint.frontier - 1) / kPagedKVPageSize;
                if (checkpoint.frontier > plan->reuse_base &&
                    checkpoint_pages <= recoverable_pages &&
                    qwen3_6::detail::prefix_matches(prompt, archive->ledger, archive->identity,
                                                   checkpoint.frontier)) {
                    plan->archived_prefix = std::make_shared<ArchivedPrefix>(*archive);
                    plan->reuse = ReusePath::RestorePrefixCheckpoint;
                    plan->reuse_base = checkpoint.frontier;
                    // Refresh the archived branch itself, not the plan's snapshot copy: only the
                    // archive's own stamp orders eviction.
                    touch_archived_prefix(*archive);
                }
            }
        }
        // Cross-restart cold restore: when no in-memory branch matched and the disk tier is
        // enabled, re-derive the content-identity chain from the re-issued prompt's token ledger
        // and restore from the disk stores (KV chunks + GDN endpoint). It only participates on a
        // memory miss, so the common memory-hit path is untouched. build_disk_cold_restore_spec
        // returns nullptr (full recompute fallback) when the KV chain is not fully recoverable to
        // the full-prompt frontier or the GDN endpoint is absent.
        if (plan->archived_prefix == nullptr && disk_kv_store != nullptr &&
            !prompt.token_ids.empty()) {
            plan->archived_prefix = build_disk_cold_restore_spec(
                prompt, prompt.token_ids.data(), prompt.token_ids.size());
            if (plan->archived_prefix != nullptr) {
                plan->reuse      = ReusePath::RestorePrefixCheckpoint;
                plan->reuse_base = static_cast<std::uint32_t>(prompt.token_ids.size());
            }
        }
    }

    // Resident-lane reuse (AppendAtFrontier or a lane prefix checkpoint) shadows archived branches
    // that hold the same content, so no plan selects them and their recency stamp would stay at
    // zero -- indistinguishable from a never-used branch. Backfill the stamp of every archived
    // branch whose content prefix still matches the prompt up to the reused frontier. This only
    // reorders eviction; it changes no reuse decision.
    if (plan->reuse != ReusePath::FullReset && plan->reuse_base != 0) {
        for (auto& archive : prefix_history) {
            const bool shadowed = std::any_of(
                archive->checkpoints.begin(), archive->checkpoints.end(),
                [&](const auto& checkpoint) {
                    return checkpoint.frontier <= plan->reuse_base &&
                           qwen3_6::detail::prefix_matches(prompt, archive->ledger, archive->identity,
                                                          checkpoint.frontier);
                });
            if (shadowed) { touch_archived_prefix(*archive); }
        }
    }

    if (speculative_backend_ == SpeculativeBackend::Mtp) {
        const bool append_ready =
            plan->reuse == ReusePath::AppendAtFrontier && sequence.tail_hidden_valid &&
            decoder->mtp_cache() != nullptr &&
            (plan->reuse_base == 0 || sequence.mtp_kv_valid >= plan->reuse_base - 1);
        const bool checkpoint_ready = (is_rewrite_checkpoint_restore(plan->reuse) ||
                                       plan->reuse == ReusePath::RestorePrefixCheckpoint) &&
                                      decoder->mtp_cache() != nullptr && plan->reuse_base != 0 &&
                                      (plan->archived_prefix ? plan->archived_prefix->mtp_valid : sequence.mtp_kv_valid) >=
                                          plan->reuse_base - 1;
        if (plan->reuse != ReusePath::FullReset && !append_ready && !checkpoint_ready) {
            plan->reuse      = ReusePath::FullReset;
            plan->reuse_base = 0;
            plan->archived_prefix.reset();
        }
    }

    if (is_rewrite_checkpoint_restore(plan->reuse) &&
        speculative_backend_ == SpeculativeBackend::DFlash &&
        (!dflash || !sequence.kv ||
         dflash->full.has_value() != sequence.kv->backend.has_value() ||
         sequence.dflash_context_frontier < plan->reuse_base)) {
        plan->reuse      = ReusePath::FullReset;
        plan->reuse_base = 0;
    }

    const std::optional<RewriteCheckpointSpec>& desired = base.rewrite_checkpoint;
    const bool existing_checkpoint_matches =
        desired && !plan->archived_prefix && plan->reuse != ReusePath::FullReset && sequence.rewrite_checkpoint.valid &&
        sequence.rewrite_checkpoint.frontier == desired->frontier &&
        qwen3_6::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                        desired->frontier);
    if (!desired) {
        plan->rewrite_checkpoint_action = RewriteCheckpointAction::Drop;
    } else if (existing_checkpoint_matches) {
        plan->rewrite_checkpoint_action = sequence.rewrite_checkpoint.kind == desired->kind
                                              ? RewriteCheckpointAction::KeepExisting
                                              : RewriteCheckpointAction::ReclassifyExisting;
    } else if (desired->frontier > plan->reuse_base) {
        plan->rewrite_checkpoint_action  = RewriteCheckpointAction::CaptureNew;
        plan->rewrite_checkpoint_capture = desired;
    } else {
        // The selected continuation state is already past the desired boundary. It remains a
        // valid hit; do not replay an otherwise reusable prefix merely to materialize an older
        // auxiliary snapshot. A later request can still use the checkpoint currently retained.
        plan->rewrite_checkpoint_action = RewriteCheckpointAction::DeferCapture;
    }

    plan->summary.reusable_prompt_tokens = plan->reuse_base;
    if (speculative_backend_ == SpeculativeBackend::Mtp) {
        if (plan->reuse == ReusePath::FullReset) {
            plan->prepare_mtp = true;
        } else if (plan->reuse == ReusePath::AppendAtFrontier) {
            plan->prepare_mtp = true;
            plan->mtp_bridge  = plan->reuse_base < plan->summary.prompt_tokens
                                    ? MtpBridgeMode::BeforeSuffix
                                    : MtpBridgeMode::AfterExactHit;
        } else if (is_rewrite_checkpoint_restore(plan->reuse) ||
                   plan->reuse == ReusePath::RestorePrefixCheckpoint) {
            plan->prepare_mtp = true;
            plan->mtp_bridge  = plan->reuse_base < plan->summary.prompt_tokens
                                    ? MtpBridgeMode::BeforeSuffix
                                    : MtpBridgeMode::AfterExactHit;
        }
    }

    if (base.vision_control != nullptr) {
        VisionPrefillPlan vision;
        vision.control = base.vision_control;
        vision.uses.reserve(base.vision_control->items.size());
        for (std::size_t index = 0; index < base.vision_control->items.size(); ++index) {
            const qwen3_6::VisionItemControl& item = base.vision_control->items[index];
            const auto first          = static_cast<std::uint32_t>(item.scatter_indices.front());
            const auto last           = static_cast<std::uint32_t>(item.scatter_indices.back());
            const std::uint32_t begin = plan->prepare_mtp && first != 0 ? first - 1 : first;
            const std::uint32_t end   = last + 1;
            if (end <= plan->reuse_base) { continue; }
            vision.uses.push_back(VisionUseSpan{begin, end, static_cast<std::uint32_t>(index)});
        }
        if (!vision.uses.empty()) {
            plan->summary.transient_alignment = 256;
            plan->summary.transient_bytes     = base.vision_transient_bytes;
            plan->vision                      = std::move(vision);
        }
    }

    const std::size_t prefill_splits =
        (plan->capture_prefix_checkpoints ? 1ULL : 0ULL) +
        (plan->vision ? plan->vision->uses.size() : 0ULL) +
        (plan->rewrite_checkpoint_capture &&
                 plan->rewrite_checkpoint_capture->frontier < plan->summary.prompt_tokens
             ? 1ULL
             : 0ULL);
    // A disk-restorable checkpoint may fall back to a full recompute at execution time (a demoted
    // chunk read can fail: missing, torn, CRC/identity mismatch, or the demotion write not yet
    // complete). The service-work projection is fixed at plan time, so project the WORST case for
    // such a plan (reuse_base = 0, i.e. a full prefill); a successful restore then simply does less
    // work than projected. Host-resident restores cannot fail, so they keep the tight projection.
    const bool disk_restore_planned = plan->archived_prefix != nullptr &&
        std::any_of(plan->archived_prefix->chunks.begin(), plan->archived_prefix->chunks.end(),
            [](const auto& chunk) { return chunk->demoted.load(std::memory_order_relaxed); });
    const std::uint32_t projected_reuse_base =
        disk_restore_planned ? 0 : plan->reuse_base;
    plan->summary.service_work_quanta =
        projected_service_work(plan->summary, projected_reuse_base, prefill_chunk, prefill_splits);
    // The executor reserves prefill execution resources from this flag: a disk-restore plan may
    // fall back to a full (multi-step) prefill, so it must retain the prefill lane even when it
    // projects no suffix (reusable == prompt), matching the worst-case projection above.
    plan->summary.may_degrade_to_full_prefill = disk_restore_planned;
    // Prefetch the demoted-chunk images this disk restore will need, off the plan/serve path, so
    // the restore read (load_disk_restore_images) is served from the bounded cache instead of
    // issuing a disk read per chunk. Non-blocking: a full queue or a disabled cache is a no-op and
    // the restore falls back to on-demand disk reads. The plan thread is the only submitter.
    if (disk_restore_planned) {
        submit_disk_restore_prefetch(*plan->archived_prefix, plan->reuse_base);
    }
    return RequestPlan(std::move(plan));
}

} // namespace ninfer::targets::qwen3_6::detail::NINFER_QWEN36_RUNTIME_NS
