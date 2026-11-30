#pragma once
// Disk-tier chunk images: the host-side per-rank payload of one archived KV chunk, its
// self-describing serialization, and the data-level validation every restored image must pass
// before it may reach the page import path.
//
// This header is deliberately free of the heavy Program/instance headers: the chunk image is a
// host-side value, and its validation is unit-tested against the disk store without a device.

#include "core/device.h"
#include "core/disk_kv_store.h"

#include <atomic>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::qwen3_6::detail {

// Immutable host chunks form a persistent prefix tree. Descendants share only complete
// chunks restored from this exact lineage; numerically recomputed prefixes never alias.
struct PrefixKVChunk {
    std::uint32_t first_page = 0;
    std::uint32_t backend_pages = 0;
    std::uint32_t pages = 0;
    // Mutable only for the disk tier: chunks are shared through const handles, and the demotion
    // worker releases the host payload (swap-with-empty) once the durable disk write succeeds.
    // No other path mutates these vectors after archival.
    mutable std::array<std::vector<std::byte>, kMaximumExecutionDevices> text;
    mutable std::array<std::vector<std::byte>, kMaximumExecutionDevices> backend;
    // Content identity for the optional disk tier: rolling (lo,hi) digest over the licensed
    // ledger prefix up to this chunk's page-tail, the program tag, and the page-tail frontier
    // (first_page + pages). Two chunks with equal identities carry equal payload bytes.
    DiskKVIdentity disk_identity;
    // Disk-tier demotion marker: set (by the demotion worker, through the const shared handle)
    // once the chunk's payload is durably in the disk store and the host vectors above have
    // been released. A demoted chunk is restored by reading its identity back from the store.
    mutable std::atomic<bool> demoted = false;
};

// Decoded disk-tier image of one demoted chunk: the per-rank text/backend payload in exactly the
// shape of PrefixKVChunk's host vectors, imported through the same import_page_prefix path.
struct DiskChunkImage {
    std::array<std::vector<std::byte>, kMaximumExecutionDevices> text;
    std::array<std::vector<std::byte>, kMaximumExecutionDevices> backend;
};

// Disk-tier chunk payload: a little-endian self-describing image of the chunk's per-rank
// text/backend vectors (the first `device_count` ranks only):
//   u32 rank_count | per rank: u32 text_len | text | u32 backend_len | backend
// The exact shape restore imports per rank through import_page_prefix.
inline std::vector<std::byte> serialize_disk_chunk_payload(const PrefixKVChunk& chunk,
                                                           std::uint32_t device_count) {
    const auto put_u32 = [](std::vector<std::byte>& out, std::uint32_t value) {
        out.push_back(std::byte{static_cast<std::uint8_t>(value)});
        out.push_back(std::byte{static_cast<std::uint8_t>(value >> 8)});
        out.push_back(std::byte{static_cast<std::uint8_t>(value >> 16)});
        out.push_back(std::byte{static_cast<std::uint8_t>(value >> 24)});
    };
    std::vector<std::byte> out;
    put_u32(out, device_count);
    for (std::uint32_t rank = 0; rank < device_count; ++rank) {
        put_u32(out, static_cast<std::uint32_t>(chunk.text[rank].size()));
        out.insert(out.end(), chunk.text[rank].begin(), chunk.text[rank].end());
        put_u32(out, static_cast<std::uint32_t>(chunk.backend[rank].size()));
        out.insert(out.end(), chunk.backend[rank].begin(), chunk.backend[rank].end());
    }
    return out;
}

inline bool deserialize_disk_chunk_payload(std::span<const std::byte> payload,
                                           std::uint32_t device_count, DiskChunkImage& out) {
    const auto get_u32 = [](std::span<const std::byte> in, std::size_t& offset,
                            std::uint32_t& value) {
        if (offset + 4 > in.size()) { return false; }
        value = static_cast<std::uint32_t>(in[offset]) |
                static_cast<std::uint32_t>(in[offset + 1]) << 8 |
                static_cast<std::uint32_t>(in[offset + 2]) << 16 |
                static_cast<std::uint32_t>(in[offset + 3]) << 24;
        offset += 4;
        return true;
    };
    std::size_t offset = 0;
    std::uint32_t rank_count = 0;
    if (!get_u32(payload, offset, rank_count) || rank_count != device_count) { return false; }
    out = DiskChunkImage{};
    for (std::uint32_t rank = 0; rank < device_count; ++rank) {
        std::uint32_t length = 0;
        if (!get_u32(payload, offset, length) || offset + length > payload.size()) { return false; }
        const auto text_span = payload.subspan(offset, length);
        out.text[rank].assign(text_span.begin(), text_span.end());
        offset += length;
        if (!get_u32(payload, offset, length) || offset + length > payload.size()) { return false; }
        const auto backend_span = payload.subspan(offset, length);
        out.backend[rank].assign(backend_span.begin(), backend_span.end());
        offset += length;
    }
    return offset == payload.size();
}

// A restored chunk image is geometrically valid only when every per-rank plane carries exactly
// the bytes the chunk's page counts imply. The archive capture sizes each plane by
// snapshot_bytes(pages) == pages * (per-plane bytes / page groups), and the program's slot and
// buffer sizing uses the same per-page sum, so the expected plane sizes are:
//   text[rank]     == chunk.pages         * text_page_bytes
//   backend[rank]  == chunk.backend_pages * backend_page_bytes
// A short, empty, or long plane is a data-level fault: the image must NOT reach
// import_page_prefix, whose geometry gate would throw exactly where the executor cannot
// contain it (the 503-storm failure mode).
inline bool disk_chunk_image_geometry_ok(const DiskChunkImage& image, const PrefixKVChunk& chunk,
                                         std::uint32_t device_count, std::size_t text_page_bytes,
                                         std::size_t backend_page_bytes) noexcept {
    for (std::uint32_t rank = 0; rank < device_count; ++rank) {
        if (image.text[rank].size() != std::size_t(chunk.pages) * text_page_bytes) {
            return false;
        }
        if (image.backend[rank].size() !=
            std::size_t(chunk.backend_pages) * backend_page_bytes) {
            return false;
        }
    }
    return true;
}

// True when no rank's text plane carries bytes: the zero-initialized image of a chunk whose
// demotion was not observed by the loader (load_disk_restore_images leaves such a slot
// untouched). A covered chunk's valid image always has non-empty text planes (pages >= 1).
inline bool disk_chunk_image_empty(const DiskChunkImage& image) noexcept {
    for (const auto& plane : image.text) {
        if (!plane.empty()) { return false; }
    }
    return true;
}

// Reads one demoted chunk's image back from the disk store and validates it at the data level:
// the store's own identity/CRC gate, the self-describing payload shape, and the chunk's page
// geometry. Any failure is a data-level fault (the store drops only the failed slot; every
// other identity stays intact and restorable) reported as false, so the caller falls back to a
// a full recompute. A null store (disk tier off) reports false; no chunk is ever demoted while
// the tier is off, so that path is not reached in practice.
inline bool load_disk_chunk_image(DiskKVStore* store, const PrefixKVChunk& chunk,
                                  std::uint32_t device_count, std::size_t text_page_bytes,
                                  std::size_t backend_page_bytes, DiskChunkImage& out) {
    if (store == nullptr) { return false; }
    // The disk payload is the FULL chunk (demotion granularity); the restore import slices the
    // covered page prefix out of it, exactly as it does for host images.
    const std::size_t expected = 4 + std::size_t(device_count) *
        (8 + std::size_t(chunk.pages) * text_page_bytes +
         std::size_t(chunk.backend_pages) * backend_page_bytes);
    std::vector<std::byte> buffer(expected);
    store->advise_read(chunk.disk_identity);
    if (!store->read(chunk.disk_identity, buffer)) { return false; }
    if (!deserialize_disk_chunk_payload(buffer, device_count, out)) { return false; }
    return disk_chunk_image_geometry_ok(out, chunk, device_count, text_page_bytes,
                                        backend_page_bytes);
}

} // namespace ninfer::targets::qwen3_6::detail