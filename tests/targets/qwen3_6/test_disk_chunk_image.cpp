// Unit tests for the disk-tier chunk image validation
// (src/targets/qwen3_6/impl/runtime/disk_chunk_image.h): the self-describing payload
// round-trip and the data-level geometry gate that keeps a shape-mismatched image from ever
// reaching the page import path (the 503-storm failure mode: a geometry-mismatched image thrown
// from import_page_prefix, uncontained, latched the whole executor).
//
// The validation is self-contained (host-side types + the disk store): this test compiles the
// store source directly and links no library, the same pattern as test_disk_kv_store.cpp.

#include "targets/qwen3_6/impl/runtime/disk_chunk_image.h"

#include "core/disk_kv_store.h"

#include <filesystem>
#include <iostream>
#include <vector>

namespace {

namespace q36d = ninfer::targets::qwen3_6::detail;
using ninfer::DiskKVIdentity;
using ninfer::DiskKVStore;
using ninfer::DiskKVStoreOptions;

int failures = 0;

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            ++failures;                                                        \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " << #condition \
                      << std::endl;                                            \
        }                                                                      \
    } while (0)

std::filesystem::path test_dir(const char* name) {
    const auto dir = std::filesystem::temp_directory_path() /
        ("ninfer_disk_chunk_image_test_" + std::to_string(::getpid()) + "_" + name);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

// Fills a chunk in place: PrefixKVChunk is not copyable/movable (it carries the sticky
// demoted atomic), so the helper takes an out parameter.
void make_chunk(q36d::PrefixKVChunk& chunk, std::uint32_t first_page, std::uint32_t pages,
                std::uint32_t backend_pages, std::uint64_t tag, std::uint32_t device_count,
                std::size_t text_page_bytes, std::size_t backend_page_bytes) {
    chunk.first_page    = first_page;
    chunk.pages         = pages;
    chunk.backend_pages = backend_pages;
    chunk.disk_identity = DiskKVIdentity{tag, tag ^ 0x9E3779B97F4A7C15ULL, 42, first_page + pages};
    for (std::uint32_t rank = 0; rank < device_count; ++rank) {
        chunk.text[rank].assign(std::size_t(pages) * text_page_bytes, std::byte{rank});
        chunk.backend[rank].assign(std::size_t(backend_pages) * backend_page_bytes,
                                   std::byte{rank + 1});
    }
}

std::unique_ptr<DiskKVStore> open_store(const std::filesystem::path& dir, std::string& error) {
    std::unique_ptr<DiskKVStore> store;
    const auto status = DiskKVStore::open(dir, 1, 1024, 8 * 4096, store,
                                          DiskKVStoreOptions{});
    if (!status.ok) { error = status.error; }
    return store;
}

// A valid round-trip: serialize -> store -> load_disk_chunk_image yields a byte-identical,
// geometry-valid image; the empty-image predicate distinguishes it from the zero-initialized
// image of a chunk the loader did not observe demoted.
void test_round_trip() {
    constexpr std::uint32_t kDeviceCount         = 2;
    constexpr std::size_t kTextPageBytes         = 100;
    constexpr std::size_t kBackendPageBytes      = 50;
    const auto dir  = test_dir("round_trip");
    std::string error;
    auto store = open_store(dir, error);
    CHECK(store != nullptr);
    if (!store) { std::cerr << "  (store open failed: " << error << ")\n"; return; }

    q36d::PrefixKVChunk chunk;
    make_chunk(chunk, 0, 2, 1, 0xA11CE, kDeviceCount, kTextPageBytes,
               kBackendPageBytes);
    CHECK(store->write(chunk.disk_identity,
                       q36d::serialize_disk_chunk_payload(chunk, kDeviceCount)));

    q36d::DiskChunkImage image;
    CHECK(q36d::load_disk_chunk_image(store.get(), chunk, kDeviceCount, kTextPageBytes,
                                      kBackendPageBytes, image));
    for (std::uint32_t rank = 0; rank < kDeviceCount; ++rank) {
        CHECK(image.text[rank] == chunk.text[rank]);
        CHECK(image.backend[rank] == chunk.backend[rank]);
    }
    CHECK(q36d::disk_chunk_image_geometry_ok(image, chunk, kDeviceCount, kTextPageBytes,
                                             kBackendPageBytes));
    CHECK(!q36d::disk_chunk_image_empty(image));
    CHECK(q36d::disk_chunk_image_empty(q36d::DiskChunkImage{}));
}

// The poisoning scenario the 503-storm post-mortage hypothesized: a payload of the WRONG shape
// resident under a chunk's identity (an identity-mapping skew, or a torn write that survives the
// store's own CRC gate). To exercise the GEOMETRY gate specifically (not the store's own
// payload-length check), the foreign payload keeps the SAME per-plane byte total as the chunk
// but a different page split: the store's read SUCCEEDS (identity + CRC match, payload fits the
// expected-size buffer), the payload deserializes, yet the per-rank plane sizes do not match the
// chunk's page counts -- so the load MUST report a data-level fault and the caller falls back to
// a full recompute instead of feeding the image to import_page_prefix.
void test_geometry_mismatch_rejected() {
    constexpr std::uint32_t kDeviceCount     = 2;
    constexpr std::size_t kTextPageBytes     = 100;
    constexpr std::size_t kBackendPageBytes  = 50;
    const auto dir  = test_dir("geometry_mismatch");
    std::string error;
    auto store = open_store(dir, error);
    CHECK(store != nullptr);
    if (!store) { std::cerr << "  (store open failed: " << error << ")\n"; return; }

    // chunk: 2 text pages + 1 backend page = 2*100 + 1*50 = 250 bytes per rank.
    q36d::PrefixKVChunk chunk;
    make_chunk(chunk, 64, 2, 1, 0xBEEF, kDeviceCount, kTextPageBytes,
               kBackendPageBytes);
    // foreign: 1 text page + 3 backend pages = 1*100 + 3*50 = 250 bytes per rank. SAME total,
    // different split -- so the serialized payload is byte-for-byte the same SIZE as the chunk's
    // own, the store read fits, and only the geometry gate can distinguish the two.
    q36d::PrefixKVChunk foreign;
    make_chunk(foreign, 64, 1, 3, 0xBEEF, kDeviceCount, kTextPageBytes,
               kBackendPageBytes);
    foreign.disk_identity = chunk.disk_identity; // the skew: same identity, different geometry
    const auto foreign_payload = q36d::serialize_disk_chunk_payload(foreign, kDeviceCount);
    CHECK(store->write(chunk.disk_identity, foreign_payload));

    q36d::DiskChunkImage image;
    CHECK(!q36d::load_disk_chunk_image(store.get(), chunk, kDeviceCount, kTextPageBytes,
                                       kBackendPageBytes, image));
    // The geometry gate is the specific reason: the store's own read SUCCEEDS (identity and CRC
    // match the foreign payload, and it fits the expected-size buffer), the payload deserializes,
    // but the planes do not match the chunk's page counts.
    q36d::DiskChunkImage deserialized;
    CHECK(q36d::deserialize_disk_chunk_payload(foreign_payload, kDeviceCount, deserialized));
    CHECK(!q36d::disk_chunk_image_geometry_ok(deserialized, chunk, kDeviceCount, kTextPageBytes,
                                              kBackendPageBytes));
}

// A missing identity is a data-level fault (the store dropped the slot, or it was never
// written): the load reports false, the caller falls back to a full recompute.
void test_missing_identity() {
    constexpr std::uint32_t kDeviceCount     = 2;
    constexpr std::size_t kTextPageBytes     = 100;
    constexpr std::size_t kBackendPageBytes  = 50;
    const auto dir  = test_dir("missing");
    std::string error;
    auto store = open_store(dir, error);
    CHECK(store != nullptr);
    if (!store) { std::cerr << "  (store open failed: " << error << ")\n"; return; }

    q36d::PrefixKVChunk chunk;
    make_chunk(chunk, 0, 2, 1, 0xDEAD, kDeviceCount, kTextPageBytes,
               kBackendPageBytes);
    q36d::DiskChunkImage image;
    CHECK(!q36d::load_disk_chunk_image(store.get(), chunk, kDeviceCount, kTextPageBytes,
                                       kBackendPageBytes, image));
    // A null store (disk tier off) reports the same data-level fault.
    CHECK(!q36d::load_disk_chunk_image(nullptr, chunk, kDeviceCount, kTextPageBytes,
                                       kBackendPageBytes, image));
}

// The self-describing payload must be consumed EXACTLY: a truncated buffer (a torn read short
// of the expected size) is rejected, and so is one with trailing bytes. This is what keeps a
// short store payload from masquerading as a complete image.
void test_deserializer_exact_consumption() {
    constexpr std::uint32_t kDeviceCount     = 2;
    constexpr std::size_t kTextPageBytes     = 100;
    constexpr std::size_t kBackendPageBytes  = 50;
    q36d::PrefixKVChunk chunk;
    make_chunk(chunk, 0, 2, 1, 0xF00D, kDeviceCount, kTextPageBytes,
               kBackendPageBytes);
    const auto payload = q36d::serialize_disk_chunk_payload(chunk, kDeviceCount);

    q36d::DiskChunkImage image;
    CHECK(q36d::deserialize_disk_chunk_payload(payload, kDeviceCount, image));
    // Truncated: drop the last four bytes (the final backend length field) -> rejected.
    std::vector<std::byte> truncated(payload.begin(), payload.end() - 4);
    CHECK(!q36d::deserialize_disk_chunk_payload(truncated, kDeviceCount, image));
    // The full-consumption gate: a buffer with trailing zero bytes (a short payload padded to
    // the caller's expected size) must NOT deserialize as a complete image.
    std::vector<std::byte> padded(payload);
    padded.insert(padded.end(), 8, std::byte{0});
    CHECK(!q36d::deserialize_disk_chunk_payload(padded, kDeviceCount, image));
    // A wrong rank count is rejected.
    CHECK(!q36d::deserialize_disk_chunk_payload(payload, kDeviceCount + 1, image));
}

} // namespace

int main() {
    test_round_trip();
    test_geometry_mismatch_rejected();
    test_missing_identity();
    test_deserializer_exact_consumption();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}