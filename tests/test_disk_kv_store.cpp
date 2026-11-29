// Independent unit tests for the self-contained disk KV store (src/core/disk_kv_store.{h,cpp}).
// The module has no CUDA and no engine-type dependencies; this test compiles the module source
// directly and links no library, which proves that property.

#include "core/disk_kv_store.h"
#include "core/disk_kv_digest.h"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <thread>
#include <vector>
#include <chrono>
#include <string>

namespace {

int failures = 0;

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            ++failures;                                                        \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " << #condition \
                      << std::endl;                                            \
        }                                                                      \
    } while (0)

using ninfer::DiskKVIdentity;
using ninfer::DiskKVStore;
using ninfer::DiskKVStoreOptions;

DiskKVIdentity make_id(std::uint64_t lo, std::uint32_t frontier = 1) {
    return DiskKVIdentity{lo, lo ^ 0x9E3779B97F4A7C15ULL, 42, frontier};
}

std::vector<std::byte> make_payload(std::uint64_t seed, std::size_t size) {
    std::vector<std::byte> payload(size);
    std::uint64_t state = seed == 0 ? 0x8E3C297D43B2B2B7ULL : seed;
    for (auto& byte : payload) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        byte = static_cast<std::byte>(state & 0xFFu);
    }
    return payload;
}

std::filesystem::path test_dir(const char* name) {
    const auto dir =
        std::filesystem::temp_directory_path() /
        ("ninfer_disk_kv_test_" + std::to_string(::getpid()) + "_" + name);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

std::filesystem::path data_file(const std::filesystem::path& dir) { return dir / "ninfer_disk_kv.dat"; }
std::filesystem::path index_file(const std::filesystem::path& dir) { return dir / "ninfer_disk_kv.idx"; }
std::filesystem::path meta_file(const std::filesystem::path& dir) { return dir / "ninfer_disk_kv.meta"; }

// Reads the 24-byte meta file (u32 magic | u32 kv_format | u64 slot_size | u64 slot_count,
// little-endian) so capacity-adoption tests can assert the persisted geometry.
struct MetaInfo {
    std::uint32_t kv_format = 0;
    std::size_t slot_size   = 0;
    std::size_t slot_count  = 0;
    bool ok                 = false;
};

MetaInfo read_meta_file(const std::filesystem::path& dir) {
    MetaInfo info;
    std::ifstream in(meta_file(dir), std::ios::binary);
    unsigned char buf[24];
    if (in.read(reinterpret_cast<char*>(buf), sizeof(buf)) &&
        in.gcount() == static_cast<std::streamsize>(sizeof(buf))) {
        const auto u32 = [&](int off) {
            return std::uint32_t(buf[off]) | std::uint32_t(buf[off + 1]) << 8 |
                   std::uint32_t(buf[off + 2]) << 16 | std::uint32_t(buf[off + 3]) << 24;
        };
        const auto u64 = [&](int off) {
            std::uint64_t v = 0;
            for (int i = 7; i >= 0; --i) { v = (v << 8) | buf[off + i]; }
            return v;
        };
        info.kv_format = u32(4);
        info.slot_size  = u64(8);
        info.slot_count = u64(16);
        info.ok         = true;
    }
    return info;
}

// Reads a whole file into a string (binary). Used to capture the on-disk index bytes so a
// stale-index reopen test can restore the lagging index over the exact close-time one.
bool read_whole_file_bytes(const std::filesystem::path& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { return false; }
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

std::unique_ptr<DiskKVStore> open_store(const std::filesystem::path& dir, std::uint32_t format,
                                        std::size_t payload, std::size_t capacity, std::string& error) {
    std::unique_ptr<DiskKVStore> store;
    const auto status = DiskKVStore::open(dir, format, payload, capacity, store);
    error = status.error;
    return status.ok ? std::move(store) : nullptr;
}

std::unique_ptr<DiskKVStore> open_store_opts(const std::filesystem::path& dir, std::uint32_t format,
                                             std::size_t payload, std::size_t capacity,
                                             const DiskKVStoreOptions& options, std::string& error) {
    std::unique_ptr<DiskKVStore> store;
    const auto status = DiskKVStore::open(dir, format, payload, capacity, store, options);
    error = status.error;
    return status.ok ? std::move(store) : nullptr;
}

void test_round_trip() {
    const auto dir = test_dir("round_trip");
    std::string error;
    auto store = open_store(dir, 1, 100 * 1024, 4 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }
    CHECK(store->slot_size() % 4096 == 0);
    CHECK(store->slot_size() >= 48 + 100 * 1024);

    std::vector<DiskKVIdentity> ids = {make_id(1), make_id(2, 65), make_id(3, 128)};
    std::vector<std::vector<std::byte>> payloads;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        payloads.push_back(make_payload(i + 1, 100 * 1024 + static_cast<std::size_t>(i)));
        CHECK(store->write(ids[i], {payloads[i].data(), payloads[i].size()}));
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
        CHECK(store->contains(ids[i]));
        auto readback = payloads[i];
        CHECK(store->read(ids[i], {readback.data(), readback.size()}));
        CHECK(readback == payloads[i]);
    }
    CHECK(!store->contains(make_id(99)));
}

void test_crc_mismatch() {
    const auto dir = test_dir("crc");
    std::string error;
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    // Exactly two slots: slots are taken from the end, so id_a -> slot 1, id_b -> slot 0.
    auto store = open_store(dir, 1, payload, 2 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    const auto id_a = make_id(1);
    const auto id_b = make_id(2);
    auto payload_a = make_payload(1, payload);
    auto payload_b = make_payload(2, payload);
    CHECK(store->write(id_a, {payload_a.data(), payload_a.size()}));
    CHECK(store->write(id_b, {payload_b.data(), payload_b.size()}));

    // Corrupt one payload byte of slot 0 (id_b) in the data file, out of band.
    int fd = ::open(data_file(dir).c_str(), O_RDWR);
    CHECK(fd >= 0);
    const std::uint64_t offset = 48 + 100; // into slot 0's payload
    const std::byte garbage = static_cast<std::byte>(0xA5);
    CHECK(::pwrite(fd, &garbage, 1, static_cast<off_t>(offset)) == 1);
    ::close(fd);

    auto read_b = payload_b;
    CHECK(!store->read(id_b, {read_b.data(), read_b.size()}));
    CHECK(!store->contains(id_b));
    // The other identity survives the single-page fault.
    auto read_a = payload_a;
    CHECK(store->read(id_a, {read_a.data(), read_a.size()}));
    CHECK(read_a == payload_a);
}

void test_identity_mismatch() {
    const auto dir = test_dir("identity");
    std::string error;
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    // Exactly one slot, so the identity lives in slot 0.
    auto store = open_store(dir, 1, payload, slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    const auto id_a = make_id(7);
    auto bytes = make_payload(7, payload);
    CHECK(store->write(id_a, {bytes.data(), bytes.size()}));

    // Tamper with the slot header's digest: the recorded identity no longer matches the request.
    int fd = ::open(data_file(dir).c_str(), O_RDWR);
    CHECK(fd >= 0);
    // `lo` is the 4th field of the 48-byte header (offset 4).
    const std::uint64_t tampered_lo = id_a.lo + 1;
    CHECK(::pwrite(fd, &tampered_lo, sizeof(tampered_lo), 4) == static_cast<ssize_t>(sizeof(tampered_lo)));
    ::close(fd);

    auto readback = bytes;
    CHECK(!store->read(id_a, {readback.data(), readback.size()}));
    CHECK(!store->contains(id_a));
}

void test_index_rebuild() {
    const auto dir = test_dir("rebuild");
    std::string error;
    auto store = open_store(dir, 2, 64 * 1024, 4 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    constexpr std::size_t kCount = 20;
    std::vector<DiskKVIdentity> ids;
    std::vector<std::vector<std::byte>> payloads;
    for (std::size_t i = 0; i < kCount; ++i) {
        ids.push_back(make_id(i + 1, static_cast<std::uint32_t>(i + 1)));
        payloads.push_back(make_payload(i + 1, 64 * 1024));
        CHECK(store->write(ids[i], {payloads[i].data(), payloads[i].size()}));
    }
    store.reset(); // close (flushes the index)

    // Missing index: reopening must rebuild it from the slot headers.
    std::error_code ec;
    std::filesystem::remove(index_file(dir), ec);
    store = open_store(dir, 2, 64 * 1024, 4 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  reopen: " << error << std::endl; return; }
    CHECK(store->active_pages() == kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        auto readback = payloads[i];
        CHECK(store->read(ids[i], {readback.data(), readback.size()}));
        CHECK(readback == payloads[i]);
    }
    store.reset();

    // Corrupt index (truncated): the rebuild path must recover the same content.
    {
        int fd = ::open(index_file(dir).c_str(), O_RDWR);
        CHECK(fd >= 0);
        CHECK(::ftruncate(fd, 64) == 0);
        ::close(fd);
    }
    store = open_store(dir, 2, 64 * 1024, 4 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    CHECK(store->active_pages() == kCount);
    auto readback = payloads[5];
    CHECK(store->read(ids[5], {readback.data(), readback.size()}));
    CHECK(readback == payloads[5]);
}

void test_lru_order() {
    const auto dir = test_dir("lru");
    std::string error;
    // Capacity sized to exactly three slots: payload 64 KiB -> slot 65560? No:
    // slot = align4k(48 + 65536) = 69632; capacity 3 * 69632.
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    auto store = open_store(dir, 1, payload, 3 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }
    CHECK(store->slot_count() == 3);

    const auto a = make_id(1);
    const auto b = make_id(2);
    const auto c = make_id(3);
    CHECK(store->write(a, make_payload(1, payload)));
    CHECK(store->write(b, make_payload(2, payload)));
    CHECK(store->write(c, make_payload(3, payload)));

    // Stamps after the three writes: a=1, b=2, c=3. Refresh `a` -> a=4; the LRU order is
    // b < c < a, so the eviction victim is `b`.
    store->touch(a);
    CHECK(store->evict_oldest());
    CHECK(!store->contains(b));
    CHECK(store->contains(a));
    CHECK(store->contains(c));

    // A read also refreshes recency: c=5 now beats a=4.
    auto read_c = make_payload(3, payload);
    CHECK(store->read(c, {read_c.data(), read_c.size()}));
    const auto d = make_id(4);
    CHECK(store->write(d, make_payload(4, payload))); // fills the last free slot: a=4, c=5, d=6
    CHECK(store->contains(a));
    const auto e = make_id(5);
    CHECK(store->write(e, make_payload(5, payload))); // must evict `a` (oldest), not `c`
    CHECK(!store->contains(a));
    CHECK(store->contains(c));
    CHECK(store->contains(d));
    CHECK(store->contains(e));
}

void test_make_room_and_full_failure() {
    const auto dir = test_dir("full");
    std::string error;
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    auto store = open_store(dir, 1, payload, slot, error); // exactly one slot
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    const auto a = make_id(1);
    const auto b = make_id(2);
    CHECK(store->write(a, make_payload(1, payload)));
    CHECK(store->write(b, make_payload(2, payload))); // evicts `a`
    CHECK(!store->contains(a));
    CHECK(store->contains(b));

    // A protected in-use slot makes the store full: writes must fail, not overwrite.
    store->protect(b);
    const auto c = make_id(3);
    CHECK(!store->write(c, make_payload(3, payload)));
    CHECK(store->contains(b));
    store->unprotect(b);
    CHECK(store->write(c, make_payload(3, payload)));
    CHECK(!store->contains(b));
    CHECK(store->contains(c));

    // make_room evicts down to the requested free-slot count.
    CHECK(store->make_room(1));
    CHECK(store->active_pages() == 0);

    // Erasing a whole branch frees its slot without touching the rest.
    CHECK(store->write(a, make_payload(1, payload)));
    CHECK(store->write(b, make_payload(2, payload))); // evicts `a`
    CHECK(store->erase(b));
    CHECK(!store->contains(b));
    CHECK(!store->erase(b));
}

void test_format_mismatch() {
    const auto dir = test_dir("format");
    std::string error;
    auto store = open_store(dir, 1, 64 * 1024, 2 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    store.reset();
    std::unique_ptr<DiskKVStore> wrong;
    const auto status = DiskKVStore::open(dir, 3, 64 * 1024, 2 * 1024 * 1024, wrong);
    CHECK(!status.ok);
    CHECK(wrong == nullptr);
    CHECK(status.error.find("format mismatch") != std::string::npos);
    // The matching format still opens the same store.
    store = open_store(dir, 1, 64 * 1024, 2 * 1024 * 1024, error);
    CHECK(store != nullptr);
}

void test_capacity_adopt_expand() {
    // Reopening with a larger capacity adopts the store: the meta is rewritten, the old entry
    // stays readable, and the new empty slots enter the free set.
    const auto dir = test_dir("adopt_expand");
    std::string error;
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    auto store = open_store(dir, 1, payload, 2 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }
    const auto id = make_id(1);
    auto bytes = make_payload(1, payload);
    CHECK(store->write(id, {bytes.data(), bytes.size()}));
    store.reset(); // close (flushes the index)

    store = open_store(dir, 1, payload, 8 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  expand: " << error << std::endl; return; }
    CHECK(store->slot_count() == 8);
    const auto meta = read_meta_file(dir);
    CHECK(meta.ok);
    CHECK(meta.slot_count == 8);
    auto readback = bytes;
    CHECK(store->read(id, {readback.data(), readback.size()}));
    CHECK(readback == bytes);
    // The six new slots are writable and fill the store to capacity.
    for (std::uint32_t i = 2; i <= 7; ++i) {
        const auto nid = make_id(i);
        CHECK(store->write(nid, make_payload(i, payload)));
        CHECK(store->contains(nid));
    }
    CHECK(store->active_pages() == 7);
    store.reset();

    // Reopening at the now-persisted capacity is a no-op.
    store = open_store(dir, 1, payload, 8 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    CHECK(store->slot_count() == 8);
    CHECK(store->active_pages() == 7);
    store.reset();
}

void test_capacity_adopt_shrink() {
    // Reopening with a smaller capacity adopts the store: out-of-bounds slots are pruned by the
    // existing index-rebuild slow path, in-capacity entries survive, and the data file is
    // truncated to the new capacity with the meta rewritten.
    const auto dir = test_dir("adopt_shrink");
    std::string error;
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    auto store = open_store(dir, 1, payload, 4 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }
    // Fill all four slots. Slots are taken from the end, so the write order maps to
    // id1 -> slot 3, id2 -> slot 2, id3 -> slot 1, id4 -> slot 0.
    std::vector<std::vector<std::byte>> payloads;
    for (std::uint32_t i = 1; i <= 4; ++i) {
        payloads.push_back(make_payload(i, payload));
        CHECK(store->write(make_id(i), {payloads[i - 1].data(), payloads[i - 1].size()}));
    }
    store.reset();

    store = open_store(dir, 1, payload, 2 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  shrink: " << error << std::endl; return; }
    CHECK(store->slot_count() == 2);
    CHECK(store->active_pages() == 2);
    const auto meta = read_meta_file(dir);
    CHECK(meta.ok);
    CHECK(meta.slot_count == 2);
    CHECK(std::filesystem::file_size(data_file(dir)) == 2 * slot);
    // The in-capacity entries (slots 0 and 1) survive and are readable.
    auto read3 = payloads[2];
    CHECK(store->read(make_id(3), {read3.data(), read3.size()}));
    CHECK(read3 == payloads[2]);
    auto read4 = payloads[3];
    CHECK(store->read(make_id(4), {read4.data(), read4.size()}));
    CHECK(read4 == payloads[3]);
    // The out-of-capacity entries (slots 2 and 3) are gone.
    CHECK(!store->contains(make_id(1)));
    CHECK(!store->contains(make_id(2)));
    auto read1 = payloads[0];
    CHECK(!store->read(make_id(1), {read1.data(), read1.size()}));
    store.reset();
}

void test_capacity_adopt_same_capacity() {
    // Reopening at the same capacity is a no-op: the strict size check still runs (fast path),
    // the meta and data file are untouched, and the entries are unchanged.
    const auto dir = test_dir("adopt_same");
    std::string error;
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    auto store = open_store(dir, 1, payload, 2 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }
    const auto id = make_id(1);
    auto bytes = make_payload(1, payload);
    CHECK(store->write(id, {bytes.data(), bytes.size()}));
    const auto size_before = std::filesystem::file_size(data_file(dir));
    const auto meta_before = read_meta_file(dir);
    store.reset();

    store = open_store(dir, 1, payload, 2 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  same: " << error << std::endl; return; }
    CHECK(store->slot_count() == 2);
    CHECK(store->stats().index_rebuilds == 0); // fast path, no slot scan
    CHECK(std::filesystem::file_size(data_file(dir)) == size_before);
    const auto meta_after = read_meta_file(dir);
    CHECK(meta_after.slot_count == meta_before.slot_count);
    auto readback = bytes;
    CHECK(store->read(id, {readback.data(), readback.size()}));
    CHECK(readback == bytes);
    store.reset();
}

void test_capacity_adopt_slot_size_mismatch() {
    // A different max payload means a different slot size (a different payload class): the open
    // must hard-fail and leave the store's files untouched (no truncation, no meta rewrite).
    const auto dir = test_dir("adopt_slot_size");
    std::string error;
    const std::size_t payload = 64 * 1024;
    auto store = open_store(dir, 1, payload, 2 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }
    const auto id = make_id(1);
    auto bytes = make_payload(1, payload);
    CHECK(store->write(id, {bytes.data(), bytes.size()}));
    const auto size_before = std::filesystem::file_size(data_file(dir));
    const auto meta_before = read_meta_file(dir);
    store.reset();

    std::unique_ptr<DiskKVStore> wrong;
    const auto status = DiskKVStore::open(dir, 1, 128 * 1024, 2 * 1024 * 1024, wrong);
    CHECK(!status.ok);
    CHECK(wrong == nullptr);
    CHECK(status.error.find("slot size mismatch") != std::string::npos);
    CHECK(std::filesystem::file_size(data_file(dir)) == size_before);
    const auto meta_after = read_meta_file(dir);
    CHECK(meta_after.slot_count == meta_before.slot_count);
    CHECK(meta_after.slot_size == meta_before.slot_size);
    // The matching payload class still opens the same store.
    store = open_store(dir, 1, payload, 2 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    auto readback = bytes;
    CHECK(store->read(id, {readback.data(), readback.size()}));
    CHECK(readback == bytes);
}

void test_index_reader_sees_complete_files() {
    // The index is replaced through tmp + rename, so a concurrent reader must only ever observe
    // a complete old or complete new index, never a partial write.
    const auto dir = test_dir("atomic");
    std::string error;
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    auto store = open_store(dir, 1, payload, 16 * slot, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }

    std::atomic<bool> stop{false};
    std::atomic<bool> saw_torn{false};
    std::thread reader([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            std::string buf;
            int fd = ::open(index_file(dir).c_str(), O_RDONLY);
            if (fd < 0) { continue; }
            char chunk[65536];
            for (;;) {
                const ssize_t n = ::read(fd, chunk, sizeof(chunk));
                if (n < 0) {
                    if (errno == EINTR) { continue; }
                    break;
                }
                if (n == 0) { break; }
                buf.append(chunk, static_cast<std::size_t>(n));
            }
            ::close(fd);
            if (buf.size() < 12) { saw_torn.store(true); continue; }
            const auto* base = reinterpret_cast<const std::uint8_t*>(buf.data());
            const std::uint32_t magic = base[0] | (base[1] << 8) | (base[2] << 16) | (base[3] << 24);
            if (magic != 0x4944564B) { saw_torn.store(true); continue; }
            const std::uint64_t entry_count =
                (std::uint64_t)base[8] | (std::uint64_t)base[9] << 8 | (std::uint64_t)base[10] << 16 |
                (std::uint64_t)base[11] << 24 | (std::uint64_t)base[12] << 32 |
                (std::uint64_t)base[13] << 40 | (std::uint64_t)base[14] << 48 |
                (std::uint64_t)base[15] << 56;
            if (buf.size() != 24 + entry_count * 40) { saw_torn.store(true); }
        }
    });
    for (std::uint64_t i = 1; i <= 400; ++i) {
        const auto id = DiskKVIdentity{i, i ^ 0xDEAD, 42, static_cast<std::uint32_t>(i % 8 + 1)};
        (void)store->write(id, make_payload(i, payload));
    }
    stop.store(true);
    reader.join();
    CHECK(!saw_torn.load());
}

void test_reopen_fast_and_rebuild_paths() {
    // Reopening with the index file present takes the fast path (no slot scan); deleting the
    // index forces the rebuild path. The per-store stats counter distinguishes the two.
    const auto dir = test_dir("reopen_paths");
    std::string error;
    const std::size_t payload = 64 * 1024;
    auto store = open_store(dir, 1, payload, 4 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    const auto id = make_id(11);
    auto bytes = make_payload(11, payload);
    CHECK(store->write(id, {bytes.data(), bytes.size()}));
    store.reset(); // closes and flushes the index

    // Fast path: the index file is intact, so no slot scan happens on open.
    store = open_store(dir, 1, payload, 4 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  reopen: " << error << std::endl; return; }
    CHECK(store->stats().index_rebuilds == 0);
    auto readback = bytes;
    CHECK(store->read(id, {readback.data(), readback.size()}));
    CHECK(readback == bytes);
    store.reset();

    // Rebuild path: the index file is gone, so open must rescan the slot headers.
    std::error_code ec;
    std::filesystem::remove(index_file(dir), ec);
    store = open_store(dir, 1, payload, 4 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    CHECK(store->stats().index_rebuilds == 1);
    readback = bytes;
    CHECK(store->read(id, {readback.data(), readback.size()}));
    CHECK(readback == bytes);
}

void test_oversized_payload() {
    // A payload larger than the slot's payload capacity is rejected; nothing is written and the
    // identity is not resident.
    const auto dir = test_dir("oversized");
    std::string error;
    auto store = open_store(dir, 1, 64 * 1024, 2 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { return; }
    const auto id = make_id(21);
    auto too_big = make_payload(21, 64 * 1024 + 4096 + 48 + 1); // one byte past the slot capacity
    CHECK(!store->write(id, {too_big.data(), too_big.size()}));
    CHECK(!store->contains(id));
    CHECK(store->stats().write_failures == 1);
    // A payload that exactly fills the slot capacity is accepted.
    auto exact = make_payload(22, store->slot_size() - 48);
    CHECK(store->write(id, {exact.data(), exact.size()}));
    CHECK(store->contains(id));
}

void test_digest() {
    using ninfer::DiskKvPrefixDigest;
    // Determinism: the same prefix yields the same digest, computed in one shot or rolled.
    const std::int32_t tokens[] = {101, 2053, 13, 68005, 299, 1};
    DiskKvPrefixDigest whole;
    whole.absorb(tokens, 6);
    DiskKvPrefixDigest rolled;
    rolled.absorb(tokens, 2);
    rolled.absorb(tokens + 2, 2);
    rolled.absorb(tokens + 4, 2);
    CHECK(whole.lo() == rolled.lo());
    CHECK(whole.hi() == rolled.hi());

    // Stable change under prefix extension: a longer prefix differs from its own prefix.
    DiskKvPrefixDigest shorter;
    shorter.absorb(tokens, 3);
    CHECK(shorter.lo() != whole.lo() || shorter.hi() != whole.hi());

    // Content sensitivity: one changed token changes the digest of the shared tail.
    DiskKvPrefixDigest variant;
    const std::int32_t variant_tokens[] = {101, 2053, 14, 68005, 299, 1};
    variant.absorb(variant_tokens, 6);
    CHECK(variant.lo() != whole.lo() || variant.hi() != whole.hi());

    // The empty prefix has a fixed, non-zero digest (the offset bases).
    DiskKvPrefixDigest empty;
    CHECK(empty.lo() == 0xcbf29ce484222325ULL);
    CHECK(empty.hi() == 0x9dc8d177d94a1b9eULL);
}

// Cross-restart cold restore frontier (disk_kv_cold_recoverable_frontier in disk_kv_digest.h):
// the re-derived chunk identity chain must match the archival path chunk for chunk, and the
// recoverable frontier must stop at the first chunk absent from the store.
void test_cold_recoverable_frontier() {
    using ninfer::DiskKvPrefixDigest;
    using ninfer::disk_kv_cold_recoverable_frontier;
    constexpr std::uint32_t kPageSize   = 64; // kPagedKVPageSize
    constexpr std::uint32_t kChunkPages = 64; // kDiskKvChunkPages
    constexpr std::uint64_t kTag        = 7;

    // A ledger of 8192 tokens (two 4096-token chunks).
    const std::size_t n_full = 8192;
    std::vector<std::int32_t> ledger(n_full);
    for (std::size_t i = 0; i < n_full; ++i) { ledger[i] = static_cast<std::int32_t>(i * 7 + 3); }

    // Reference: replicate the archival path's chunk identity chain (chunking + rolling digest).
    const auto archive_identities = [&](std::size_t n) {
        std::vector<DiskKVIdentity> ids;
        const std::uint32_t pages = n == 0 ? 0 : 1 + (n - 1) / kPageSize;
        DiskKvPrefixDigest digest;
        std::size_t absorbed = 0;
        for (std::uint32_t first = 0; first < pages; first += kChunkPages) {
            const std::uint32_t count = std::min(kChunkPages, pages - first);
            const std::size_t tail =
                std::min<std::uint64_t>(std::uint64_t(first + count) * kPageSize, n);
            digest.absorb(ledger.data() + absorbed, tail - absorbed);
            absorbed = tail;
            ids.push_back(DiskKVIdentity{digest.lo(), digest.hi(), kTag, first + count});
        }
        return ids;
    };
    // Cold re-derivation: collect the re-derived identities through a recording predicate.
    const auto cold_identities = [&](std::size_t n) {
        std::vector<DiskKVIdentity> ids;
        disk_kv_cold_recoverable_frontier(ledger.data(), n, kTag, kPageSize, kChunkPages,
            [&](const DiskKVIdentity& id) { ids.push_back(id); return true; });
        return ids;
    };

    // (a) The archival and cold re-derivation paths yield identical chunk identity chains
    // (lo, hi, tag, frontier) for the same ledger.
    CHECK(archive_identities(n_full) == cold_identities(n_full));

    const auto dir = test_dir("cold_frontier");
    std::string error;
    auto store = open_store(dir, 1, 64 * 1024, 4 * 1024 * 1024, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }
    for (const auto& id : archive_identities(n_full)) {
        CHECK(store->write(id, make_payload(id.lo, 1024)));
    }
    const auto contains = [s = store.get()](const DiskKVIdentity& id) { return s->contains(id); };

    // (a/cont.) With every chunk resident, the frontier reaches the full ledger's page-tail.
    CHECK(disk_kv_cold_recoverable_frontier(ledger.data(), n_full, kTag, kPageSize, kChunkPages,
                                            contains) == 1 + (n_full - 1) / kPageSize);

    // (b) A tag mismatch means no re-derived identity matches the store: the frontier is 0.
    CHECK(disk_kv_cold_recoverable_frontier(ledger.data(), n_full, kTag + 1, kPageSize, kChunkPages,
                                            contains) == 0);

    // (c) A truncated ledger (a prefix) stops the frontier at the truncation's last full chunk:
    // 5000 tokens = 79 pages, so the re-derived second chunk is partial (over 5000 tokens) and its
    // identity differs from the archived one; the frontier stops at the first chunk's tail (64).
    CHECK(disk_kv_cold_recoverable_frontier(ledger.data(), 5000, kTag, kPageSize, kChunkPages,
                                            contains) == 64);

    // (d) An empty store (no resident identities) yields a frontier of 0.
    const auto empty_dir = test_dir("cold_frontier_empty");
    auto empty_store = open_store(empty_dir, 1, 64 * 1024, 4 * 1024 * 1024, error);
    CHECK(empty_store != nullptr);
    if (empty_store == nullptr) { return; }
    CHECK(disk_kv_cold_recoverable_frontier(
              ledger.data(), n_full, kTag, kPageSize, kChunkPages,
              [s = empty_store.get()](const DiskKVIdentity& id) { return s->contains(id); }) == 0);
}

// Task 1.3: with Options::concurrent_io the bulk read runs at queue depth up to max_inflight, so
// more than one aligned O_DIRECT transfer is in flight at once. The relaxed running-peak counter
// only exceeds 1 when the concurrent path has actually overlapped two or more transfers.
void test_concurrent_inflight() {
    const auto dir = test_dir("concurrent");
    std::string error;
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    constexpr std::size_t kBatch = 128; // well above the 8-thread pool so transfers overlap
    ninfer::DiskKVStoreOptions opts;
    opts.concurrent_io = true;
    opts.max_inflight  = 8;
    auto store = open_store_opts(dir, 1, payload, kBatch * slot, opts, error);
    CHECK(store != nullptr);
    if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }

    std::vector<DiskKVIdentity> ids;
    std::vector<std::vector<std::byte>> payloads;
    for (std::size_t i = 0; i < kBatch; ++i) {
        ids.push_back(make_id(i + 1));
        payloads.push_back(make_payload(i + 1, payload));
        CHECK(store->write(ids[i], {payloads[i].data(), payloads[i].size()}));
    }
    // Keep a pristine copy as the expected read-back, then use `payloads` as the output buffer.
    std::vector<std::vector<std::byte>> expected = payloads;
    std::vector<std::span<std::byte>> outputs;
    for (std::size_t i = 0; i < kBatch; ++i) {
        std::fill(payloads[i].begin(), payloads[i].end(), std::byte{0});
        outputs.push_back({payloads[i].data(), payloads[i].size()});
    }
    // Concurrent bulk read: the 8-thread I/O pool runs the batch at queue depth up to 8, so the
    // observed peak in-flight transfer count exceeds 1, and every transfer has completed (count 0)
    // once read_bulk returns.
    CHECK(store->read_bulk(ids, outputs));
    CHECK(store->in_flight_peak() > 1);
    CHECK(store->in_flight_count() == 0);
    for (std::size_t i = 0; i < kBatch; ++i) {
        CHECK(payloads[i] == expected[i]);
    }
    // The serial (delivered) path runs one transfer at a time: the peak in-flight count is exactly 1
// (never 2+), in contrast to the concurrent path's > 1.
    const auto serial_dir = test_dir("concurrent_serial");
    auto serial = open_store(serial_dir, 1, payload, kBatch * slot, error);
    CHECK(serial != nullptr);
    if (serial != nullptr) {
        for (std::size_t i = 0; i < kBatch; ++i) {
            CHECK(serial->write(ids[i], {expected[i].data(), expected[i].size()}));
        }
        std::vector<std::span<std::byte>> souts;
        for (std::size_t i = 0; i < kBatch; ++i) { souts.push_back({payloads[i].data(), payloads[i].size()}); }
        CHECK(serial->read_bulk(ids, souts));
        CHECK(serial->in_flight_peak() == 1);
    }
}

// Task 3.2: with Options::decoupled_index_flush the on-disk index may lag the slot contents
// (bounded-cadence + close-time flush), so a stale index must be recoverable by scanning the
// self-describing slot headers. Two sub-cases: (a) the index file is missing entirely, and
// (b) the index file is present but stale (fewer entries than the slots actually written) -- the
// crash-before-close state the decoupled mode produces. Both must recover the full identity set.
void test_decoupled_index_rebuild() {
    const std::size_t payload = 64 * 1024;
    const std::size_t slot = (48 + payload + 4095) & ~std::size_t(4095);
    constexpr std::size_t kCount = 8;
    ninfer::DiskKVStoreOptions opts;
    opts.decoupled_index_flush = true;
    opts.index_flush_interval  = 1024; // far above kCount, so no cadence flush fires on these writes

    // (a) missing index: write kCount slots, close (close-time flush persists an exact index),
    // delete the index file, reopen -- the rebuild path must recover every identity.
    {
        const auto dir = test_dir("decoupled_missing");
        std::string error;
        auto store = open_store_opts(dir, 1, payload, kCount * slot, opts, error);
        CHECK(store != nullptr);
        if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }
        std::vector<std::vector<std::byte>> payloads;
        for (std::size_t i = 0; i < kCount; ++i) {
            payloads.push_back(make_payload(i + 1, payload));
            CHECK(store->write(make_id(i + 1), {payloads[i].data(), payloads[i].size()}));
        }
        store.reset(); // close-time flush
        std::error_code ec;
        std::filesystem::remove(index_file(dir), ec);
        store = open_store_opts(dir, 1, payload, kCount * slot, opts, error);
        CHECK(store != nullptr);
        if (store == nullptr) { std::cerr << "  reopen: " << error << std::endl; return; }
        CHECK(store->stats().index_rebuilds == 1);
        CHECK(store->active_pages() == kCount);
        for (std::size_t i = 0; i < kCount; ++i) {
            auto readback = payloads[i];
            CHECK(store->read(make_id(i + 1), {readback.data(), readback.size()}));
            CHECK(readback == payloads[i]);
        }
    }

    // (b) stale index: capture the lagging on-disk index (written before the kCount writes),
    // restore it over the exact close-time index, and reopen -- the decoupled open must NOT adopt
    // the stale index; it must rebuild from the slot headers and recover every identity.
    {
        const auto dir = test_dir("decoupled_stale");
        std::string error;
        auto store = open_store_opts(dir, 1, payload, kCount * slot, opts, error);
        CHECK(store != nullptr);
        if (store == nullptr) { std::cerr << "  open: " << error << std::endl; return; }
        // The freshly-created store has a 0-entry on-disk index. Capture it: this is exactly the
        // lagging index that survives a crash before the close-time flush.
        std::string stale_index;
        CHECK(read_whole_file_bytes(index_file(dir), stale_index));
        std::vector<std::vector<std::byte>> payloads;
        for (std::size_t i = 0; i < kCount; ++i) {
            payloads.push_back(make_payload(i + 1, payload));
            CHECK(store->write(make_id(i + 1), {payloads[i].data(), payloads[i].size()}));
        }
        // No cadence flush fired (kCount < interval), so the on-disk index is still the stale
        // 0-entry capture. Closing flushes an exact index; restore the stale one to simulate the
        // crash-before-close on-disk state.
        store.reset();
        {
            std::ofstream out(index_file(dir), std::ios::binary | std::ios::trunc);
            out.write(stale_index.data(), static_cast<std::streamsize>(stale_index.size()));
        }
        store = open_store_opts(dir, 1, payload, kCount * slot, opts, error);
        CHECK(store != nullptr);
        if (store == nullptr) { std::cerr << "  reopen: " << error << std::endl; return; }
        // The stale index (0 entries) must not be adopted: the decoupled open rebuilds from the
        // slot headers and recovers all kCount identities.
        CHECK(store->stats().index_rebuilds == 1);
        CHECK(store->active_pages() == kCount);
        for (std::size_t i = 0; i < kCount; ++i) {
            auto readback = payloads[i];
            CHECK(store->read(make_id(i + 1), {readback.data(), readback.size()}));
            CHECK(readback == payloads[i]);
        }
    }
}

} // namespace

// T1 store-level microbenchmark (task 2.2 read throughput, task 3.3 demotion write rate). Run
// with `ninfer_disk_kv_store_test --bench`. Zero GPU: pure CPU + NVMe/O_DIRECT. The store is the
// change's "operator", so operator-level I/O throughput is judged here, not end-to-end.
void bench_store() {
    using namespace std::chrono;
    const std::size_t payload  = 1u << 20;  // 1 MiB per chunk (a realistic demoted KV chunk)
    const std::size_t capacity = 512u << 20; // 512 MiB store
    auto now = [] { return steady_clock::now(); };
    auto ms_between = [](const time_point<steady_clock>& a, const time_point<steady_clock>& b) {
        return duration_cast<duration<double, std::milli>>(b - a).count();
    };

    // --- Task 2.2: read throughput, queue depth 1 (serial read) vs 8 (concurrent read_bulk) ---
    std::cout << "### T1 store read throughput (payload=1MiB, store=512MiB)\n";
    std::cout << "chunks  serial_ms  serial_GB/s  conc8_ms  conc8_GB/s  speedup\n";
    for (const int chunks : {16, 32, 64, 128}) {
        const auto dir = test_dir("bench_read");
        std::unique_ptr<DiskKVStore> sstore;
        if (!DiskKVStore::open(dir, 1, payload, capacity, sstore).ok) { std::cerr << "open failed\n"; continue; }
        std::vector<DiskKVIdentity> ids;
        std::vector<std::vector<std::byte>> payloads;
        for (int i = 0; i < chunks; ++i) {
            ids.push_back(make_id(1000 + i));
            payloads.push_back(make_payload(1000 + i, payload));
            if (!sstore->write(ids[i], payloads[i])) { std::cerr << "write failed\n"; break; }
        }
        std::vector<std::span<std::byte>> outs;
        for (int i = 0; i < chunks; ++i) { outs.emplace_back(payloads[i].data(), payloads[i].size()); }
        auto t0 = now();
        for (int i = 0; i < chunks; ++i) { sstore->read(ids[i], outs[i]); }
        auto t1 = now();
        const double serial_ms = ms_between(t0, t1);
        DiskKVStoreOptions copts;
        copts.concurrent_io = true;
        copts.max_inflight  = 8;
        std::unique_ptr<DiskKVStore> cstore;
        if (!DiskKVStore::open(dir, 1, payload, capacity, cstore, copts).ok) { std::cerr << "copen failed\n"; continue; }
        t0 = now();
        cstore->read_bulk(ids, outs);
        t1 = now();
        const double conc_ms = ms_between(t0, t1);
        const double bytes = double(chunks) * double(payload);
        std::cout << chunks << "  " << serial_ms << "  " << bytes / 1e9 / (serial_ms / 1000.0)
                  << "  " << conc_ms << "  " << bytes / 1e9 / (conc_ms / 1000.0)
                  << "  " << (serial_ms / conc_ms) << "x\n";
    }

    // --- Task 3.3: demotion write rate, index flush coupled (per-write) vs decoupled ---
    std::cout << "\n### T1 store demotion write rate (payload=1MiB, 64 writes)\n";
    for (const bool decoupled : {false, true}) {
        const auto dir = test_dir(decoupled ? "bench_write_dec" : "bench_write_cpl");
        DiskKVStoreOptions wo;
        wo.decoupled_index_flush = decoupled;
        wo.index_flush_interval  = 1024; // high threshold => no in-burst flush (close-time only)
        std::unique_ptr<DiskKVStore> wstore;
        if (!DiskKVStore::open(dir, 1, payload, capacity, wstore, wo).ok) { std::cerr << "open failed\n"; continue; }
        const int writes = 64;
        auto t0 = now();
        for (int i = 0; i < writes; ++i) {
            auto p = make_payload(5000 + i, payload);
            wstore->write(make_id(5000 + i), p);
        }
        auto t1 = now();
        const double ms = ms_between(t0, t1);
        std::cout << (decoupled ? "decoupled  " : "coupled    ") << "  " << ms << " ms  "
                  << (writes / (ms / 1000.0)) << " writes/s\n";
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench_store();
        return 0;
    }
    test_digest();
    test_cold_recoverable_frontier();
    test_round_trip();
    test_crc_mismatch();
    test_identity_mismatch();
    test_index_rebuild();
    test_lru_order();
    test_make_room_and_full_failure();
    test_format_mismatch();
    test_capacity_adopt_expand();
    test_capacity_adopt_shrink();
    test_capacity_adopt_same_capacity();
    test_capacity_adopt_slot_size_mismatch();
    test_oversized_payload();
    test_reopen_fast_and_rebuild_paths();
    test_index_reader_sees_complete_files();
    test_concurrent_inflight();
    test_decoupled_index_rebuild();
    if (failures != 0) {
        std::cerr << failures << " disk KV store check(s) failed" << std::endl;
        return 1;
    }
    std::cout << "disk KV store: all checks passed" << std::endl;
    return 0;
}