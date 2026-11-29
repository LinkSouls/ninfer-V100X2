// Self-contained (no CUDA, no engine types): builds and unit-tests in seconds.
// See disk_kv_store.h for the slot/index design.

#include "core/disk_kv_store.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ninfer {
namespace {

inline constexpr std::uint32_t kDiskKvCrcPolynomial = 0x82F63B78; // CRC32C (Castagnoli), reflected
inline constexpr std::uint32_t kDiskKvIndexVersion  = 1;
inline constexpr std::size_t kDiskKvHeaderBytes     = 48;

std::uint32_t crc32c_bytes(const std::byte* data, std::size_t size) {
    struct Crc32cTable {
        std::uint32_t values[256];
        Crc32cTable() {
            for (std::uint32_t i = 0; i < 256; ++i) {
                std::uint32_t crc = i;
                for (int bit = 0; bit < 8; ++bit) {
                    crc = (crc & 1U) != 0U ? (crc >> 1) ^ kDiskKvCrcPolynomial : crc >> 1;
                }
                values[i] = crc;
            }
        }
    };
    static const Crc32cTable table;
    const auto* t = table.values;
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < size; ++i) {
        crc = t[(crc ^ static_cast<std::uint32_t>(data[i])) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

// Little-endian field (de)serialization so the on-disk layout never depends on host endianness:
// on a little-endian host the raw value bytes are already in on-disk order; on a big-endian
// host they must be swapped.
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define NINFER_DISK_KV_SWAP32(value) __builtin_bswap32(value)
#define NINFER_DISK_KV_SWAP64(value) __builtin_bswap64(value)
#else
#define NINFER_DISK_KV_SWAP32(value) (value)
#define NINFER_DISK_KV_SWAP64(value) (value)
#endif

void put_u32(std::string& out, std::uint32_t value) {
    const std::uint32_t le = NINFER_DISK_KV_SWAP32(value);
    out.append(reinterpret_cast<const char*>(&le), sizeof(le));
}
void put_u64(std::string& out, std::uint64_t value) {
    const std::uint64_t le = NINFER_DISK_KV_SWAP64(value);
    out.append(reinterpret_cast<const char*>(&le), sizeof(le));
}
bool get_u32(const std::string& in, std::size_t& offset, std::uint32_t& value) {
    if (offset + 4 > in.size()) { return false; }
    std::uint32_t le;
    std::memcpy(&le, in.data() + offset, 4);
    value = NINFER_DISK_KV_SWAP32(le);
    offset += 4;
    return true;
}
bool get_u64(const std::string& in, std::size_t& offset, std::uint64_t& value) {
    if (offset + 8 > in.size()) { return false; }
    std::uint64_t le;
    std::memcpy(&le, in.data() + offset, 8);
    value = NINFER_DISK_KV_SWAP64(le);
    offset += 8;
    return true;
}

bool read_whole_file(const std::filesystem::path& path, std::string& out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { return false; }
    out.clear();
    char buffer[65536];
    for (;;) {
        const ssize_t n = ::read(fd, buffer, sizeof(buffer));
        if (n < 0) { ::close(fd); return false; }
        if (n == 0) { break; }
        out.append(buffer, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return true;
}

// Writes `data` to a temp file in the same directory and renames it over `path`: a reader of
// `path` only ever sees the old complete file or the new complete file, never a partial write.
bool atomic_replace_file(const std::filesystem::path& path, const std::string& data) {
    auto tmp = path;
    tmp += ".tmp." + std::to_string(::getpid());
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { return false; }
    bool ok = true;
    std::size_t written = 0;
    while (written < data.size()) {
        const ssize_t n = ::write(fd, data.data() + written, data.size() - written);
        if (n <= 0) { ok = false; break; }
        written += static_cast<std::size_t>(n);
    }
    if (ok) { ok = ::fsync(fd) == 0; }
    const int close_result = ::close(fd);
    if (close_result != 0) { ok = false; }
    if (!ok) { (void)::unlink(tmp.c_str()); return false; }
    if (::rename(tmp.c_str(), path.c_str()) != 0) { (void)::unlink(tmp.c_str()); return false; }
    return true;
}

struct MetaRecord {
    std::uint32_t kv_format = 0;
    std::size_t slot_size   = 0;
    std::size_t slot_count  = 0;
};

bool read_meta(const std::filesystem::path& path, MetaRecord& out) {
    std::string buf;
    if (!read_whole_file(path, buf) || buf.size() < 24) { return false; }
    std::size_t offset = 0;
    std::uint32_t magic = 0;
    if (!get_u32(buf, offset, magic) || magic != detail::kDiskKvMetaMagic) { return false; }
    if (!get_u32(buf, offset, out.kv_format)) { return false; }
    std::uint64_t slot_size = 0;
    std::uint64_t slot_count = 0;
    if (!get_u64(buf, offset, slot_size) || !get_u64(buf, offset, slot_count)) { return false; }
    out.slot_size  = slot_size;
    out.slot_count = slot_count;
    return true;
}

bool write_meta(const std::filesystem::path& path, std::uint32_t kv_format, std::size_t slot_size,
                std::size_t slot_count) {
    std::string buf;
    put_u32(buf, detail::kDiskKvMetaMagic);
    put_u32(buf, kv_format);
    put_u64(buf, slot_size);
    put_u64(buf, slot_count);
    return atomic_replace_file(path, buf);
}

struct IndexRecord {
    std::vector<std::pair<DiskKVIdentity, std::uint32_t>> entries; // identity -> slot
    std::vector<std::uint64_t> last_used;                          // parallel stamps
    std::uint64_t max_stamp = 0;
};

// Structural validation only: the fast path trusts the index and leaves per-slot content checks
// to the read CRC.
bool parse_index(const std::string& buf, std::size_t slot_count, IndexRecord& out) {
    std::size_t offset = 0;
    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    if (!get_u32(buf, offset, magic) || magic != detail::kDiskKvIndexMagic) { return false; }
    if (!get_u32(buf, offset, version) || version != kDiskKvIndexVersion) { return false; }
    std::uint64_t entry_count = 0;
    if (!get_u64(buf, offset, entry_count)) { return false; }
    if (!get_u64(buf, offset, out.max_stamp)) { return false; }
    if (entry_count > slot_count) { return false; }
    if (offset + entry_count * 40 != buf.size()) { return false; }
    out.entries.clear();
    out.last_used.clear();
    out.max_stamp = 0;
    std::vector<bool> slot_seen(slot_count, false);
    for (std::uint64_t i = 0; i < entry_count; ++i) {
        std::uint64_t lo = 0;
        std::uint64_t hi = 0;
        std::uint64_t tag = 0;
        std::uint32_t frontier = 0;
        std::uint32_t slot = 0;
        std::uint64_t last_used = 0;
        if (!get_u64(buf, offset, lo) || !get_u64(buf, offset, hi) || !get_u64(buf, offset, tag) ||
            !get_u32(buf, offset, frontier) || !get_u32(buf, offset, slot) ||
            !get_u64(buf, offset, last_used)) {
            return false;
        }
        if (slot >= slot_count || slot_seen[slot]) { return false; }
        slot_seen[slot] = true;
        out.entries.emplace_back(DiskKVIdentity{lo, hi, tag, frontier}, slot);
        out.last_used.push_back(last_used);
        out.max_stamp = std::max(out.max_stamp, last_used);
    }
    return true;
}

bool serialize_index(const IndexRecord& record, std::string& out) {
    out.clear();
    put_u32(out, detail::kDiskKvIndexMagic);
    put_u32(out, kDiskKvIndexVersion);
    put_u64(out, record.entries.size());
    put_u64(out, record.max_stamp);
    for (std::size_t i = 0; i < record.entries.size(); ++i) {
        const auto& [identity, slot] = record.entries[i];
        put_u64(out, identity.lo);
        put_u64(out, identity.hi);
        put_u64(out, identity.tag);
        put_u32(out, identity.frontier);
        put_u32(out, slot);
        put_u64(out, record.last_used[i]);
    }
    return true;
}

std::string format_name(std::uint32_t kv_format) {
    switch (kv_format) {
        case 0: return "bfloat16";
        case 1: return "int8-group64";
        case 2: return "fp8-e4m3-group64";
        case 3: return "nvfp4-group16";
        case 4: return "fp8-key-nvfp4-value";
        default: return "unknown";
    }
}

// Fixed 48-byte little-endian slot-header (de)serialization (see the struct's header comment).
bool serialize_slot_header(const detail::DiskKvSlotHeader& header, std::string& out) {
    out.clear();
    put_u32(out, header.magic);
    put_u64(out, header.lo);
    put_u64(out, header.hi);
    put_u64(out, header.tag);
    put_u32(out, header.frontier);
    put_u32(out, header.crc);
    put_u64(out, header.last_used);
    put_u32(out, header.payload_len);
    return out.size() == kDiskKvHeaderBytes;
}

// O_DIRECT path: the header is parsed straight out of the aligned whole-slot staging buffer.
bool parse_slot_header_span(std::span<const std::byte> in, detail::DiskKvSlotHeader& out) {
    if (in.size() < kDiskKvHeaderBytes) { return false; }
    const auto* p = in.data();
    auto u32 = [&p](std::size_t off) {
        std::uint32_t v;
        std::memcpy(&v, p + off, 4);
        return NINFER_DISK_KV_SWAP32(v);
    };
    auto u64 = [&p](std::size_t off) {
        std::uint64_t v;
        std::memcpy(&v, p + off, 8);
        return NINFER_DISK_KV_SWAP64(v);
    };
    out.magic       = u32(0);
    out.lo          = u64(4);
    out.hi          = u64(12);
    out.tag         = u64(20);
    out.frontier    = u32(28);
    out.crc         = u32(32);
    out.last_used   = u64(36);
    out.payload_len = u32(44);
    return true;
}

} // namespace

std::uint32_t detail::disk_kv_crc32c(const std::byte* data, std::size_t size) noexcept {
    return crc32c_bytes(data, size);
}

struct DiskKVStore::Impl {
    std::filesystem::path dir;
    int data_fd = -1;
    std::string data_path;
    std::string index_path;
    std::string meta_path;
    std::uint32_t kv_format = 0;
    std::size_t slot_size        = 0;
    std::size_t slot_count       = 0;
    std::size_t payload_capacity = 0;
    std::size_t capacity_bytes   = 0;
    // Whole-slot O_DIRECT staging: one 4 KiB-aligned buffer of slot_size bytes. Every data read
    // and write moves a full slot in a single aligned transfer (header + payload + zero pad), so
    // offset, length, and buffer all satisfy the direct-I/O alignment contract, and the store
    // never touches the kernel page cache. All data I/O runs under `mutex`, so one buffer serves
    // every path (read, write, index rebuild, GDN sub-store included).
    std::byte* io_buf = nullptr;

    // ---- A1: concurrent I/O (buffer pool + dedicated I/O thread pool) ---------------------
    // Enabled only by Options::concurrent_io; the delivered path leaves these empty.
    bool concurrent_io = false;
    std::uint32_t max_inflight = 8;
    // Aligned buffer pool: one slot_size buffer per in-flight transfer (io_buf is buffer 0). A
    // transfer is pinned to a buffer for the duration of its pread/pwrite, so several aligned
    // O_DIRECT transfers run concurrently (queue depth up to max_inflight).
    std::vector<std::byte*> io_buffers; // size max_inflight; io_buffers[0] == io_buf
    std::mutex pool_mutex;
    std::vector<std::size_t> pool_free; // free buffer indices (all of them at open)
    // Observable concurrent in-flight transfer count (current + relaxed running peak).
    std::atomic<std::uint64_t> in_flight{0};
    std::atomic<std::uint64_t> in_flight_peak{0};
    // Dedicated I/O thread pool: bulk reads/writes submit per-transfer tasks here so a
    // multi-chunk restore runs at queue depth up to max_inflight.
    std::mutex io_work_mutex;
    std::condition_variable io_work_available;
    std::deque<std::function<void()>> io_work;
    std::vector<std::thread> io_threads;
    bool io_stopping = false;

    // ---- A2: index-persistence decoupling -------------------------------------------------
    bool decoupled_index_flush = false;
    std::uint64_t index_flush_interval = 16;
    std::uint64_t writes_since_flush   = 0;

    std::mutex mutex;
    std::string last_error;

    struct Entry {
        std::uint32_t slot      = 0;
        std::uint64_t last_used = 0;
    };
    using Lru = std::map<std::uint64_t, std::uint32_t>; // last_used -> slot, oldest first
    std::unordered_map<DiskKVIdentity, Entry, DiskKVIdentityHash> index;
    Lru lru;
    std::unordered_map<std::uint32_t, Lru::iterator> lru_pos; // slot -> Lru position
    std::vector<DiskKVIdentity> slot_identity;
    std::vector<bool> slot_in_use;
    // Per-slot in-flight transfer count (A1): a slot mid-transfer is pinned, so LRU eviction and
    // free_slot skip it until the transfer releases the pin. Every access is under the meta lock,
    // so a plain counter (not atomic) is sufficient. Zero everywhere in the delivered (serial)
    // path.
    std::vector<std::uint32_t> slot_inflight;
    std::vector<std::uint32_t> free_slots;
    std::set<DiskKVIdentity> protected_;
    std::uint64_t stamp = 0; // monotonic recency counter; zero means "never used"
    DiskKVStats stats;

    // ---- locked helpers (caller holds mutex) -------------------------------------------

    void free_slot(std::uint32_t slot) {
        const auto identity = slot_identity[slot];
        index.erase(identity);
        const auto position = lru_pos.find(slot);
        if (position != lru_pos.end()) {
            lru.erase(position->second);
            lru_pos.erase(position);
        }
        slot_in_use[slot] = false;
        free_slots.push_back(slot);
    }

    void move_lru(std::uint32_t slot, std::uint64_t new_last_used) {
        const auto position = lru_pos.find(slot);
        if (position != lru_pos.end()) { lru.erase(position->second); }
        lru_pos[slot] = lru.emplace(new_last_used, slot).first;
    }

    bool evict_oldest_locked() {
        for (const auto& [last_used, slot] : lru) {
            (void)last_used;
            if (slot_inflight[slot] != 0) { continue; }
            if (protected_.count(slot_identity[slot]) != 0) { continue; }
            free_slot(slot);
            ++stats.evictions;
            return true;
        }
        return false;
    }

    bool flush_index_locked() {
        IndexRecord record;
        record.max_stamp = stamp;
        for (const auto& [identity, entry] : index) {
            record.entries.emplace_back(identity, entry.slot);
            record.last_used.push_back(entry.last_used);
        }
        std::string buf;
        if (!serialize_index(record, buf)) {
            last_error = "index serialization failed";
            return false;
        }
        if (!atomic_replace_file(index_path, buf)) {
            last_error = "index atomic replace failed: " + index_path;
            return false;
        }
        ++stats.index_flushes;
        return true;
    }

    // A2: bounded-cadence index persistence. The caller (a data write) has already updated the
    // in-memory index under the meta lock; this flushes it to disk only when the write-count
    // threshold is reached, so a single write does not pay a full index rewrite + fsync. The
    // on-disk index may lag, but a missing/stale index is always recoverable by scanning the
    // self-describing slot headers (magic + CRC), so no content is lost. Close always flushes.
    void flush_index_cadence_locked() {
        if (!decoupled_index_flush) {
            (void)flush_index_locked(); // delivered behavior: per-write persistence
            return;
        }
        if (++writes_since_flush >= index_flush_interval) {
            writes_since_flush = 0;
            (void)flush_index_locked();
        }
    }

    // Scans every slot header and keeps only entries whose magic and CRC verify.
    void refresh_index_locked() {
        ++stats.index_rebuilds;
        index.clear();
        lru.clear();
        lru_pos.clear();
        slot_identity.assign(slot_count, DiskKVIdentity{});
        slot_in_use.assign(slot_count, false);
        slot_inflight.assign(slot_count, 0);
        free_slots.clear();
        std::uint64_t max_last_used = 0;
        for (std::size_t slot = 0; slot < slot_count; ++slot) {
            const std::uint64_t base = slot * slot_size;
            // Whole-slot aligned read (O_DIRECT): one transfer brings the header and the
            // payload into the staging buffer; the CRC runs over the staged payload.
            if (::pread(data_fd, io_buf, static_cast<std::size_t>(slot_size), static_cast<off_t>(base)) !=
                static_cast<ssize_t>(slot_size)) {
                continue;
            }
            detail::DiskKvSlotHeader head;
            if (!parse_slot_header_span(std::span<const std::byte>(io_buf, kDiskKvHeaderBytes), head)) {
                continue;
            }
            if (head.magic != detail::kDiskKvSlotMagic) { continue; }
            const DiskKVIdentity identity{head.lo, head.hi, head.tag, head.frontier};
            if (identity.empty() || head.payload_len > payload_capacity) { continue; }
            if (detail::disk_kv_crc32c(io_buf + kDiskKvHeaderBytes, head.payload_len) != head.crc) {
                continue;
            }
            // Recency stamps are unique in a healthy store; out-of-band damage can leave ties,
            // so bump the later slot past the earlier one (monotonicity is the invariant).
            std::uint64_t last_used = head.last_used;
            while (lru.count(last_used) != 0) { ++last_used; }
            index[identity] = Entry{static_cast<std::uint32_t>(slot), last_used};
            lru_pos[static_cast<std::uint32_t>(slot)] = lru.emplace(last_used, static_cast<std::uint32_t>(slot)).first;
            slot_identity[slot] = identity;
            slot_in_use[slot]   = true;
            max_last_used       = std::max(max_last_used, last_used);
        }
        for (std::size_t slot = 0; slot < slot_count; ++slot) {
            if (!slot_in_use[slot]) { free_slots.push_back(static_cast<std::uint32_t>(slot)); }
        }
        stamp = max_last_used;
        (void)flush_index_locked();
    }

    void adopt_index(const IndexRecord& record) {
        index.clear();
        lru.clear();
        lru_pos.clear();
        slot_identity.assign(slot_count, DiskKVIdentity{});
        slot_in_use.assign(slot_count, false);
        slot_inflight.assign(slot_count, 0);
        free_slots.clear();
        for (std::size_t i = 0; i < record.entries.size(); ++i) {
            const auto& [identity, slot] = record.entries[i];
            std::uint64_t last_used = record.last_used[i];
            while (lru.count(last_used) != 0) { ++last_used; }
            index[identity] = Entry{slot, last_used};
            lru_pos[slot]   = lru.emplace(last_used, slot).first;
            slot_identity[slot] = identity;
            slot_in_use[slot]   = true;
        }
        for (std::size_t slot = 0; slot < slot_count; ++slot) {
            if (!slot_in_use[slot]) { free_slots.push_back(static_cast<std::uint32_t>(slot)); }
        }
        stamp = record.max_stamp;
    }

    // ---- A1: buffer pool + I/O thread pool lifecycle ---------------------------------------

    // Allocates io_buf (buffer 0) and, when the concurrent path is on, the rest of the aligned
    // buffer pool (one slot_size buffer per in-flight transfer) plus the free list.
    bool alloc_buffers() {
        if (::posix_memalign(reinterpret_cast<void**>(&io_buf), 4096, slot_size) != 0) { return false; }
        io_buffers.push_back(io_buf); // buffer 0 is always present
        if (!concurrent_io) {
            pool_free.push_back(0); // single-buffer pool so do_one_read/read_bulk work serially
            return true;
        }
        for (std::uint32_t i = 1; i < max_inflight; ++i) {
            std::byte* buffer = nullptr;
            if (::posix_memalign(reinterpret_cast<void**>(&buffer), 4096, slot_size) != 0) { return false; }
            io_buffers.push_back(buffer);
        }
        pool_free.resize(max_inflight);
        for (std::uint32_t i = 0; i < max_inflight; ++i) { pool_free[i] = i; }
        return true;
    }
    void free_buffers() {
        for (auto* buffer : io_buffers) {
            if (buffer != nullptr) { ::free(buffer); }
        }
        io_buffers.clear();
        io_buf = nullptr;
    }
    // Starts the dedicated I/O thread pool (A1). Threads idle on the work queue until a bulk
    // read/write submits per-transfer tasks; the pool size (== max_inflight) is the queue-depth
    // cap a bulk operation can reach.
    void start_io_pool() {
        if (!concurrent_io) { return; }
        io_threads.reserve(max_inflight);
        for (std::uint32_t i = 0; i < max_inflight; ++i) {
            io_threads.emplace_back([this] {
                for (;;) {
                    std::function<void()> task;
                    {
                        std::unique_lock lock(io_work_mutex);
                        io_work_available.wait(lock, [this] { return io_stopping || !io_work.empty(); });
                        if (io_stopping && io_work.empty()) { return; }
                        task = std::move(io_work.front());
                        io_work.pop_front();
                    }
                    task();
                }
            });
        }
    }
    void acquire_pool_buffer(std::size_t& index) {
        std::lock_guard lock(pool_mutex);
        index  = pool_free.back();
        pool_free.pop_back();
    }
    void release_pool_buffer(std::size_t index) {
        std::lock_guard lock(pool_mutex);
        pool_free.push_back(index);
    }

    // A1: one aligned read outside the single-global lock. The meta lock is held only for the
    // index lookup and the pin/unpin + LRU update; the pread itself runs with the slot pinned
    // (in-flight), so several aligned transfers are in flight at once (queue depth > 1).
    bool do_one_read(const DiskKVIdentity& identity, std::span<std::byte> out) {
        std::uint32_t slot = 0;
        std::uint64_t base = 0;
        {
            std::lock_guard lock(mutex);
            const auto existing = index.find(identity);
            if (existing == index.end()) {
                ++stats.read_failures;
                last_error = "disk KV identity is not resident";
                return false;
            }
            slot = existing->second.slot;
            base = static_cast<std::uint64_t>(slot) * slot_size;
            ++slot_inflight[slot]; // pin the slot (plain counter; every access is under the meta lock)
        }
        // Count this transfer as in flight (observable queue depth): the serial path is exactly one
        // transfer at a time (peak 1); the concurrent path runs up to max_inflight at once (peak > 1).
        const std::uint64_t now_in_flight = in_flight.fetch_add(1, std::memory_order_relaxed) + 1;
        std::uint64_t peak = in_flight_peak.load(std::memory_order_relaxed);
        while (now_in_flight > peak &&
               !in_flight_peak.compare_exchange_weak(peak, now_in_flight, std::memory_order_relaxed)) {}
        bool ok = false;
        // The pool buffer must stay pinned for the whole transfer+consume window: it is released
        // only after the payload has been copied out, so a concurrent transfer can never clobber it
        // mid-read (a released-and-reused buffer would corrupt the header parse / CRC / memcpy).
        std::size_t buffer_index = 0;
        acquire_pool_buffer(buffer_index);
        std::byte* buffer = io_buffers[buffer_index];
        const bool transfer_ok =
            ::pread(data_fd, buffer, static_cast<std::size_t>(slot_size), static_cast<off_t>(base)) ==
            static_cast<ssize_t>(slot_size);
        {
            std::lock_guard lock(mutex);
            if (!transfer_ok) {
                free_slot(slot);
                (void)flush_index_cadence_locked();
                ++stats.read_failures;
                last_error = "disk KV slot read failed";
            } else {
                detail::DiskKvSlotHeader head;
                const bool verified =
                    parse_slot_header_span(std::span<const std::byte>(buffer, kDiskKvHeaderBytes), head) &&
                    head.magic == detail::kDiskKvSlotMagic && head.lo == identity.lo &&
                    head.hi == identity.hi && head.tag == identity.tag &&
                    head.frontier == identity.frontier;
                if (!verified) {
                    free_slot(slot);
                    (void)flush_index_cadence_locked();
                    ++stats.read_failures;
                    ++stats.identity_mismatches;
                    last_error = "disk KV slot failed identity verification";
                } else if (head.payload_len > payload_capacity || head.payload_len > out.size()) {
                    free_slot(slot);
                    (void)flush_index_cadence_locked();
                    ++stats.read_failures;
                    last_error = "disk KV payload length is inconsistent";
                } else if (detail::disk_kv_crc32c(buffer + kDiskKvHeaderBytes, head.payload_len) != head.crc) {
                    free_slot(slot);
                    (void)flush_index_cadence_locked();
                    ++stats.read_failures;
                    ++stats.crc_mismatches;
                    last_error = "disk KV payload CRC mismatch";
                } else {
                    std::memcpy(out.data(), buffer + kDiskKvHeaderBytes, head.payload_len);
                    ++stamp;
                    move_lru(slot, stamp);
                    auto existing = index.find(identity);
                    if (existing != index.end()) { existing->second.last_used = stamp; }
                    ++stats.reads;
                    stats.bytes_read += head.payload_len;
                    ok = true;
                }
            }
            --slot_inflight[slot]; // unpin the slot
        }
        release_pool_buffer(buffer_index); // release only after the payload has been consumed
        in_flight.fetch_sub(1, std::memory_order_relaxed);
        return ok;
    }

    // A1: one aligned write outside the single-global lock, mirroring do_one_read. The slot is
    // pinned across the pwrite; the index is updated (and, per the A2 cadence, flushed) under the
    // meta lock afterward.
    bool do_one_write(const DiskKVIdentity& identity, std::span<const std::byte> data) {
        if (identity.empty()) {
            ++stats.write_failures;
            last_error = "disk KV identity is empty";
            return false;
        }
        if (data.size() > payload_capacity) {
            ++stats.write_failures;
            last_error = "disk KV payload of " + std::to_string(data.size()) +
                         " bytes exceeds the slot capacity of " +
                         std::to_string(payload_capacity) + " bytes";
            return false;
        }
        std::uint32_t slot = 0;
        std::string header_buf;
        std::uint64_t write_stamp = 0; // the recency stamp this write claims (used consistently)
        {
            std::lock_guard lock(mutex);
            const auto existing = index.find(identity);
            if (existing != index.end()) {
                slot = existing->second.slot;
            } else {
                if (free_slots.empty() && !evict_oldest_locked()) {
                    ++stats.write_failures;
                    last_error = "disk KV store is full and every in-use slot is protected";
                    return false;
                }
                slot = free_slots.back();
                free_slots.pop_back();
            }
            ++stamp;
            write_stamp = stamp;
            detail::DiskKvSlotHeader header{};
            header.magic       = detail::kDiskKvSlotMagic;
            header.lo          = identity.lo;
            header.hi          = identity.hi;
            header.tag         = identity.tag;
            header.frontier    = identity.frontier;
            header.crc         = detail::disk_kv_crc32c(data.data(), data.size());
            header.last_used   = write_stamp;
            header.payload_len = static_cast<std::uint32_t>(data.size());
            if (!serialize_slot_header(header, header_buf)) {
                ++stats.write_failures;
                last_error = "slot header serialization failed";
                return false;
            }
            ++slot_inflight[slot]; // pin the slot (plain counter; every access is under the meta lock)
        }
        const std::uint64_t base = static_cast<std::uint64_t>(slot) * slot_size;
        // Count this transfer as in flight (serial one at a time; concurrent up to N at once).
        const std::uint64_t now_in_flight = in_flight.fetch_add(1, std::memory_order_relaxed) + 1;
        std::uint64_t peak = in_flight_peak.load(std::memory_order_relaxed);
        while (now_in_flight > peak &&
               !in_flight_peak.compare_exchange_weak(peak, now_in_flight, std::memory_order_relaxed)) {}
        bool ok = false;
        {
            std::size_t buffer_index = 0;
            acquire_pool_buffer(buffer_index);
            std::byte* buffer = io_buffers[buffer_index];
            std::memset(buffer, 0, slot_size);
            std::memcpy(buffer, header_buf.data(), header_buf.size());
            if (data.size() > 0) { std::memcpy(buffer + kDiskKvHeaderBytes, data.data(), data.size()); }
            const bool transfer_ok =
                ::pwrite(data_fd, buffer, static_cast<std::size_t>(slot_size), static_cast<off_t>(base)) ==
                static_cast<ssize_t>(slot_size);
            release_pool_buffer(buffer_index);
            std::lock_guard lock(mutex);
            if (!transfer_ok) {
                free_slot(slot);
                (void)flush_index_cadence_locked();
                ++stats.write_failures;
                last_error = "disk KV slot write failed";
            } else {
                move_lru(slot, write_stamp);
                slot_identity[slot] = identity;
                slot_in_use[slot]   = true;
                index[identity]     = Entry{slot, write_stamp};
                ++stats.writes;
                stats.bytes_written += data.size();
                flush_index_cadence_locked(); // A2: per-write persistence
                ok = true;
            }
            --slot_inflight[slot]; // unpin the slot
        }
        in_flight.fetch_sub(1, std::memory_order_relaxed);
        return ok;
    }

    // A1: submit one read as an I/O-pool task and block until it completes (used by read_bulk).
    void run_read_task(const DiskKVIdentity& identity, std::span<std::byte> out, std::atomic<bool>& failed) {
        if (!do_one_read(identity, out)) { failed.store(true, std::memory_order_relaxed); }
    }
};

DiskKVStore::DiskKVStore(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

DiskKVStore::~DiskKVStore() {
    // Close-time index flush (A2): the delivered path flushes per write, the decoupled path defers
    // to here, so a short-lived process never loses the in-memory LRU stamps to a slot-header
    // rebuild (identity set is unaffected either way).
    {
        std::lock_guard lock(impl_->mutex);
        (void)impl_->flush_index_locked();
    }
    // Stop and join the dedicated I/O thread pool (A1) before freeing the buffer pool and fd the
    // threads transfer through.
    if (impl_->concurrent_io) {
        {
            std::lock_guard lock(impl_->io_work_mutex);
            impl_->io_stopping = true;
        }
        impl_->io_work_available.notify_all();
        for (auto& thread : impl_->io_threads) {
            if (thread.joinable()) { thread.join(); }
        }
    }
    if (impl_->data_fd >= 0) { ::close(impl_->data_fd); }
    for (auto* buffer : impl_->io_buffers) {
        if (buffer != nullptr) { ::free(buffer); }
    }
}

DiskKVStore::OpenStatus
DiskKVStore::open(const std::filesystem::path& dir, std::uint32_t kv_format,
                  std::size_t max_payload_bytes, std::size_t capacity_bytes,
                  std::unique_ptr<DiskKVStore>& out, const DiskKVStoreOptions& options) {
    auto fail = [&out](std::string message) -> OpenStatus {
        out.reset();
        return OpenStatus{false, std::move(message)};
    };
    if (dir.empty()) { return fail("disk KV directory is empty"); }
    if (capacity_bytes == 0) { return fail("disk KV capacity is zero"); }
    const std::size_t slot_size =
        (kDiskKvHeaderBytes + max_payload_bytes + detail::kDiskKvAlignment - 1) &
        ~(detail::kDiskKvAlignment - 1);
    if (slot_size <= kDiskKvHeaderBytes) {
        return fail("disk KV slot size underflows the header");
    }
    if (capacity_bytes < slot_size) {
        return fail("disk KV capacity below one slot (" + std::to_string(capacity_bytes) +
                    " < " + std::to_string(slot_size) + " bytes)");
    }
    const std::size_t slot_count = capacity_bytes / slot_size;

    auto impl = std::make_unique<Impl>();
    impl->dir            = dir;
    impl->kv_format      = kv_format;
    impl->slot_size      = slot_size;
    impl->slot_count     = slot_count;
    impl->payload_capacity = slot_size - kDiskKvHeaderBytes;
    impl->capacity_bytes = slot_count * slot_size;
    impl->concurrent_io          = options.concurrent_io;
    impl->max_inflight           = options.max_inflight < 1 ? 8 : options.max_inflight;
    impl->decoupled_index_flush  = options.decoupled_index_flush;
    impl->index_flush_interval   = options.index_flush_interval < 1 ? 16 : options.index_flush_interval;
    impl->data_path      = (dir / "ninfer_disk_kv.dat").string();
    impl->index_path     = (dir / "ninfer_disk_kv.idx").string();
    impl->meta_path      = (dir / "ninfer_disk_kv.meta").string();

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const bool data_exists = std::filesystem::exists(impl->data_path);
    if (data_exists) {
        if (!std::filesystem::exists(impl->meta_path)) {
            return fail("disk KV meta file is missing for the existing data file; refusing to "
                        "adopt a store of unknown KV format");
        }
        MetaRecord meta;
        if (!read_meta(impl->meta_path, meta)) {
            return fail("disk KV meta file is unreadable or corrupt");
        }
        if (meta.kv_format != kv_format) {
            return fail("disk KV format mismatch: store records " + format_name(meta.kv_format) +
                        ", engine requires " + format_name(kv_format) +
                        "; remove the store directory or match the KV format");
        }
        // slot_size is the payload class (a function of KV format and max payload); a different
        // size means the data cannot be mixed, so it stays a hard fail. slot_count is pure
        // capacity and is adopted below (resize + meta rewrite), never an error.
        if (meta.slot_size != slot_size) {
            return fail("disk KV slot size mismatch: store records " +
                        std::to_string(meta.slot_size) + ", this open requires " +
                        std::to_string(slot_size) +
                        "; remove the store directory or match the payload class");
        }
        const bool adopt_capacity = meta.slot_count != slot_count;
        // O_DIRECT is the tier's memory contract (no page-cache residency for the data file);
        // there is deliberately no buffered fallback -- a filesystem without direct I/O starts
        // the tier disabled with an observable reason.
        impl->data_fd = ::open(impl->data_path.c_str(), O_RDWR | O_DIRECT);
        if (impl->data_fd < 0) {
            return fail("cannot open disk KV data file with O_DIRECT (direct I/O unsupported on "
                        "this filesystem), tier disabled: " + impl->data_path);
        }
        if (!impl->alloc_buffers()) {
            ::close(impl->data_fd);
            impl->data_fd = -1;
            return fail("cannot allocate the disk KV aligned I/O buffer");
        }
        if (adopt_capacity) {
            // Capacity changed since the store was written: adopt it. Expanding sparse-extends the
            // data file (the new region reads as zero => empty slot headers); shrinking truncates
            // it. Both cases persist the new slot_count. The index below then reconciles: a
            // shrunken index is rejected by parse_index (entry_count > slot_count, or a slot >=
            // slot_count) and rebuilt by the existing slow path, which prunes out-of-bounds entries
            // and persists the result atomically; an expanded index is adopted on the fast path and
            // the new empty slots enter the free set. No new index-side code is needed.
            if (::ftruncate(impl->data_fd, static_cast<off_t>(impl->capacity_bytes)) != 0) {
                ::close(impl->data_fd);
                impl->data_fd = -1;
                return fail("cannot resize disk KV data file to the requested capacity");
            }
            if (!write_meta(impl->meta_path, kv_format, slot_size, slot_count)) {
                ::close(impl->data_fd);
                impl->data_fd = -1;
                return fail("cannot rewrite disk KV meta file");
            }
        } else {
            // Same capacity: keep the strict size check (the p5 corruption-detection contract is
            // unchanged); the size was not just established by ftruncate.
            struct stat st;
            if (::fstat(impl->data_fd, &st) != 0 ||
                static_cast<std::size_t>(st.st_size) != impl->capacity_bytes) {
                ::close(impl->data_fd);
                impl->data_fd = -1;
                return fail("disk KV data file size does not match the recorded geometry");
            }
        }
    } else {
        impl->data_fd = ::open(impl->data_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_DIRECT, 0644);
        if (impl->data_fd < 0) {
            return fail("cannot create disk KV data file with O_DIRECT (direct I/O unsupported on "
                        "this filesystem), tier disabled: " + impl->data_path);
        }
        if (!impl->alloc_buffers()) {
            ::close(impl->data_fd);
            impl->data_fd = -1;
            (void)::unlink(impl->data_path.c_str());
            return fail("cannot allocate the disk KV aligned I/O buffer");
        }
        if (::ftruncate(impl->data_fd, static_cast<off_t>(impl->capacity_bytes)) != 0) {
            ::close(impl->data_fd);
            impl->data_fd = -1;
            return fail("cannot size disk KV data file");
        }
        if (!write_meta(impl->meta_path, kv_format, slot_size, slot_count)) {
            ::close(impl->data_fd);
            impl->data_fd = -1;
            return fail("cannot write disk KV meta file");
        }
    }

    {
        std::lock_guard lock(impl->mutex);
        IndexRecord record;
        std::string buf;
        // The fast path trusts the index only when it is complete: in the delivered (per-write
        // flush) mode the on-disk index always matches the slot contents, so a structurally valid
        // index is adopted as-is. In the decoupled mode the index is explicitly permitted to lag
        // (bounded-cadence + close-time flush), so a structurally valid index may still be stale
        // (fewer entries than the slots actually present); it is never trusted, and the store
        // always reconciles by scanning the self-describing slot headers (magic + CRC). That is the
        // "a missing/stale index is recoverable by scanning slot headers" guarantee the decoupled
        // mode advertises: no recently-written slot is lost to a lagging index.
        if (!impl->decoupled_index_flush &&
            read_whole_file(impl->index_path, buf) && parse_index(buf, impl->slot_count, record)) {
            impl->adopt_index(record); // fast path: the index is complete and structurally valid
        } else {
            // Slow one-shot path: the index is missing, corrupt, or (decoupled) permitted to lag;
            // rebuild it from the self-describing slot headers (magic + CRC gate) and persist it
            // atomically.
            impl->refresh_index_locked();
        }
    }
    impl->start_io_pool(); // A1: the dedicated I/O threads are idle until a bulk transfer submits
    out = std::unique_ptr<DiskKVStore>(new DiskKVStore(std::move(impl)));
    return OpenStatus{true, {}};
}

bool DiskKVStore::write(const DiskKVIdentity& identity, std::span<const std::byte> data) {
    if (impl_->concurrent_io) {
        return impl_->do_one_write(identity, data); // A1: pinned-slot, pool-buffer, lock-split write
    }
    std::lock_guard lock(impl_->mutex);
    if (identity.empty()) {
        ++impl_->stats.write_failures;
        impl_->last_error = "disk KV identity is empty";
        return false;
    }
    if (data.size() > impl_->payload_capacity) {
        ++impl_->stats.write_failures;
        impl_->last_error = "disk KV payload of " + std::to_string(data.size()) +
                            " bytes exceeds the slot capacity of " +
                            std::to_string(impl_->payload_capacity) + " bytes";
        return false;
    }
    std::uint32_t slot = 0;
    const auto existing = impl_->index.find(identity);
    if (existing != impl_->index.end()) {
        slot = existing->second.slot;
    } else {
        if (impl_->free_slots.empty() && !impl_->evict_oldest_locked()) {
            ++impl_->stats.write_failures;
            impl_->last_error = "disk KV store is full and every in-use slot is protected";
            return false;
        }
        slot = impl_->free_slots.back();
        impl_->free_slots.pop_back();
    }
    ++impl_->stamp;
    detail::DiskKvSlotHeader header{};
    header.magic       = detail::kDiskKvSlotMagic;
    header.lo          = identity.lo;
    header.hi          = identity.hi;
    header.tag         = identity.tag;
    header.frontier    = identity.frontier;
    header.crc         = detail::disk_kv_crc32c(data.data(), data.size());
    header.last_used   = impl_->stamp;
    header.payload_len = static_cast<std::uint32_t>(data.size());
    std::string header_buf;
    if (!serialize_slot_header(header, header_buf)) {
        ++impl_->stats.write_failures;
        impl_->last_error = "slot header serialization failed";
        return false;
    }
    const std::uint64_t base = static_cast<std::uint64_t>(slot) * impl_->slot_size;
    // Whole-slot aligned write (O_DIRECT): header + payload + zero pad staged in the aligned
    // buffer, moved in one transfer. No fsync: the tier is a content-identity/CRC-guarded
    // cache, a torn slot is a read miss (the restore path falls back to recompute), and the
    // meta/index files keep the buffered + fsync + atomic-replace durability.
    std::memset(impl_->io_buf, 0, impl_->slot_size);
    std::memcpy(impl_->io_buf, header_buf.data(), header_buf.size());
    if (data.size() > 0) { std::memcpy(impl_->io_buf + kDiskKvHeaderBytes, data.data(), data.size()); }
    if (::pwrite(impl_->data_fd, impl_->io_buf, static_cast<std::size_t>(impl_->slot_size),
                 static_cast<off_t>(base)) != static_cast<ssize_t>(impl_->slot_size)) {
        impl_->free_slot(slot);
        ++impl_->stats.write_failures;
        impl_->last_error = "disk KV slot write failed";
        return false;
    }
    impl_->move_lru(slot, impl_->stamp);
    impl_->slot_identity[slot] = identity;
    impl_->slot_in_use[slot]   = true;
    impl_->index[identity]     = Impl::Entry{slot, impl_->stamp};
    ++impl_->stats.writes;
    impl_->stats.bytes_written += data.size();
    (void)impl_->flush_index_cadence_locked(); // A2: per-write (delivered) or bounded-cadence
    return true;
}

bool DiskKVStore::read(const DiskKVIdentity& identity, std::span<std::byte> out) {
    if (impl_->concurrent_io) {
        return impl_->do_one_read(identity, out); // A1: pinned-slot, pool-buffer, lock-split read
    }
    std::lock_guard lock(impl_->mutex);
    const auto existing = impl_->index.find(identity);
    if (existing == impl_->index.end()) {
        ++impl_->stats.read_failures;
        impl_->last_error = "disk KV identity is not resident";
        return false;
    }
    const std::uint32_t slot = existing->second.slot;
    const std::uint64_t base = static_cast<std::uint64_t>(slot) * impl_->slot_size;
    // Whole-slot aligned read (O_DIRECT): one transfer brings the header and the full payload
    // range into the staging buffer; the caller's (unaligned) span is filled by copy.
    if (::pread(impl_->data_fd, impl_->io_buf, static_cast<std::size_t>(impl_->slot_size),
                static_cast<off_t>(base)) != static_cast<ssize_t>(impl_->slot_size)) {
        impl_->free_slot(slot);
        (void)impl_->flush_index_cadence_locked();
        ++impl_->stats.read_failures;
        impl_->last_error = "disk KV slot read failed";
        return false;
    }
    detail::DiskKvSlotHeader head;
    if (!parse_slot_header_span(std::span<const std::byte>(impl_->io_buf, kDiskKvHeaderBytes), head) ||
        head.magic != detail::kDiskKvSlotMagic ||
        head.lo != identity.lo || head.hi != identity.hi || head.tag != identity.tag ||
        head.frontier != identity.frontier) {
        // Torn header or foreign content: report as missing, drop only this slot, keep every
        // other identity.
        impl_->free_slot(slot);
        (void)impl_->flush_index_cadence_locked();
        ++impl_->stats.read_failures;
        ++impl_->stats.identity_mismatches;
        impl_->last_error = "disk KV slot failed identity verification";
        return false;
    }
    if (head.payload_len > impl_->payload_capacity || head.payload_len > out.size()) {
        impl_->free_slot(slot);
        (void)impl_->flush_index_cadence_locked();
        ++impl_->stats.read_failures;
        impl_->last_error = "disk KV payload length is inconsistent";
        return false;
    }
    const std::size_t payload_len = head.payload_len;
    const auto* payload = impl_->io_buf + kDiskKvHeaderBytes;
    if (detail::disk_kv_crc32c(payload, payload_len) != head.crc) {
        impl_->free_slot(slot);
        (void)impl_->flush_index_cadence_locked();
        ++impl_->stats.read_failures;
        ++impl_->stats.crc_mismatches;
        impl_->last_error = "disk KV payload CRC mismatch";
        return false;
    }
    std::memcpy(out.data(), payload, payload_len);
    // A successful read refreshes the recency stamp (in-memory; it persists with the next index
    // flush, and the rebuild path falls back to the slot's persisted stamp).
    ++impl_->stamp;
    impl_->move_lru(slot, impl_->stamp);
    existing->second.last_used = impl_->stamp;
    ++impl_->stats.reads;
    impl_->stats.bytes_read += payload_len;
    return true;
}

void DiskKVStore::advise_read(const DiskKVIdentity& identity) const {
    std::lock_guard lock(impl_->mutex);
    const auto existing = impl_->index.find(identity);
    if (existing == impl_->index.end()) { return; }
    const std::uint64_t base = static_cast<std::uint64_t>(existing->second.slot) * impl_->slot_size;
    // Advisory pre-announce of the whole slot range. With O_DIRECT the kernel page cache is
    // bypassed, so this is a no-op on current Linux; it keeps the sequential intent explicit and
    // effective if the store is ever opened on a direct-I/O path with kernel-assisted readahead.
    (void)::posix_fadvise(impl_->data_fd, static_cast<off_t>(base),
                          static_cast<off_t>(impl_->slot_size), POSIX_FADV_WILLNEED);
}

bool DiskKVStore::read_bulk(const std::vector<DiskKVIdentity>& identities,
                            const std::vector<std::span<std::byte>>& outputs) {
    if (identities.empty()) { return true; }
    if (outputs.size() != identities.size()) {
        return false;
    }
    // Serial path (delivered behavior): read the batch one at a time.
    if (!impl_->concurrent_io) {
        bool all_ok = true;
        for (std::size_t i = 0; i < identities.size(); ++i) {
            if (!impl_->do_one_read(identities[i], outputs[i])) { all_ok = false; }
        }
        return all_ok;
    }
    // Concurrent path (A1): submit every transfer to the dedicated I/O pool so the batch runs at
    // queue depth up to max_inflight; block until all complete. The pool's thread count (==
    // max_inflight) caps the number of simultaneously in-flight aligned transfers.
    std::atomic<bool> any_failed{false};
    std::atomic<int> remaining{static_cast<int>(identities.size())};
    std::mutex done_mutex;
    std::condition_variable done_cv;
    for (std::size_t i = 0; i < identities.size(); ++i) {
        const DiskKVIdentity id = identities[i];
        auto out_span = outputs[i];
        auto task = [this, id, out_span, &any_failed, &remaining, &done_mutex, &done_cv] {
            if (!impl_->do_one_read(id, out_span)) {
                any_failed.store(true, std::memory_order_relaxed);
            }
            int left = remaining.fetch_sub(1, std::memory_order_acq_rel) - 1;
            if (left == 0) {
                std::lock_guard lock(done_mutex);
                done_cv.notify_all();
            }
        };
        {
            std::lock_guard lock(impl_->io_work_mutex);
            impl_->io_work.push_back(std::move(task));
        }
        impl_->io_work_available.notify_one();
    }
    {
        std::unique_lock lock(done_mutex);
        done_cv.wait(lock, [&] { return remaining.load(std::memory_order_acquire) == 0; });
    }
    return !any_failed.load();
}

std::uint64_t DiskKVStore::in_flight_count() const noexcept {
    return impl_->in_flight.load(std::memory_order_relaxed);
}
std::uint64_t DiskKVStore::in_flight_peak() const noexcept {
    return impl_->in_flight_peak.load(std::memory_order_relaxed);
}

bool DiskKVStore::contains(const DiskKVIdentity& identity) const {
    std::lock_guard lock(impl_->mutex);
    return impl_->index.count(identity) != 0;
}

void DiskKVStore::touch(const DiskKVIdentity& identity) {
    std::lock_guard lock(impl_->mutex);
    auto existing = impl_->index.find(identity);
    if (existing == impl_->index.end()) { return; }
    ++impl_->stamp;
    impl_->move_lru(existing->second.slot, impl_->stamp);
    existing->second.last_used = impl_->stamp;
}

bool DiskKVStore::evict_oldest() {
    std::lock_guard lock(impl_->mutex);
    if (!impl_->evict_oldest_locked()) {
        impl_->last_error = "no evictable disk KV slot";
        return false;
    }
    (void)impl_->flush_index_cadence_locked(); // A2: per-write (delivered) or bounded-cadence
    return true;
}

bool DiskKVStore::make_room(std::size_t slots) {
    std::lock_guard lock(impl_->mutex);
    for (;;) {
        if (impl_->free_slots.size() >= slots) { return true; }
        if (!impl_->evict_oldest_locked()) {
            impl_->last_error = "cannot free disk KV slots: in-use slots are protected";
            return false;
        }
    }
}

void DiskKVStore::protect(const DiskKVIdentity& identity) {
    std::lock_guard lock(impl_->mutex);
    if (impl_->index.count(identity) != 0) { impl_->protected_.insert(identity); }
}

void DiskKVStore::unprotect(const DiskKVIdentity& identity) {
    std::lock_guard lock(impl_->mutex);
    impl_->protected_.erase(identity);
}

std::vector<DiskKVIdentity> DiskKVStore::active_identities() const {
    std::lock_guard lock(impl_->mutex);
    std::vector<DiskKVIdentity> identities;
    identities.reserve(impl_->index.size());
    for (const auto& [identity, entry] : impl_->index) { (void)entry; identities.push_back(identity); }
    return identities;
}

bool DiskKVStore::erase(const DiskKVIdentity& identity) {
    std::lock_guard lock(impl_->mutex);
    const auto existing = impl_->index.find(identity);
    if (existing == impl_->index.end()) {
        impl_->last_error = "disk KV identity is not resident";
        return false;
    }
    impl_->index.erase(existing);
    impl_->free_slot(existing->second.slot);
    impl_->protected_.erase(identity);
    (void)impl_->flush_index_cadence_locked(); // A2: per-write (delivered) or bounded-cadence
    return true;
}

void DiskKVStore::refresh_index() {
    std::lock_guard lock(impl_->mutex);
    impl_->refresh_index_locked();
}

void DiskKVStore::flush_index() {
    std::lock_guard lock(impl_->mutex);
    (void)impl_->flush_index_locked();
}

std::size_t DiskKVStore::capacity_bytes() const noexcept { return impl_->capacity_bytes; }
std::size_t DiskKVStore::used_bytes() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->index.size() * impl_->slot_size;
}
std::size_t DiskKVStore::active_pages() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->index.size();
}
std::size_t DiskKVStore::slot_size() const noexcept { return impl_->slot_size; }
std::size_t DiskKVStore::slot_count() const noexcept { return impl_->slot_count; }
std::uint32_t DiskKVStore::kv_format() const noexcept { return impl_->kv_format; }
const std::string& DiskKVStore::last_error() const noexcept { return impl_->last_error; }
DiskKVStats DiskKVStore::stats() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->stats;
}

} // namespace ninfer