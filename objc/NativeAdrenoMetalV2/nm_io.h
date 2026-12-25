// SPDX-License-Identifier: BSD-2-Clause-Patent
// The parts of MTLIOCommandQueue that are not Metal: the order of its command buffers, reading a file, and how the load of a
// texture is cut into pieces. Used by NMV2IOCommandQueue.inc and its host test.
#pragma once

#include <errno.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace nm_io {

// Which command buffers may run. A buffer gets its place when it is enqueued, or committed without that, and runs when it is
// committed, everything in front of the last barrier before it is finished, and fewer than `limit` buffers run. In a serial
// queue there is a barrier between any two. Not thread safe: the queue has a lock.
class Order {
public:
    Order(bool serial, uint32_t limit) : _serial(serial), _limit(std::max(limit, 1u)) {}

    uint64_t add() {
        if (_serial) ++_group;
        _buffers[++_last] = {_group, false, false};
        return _last;
    }
    void barrier() { ++_group; }
    void commit(uint64_t id) {
        const auto it = _buffers.find(id);
        if (it != _buffers.end()) it->second.committed = true;
    }
    // The buffers to start now. They run from here on.
    std::vector<uint64_t> start() {
        std::vector<uint64_t> ids;
        for (auto &[id, b] : _buffers) {
            if (b.group != _buffers.begin()->second.group || _running >= _limit) break;
            if (!b.committed || b.running) continue;
            b.running = true;
            ++_running;
            ids.push_back(id);
        }
        return ids;
    }
    void finish(uint64_t id) {
        const auto it = _buffers.find(id);
        if (it == _buffers.end()) return;
        if (it->second.running) --_running;
        _buffers.erase(it);
    }

private:
    struct Buffer {
        uint64_t group;
        bool committed, running;
    };
    const bool _serial;
    const uint32_t _limit;
    std::map<uint64_t, Buffer> _buffers;  // in the order of their places
    uint64_t _last = 0, _group = 0;
    uint32_t _running = 0;
};

constexpr int kEndOfFile = -1, kCancelled = -2;
constexpr uint64_t kPieceBytes = 16ull << 20;  // the most that is read before somebody looks whether to go on

// Reads exactly `size` bytes. 0, an errno, kEndOfFile when the file is shorter, or kCancelled when `cancelled` says so.
template <typename Cancelled>
int read_file(int fd, void *to, uint64_t size, uint64_t offset, Cancelled &&cancelled) {
    if (offset > static_cast<uint64_t>(INT64_MAX) || size > static_cast<uint64_t>(INT64_MAX) - offset) return kEndOfFile;
    for (uint64_t done = 0; done < size;) {
        if (cancelled()) return kCancelled;
        const size_t want = static_cast<size_t>(std::min(size - done, kPieceBytes));
        const ssize_t n = pread(fd, static_cast<uint8_t *>(to) + done, want, static_cast<off_t>(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) return errno;
        if (n == 0) return kEndOfFile;
        done += static_cast<uint64_t>(n);
    }
    return 0;
}

struct TextureLoad {
    uint32_t width, height, depth;         // texels
    uint32_t block_w, block_h, block_bytes;
    uint64_t row_bytes, image_bytes;       // of the file; 0: packed
};

struct TexturePiece {
    uint32_t z, y, height;                 // texels, from the origin of the load
    uint64_t offset;                       // in the file, from the start of the load
    uint64_t bytes;                        // to read: the last row without its padding
    uint64_t row_bytes, rows;
};

// Cuts the load into pieces of whole rows of one plane, each at most `most` bytes or one row. Fills in the packed distances.
// Empty when the distances are shorter than what they step over, or the size is zero.
inline std::vector<TexturePiece> texture_pieces(TextureLoad l, uint64_t most) {
    std::vector<TexturePiece> pieces;
    if (!l.width || !l.height || !l.depth || !l.block_w || !l.block_h || !l.block_bytes) return pieces;
    const uint64_t used = (static_cast<uint64_t>(l.width) + l.block_w - 1) / l.block_w * l.block_bytes;
    const uint64_t rows = (static_cast<uint64_t>(l.height) + l.block_h - 1) / l.block_h;
    if (!l.row_bytes) l.row_bytes = used;
    if (l.row_bytes < used || l.row_bytes > UINT64_MAX / 4 / rows) return pieces;
    if (!l.image_bytes) l.image_bytes = l.row_bytes * rows;
    if (l.depth > 1 && (l.image_bytes < l.row_bytes * (rows - 1) + used || l.image_bytes > UINT64_MAX / 4 / l.depth)) return pieces;
    const uint64_t step = std::max<uint64_t>(most / l.row_bytes, 1);
    for (uint32_t z = 0; z < l.depth; ++z) {
        for (uint64_t row = 0; row < rows; row += step) {
            const uint64_t n = std::min(step, rows - row);
            const uint32_t y = static_cast<uint32_t>(row * l.block_h);
            pieces.push_back({z, y, static_cast<uint32_t>(std::min<uint64_t>(n * l.block_h, l.height - y)),
                              z * l.image_bytes + row * l.row_bytes, (n - 1) * l.row_bytes + used, l.row_bytes, n});
        }
    }
    return pieces;
}

}  // namespace nm_io
