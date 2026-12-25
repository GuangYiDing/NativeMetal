// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host test of nm_io.h: the order of the command buffers of an IO queue, reads at the edges of a file, and the pieces of a
// texture load put together again against a direct copy.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../nm_io.h"

namespace {
int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
                                       std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); ++g_fail; } } while (0)
using Ids = std::vector<uint64_t>;

void test_order() {
    nm_io::Order serial(true, 8);
    const uint64_t a = serial.add(), b = serial.add();
    serial.commit(b);
    CHECK(serial.start().empty(), "a serial queue runs the second buffer before the first");
    serial.commit(a);
    CHECK(serial.start() == Ids{a} && serial.start().empty(), "a serial queue runs one buffer once");
    serial.finish(a);
    CHECK(serial.start() == Ids{b}, "a serial queue goes on with the next buffer");

    nm_io::Order q(false, 2);
    const uint64_t c = q.add(), d = q.add(), e = q.add();
    q.commit(d);
    q.commit(e);
    CHECK((q.start() == Ids{d, e}), "a concurrent queue does not wait for a buffer that is only enqueued");
    q.commit(c);
    CHECK(q.start().empty(), "a third buffer runs with a limit of two");
    q.barrier();
    const uint64_t f = q.add();
    q.commit(f);
    q.finish(e);
    CHECK(q.start() == Ids{c}, "the buffer in front of a barrier goes first");
    q.finish(d);
    CHECK(q.start().empty(), "a buffer behind a barrier waits for all in front of it");
    q.finish(c);
    CHECK(q.start() == Ids{f}, "a buffer behind a barrier runs after them");
    q.finish(f);
    q.finish(f);
    q.barrier();
    const uint64_t g = q.add();
    q.commit(g);
    CHECK(q.start() == Ids{g}, "a barrier in an empty queue holds nothing up");
}

void test_read(int fd, const std::vector<uint8_t> &file) {
    std::vector<uint8_t> to(file.size());
    const auto go = [] { return false; };
    CHECK(nm_io::read_file(fd, to.data(), file.size() - 7, 7, go) == 0 && !std::memcmp(to.data(), &file[7], file.size() - 7),
          "a read across pieces, up to the last byte");
    CHECK(nm_io::read_file(fd, to.data(), 8, file.size() - 7, go) == nm_io::kEndOfFile, "one byte behind the end");
    CHECK(nm_io::read_file(fd, to.data(), 8, UINT64_MAX - 3, go) == nm_io::kEndOfFile, "an offset that overflows");
    CHECK(nm_io::read_file(fd, to.data(), 0, file.size() + 9, go) == 0, "nothing to read");
    CHECK(nm_io::read_file(-1, to.data(), 1, 0, go) == EBADF, "no file");
    int asked = 0;
    CHECK(nm_io::read_file(fd, to.data(), file.size(), 0, [&] { return ++asked > 1; }) == nm_io::kCancelled && asked == 2,
          "cancelled after the first piece, asked %d times", asked);
}

void test_pieces(const std::vector<uint8_t> &file) {
    struct Case {
        nm_io::TextureLoad load;
        uint64_t most;
        size_t pieces;
    };
    const Case cases[] = {
        {{64, 32, 1, 1, 1, 4, 256, 8192}, 1u << 20, 1}, {{64, 32, 1, 1, 1, 4, 0, 0}, 1000, 11},
        {{10, 7, 3, 1, 1, 4, 48, 400}, 100, 12},        {{13, 9, 2, 4, 4, 16, 80, 300}, 160, 4},
        {{5, 5, 1, 1, 1, 8, 64, 0}, 1, 5},
    };
    for (const Case &c : cases) {
        const auto &l = c.load;
        const uint32_t used = (l.width + l.block_w - 1) / l.block_w * l.block_bytes, rows = (l.height + l.block_h - 1) / l.block_h;
        const uint64_t row_bytes = l.row_bytes ? l.row_bytes : used, image = l.image_bytes ? l.image_bytes : row_bytes * rows;
        std::vector<uint8_t> want(size_t(used) * rows * l.depth), got(want.size());
        for (uint32_t z = 0; z < l.depth; ++z)
            for (uint32_t r = 0; r < rows; ++r) std::memcpy(&want[(z * rows + r) * used], &file[z * image + r * row_bytes], used);
        const auto pieces = nm_io::texture_pieces(l, c.most);
        CHECK(pieces.size() == c.pieces, "%ux%ux%u: %zu pieces, want %zu", l.width, l.height, l.depth, pieces.size(), c.pieces);
        uint32_t texels = 0;
        for (const auto &p : pieces) {
            CHECK(p.y % l.block_h == 0 && p.y + p.height <= l.height && p.bytes <= std::max(c.most, row_bytes), "piece of %u rows", p.height);
            texels += p.height;
            const std::vector<uint8_t> staging(&file[p.offset], &file[p.offset] + p.bytes);  // exactly what is read
            for (uint32_t r = 0; r < p.rows; ++r)
                std::memcpy(&got[(p.z * rows + p.y / l.block_h + r) * used], staging.data() + r * p.row_bytes, used);
        }
        CHECK(texels == l.height * l.depth && got == want, "%ux%ux%u: the pieces are not the texture", l.width, l.height, l.depth);
    }
    CHECK(nm_io::texture_pieces({64, 4, 1, 1, 1, 4, 255, 0}, 1u << 20).empty(), "rows shorter than the texture");
    CHECK(nm_io::texture_pieces({64, 4, 2, 1, 1, 4, 256, 1023}, 1u << 20).empty(), "planes shorter than the texture");
    CHECK(nm_io::texture_pieces({64, 4, 1, 1, 1, 4, UINT64_MAX, 0}, 1u << 20).empty(), "distance overflows");
    CHECK(nm_io::texture_pieces({0, 4, 1, 1, 1, 4, 256, 0}, 1u << 20).empty(), "no width");
}
}  // namespace

int main() {
    std::vector<uint8_t> file(nm_io::kPieceBytes * 2 + 1234);
    uint32_t x = 1;
    for (uint8_t &b : file) b = uint8_t((x = x * 1664525u + 1013904223u) >> 24);
    char name[] = "/tmp/nm_io_testXXXXXX";
    const int fd = mkstemp(name);
    if (fd < 0 || write(fd, file.data(), file.size()) != ssize_t(file.size())) {
        std::perror(name);
        return 1;
    }
    unlink(name);
    test_order();
    test_read(fd, file);
    test_pieces(file);
    close(fd);
    if (g_fail) {
        std::fprintf(stderr, "FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: nm_io: order of IO command buffers, reads of a file, pieces of a texture load\n");
    return 0;
}
