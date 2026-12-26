// SPDX-License-Identifier: MIT
// Rules of the ray tracing in the front end (NMV2AccelerationStructure.inc) that need nothing of Metal. Plain C++, tested by
// tests/nm_ray_rules_test.cpp.
#ifndef NM_RAY_RULES_H
#define NM_RAY_RULES_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

// A function as its pipeline or a program knows it. The hashes are of 32 bytes each.
struct NmRayFunction {
    const void *object;
    bool intersection; // [[intersection(...)]]
    const char *name;
    const uint8_t *code, *constants;
};
// The number of `wanted` in a pipeline that is linked with `count` functions, linked(i): its place among them, from 1. A program may
// have made the same function twice, from one library with the same constants. 0: it is no intersection function, or the pipeline was
// linked with none like it; one that only has the same name does something else, and to call that instead would be wrong.
template <class Linked> static inline uint32_t nm_ray_function_number(uint32_t count, const Linked &linked, const NmRayFunction &wanted) {
    if (!wanted.object || !wanted.intersection) return 0;
    for (uint32_t i = 0; i < count; ++i) if (linked(i).object == wanted.object) return i + 1;
    for (uint32_t i = 0; i < count; ++i) {
        const NmRayFunction f = linked(i);
        if (f.intersection && f.name && wanted.name && !std::strcmp(f.name, wanted.name) && !std::memcmp(f.code, wanted.code, 32) && !std::memcmp(f.constants, wanted.constants, 32)) return i + 1;
    }
    return 0;
}

// How to declare a buffer of a table of intersection functions, as MTLResourceUsage. The functions may write to it, and the encoder
// does not know whether they do; declared as read, nothing behind it would wait for that.
static constexpr uint32_t nm_ray_table_buffer_usage(bool read_only_for_the_gpu) { return read_only_for_the_gpu ? 1u : 1u | 2u; }

// Which other structures a structure of instances needs. A build changes that when it runs and not when it is encoded: until then the
// GPU reads the structure as it was, and what is encoded behind the build reads it as it will be. `List` is a strong reference to a list
// that never changes, and null is one without anything.
template <class List> class NmRayParts {
    struct Coming { uint64_t build; List list; };
    std::mutex mutex_;
    List now_{};
    std::vector<Coming> coming_;
    uint64_t builds_ = 0;

public:
    // A build from its encoding to its end. When it goes without having run, what it would have needed goes too.
    class Build {
        const std::shared_ptr<NmRayParts> of_;
        const uint64_t number_;

    public:
        Build(std::shared_ptr<NmRayParts> of, uint64_t number) : of_(std::move(of)), number_(number) {}
        Build(const Build &) = delete;
        Build &operator=(const Build &) = delete;
        ~Build() { of_->end(number_, nullptr); }
        // It has run, and this is what the structure has instances of now.
        void done(List list) const { of_->end(number_, &list); }
    };
    static std::shared_ptr<const Build> encode(const std::shared_ptr<NmRayParts> &of, const std::vector<List> &may_need) {
        const std::lock_guard<std::mutex> lock(of->mutex_);
        const uint64_t number = ++of->builds_;
        for (const List &one : may_need) if (one) of->coming_.push_back({number, one});
        return std::make_shared<const Build>(of, number);
    }
    List now() {
        const std::lock_guard<std::mutex> lock(mutex_);
        return now_;
    }
    // Everything that somebody may need who uses the structure at this point of the encoding
    std::vector<List> all() {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::vector<List> r;
        if (now_) r.push_back(now_);
        for (const Coming &c : coming_) r.push_back(c.list);
        return r;
    }

private:
    void end(uint64_t build, List *list) {
        std::vector<Coming> gone; // Like what *list gets, it goes when the lock is open again: a structure may go with it
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto from = std::partition(coming_.begin(), coming_.end(), [&](const Coming &c) { return c.build != build; });
        gone.assign(std::make_move_iterator(from), std::make_move_iterator(coming_.end()));
        coming_.erase(from, coming_.end());
        if (list) std::swap(now_, *list);
    }
};

#endif
