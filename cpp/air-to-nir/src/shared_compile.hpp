// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// What lets the threads of a process compile at the same time with one compiler (nm_air_compile_shared,
// air_to_nir_cabi.cpp). Method: UniXNU/NativeMetal pull request 96, a21c97df71 (BSD-2-Clause-Patent): a compiler is only
// read once it is made, as Turnip shares its ir3_compiler, so a lock is needed for making and dropping it and not for a
// compile; equal requests that run at the same moment are joined. Written anew for this tree. The two places for large
// programs and the count of what runs at once are its own.
#pragma once

#include "air_to_nir/air_cache_cabi.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#if defined(__APPLE__)
#include <os/lock.h>
#endif

namespace nm::air {

// A lock that knows its owner: on macOS a thread that waits for it lends the owner its priority. A condition variable or a
// semaphore cannot do that, and the window system would wait for a compile that a background thread is not given time for.
// The thread that locks must be the one that unlocks.
class OwnedLock {
  public:
#if defined(__APPLE__)
    void lock() { os_unfair_lock_lock(&lock_); }
    bool try_lock() { return os_unfair_lock_trylock(&lock_); }
    void unlock() { os_unfair_lock_unlock(&lock_); }

  private:
    os_unfair_lock lock_ = OS_UNFAIR_LOCK_INIT;
#else
    void lock() { lock_.lock(); }
    bool try_lock() { return lock_.try_lock(); }
    void unlock() { lock_.unlock(); }

  private:
    std::mutex lock_;
#endif
};

// How many compiles run at the same moment, and for how long: a log line made from it tells whether they really overlapped
// and how much time that saved.
class CompileMeter {
  public:
    void begin() { change(1, 0u); }     // a compile starts, or goes on after it waited for a place
    void pause() { change(-1, 0u); }    // it waits for one
    void end() { change(-1, 1u); }      // it is over

    void read(NmAirSharedStats &out) {
        std::lock_guard<OwnedLock> guard(lock_);
        add_time();
        out.programs = programs_;
        out.most = static_cast<uint32_t>(most_);
        out.work_ns = work_ns_;
        out.wall_ns = wall_ns_;
    }

  private:
    using Clock = std::chrono::steady_clock;
    void change(int by, uint32_t over) {
        std::lock_guard<OwnedLock> guard(lock_);
        add_time();
        running_ += by;
        most_ = std::max(most_, running_);
        programs_ += over;
    }
    void add_time() {
        const Clock::time_point now = Clock::now();
        const auto ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - since_).count());
        if (running_ > 0) {
            wall_ns_ += ns;
            work_ns_ += ns * static_cast<uint64_t>(running_);
        }
        since_ = now;
    }
    OwnedLock lock_;
    Clock::time_point since_ = Clock::now();
    int running_ = 0, most_ = 0;
    uint32_t programs_ = 0u;
    uint64_t work_ns_ = 0u, wall_ns_ = 0u;
};

// Two places for programs that take hundreds of megabytes while they are compiled (Core Animation's shader for every case
// at once: 200 MB). Small ones do not ask. A thread keeps its place only while it compiles, and a compile waits for
// nothing else, so the places are always given back.
class LargeCompileGate {
  public:
    static constexpr int kPlaces = 2;

    // A place, or -1 when both are taken.
    int try_enter() {
        for (int i = 0; i < kPlaces; ++i) {
            if (places_[i].try_lock()) return i;
        }
        return -1;
    }
    // Waits for a place. It waits for one of the two, not for whichever is free first, because only then its owner gets the
    // priority of the waiting thread.
    int enter() {
        waited_.fetch_add(1u, std::memory_order_relaxed);
        const int i = static_cast<int>(turn_.fetch_add(1u, std::memory_order_relaxed) % static_cast<unsigned>(kPlaces));
        meter.pause();
        places_[i].lock();
        meter.begin();
        return i;
    }
    void leave(int place) { places_[place].unlock(); }

    uint32_t waited() const { return waited_.load(std::memory_order_relaxed); }

    CompileMeter meter;   // of the compiles that use this gate: one that waits here does not run

  private:
    OwnedLock places_[kPlaces];
    std::atomic<unsigned> turn_{0};
    std::atomic<uint32_t> waited_{0};
};

// The place one compile holds, given back when it goes out of scope. Without a gate there is no limit.
class LargeCompilePlace {
  public:
    explicit LargeCompilePlace(LargeCompileGate *gate) : gate_(gate) {}
    ~LargeCompilePlace() {
        if (place_ >= 0) gate_->leave(place_);
    }
    LargeCompilePlace(const LargeCompilePlace &) = delete;
    LargeCompilePlace &operator=(const LargeCompilePlace &) = delete;

    // False: both places are taken.
    bool try_take() {
        if (gate_ && place_ < 0) place_ = gate_->try_enter();
        return !gate_ || place_ >= 0;
    }
    void take() {
        if (!try_take()) place_ = gate_->enter();
    }

  private:
    LargeCompileGate *gate_;
    int place_ = -1;
};

// The compiles that run at this moment, by cache key.
class RunningCompiles {
  public:
    using Key = std::array<uint8_t, NM_AIR_CACHE_KEY_BYTES>;

    struct Compile {
        OwnedLock busy;   // held by the compiling thread until the result is there
        NmAirStatus status = NM_AIR_ERR_OUT_OF_MEMORY;
        NmAirCompiledShader result{};
        ~Compile() { nm_air_shader_free(&result); }
    };

    // The running compile of this key. `mine`: there was none, the caller compiles, then calls publish() and leave();
    // otherwise it calls wait().
    std::shared_ptr<Compile> join(const Key &key, bool &mine) {
        auto fresh = std::make_shared<Compile>();
        fresh->busy.lock();   // before anybody can see it
        std::shared_ptr<Compile> running;
        {
            std::lock_guard<OwnedLock> guard(lock_);
            auto [it, inserted] = table_.try_emplace(key, fresh);
            if (!inserted) running = it->second;
        }
        mine = !running;
        if (mine) return fresh;
        fresh->busy.unlock();
        joined_.fetch_add(1u, std::memory_order_relaxed);
        return running;
    }

    // The caller's compile is over: the threads that wait, and those that join until leave(), get copies of `shader`.
    static void publish(Compile &c, NmAirStatus status, const NmAirCompiledShader &shader) {
        const NmAirStatus copied = nm_air_shader_clone(&shader, &c.result);
        c.status = (copied == NM_AIR_OK) ? status : copied;
        c.busy.unlock();
    }

    // From now on a request with this key is compiled again.
    void leave(const Key &key) {
        std::lock_guard<OwnedLock> guard(lock_);
        table_.erase(key);
    }

    static NmAirStatus wait(Compile &c, NmAirCompiledShader &out) {
        std::lock_guard<OwnedLock> guard(c.busy);
        const NmAirStatus copied = nm_air_shader_clone(&c.result, &out);
        return (copied == NM_AIR_OK) ? c.status : copied;
    }

    uint32_t joined() const { return joined_.load(std::memory_order_relaxed); }

  private:
    struct KeyHash {
        size_t operator()(const Key &k) const noexcept {   // the key is a SHA-256: any part of it is a hash
            size_t h = 0;
            std::memcpy(&h, k.data(), sizeof(h));
            return h;
        }
    };
    OwnedLock lock_;
    std::unordered_map<Key, std::shared_ptr<Compile>, KeyHash> table_;
    std::atomic<uint32_t> joined_{0};
};

// The compilers of the process: one per chip, made when the first program needs it and dropped after a while without use.
class SharedCompilers {
  public:
    // nullptr when it cannot be made. Every acquire() that gave one needs a release().
    NmAirCompiler *acquire(uint32_t chip_id) {
        std::lock_guard<OwnedLock> guard(lock_);
        for (Entry &e : entries_) {
            if (e.chip_id != chip_id) continue;
            ++e.users;
            return e.compiler;
        }
        NmAirCompiler *made = nullptr;
        if (nm_air_compiler_create(chip_id, &made) != NM_AIR_OK || !made) return nullptr;
        entries_.push_back(Entry{chip_id, made, 1u, {}});
        return made;
    }

    // True: the caller has to call trim() after the idle time; nobody else is going to.
    bool release(uint32_t chip_id) {
        std::lock_guard<OwnedLock> guard(lock_);
        for (Entry &e : entries_) {
            if (e.chip_id != chip_id) continue;
            --e.users;
            e.last_use = Clock::now();
        }
        const bool ask = !trim_asked_;
        trim_asked_ = true;
        return ask;
    }

    // Drops every compiler that has not been used for `idle_ns`. Returns after how many nanoseconds to call it again; 0: none
    // is left, the next release() asks for the next call.
    uint64_t trim(uint64_t idle_ns) {
        std::lock_guard<OwnedLock> guard(lock_);
        uint64_t again = 0u;
        const Clock::time_point now = Clock::now();
        for (size_t i = 0; i < entries_.size();) {
            Entry &e = entries_[i];
            uint64_t left = idle_ns ? idle_ns : 1u;
            if (e.users == 0u) {
                const auto idle = std::chrono::duration_cast<std::chrono::nanoseconds>(now - e.last_use).count();
                left = (idle >= 0 && static_cast<uint64_t>(idle) < idle_ns) ? idle_ns - static_cast<uint64_t>(idle) : 0u;
            }
            if (left == 0u) {
                nm_air_compiler_destroy(e.compiler);
                entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
            if (again == 0u || left < again) again = left;
            ++i;
        }
        if (entries_.empty()) trim_asked_ = false;
        return again;
    }

  private:
    using Clock = std::chrono::steady_clock;
    struct Entry {
        uint32_t chip_id;
        NmAirCompiler *compiler;
        uint32_t users;
        Clock::time_point last_use;
    };
    OwnedLock lock_;
    std::vector<Entry> entries_;
    bool trim_asked_ = false;
};

} // namespace nm::air
