// q4e_second.hpp (28 Dec 2026, 404 Engine; Q4E_ON=twohost; extended to N cards): a card's launches from a thread of its own.
// A window's graph is some 200 to 600 launches, and the thread that submits it is busy until the last one is in the card's queue. One thread for all cards: card 1 gets its first
// launch when card 0 has its last, and card 0 stands in its first exchange until then (the trace of 27 Dec: 0.68 - 0.74 ms of every window under the profiler). With a thread a
// card (all(n, f): f(c) for card c) every card starts together. The helpers spin between two jobs that follow each other closely (SPIN_MS), so a job starts at once, and sleep otherwise
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <emmintrin.h>   // (_mm_pause; nvcc 12.4 does not read all of immintrin.h of GCC 13)
#endif
namespace q4e {
class Second {
  public:
    ~Second() {
        for (size_t i = 0; i < nh; ++i) {
            Helper& h = hs[i];
            if (!h.th.joinable()) continue;
            h.quit = true;
            h.raise();
            h.th.join();
        }
    }
    // both(f): f(0) here and f(1) on the helper at the same time; back when both are done. What one of them throws is thrown here (f(0)'s first), after both have ended
    template <class F>
    void both(F&& f) {
        all(2, std::forward<F>(f));
    }
    // all(n, f): f(c) for c = 0 .. n-1 at the same time (c = 0 here, the others on helpers); back when all are done. What one throws is thrown here after all have ended
    template <class F>
    void all(int n, F&& f) {
        if (n <= 1) {
            f(0);
            return;
        }
        ensure((size_t) n - 1);
        struct Call {
            F& f;
            static void run(void* p, int c) { ((Call*) p)->f(c); }
        } call{f};
        for (int c = 1; c < n; ++c) {
            Helper& h = hs[(size_t) c - 1];
            h.fn = &Call::run, h.arg = &call, h.idx = c, h.err = nullptr;
            h.raise();
        }
        std::exception_ptr e0;
        try {
            f(0);
        } catch (...) {
            e0 = std::current_exception();
        }
        for (int c = 1; c < n; ++c) {
            Helper& h = hs[(size_t) c - 1];
            const unsigned seen = h.want.load(std::memory_order_relaxed);
            while (h.done.load(std::memory_order_acquire) != seen) relax();
        }
        if (e0) std::rethrow_exception(e0);
        for (int c = 1; c < n; ++c) {
            Helper& h = hs[(size_t) c - 1];
            if (h.err) {
                std::exception_ptr e = h.err;
                h.err = nullptr;
                std::rethrow_exception(e);
            }
        }
    }

  private:
    static void relax() {
#if defined(__x86_64__)
        _mm_pause();
#endif
    }
    struct Helper {
        ~Helper() {
            if (!th.joinable()) return;
            quit = true;
            raise();
            th.join();
        }
        void raise() {
            want.fetch_add(1);          // (sequentially consistent, as the helper's: either it sees the job before it sleeps or this thread sees it asleep)
            if (!asleep.load()) return;
            { std::lock_guard<std::mutex> g(mu); }
            cv.notify_one();
        }
        void start() {
            th = std::thread([this] { loop(); });
        }
        void loop() {
            static const int spin_ms = [] { const char* e = std::getenv("Q4E_TWOHOST_SPIN"); return e ? std::atoi(e) : 25; }();
            unsigned seen = 0;
            for (;;) {
                auto t0 = std::chrono::steady_clock::now();
                for (unsigned n = 1; want.load(std::memory_order_acquire) == seen; ++n) {
                    relax();
                    if (n % 1024 || std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(spin_ms)) continue;
                    std::unique_lock<std::mutex> g(mu);
                    asleep = true;
                    cv.wait(g, [&] { return want.load() != seen; });
                    asleep = false;
                }
                ++seen;
                if (quit) return;
                try {
                    fn(arg, idx);
                } catch (...) {
                    err = std::current_exception();
                }
                done.store(seen, std::memory_order_release);
            }
        }
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<unsigned> want{0}, done{0};
        std::atomic<bool> asleep{false}, quit{false};
        void (*fn)(void*, int) = nullptr;
        void* arg = nullptr;
        int idx = 0;
        std::exception_ptr err;
    };
    void ensure(size_t n) {
        while (nh < n && nh < sizeof(hs) / sizeof(hs[0])) hs[nh++].start();
    }
    Helper hs[8];
    size_t nh = 0;
};
}  // namespace q4e
