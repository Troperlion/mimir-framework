#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

// Persistent workers; each BPE iteration is a barrier. Shared dictionaries are
// reduced by the caller only after all disjoint word updates have completed.
class BPEParallelExecutor {
    size_t size_;
    bool stopping_ = false;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::queue<std::packaged_task<void()>> tasks_;
    std::vector<std::thread> workers_;
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto &thread : workers_)
            if (thread.joinable())
                thread.join();
    }

  public:
    explicit BPEParallelExecutor(size_t size) : size_(std::max<size_t>(1, size)) {
        if (size_ == 1)
            return;
        try {
            for (size_t i = 0; i < size_; ++i)
                workers_.emplace_back([this] {
                    for (;;) {
                        std::packaged_task<void()> task;
                        {
                            std::unique_lock<std::mutex> lock(mutex_);
                            ready_.wait(lock, [&] { return stopping_ || !tasks_.empty(); });
                            if (tasks_.empty())
                                return;
                            task = std::move(tasks_.front());
                            tasks_.pop();
                        }
                        task();
                    }
                });
        } catch (...) {
            stop();
            throw;
        }
    }
    size_t size() const { return size_; }
    void forEach(size_t count, const std::function<void(size_t)> &function,
                 const std::function<void(size_t)> &progress = {}) {
        if (size_ == 1 || count < 64) {
            for (size_t i = 0; i < count; ++i) {
                function(i);
                if (progress)
                    progress(i + 1);
            }
            return;
        }
        std::atomic<size_t> next{0}, done{0};
        std::vector<std::future<void>> futures;
        // Small batches balance variable word lengths without one future per word.
        try {
            for (size_t worker = 0; worker < std::min(size_, count); ++worker) {
                std::packaged_task<void()> task([&] {
                    for (;;) {
                        const size_t begin = next.fetch_add(32);
                        if (begin >= count)
                            return;
                        const size_t end = std::min(count, begin + 32);
                        for (size_t i = begin; i < end; ++i) {
                            function(i);
                            ++done;
                        }
                    }
                });
                futures.push_back(task.get_future());
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    tasks_.push(std::move(task));
                }
            }
        } catch (...) {
            ready_.notify_all();
            for (auto &future : futures)
                future.wait();
            throw;
        }
        ready_.notify_all();
        std::exception_ptr failure;
        auto report = [&] {
            if (progress && !failure)
                try {
                    progress(done.load());
                } catch (...) {
                    failure = std::current_exception();
                }
        };
        for (auto &future : futures) {
            while (future.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
                report();
            try {
                future.get();
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
        }
        report();
        if (failure)
            std::rethrow_exception(failure);
    }
    ~BPEParallelExecutor() { stop(); }
};
