#pragma once
#include "Tokenizer.hpp"
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>

// Workers read an immutable tokenizer snapshot. Vocabulary mutations and
// frequency reduction happen on the caller in submission order.
class TokenizerScanWorkers {
  public:
    struct Result {
        Tokenizer::BPECounts counts;
        std::vector<std::string> words;
        size_t bytes = 0;
    };

  private:
    const Tokenizer tokenizer_;
    const bool count_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::queue<std::packaged_task<Result()>> jobs_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto &worker : workers_)
            if (worker.joinable())
                worker.join();
    }

  public:
    TokenizerScanWorkers(const Tokenizer &tokenizer, bool count, size_t threads)
        : tokenizer_(tokenizer), count_(count) {
        try {
            for (size_t i = 0; i < threads; ++i)
                workers_.emplace_back([this] {
                    for (;;) {
                        std::packaged_task<Result()> task;
                        {
                            std::unique_lock<std::mutex> lock(mutex_);
                            ready_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
                            if (jobs_.empty())
                                return;
                            task = std::move(jobs_.front());
                            jobs_.pop();
                        }
                        task();
                    }
                });
        } catch (...) {
            stop();
            throw;
        }
    }
    std::future<Result> submit(std::string text) {
        std::packaged_task<Result()> task([this, text = std::move(text)] {
            Result result;
            result.bytes = text.size();
            if (count_)
                tokenizer_.countBPEText(text, result.counts);
            else
                result.words = tokenizer_.normalizeTextTokens(text);
            return result;
        });
        auto future = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            jobs_.push(std::move(task));
        }
        ready_.notify_one();
        return future;
    }
    ~TokenizerScanWorkers() { stop(); }
};
