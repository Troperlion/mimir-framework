#include "FrameworkLog.hpp"

#include <mutex>
#include <ostream>

namespace {
std::mutex log_mutex;
std::ostream *log_stream = nullptr;
bool detailed_messages = true;

void write_log(const char *data, std::size_t size, bool file_only) {
    std::lock_guard<std::mutex> lock(log_mutex);
    if (!log_stream || !data || !size || (file_only && !detailed_messages))
        return;
    log_stream->write(data, static_cast<std::streamsize>(size));
    log_stream->flush();
}
}

void framework_log_set_stream(std::ostream *stream, bool include_file_only) {
    std::lock_guard<std::mutex> lock(log_mutex);
    log_stream = stream;
    detailed_messages = include_file_only;
}

void framework_log_write(const char *data, std::size_t size) { write_log(data, size, false); }

void framework_log_write_file_only(const char *data, std::size_t size) {
    write_log(data, size, true);
}
