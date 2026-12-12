#pragma once

#include <cstddef>
#include <iosfwd>

// The library is silent unless its host attaches a stream. The stream must
// outlive its registration; detach with nullptr before destroying it.
// Set include_file_only=false to suppress detailed file-only diagnostics while
// retaining explicit framework_log_write messages.
void framework_log_set_stream(std::ostream *stream, bool include_file_only = true);
void framework_log_write(const char *data, std::size_t size);
void framework_log_write_file_only(const char *data, std::size_t size);
