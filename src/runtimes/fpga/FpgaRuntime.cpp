#include "runtimes/fpga/FpgaRuntime.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <termios.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

constexpr uint16_t kJtagMailboxSignature = 0x4d4a;
constexpr uint32_t kJtagResponseValid = 1U << 8U;
constexpr uint32_t kJtagRequestReady = 1U << 9U;
constexpr uint32_t kJtagRequestValid = 1U << 8U;
constexpr uint32_t kJtagResponseAcknowledge = 1U << 9U;
constexpr uint8_t kEcp5User1Instruction = 0x02;
constexpr uint32_t kEcp5IdCode = 0x41111043;

std::string readTrimmed(const fs::path &path) {
    std::ifstream stream(path);
    std::string value;
    std::getline(stream, value);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) {
        value.pop_back();
    }
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

std::string findTty(const fs::path &device_path) {
    std::error_code error;
    fs::recursive_directory_iterator iterator(device_path,
                                              fs::directory_options::skip_permission_denied, error);
    const fs::recursive_directory_iterator end;
    while (!error && iterator != end) {
        const std::string name = iterator->path().filename().string();
        if (name.rfind("ttyACM", 0) == 0) {
            return "/dev/" + name;
        }
        iterator.increment(error);
    }
    return {};
}

bool ttyAccessible(const std::string &path) {
    if (path.empty())
        return false;
#if defined(__linux__) || defined(__APPLE__)
    return access(path.c_str(), R_OK | W_OK) == 0;
#else
    return fs::exists(path);
#endif
}

#if defined(__linux__) || defined(__APPLE__)
bool writeAll(int descriptor, const uint8_t *data, size_t size, int timeout_ms) {
    size_t written = 0;
    while (written < size) {
        pollfd event{descriptor, POLLOUT, 0};
        if (poll(&event, 1, timeout_ms) <= 0 || (event.revents & POLLOUT) == 0)
            return false;
        const ssize_t count = write(descriptor, data + written, size - written);
        if (count > 0)
            written += static_cast<size_t>(count);
        else if (count < 0 && errno != EINTR)
            return false;
    }
    return true;
}

bool readTclPrompt(int descriptor, std::string &response, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::array<char, 512> buffer{};
    while (std::chrono::steady_clock::now() < deadline) {
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   deadline - std::chrono::steady_clock::now())
                                   .count();
        pollfd event{descriptor, POLLIN, 0};
        const int ready = poll(&event, 1, static_cast<int>(std::max<int64_t>(1, remaining)));
        if (ready <= 0 || (event.revents & POLLIN) == 0)
            return false;
        const ssize_t count = read(descriptor, buffer.data(), buffer.size());
        if (count <= 0) {
            if (count < 0 && errno == EINTR)
                continue;
            return false;
        }
        response.append(buffer.data(), static_cast<size_t>(count));
        if (response.size() >= 2 && response.compare(response.size() - 2, 2, "> ") == 0)
            return true;
        if (!response.empty() && response.back() == '>')
            return true;
    }
    return false;
}

int reserveLocalPort() {
    const int descriptor = socket(AF_INET, SOCK_STREAM, 0);
    if (descriptor < 0)
        return -1;
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = 0;
    if (bind(descriptor, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0) {
        close(descriptor);
        return -1;
    }
    socklen_t address_size = sizeof(address);
    if (getsockname(descriptor, reinterpret_cast<sockaddr *>(&address), &address_size) != 0) {
        close(descriptor);
        return -1;
    }
    const int port = ntohs(address.sin_port);
    close(descriptor);
    return port;
}

int connectLocalPort(int port, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        const int descriptor = socket(AF_INET, SOCK_STREAM, 0);
        if (descriptor >= 0) {
            sockaddr_in address{};
            address.sin_family = AF_INET;
            address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            address.sin_port = htons(static_cast<uint16_t>(port));
            if (connect(descriptor, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0)
                return descriptor;
            close(descriptor);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return -1;
}

bool readAll(int descriptor, uint8_t *data, size_t size, int timeout_ms) {
    size_t received = 0;
    while (received < size) {
        pollfd event{descriptor, POLLIN, 0};
        if (poll(&event, 1, timeout_ms) <= 0 || (event.revents & POLLIN) == 0)
            return false;
        const ssize_t count = read(descriptor, data + received, size - received);
        if (count > 0)
            received += static_cast<size_t>(count);
        else if (count < 0 && errno != EINTR)
            return false;
    }
    return true;
}
#endif

} // namespace

bool Mimir::FpgaProtocol::decodeCapabilities(const uint8_t *response, size_t response_size,
                                             Capabilities &capabilities) {
    if (!response || response_size != kCapabilitiesResponseSize ||
        !std::equal(kCapabilitiesSignature.begin(), kCapabilitiesSignature.end(), response)) {
        return false;
    }
    capabilities.protocol_major = response[8];
    capabilities.protocol_minor = response[9];
    capabilities.operations =
        static_cast<uint32_t>(response[10]) | (static_cast<uint32_t>(response[11]) << 8U) |
        (static_cast<uint32_t>(response[12]) << 16U) | (static_cast<uint32_t>(response[13]) << 24U);
    capabilities.max_vector_elements =
        static_cast<uint16_t>(response[14]) |
        static_cast<uint16_t>(static_cast<uint16_t>(response[15]) << 8U);
    return capabilities.protocol_major == kProtocolMajor;
}

std::optional<FpgaDeviceInfo> FpgaRuntime::detectDevice(const std::string &sysfs_root) {
    std::error_code error;
    fs::directory_iterator iterator(sysfs_root, fs::directory_options::skip_permission_denied,
                                    error);
    const fs::directory_iterator end;
    while (!error && iterator != end) {
        const fs::path path = iterator->path();
        if (readTrimmed(path / "idVendor") == "1d50" && readTrimmed(path / "idProduct") == "602b") {
            const std::string serial = readTrimmed(path / "serial");
            if (serial.rfind("0710", 0) == 0) {
                FpgaDeviceInfo info;
                info.sysfs_path = path.string();
                info.serial = serial;
                info.tty_path = findTty(path);
                if (const char *override_path = std::getenv("MIMIR_FPGA_DEVICE")) {
                    if (override_path[0] != '\0')
                        info.tty_path = override_path;
                }
                return info;
            }
        }
        iterator.increment(error);
    }
    return std::nullopt;
}

std::optional<FpgaDeviceInfo> FpgaRuntime::detectDapLink(const std::string &sysfs_root) {
    std::error_code error;
    fs::directory_iterator iterator(sysfs_root, fs::directory_options::skip_permission_denied,
                                    error);
    const fs::directory_iterator end;
    while (!error && iterator != end) {
        const fs::path path = iterator->path();
        if (readTrimmed(path / "idVendor") == "0d28" && readTrimmed(path / "idProduct") == "0204") {
            const std::string serial = readTrimmed(path / "serial");
            if (serial.rfind("0700", 0) == 0) {
                FpgaDeviceInfo info;
                info.sysfs_path = path.string();
                info.serial = serial;
                info.transport = FpgaTransport::CmsisDapJtag;
                return info;
            }
        }
        iterator.increment(error);
    }
    return std::nullopt;
}

bool FpgaRuntime::initialize(const RuntimeConfig &cfg) {
    shutdown();
    config_ = cfg;
    if (cfg.disabled)
        return false;

    const char *root_override = std::getenv("MIMIR_FPGA_SYSFS_ROOT");
    const std::string sysfs_root =
        root_override && root_override[0] != '\0' ? root_override : "/sys/bus/usb/devices";
    const char *transport_override = std::getenv("MIMIR_FPGA_TRANSPORT");
    const bool use_jtag = transport_override && std::string(transport_override) == "jtag";
    if (transport_override && !use_jtag && std::string(transport_override) != "serial" &&
        std::string(transport_override) != "auto") {
        std::cerr << "[FPGA] unsupported transport '" << transport_override
                  << "' (expected auto, serial, or jtag)\n";
        return false;
    }
    if (use_jtag) {
        const char *allow_jtag = std::getenv("MIMIR_FPGA_ALLOW_JTAG");
        if (!allow_jtag || std::string(allow_jtag) != "1") {
            std::cerr << "[FPGA] JTAG transport requires MIMIR_FPGA_ALLOW_JTAG=1\n";
            return false;
        }
        device_ = detectDapLink(sysfs_root);
    } else {
        device_ = detectDevice(sysfs_root);
    }
    if (!device_ ||
        (device_->transport == FpgaTransport::Serial && !ttyAccessible(device_->tty_path))) {
        device_.reset();
        return false;
    }

    if (!openAndHandshake() || !hasComputeCapabilities()) {
        shutdown();
        return false;
    }

    initialized_ = true;
    return true;
}

void FpgaRuntime::shutdown() {
#if defined(__linux__) || defined(__APPLE__)
    if (transport_descriptor_ >= 0)
        close(transport_descriptor_);
#endif
    transport_descriptor_ = -1;
    jtag_worker_stop_.store(true);
    if (jtag_worker_.joinable())
        jtag_worker_.join();
#if defined(__linux__) || defined(__APPLE__)
    if (jtag_worker_descriptor_ >= 0)
        close(jtag_worker_descriptor_);
    jtag_worker_descriptor_ = -1;
    if (jtag_tcl_descriptor_ >= 0)
        close(jtag_tcl_descriptor_);
    jtag_tcl_descriptor_ = -1;
#endif
    stopOpenOcd();
    initialized_ = false;
    device_.reset();
    capabilities_ = {};
    resident_weight_elements_ = 0;
    resident_matrix_rows_ = 0;
    resident_matrix_columns_ = 0;
}

bool FpgaRuntime::openAndHandshake() {
#if !defined(__linux__) && !defined(__APPLE__)
    return false;
#else
    if (device_->transport == FpgaTransport::CmsisDapJtag) {
        if (!openJtagTransport())
            return false;
    } else {
        transport_descriptor_ = open(device_->tty_path.c_str(), O_RDWR | O_NOCTTY | O_SYNC);
        if (transport_descriptor_ < 0)
            return false;
        if (flock(transport_descriptor_, LOCK_EX | LOCK_NB) != 0)
            return false;

        termios tty{};
        if (tcgetattr(transport_descriptor_, &tty) != 0)
            return false;
        cfmakeraw(&tty);
        cfsetispeed(&tty, B115200);
        cfsetospeed(&tty, B115200);
        tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
        tty.c_cflag |= CLOCAL | CREAD;
        tty.c_cflag &= ~(PARENB | CSTOPB | CRTSCTS);
        tty.c_cc[VMIN] = 0;
        tty.c_cc[VTIME] = 0;
        if (tcsetattr(transport_descriptor_, TCSANOW, &tty) != 0)
            return false;
        tcflush(transport_descriptor_, TCIOFLUSH);
    }

    const int handshake_timeout = device_->transport == FpgaTransport::CmsisDapJtag ? 5000 : 250;
    std::array<uint8_t, Mimir::FpgaProtocol::kCapabilitiesResponseSize> response{};
    return writeAll(transport_descriptor_, Mimir::FpgaProtocol::kGetCapabilities.data(),
                    Mimir::FpgaProtocol::kGetCapabilities.size(), handshake_timeout) &&
           readAll(transport_descriptor_, response.data(), response.size(), handshake_timeout) &&
           Mimir::FpgaProtocol::decodeCapabilities(response.data(), response.size(), capabilities_);
#endif
}

bool FpgaRuntime::sendOpenOcdCommand(const std::string &command, std::string &response,
                                     int timeout_ms) {
#if !defined(__linux__) && !defined(__APPLE__)
    (void)command;
    (void)response;
    (void)timeout_ms;
    return false;
#else
    response.clear();
    const std::string line = command + "\n";
    if (!writeAll(jtag_tcl_descriptor_, reinterpret_cast<const uint8_t *>(line.data()), line.size(),
                  timeout_ms)) {
        return false;
    }
    return readTclPrompt(jtag_tcl_descriptor_, response, timeout_ms);
#endif
}

bool FpgaRuntime::executeJtagScan(uint32_t input, uint32_t &output, int timeout_ms) {
#if !defined(__linux__) && !defined(__APPLE__)
    (void)input;
    (void)output;
    (void)timeout_ms;
    return false;
#else
    std::ostringstream command;
    command << "drscan ecp5.tap 32 0x" << std::hex << std::setw(8) << std::setfill('0') << input;
    std::string response;
    if (!sendOpenOcdCommand(command.str(), response, timeout_ms))
        return false;

    const size_t value_start = response.rfind("0x");
    if (value_start == std::string::npos)
        return false;
    try {
        const unsigned long value = std::stoul(response.substr(value_start + 2), nullptr, 16);
        if (value > UINT32_MAX)
            return false;
        output = static_cast<uint32_t>(value);
    } catch (const std::invalid_argument &) {
        return false;
    } catch (const std::out_of_range &) {
        return false;
    }
    return true;
#endif
}

bool FpgaRuntime::openJtagTransport() {
#if !defined(__linux__) && !defined(__APPLE__)
    return false;
#else
    int port = reserveLocalPort();
    if (port < 0) {
        std::cerr << "[FPGA] cannot reserve a local OpenOCD Tcl port\n";
        return false;
    }

    const char *configured_openocd = std::getenv("MIMIR_FPGA_OPENOCD");
    const std::string openocd =
        configured_openocd && configured_openocd[0] != '\0' ? configured_openocd : "openocd";
    std::ostringstream tap_command;
    tap_command << "jtag newtap ecp5 tap -irlen 8 -expected-id 0x" << std::hex << kEcp5IdCode;
    std::ostringstream irscan_command;
    irscan_command << "irscan ecp5.tap 0x" << std::hex
                   << static_cast<unsigned int>(kEcp5User1Instruction);
    const std::vector<std::string> arguments = {openocd,
                                                "-f",
                                                "interface/cmsis-dap.cfg",
                                                "-c",
                                                "bindto 127.0.0.1",
                                                "-c",
                                                "adapter serial " + device_->serial,
                                                "-c",
                                                "transport select jtag",
                                                "-c",
                                                "adapter speed 100",
                                                "-c",
                                                "reset_config none",
                                                "-c",
                                                tap_command.str(),
                                                "-c",
                                                "telnet_port disabled",
                                                "-c",
                                                "gdb_port disabled",
                                                "-c",
                                                "tcl_port " + std::to_string(port),
                                                "-c",
                                                "init"};

    std::vector<char *> argument_pointers;
    argument_pointers.reserve(arguments.size() + 1);
    for (const std::string &argument : arguments)
        argument_pointers.push_back(const_cast<char *>(argument.c_str()));
    argument_pointers.push_back(nullptr);

    openocd_process_ = static_cast<int>(fork());
    if (openocd_process_ < 0) {
        openocd_process_ = -1;
        std::cerr << "[FPGA] cannot start OpenOCD for CMSIS-DAP JTAG\n";
        return false;
    }
    if (openocd_process_ == 0) {
        const int null_descriptor = open("/dev/null", O_WRONLY);
        if (null_descriptor >= 0) {
            dup2(null_descriptor, STDOUT_FILENO);
            dup2(null_descriptor, STDERR_FILENO);
            if (null_descriptor > STDERR_FILENO)
                close(null_descriptor);
        }
        execvp(argument_pointers[0], argument_pointers.data());
        _exit(127);
    }

    jtag_tcl_descriptor_ = connectLocalPort(port, 5000);
    if (jtag_tcl_descriptor_ < 0) {
        std::cerr << "[FPGA] OpenOCD Tcl server did not start; verify the DAPLink and OpenOCD\n";
        return false;
    }
    std::string response;
    if (!readTclPrompt(jtag_tcl_descriptor_, response, 1000) ||
        !sendOpenOcdCommand(irscan_command.str(), response, 1000)) {
        std::cerr << "[FPGA] OpenOCD could not select the ECP5 USER1 JTAG register\n";
        return false;
    }

    uint32_t mailbox = 0;
    if (!executeJtagScan(0, mailbox, 1000) ||
        static_cast<uint16_t>(mailbox >> 16U) != kJtagMailboxSignature ||
        ((mailbox >> 10U) & 0x3fU) != 1U) {
        std::cerr << "[FPGA] ECP5 USER1 mailbox not detected; refusing the JTAG transport\n";
        return false;
    }

    int sockets[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0) {
        std::cerr << "[FPGA] cannot create the JTAG byte-stream socket\n";
        return false;
    }
    transport_descriptor_ = sockets[0];
    jtag_worker_descriptor_ = sockets[1];
    jtag_worker_stop_.store(false);
    try {
        jtag_worker_ = std::thread(&FpgaRuntime::jtagWorkerLoop, this);
    } catch (const std::system_error &error) {
        close(transport_descriptor_);
        close(jtag_worker_descriptor_);
        transport_descriptor_ = -1;
        jtag_worker_descriptor_ = -1;
        std::cerr << "[FPGA] cannot start JTAG transport worker: " << error.what() << '\n';
        return false;
    }
    return true;
#endif
}

void FpgaRuntime::jtagWorkerLoop() {
#if defined(__linux__) || defined(__APPLE__)
    std::deque<uint8_t> pending;
    bool waiting_for_response = false;
    bool response_seen = false;
    auto response_deadline = std::chrono::steady_clock::now();
    auto last_response = std::chrono::steady_clock::now();

    while (!jtag_worker_stop_.load()) {
        pollfd event{jtag_worker_descriptor_, POLLIN, 0};
        const int wait_ms = pending.empty() ? (waiting_for_response ? 2 : 25) : 0;
        const int ready = poll(&event, 1, wait_ms);
        if (ready < 0 && errno == EINTR)
            continue;
        if (ready < 0 || (ready > 0 && (event.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0)) {
            break;
        }
        if (ready > 0 && (event.revents & POLLIN) != 0) {
            std::array<uint8_t, 256> input{};
            const ssize_t count = read(jtag_worker_descriptor_, input.data(), input.size());
            if (count <= 0)
                break;
            pending.insert(pending.end(), input.begin(), input.begin() + count);
            if (pending.size() > 4096) {
                std::cerr << "[FPGA] JTAG request queue exceeded its bounded capacity\n";
                break;
            }
        }

        if (pending.empty() && !waiting_for_response)
            continue;

        uint32_t status = 0;
        if (!executeJtagScan(0, status, 500) ||
            static_cast<uint16_t>(status >> 16U) != kJtagMailboxSignature) {
            std::cerr << "[FPGA] JTAG USER1 mailbox scan failed\n";
            break;
        }

        if ((status & kJtagResponseValid) != 0) {
            uint32_t acknowledged = 0;
            if (!executeJtagScan(kJtagResponseAcknowledge, acknowledged, 500) ||
                static_cast<uint16_t>(acknowledged >> 16U) != kJtagMailboxSignature) {
                std::cerr << "[FPGA] JTAG response acknowledgement failed\n";
                break;
            }
            const uint8_t byte = static_cast<uint8_t>(acknowledged);
            if (!writeAll(jtag_worker_descriptor_, &byte, 1, 1000))
                break;
            response_seen = true;
            last_response = std::chrono::steady_clock::now();
            continue;
        }

        if (!pending.empty() && (status & kJtagRequestReady) != 0) {
            const uint32_t request = static_cast<uint32_t>(pending.front()) | kJtagRequestValid;
            uint32_t ignored = 0;
            if (!executeJtagScan(request, ignored, 500)) {
                std::cerr << "[FPGA] JTAG request transfer failed\n";
                break;
            }
            pending.pop_front();
            waiting_for_response = true;
            response_seen = false;
            response_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            continue;
        }

        const auto now = std::chrono::steady_clock::now();
        if (waiting_for_response && pending.empty() &&
            ((response_seen && now - last_response > std::chrono::milliseconds(50)) ||
             now > response_deadline)) {
            waiting_for_response = false;
        }
    }
    if (jtag_worker_descriptor_ >= 0)
        ::shutdown(jtag_worker_descriptor_, SHUT_RDWR);
#endif
}

void FpgaRuntime::stopOpenOcd() {
#if defined(__linux__) || defined(__APPLE__)
    if (openocd_process_ > 0) {
        kill(openocd_process_, SIGTERM);
        int status = 0;
        bool exited = false;
        for (int attempt = 0; attempt < 100; ++attempt) {
            const pid_t result = waitpid(openocd_process_, &status, WNOHANG);
            if (result == openocd_process_ || (result < 0 && errno == ECHILD)) {
                exited = true;
                break;
            }
            if (result < 0 && errno != EINTR)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!exited) {
            kill(openocd_process_, SIGKILL);
            while (waitpid(openocd_process_, &status, 0) < 0 && errno == EINTR) {
            }
        }
    }
#endif
    openocd_process_ = -1;
}

bool FpgaRuntime::int8DotProduct(const int8_t *lhs, const int8_t *rhs, size_t elements,
                                 int32_t &result) {
#if !defined(__linux__) && !defined(__APPLE__)
    (void)lhs;
    (void)rhs;
    (void)elements;
    (void)result;
    return false;
#else
    if (!initialized_ || !lhs || !rhs || elements == 0 || elements > 255 ||
        elements > capabilities_.max_vector_elements ||
        (capabilities_.operations & Mimir::FpgaProtocol::DotProductInt8) == 0) {
        return false;
    }

    std::vector<uint8_t> request;
    request.reserve(5 + elements * 2);
    request.insert(request.end(), Mimir::FpgaProtocol::kDotCommand.begin(),
                   Mimir::FpgaProtocol::kDotCommand.end());
    request.push_back(static_cast<uint8_t>(elements));
    for (size_t index = 0; index < elements; ++index) {
        request.push_back(static_cast<uint8_t>(lhs[index]));
        request.push_back(static_cast<uint8_t>(rhs[index]));
    }

    std::array<uint8_t, 8> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    if (!writeAll(transport_descriptor_, request.data(), request.size(), 500) ||
        !readAll(transport_descriptor_, response.data(), response.size(), 500) ||
        !std::equal(Mimir::FpgaProtocol::kDotResponse.begin(),
                    Mimir::FpgaProtocol::kDotResponse.end(), response.begin())) {
        return false;
    }
    const uint32_t bits =
        static_cast<uint32_t>(response[4]) | (static_cast<uint32_t>(response[5]) << 8U) |
        (static_cast<uint32_t>(response[6]) << 16U) | (static_cast<uint32_t>(response[7]) << 24U);
    result = static_cast<int32_t>(bits);
    return true;
#endif
}

bool FpgaRuntime::uploadInt8Weights(const int8_t *weights, size_t elements) {
#if !defined(__linux__) && !defined(__APPLE__)
    (void)weights;
    (void)elements;
    return false;
#else
    if (!initialized_ || !weights || elements == 0 || elements > 255 ||
        elements > capabilities_.max_vector_elements ||
        (capabilities_.operations & Mimir::FpgaProtocol::ResidentDotProductInt8) == 0) {
        return false;
    }

    std::vector<uint8_t> request;
    request.reserve(5 + elements);
    request.insert(request.end(), Mimir::FpgaProtocol::kLoadWeightsCommand.begin(),
                   Mimir::FpgaProtocol::kLoadWeightsCommand.end());
    request.push_back(static_cast<uint8_t>(elements));
    for (size_t index = 0; index < elements; ++index) {
        request.push_back(static_cast<uint8_t>(weights[index]));
    }

    std::array<uint8_t, 4> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    if (!writeAll(transport_descriptor_, request.data(), request.size(), 500) ||
        !readAll(transport_descriptor_, response.data(), response.size(), 500) ||
        !std::equal(Mimir::FpgaProtocol::kLoadWeightsResponse.begin(),
                    Mimir::FpgaProtocol::kLoadWeightsResponse.end(), response.begin())) {
        resident_weight_elements_ = 0;
        return false;
    }
    resident_weight_elements_ = elements;
    return true;
#endif
}

bool FpgaRuntime::int8ResidentDotProduct(const int8_t *input, size_t elements, int32_t &result) {
#if !defined(__linux__) && !defined(__APPLE__)
    (void)input;
    (void)elements;
    (void)result;
    return false;
#else
    if (!initialized_ || !input || elements == 0 || elements != resident_weight_elements_ ||
        (capabilities_.operations & Mimir::FpgaProtocol::ResidentDotProductInt8) == 0) {
        return false;
    }

    std::vector<uint8_t> request;
    request.reserve(5 + elements);
    request.insert(request.end(), Mimir::FpgaProtocol::kExecuteResidentCommand.begin(),
                   Mimir::FpgaProtocol::kExecuteResidentCommand.end());
    request.push_back(static_cast<uint8_t>(elements));
    for (size_t index = 0; index < elements; ++index) {
        request.push_back(static_cast<uint8_t>(input[index]));
    }

    std::array<uint8_t, 8> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    if (!writeAll(transport_descriptor_, request.data(), request.size(), 500) ||
        !readAll(transport_descriptor_, response.data(), response.size(), 500) ||
        !std::equal(Mimir::FpgaProtocol::kDotResponse.begin(),
                    Mimir::FpgaProtocol::kDotResponse.end(), response.begin())) {
        return false;
    }
    const uint32_t bits =
        static_cast<uint32_t>(response[4]) | (static_cast<uint32_t>(response[5]) << 8U) |
        (static_cast<uint32_t>(response[6]) << 16U) | (static_cast<uint32_t>(response[7]) << 24U);
    result = static_cast<int32_t>(bits);
    return true;
#endif
}

bool FpgaRuntime::uploadInt8Matrix(const int8_t *weights, size_t rows, size_t columns) {
#if !defined(__linux__) && !defined(__APPLE__)
    (void)weights;
    (void)rows;
    (void)columns;
    return false;
#else
    if (!initialized_ || !weights || rows == 0 || rows > 8 || columns != 64 ||
        (capabilities_.operations & Mimir::FpgaProtocol::ResidentMatrixVectorInt8) == 0) {
        return false;
    }

    const size_t elements = rows * columns;
    std::vector<uint8_t> request;
    request.reserve(6 + elements);
    request.insert(request.end(), Mimir::FpgaProtocol::kLoadMatrixCommand.begin(),
                   Mimir::FpgaProtocol::kLoadMatrixCommand.end());
    request.push_back(static_cast<uint8_t>(rows));
    request.push_back(static_cast<uint8_t>(columns));
    for (size_t index = 0; index < elements; ++index) {
        request.push_back(static_cast<uint8_t>(weights[index]));
    }

    std::array<uint8_t, 4> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    if (!writeAll(transport_descriptor_, request.data(), request.size(), 1000) ||
        !readAll(transport_descriptor_, response.data(), response.size(), 1000) ||
        !std::equal(Mimir::FpgaProtocol::kLoadMatrixResponse.begin(),
                    Mimir::FpgaProtocol::kLoadMatrixResponse.end(), response.begin())) {
        resident_matrix_rows_ = 0;
        resident_matrix_columns_ = 0;
        return false;
    }
    resident_matrix_rows_ = rows;
    resident_matrix_columns_ = columns;
    return true;
#endif
}

bool FpgaRuntime::int8MatrixVector(const int8_t *input, size_t columns,
                                   std::vector<int32_t> &output) {
#if !defined(__linux__) && !defined(__APPLE__)
    (void)input;
    (void)columns;
    (void)output;
    return false;
#else
    if (!initialized_ || !input || columns != resident_matrix_columns_ ||
        resident_matrix_rows_ == 0 ||
        (capabilities_.operations & Mimir::FpgaProtocol::ResidentMatrixVectorInt8) == 0) {
        return false;
    }

    std::vector<uint8_t> request;
    request.reserve(5 + columns);
    request.insert(request.end(), Mimir::FpgaProtocol::kExecuteMatrixCommand.begin(),
                   Mimir::FpgaProtocol::kExecuteMatrixCommand.end());
    request.push_back(static_cast<uint8_t>(columns));
    for (size_t index = 0; index < columns; ++index) {
        request.push_back(static_cast<uint8_t>(input[index]));
    }

    std::vector<uint8_t> response(5 + resident_matrix_rows_ * 4);
    std::lock_guard<std::mutex> lock(transport_mutex_);
    if (!writeAll(transport_descriptor_, request.data(), request.size(), 1000) ||
        !readAll(transport_descriptor_, response.data(), response.size(), 1000) ||
        !std::equal(Mimir::FpgaProtocol::kMatrixResponse.begin(),
                    Mimir::FpgaProtocol::kMatrixResponse.end(), response.begin()) ||
        response[4] != resident_matrix_rows_) {
        return false;
    }

    output.resize(resident_matrix_rows_);
    for (size_t row = 0; row < resident_matrix_rows_; ++row) {
        const size_t offset = 5 + row * 4;
        const uint32_t bits = static_cast<uint32_t>(response[offset]) |
                              (static_cast<uint32_t>(response[offset + 1]) << 8U) |
                              (static_cast<uint32_t>(response[offset + 2]) << 16U) |
                              (static_cast<uint32_t>(response[offset + 3]) << 24U);
        output[row] = static_cast<int32_t>(bits);
    }
    return true;
#endif
}

bool FpgaRuntime::setRgbLed(Mimir::FpgaProtocol::RgbLedColor color, uint8_t lease_seconds) {
    const char *allow_control = std::getenv("MIMIR_FPGA_ALLOW_RGB_LED");
    const uint8_t code = static_cast<uint8_t>(color);
    if (!initialized_ || !allow_control || std::string(allow_control) != "1" ||
        (capabilities_.operations & Mimir::FpgaProtocol::BoardRgbLed) == 0 || code > 7 ||
        (code == 0 ? lease_seconds != 0
                   : (lease_seconds == 0 ||
                      lease_seconds > Mimir::FpgaProtocol::kRgbLedMaximumLeaseSeconds))) {
        return false;
    }
#if defined(__linux__) || defined(__APPLE__)
    const std::array<uint8_t, 6> request = {Mimir::FpgaProtocol::kRgbLedCommand[0],
                                            Mimir::FpgaProtocol::kRgbLedCommand[1],
                                            Mimir::FpgaProtocol::kRgbLedCommand[2],
                                            Mimir::FpgaProtocol::kRgbLedCommand[3],
                                            code,
                                            lease_seconds};
    std::array<uint8_t, 4> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    return writeAll(transport_descriptor_, request.data(), request.size(), 500) &&
           readAll(transport_descriptor_, response.data(), response.size(), 500) &&
           std::equal(Mimir::FpgaProtocol::kRgbLedAck.begin(),
                      Mimir::FpgaProtocol::kRgbLedAck.end(), response.begin());
#else
    return false;
#endif
}

bool FpgaRuntime::setGpioInput(uint8_t pin_index) {
    if (!initialized_ || pin_index >= Mimir::FpgaProtocol::kBoardGpioPinCount ||
        (capabilities_.operations & Mimir::FpgaProtocol::BoardDigitalGpio) == 0) {
        return false;
    }
#if defined(__linux__) || defined(__APPLE__)
    const std::array<uint8_t, 8> request = {Mimir::FpgaProtocol::kGpioConfigureCommand[0],
                                            Mimir::FpgaProtocol::kGpioConfigureCommand[1],
                                            Mimir::FpgaProtocol::kGpioConfigureCommand[2],
                                            Mimir::FpgaProtocol::kGpioConfigureCommand[3],
                                            pin_index,
                                            0,
                                            0,
                                            0};
    std::array<uint8_t, 4> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    return writeAll(transport_descriptor_, request.data(), request.size(), 500) &&
           readAll(transport_descriptor_, response.data(), response.size(), 500) &&
           std::equal(Mimir::FpgaProtocol::kGpioAck.begin(), Mimir::FpgaProtocol::kGpioAck.end(),
                      response.begin());
#else
    return false;
#endif
}

bool FpgaRuntime::writeGpio(uint8_t pin_index, bool high, uint8_t lease_seconds) {
    const char *allow_control = std::getenv("MIMIR_FPGA_ALLOW_GPIO");
    if (!initialized_ || pin_index >= Mimir::FpgaProtocol::kBoardGpioPinCount || !allow_control ||
        std::string(allow_control) != "1" ||
        (capabilities_.operations & Mimir::FpgaProtocol::BoardDigitalGpio) == 0 ||
        lease_seconds == 0 || lease_seconds > Mimir::FpgaProtocol::kGpioMaximumLeaseSeconds) {
        return false;
    }
#if defined(__linux__) || defined(__APPLE__)
    const std::array<uint8_t, 8> request = {Mimir::FpgaProtocol::kGpioConfigureCommand[0],
                                            Mimir::FpgaProtocol::kGpioConfigureCommand[1],
                                            Mimir::FpgaProtocol::kGpioConfigureCommand[2],
                                            Mimir::FpgaProtocol::kGpioConfigureCommand[3],
                                            pin_index,
                                            1,
                                            static_cast<uint8_t>(high ? 1 : 0),
                                            lease_seconds};
    std::array<uint8_t, 4> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    return writeAll(transport_descriptor_, request.data(), request.size(), 500) &&
           readAll(transport_descriptor_, response.data(), response.size(), 500) &&
           std::equal(Mimir::FpgaProtocol::kGpioAck.begin(), Mimir::FpgaProtocol::kGpioAck.end(),
                      response.begin());
#else
    return false;
#endif
}

bool FpgaRuntime::readGpio(uint8_t pin_index, bool &high) {
    if (!initialized_ || pin_index >= Mimir::FpgaProtocol::kBoardGpioPinCount ||
        (capabilities_.operations & Mimir::FpgaProtocol::BoardDigitalGpio) == 0) {
        return false;
    }
#if defined(__linux__) || defined(__APPLE__)
    const std::array<uint8_t, 5> request = {Mimir::FpgaProtocol::kGpioReadCommand[0],
                                            Mimir::FpgaProtocol::kGpioReadCommand[1],
                                            Mimir::FpgaProtocol::kGpioReadCommand[2],
                                            Mimir::FpgaProtocol::kGpioReadCommand[3], pin_index};
    std::array<uint8_t, 5> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    if (!writeAll(transport_descriptor_, request.data(), request.size(), 500) ||
        !readAll(transport_descriptor_, response.data(), response.size(), 500) ||
        !std::equal(Mimir::FpgaProtocol::kGpioReadResponse.begin(),
                    Mimir::FpgaProtocol::kGpioReadResponse.end(), response.begin()) ||
        response[4] > 1) {
        return false;
    }
    high = response[4] == 1;
    return true;
#else
    (void)high;
    return false;
#endif
}

bool FpgaRuntime::linearForward(const float *, const float *, const float *, float *, int, int,
                                int) {
    return false;
}

bool FpgaRuntime::forwardLayer(const std::vector<const std::vector<float> *> &,
                               std::vector<std::vector<float>> &, const Layer &, bool) {
    return false;
}

bool FpgaRuntime::supportsForwardLayerType(LayerType) const { return false; }

bool FpgaRuntime::supportsBackwardLayerType(LayerType) const { return false; }

namespace {
uint32_t fpgaCrc(const uint8_t *bytes, size_t size) {
    uint32_t crc = 0xffffffffU;
    for (size_t i = 0; i < size; ++i) {
        crc ^= bytes[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320U : 0);
    }
    return ~crc;
}
uint32_t readLe32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
}
bool FpgaRuntime::transferBlock(uint8_t mode, const uint8_t *input, size_t size,
                                std::vector<uint8_t> &output) {
    output.clear();
#if defined(__linux__) || defined(__APPLE__)
    if (!initialized_ || !(capabilities_.operations & Mimir::FpgaProtocol::BufferedIoConversion) ||
        !input || !size || size > 256 || mode > 5 || ((mode == 1 || mode == 3) && size % 4) ||
        ((mode == 2 || mode == 4) && size % 2))
        return false;
    const uint32_t crc = fpgaCrc(input, size);
    std::vector<uint8_t> request = {
        '@', 'B', 'U', 'F', mode, static_cast<uint8_t>(size), static_cast<uint8_t>(size >> 8)};
    for (int shift = 0; shift < 32; shift += 8)
        request.push_back(static_cast<uint8_t>(crc >> shift));
    request.insert(request.end(), input, input + size);
    std::lock_guard<std::mutex> lock(transport_mutex_);
    std::array<uint8_t, 7> header{};
    if (!writeAll(transport_descriptor_, request.data(), request.size(), 1000) ||
        !readAll(transport_descriptor_, header.data(), header.size(), 1000) ||
        !std::equal(header.begin(), header.begin() + 4, "XRES"))
        return false;
    const size_t length = header[5] + (size_t(header[6]) << 8);
    if (length > 512)
        return false;
    std::vector<uint8_t> response(length + 4);
    if (!readAll(transport_descriptor_, response.data(), response.size(), 1000))
        return false;
    const size_t expected = (mode == 1 || mode == 3)   ? size / 2
                            : (mode == 2 || mode == 4) ? size * 2
                                                       : size;
    if (header[4] != mode || length != expected ||
        readLe32(response.data() + length) != fpgaCrc(response.data(), length))
        return false;
    output.assign(response.begin(), response.begin() + length);
    return true;
#else
    (void)mode;
    (void)input;
    (void)size;
    return false;
#endif
}
bool FpgaRuntime::beginCheckpoint(uint8_t operation) {
#if defined(__linux__) || defined(__APPLE__)
    if (!initialized_ || !(capabilities_.operations & Mimir::FpgaProtocol::BufferedIoConversion) ||
        operation > 2)
        return false;
    const std::array<uint8_t, 5> request = {'@', 'B', 'E', 'G', operation};
    std::array<uint8_t, 4> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    return writeAll(transport_descriptor_, request.data(), request.size(), 1000) &&
           readAll(transport_descriptor_, response.data(), response.size(), 1000) &&
           std::equal(response.begin(), response.end(), "CACK");
#else
    (void)operation;
    return false;
#endif
}
bool FpgaRuntime::endCheckpoint(uint8_t &operation, uint64_t &bytes, uint32_t &crc) {
#if defined(__linux__) || defined(__APPLE__)
    if (!initialized_ || !(capabilities_.operations & Mimir::FpgaProtocol::BufferedIoConversion))
        return false;
    const std::array<uint8_t, 4> request = {'@', 'E', 'N', 'D'};
    std::array<uint8_t, 17> response{};
    std::lock_guard<std::mutex> lock(transport_mutex_);
    if (!writeAll(transport_descriptor_, request.data(), request.size(), 1000) ||
        !readAll(transport_descriptor_, response.data(), response.size(), 1000) ||
        !std::equal(response.begin(), response.begin() + 4, "CRES"))
        return false;
    operation = response[4];
    bytes = 0;
    for (int i = 0; i < 8; ++i)
        bytes |= uint64_t(response[5 + i]) << (i * 8);
    crc = readLe32(response.data() + 13);
    return true;
#else
    (void)operation;
    (void)bytes;
    (void)crc;
    return false;
#endif
}
