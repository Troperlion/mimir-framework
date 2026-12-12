#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace Mimir::FpgaProtocol {

inline constexpr std::array<uint8_t, 8> kGetCapabilities = {'M', 'I', 'M', 'I', 'R', '?', 1, '\n'};
inline constexpr std::array<uint8_t, 8> kCapabilitiesSignature = {'M', 'I', 'M', 'I',
                                                                  'R', 'F', 'P', 'G'};
inline constexpr std::array<uint8_t, 4> kDotCommand = {'D', 'O', 'T', '8'};
inline constexpr std::array<uint8_t, 4> kDotResponse = {'D', 'R', 'E', 'S'};
inline constexpr std::array<uint8_t, 4> kLoadWeightsCommand = {'L', 'O', 'A', 'D'};
inline constexpr std::array<uint8_t, 4> kLoadWeightsResponse = {'W', 'A', 'C', 'K'};
inline constexpr std::array<uint8_t, 4> kExecuteResidentCommand = {'E', 'X', 'E', 'C'};
inline constexpr std::array<uint8_t, 4> kLoadMatrixCommand = {'M', 'W', 'G', 'T'};
inline constexpr std::array<uint8_t, 4> kLoadMatrixResponse = {'M', 'A', 'C', 'K'};
inline constexpr std::array<uint8_t, 4> kExecuteMatrixCommand = {'M', 'V', 'E', 'C'};
inline constexpr std::array<uint8_t, 4> kMatrixResponse = {'M', 'R', 'E', 'S'};
inline constexpr std::array<uint8_t, 4> kRgbLedCommand = {'R', 'G', 'B', '!'};
inline constexpr std::array<uint8_t, 4> kRgbLedAck = {'L', 'A', 'C', 'K'};
inline constexpr std::array<uint8_t, 4> kRgbLedError = {'L', 'E', 'R', 'R'};
inline constexpr std::array<uint8_t, 4> kGpioConfigureCommand = {'G', 'P', 'I', '!'};
inline constexpr std::array<uint8_t, 4> kGpioReadCommand = {'G', 'P', 'R', '?'};
inline constexpr std::array<uint8_t, 4> kGpioAck = {'G', 'A', 'C', 'K'};
inline constexpr std::array<uint8_t, 4> kGpioError = {'G', 'E', 'R', 'R'};
inline constexpr std::array<uint8_t, 4> kGpioReadResponse = {'G', 'R', 'S', 'P'};
inline constexpr size_t kCapabilitiesResponseSize = 16;
inline constexpr uint8_t kProtocolMajor = 1;
inline constexpr uint8_t kProtocolMinor = 5;
inline constexpr uint8_t kRgbLedMaximumLeaseSeconds = 5;
inline constexpr uint8_t kGpioMaximumLeaseSeconds = 5;
inline constexpr size_t kBoardGpioPinCount = 98;

enum Capability : uint32_t {
    DotProductInt8 = 1U << 0,
    ResidentDotProductInt8 = 1U << 1,
    ResidentMatrixVectorInt8 = 1U << 2,
    BufferedIoConversion = 1U << 3,
    BoardRgbLed = 1U << 4,
    BoardDigitalGpio = 1U << 5
};

enum class RgbLedColor : uint8_t {
    Off = 0,
    Red = 1,
    Green = 2,
    Yellow = 3,
    Blue = 4,
    Magenta = 5,
    Cyan = 6,
    White = 7
};

struct BoardGpioPin {
    std::string_view connector;
    std::string_view site;
};

#define MIMIR_FPGA_GPIO_PIN(connector, site) {connector, site},
inline constexpr std::array<BoardGpioPin, kBoardGpioPinCount> kBoardGpioPins = {{
#include "FpgaGpioPinMap.def"
}};
#undef MIMIR_FPGA_GPIO_PIN

inline std::optional<uint8_t> gpioPinIndex(std::string_view connector, std::string_view site) {
    for (size_t index = 0; index < kBoardGpioPins.size(); ++index) {
        if (kBoardGpioPins[index].connector == connector && kBoardGpioPins[index].site == site) {
            return static_cast<uint8_t>(index);
        }
    }
    return std::nullopt;
}

struct Capabilities {
    uint8_t protocol_major = 0;
    uint8_t protocol_minor = 0;
    uint32_t operations = 0;
    uint16_t max_vector_elements = 0;
};

bool decodeCapabilities(const uint8_t *response, size_t response_size, Capabilities &capabilities);

} // namespace Mimir::FpgaProtocol