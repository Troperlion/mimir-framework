#include "test_utils.hpp"
#include "HtopDisplay.hpp"
#include "viz/BrandAssets.hpp"
#include <cstdio>
#include <string>

int main() {
    FILE* capture = std::tmpfile();
    TASSERT_TRUE(capture != nullptr);
#ifdef _WIN32
    const int fd = _fileno(capture);
#else
    const int fd = fileno(capture);
#endif
    {
        HtopDisplay display(fd);
        display.render();
    }
    std::rewind(capture);
    std::string rendered;
    char buffer[4096];
    while (const size_t bytes = std::fread(buffer, 1, sizeof(buffer), capture))
        rendered.append(buffer, bytes);
    std::fclose(capture);
    TASSERT_TRUE(rendered.find("Mímir Framework") != std::string::npos);
    TASSERT_TRUE(rendered.find("EPOCH") != std::string::npos);
    for (const auto& row : Mimir::Viz::mimirTerminalIconRows())
        TASSERT_TRUE(rendered.find(row) != std::string::npos);
    std::cout << "HTOP_BRAND_OK same SVG icon rendered with training metrics\n";
}
