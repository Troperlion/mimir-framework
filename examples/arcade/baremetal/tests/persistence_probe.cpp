// Compiled as a real static glibc/C++ ELF and executed by the bare-metal runtime.
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
    bool powercut = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--powercut")
            powercut = true;
    try {
        namespace fs = std::filesystem;
        fs::create_directories("/arcade/checkpoints/probe");
        const fs::path file =
            powercut ? "/arcade/checkpoints/probe/latest.json" : "/arcade/persistence.txt";
        std::string expected;
        for (int i = 0; i < 32768; ++i)
            expected.push_back(char('A' + i % 23));
        if (fs::exists(file)) {
            std::ifstream input(file, std::ios::binary);
            const std::string received((std::istreambuf_iterator<char>(input)), {});
            if (received != expected) {
                std::cout << "PERSISTENCE_MISMATCH " << received.size() << '\n';
                return 3;
            }
            struct stat status{};
            if (stat(file.c_str(), &status) || status.st_size != 32768)
                return 4;
            size_t entries = 0;
            for (const auto &entry : fs::directory_iterator("/arcade")) {
                (void)entry;
                ++entries;
            }
            if (entries < (powercut ? 3u : 4u))
                return 5;
            if (fs::exists("/tmp/volatile.txt"))
                return 7;
            if (powercut) {
                std::cout << "BAREMETAL_POWERCUT_RESTART_OK bytes=" << received.size() << '\n';
                return 0;
            }
            // Commit a second generation so corrupt-latest recovery can be tested.
            std::ofstream marker("/arcade/second-boot.txt");
            marker << "generation two";
            marker.close();
            std::cout << "BAREMETAL_PERSISTENCE_RESTART_OK bytes=" << received.size()
                      << " entries=" << entries << '\n';
            return 0;
        }
        std::ofstream volatileFile("/tmp/volatile.txt");
        volatileFile << "tmpfs must not persist";
        volatileFile.close();
        int temporary = open("/tmp/volatile.txt", O_RDONLY);
        if (temporary < 0 || fsync(temporary) || close(temporary))
            return 8;
        std::ofstream output("/arcade/checkpoints/probe/pending", std::ios::binary);
        output.write(expected.data(), expected.size());
        output.close();
        fs::rename("/arcade/checkpoints/probe/pending", file);
        if (powercut) {
            // No fsync and no normal exit: latest.json's rename is the native
            // checkpoint publication boundary and must itself be durable.
            std::cout << "BAREMETAL_POWERCUT_READY" << std::endl;
            for (;;)
                asm volatile("pause");
        }
        const int fd = open(file.c_str(), O_RDONLY);
        if (fd < 0 || fsync(fd) || close(fd))
            return 6;
        std::cout << "BAREMETAL_PERSISTENCE_FIRST_BOOT_OK bytes=" << expected.size() << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "PROBE_ERROR " << error.what() << '\n';
        return 2;
    }
}
