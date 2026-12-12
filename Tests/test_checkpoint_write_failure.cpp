#include "test_utils.hpp"
#include "checkpoint_test_fixture.hpp"
#include "Serialization/RawCheckpointWriter.hpp"
#include "Serialization/SafeTensorsWriter.hpp"
#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

int main(int argc, char **argv) {
    using namespace CheckpointTest;
    if (argc == 3) {
        Model model;
        build(model, 200);
        const auto format = std::string(argv[1]).find("--raw") == 0 ? CheckpointFormat::RawFolder
                                                                    : CheckpointFormat::SafeTensors;
        std::string error;
        const bool saved = save_checkpoint(model, argv[2], saveOptions(format), &error);
        return !saved && !error.empty() ? 0 : 2;
    }
    Directory temporary;
    Model model;
    build(model);
    for (auto format : {CheckpointFormat::RawFolder, CheckpointFormat::SafeTensors}) {
        const auto path =
            temporary.path / (format == CheckpointFormat::RawFolder ? "raw" : "model.safetensors");
        std::string error;
        TASSERT_TRUE(save_checkpoint(model, path.string(), saveOptions(format), &error));
        const auto before = files(path);
        bool checked = false;
        const auto fail_validation = [&](const std::string &staged) {
            checked = true;
            if (!fs::exists(staged) || fs::path(staged) == path)
                throw std::logic_error("Invalid unpublished checkpoint path");
            throw std::runtime_error("Simulated final checkpoint validation failure");
        };
        bool saved;
        if (format == CheckpointFormat::RawFolder) {
            RawCheckpointWriter writer;
            saved = writer.save(model, path.string(), saveOptions(format), &error, fail_validation);
        } else {
            SafeTensorsWriter writer;
            saved = writer.save(model, path.string(), saveOptions(format), &error, fail_validation);
        }
        TASSERT_TRUE(checked && !saved &&
                     error.find("Simulated final checkpoint validation failure") !=
                         std::string::npos);
        TASSERT_TRUE(files(path) == before);
#ifndef _WIN32
        const std::string destination = path.string(),
                          kind = format == CheckpointFormat::RawFolder ? "--raw" : "--safe";
        const std::vector<rlim_t> quotas = format == CheckpointFormat::RawFolder
                                               ? std::vector<rlim_t>{0, 512}
                                               : std::vector<rlim_t>{512};
        for (const auto limit : quotas) {
            const pid_t child = fork();
            TASSERT_TRUE(child >= 0);
            if (child == 0) {
                signal(SIGXFSZ, SIG_IGN);
                const rlimit quota{limit, limit};
                if (setrlimit(RLIMIT_FSIZE, &quota) != 0)
                    _exit(3);
                execl(argv[0], argv[0], kind.c_str(), destination.c_str(),
                      static_cast<char *>(nullptr));
                _exit(4);
            }
            int status = 0;
            TASSERT_TRUE(waitpid(child, &status, 0) == child);
            TASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
            TASSERT_TRUE(files(path) == before);
        }
#endif
        Model restored;
        build(restored, 100);
        TASSERT_TRUE(load_checkpoint(restored, path.string(), loadOptions(format), &error));
        TASSERT_TRUE(weights(restored) == weights(model));
    }
    for (const auto &e : fs::directory_iterator(temporary.path))
        TASSERT_TRUE(e.path().filename().string().find(".writing-") == std::string::npos);
#ifndef _WIN32
    // Preserve output symlinks, including links whose destination is created by
    // the first save. Publication replaces the destination, never the link.
    const auto linked = temporary.path / "linked.safetensors",
               alias = temporary.path / "alias.safetensors";
    fs::create_symlink(linked.filename(), alias);
    TASSERT_TRUE(!fs::exists(linked));
    std::string error;
    TASSERT_TRUE(
        save_checkpoint(model, alias.string(), saveOptions(CheckpointFormat::SafeTensors), &error));
    TASSERT_TRUE(fs::is_symlink(alias) && fs::is_regular_file(linked));
    const auto private_permissions = fs::perms::owner_read | fs::perms::owner_write;
    fs::permissions(linked, private_permissions, fs::perm_options::replace);
    TASSERT_TRUE(
        save_checkpoint(model, alias.string(), saveOptions(CheckpointFormat::SafeTensors), &error));
    TASSERT_TRUE(fs::status(linked).permissions() == private_permissions);
    const auto prior = bytes(linked);
    SafeTensorsWriter writer;
    const auto rejected = writer.save(
        model, alias.string(), saveOptions(CheckpointFormat::SafeTensors), &error,
        [](const std::string &) { throw std::runtime_error("Rejected linked checkpoint"); });
    TASSERT_TRUE(!rejected && fs::is_symlink(alias) && bytes(linked) == prior);
#endif
    std::cout << "CHECKPOINT_WRITE_FAILURE_PRESERVES_PREVIOUS_OK\n";
}
