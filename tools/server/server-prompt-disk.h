#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// The caller owns prompt matching and the sequence-state format. This store
// only manages private files, identity, atomic publication and disk capacity.
class server_prompt_disk {
    std::filesystem::path directory;
    uintmax_t limit;
#ifndef _WIN32
    int fd = -1;

    static int open_private_directory(const std::filesystem::path & path) {
        if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
            throw std::runtime_error("cannot create prompt cache directory");
        }
        int result = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        struct stat st {};
        if (result < 0 || ::fstat(result, &st) != 0 || st.st_uid != ::geteuid() || (st.st_mode & 077) != 0) {
            if (result >= 0) { ::close(result); }
            throw std::runtime_error("prompt cache directory must be private and owner-controlled");
        }
        return result;
    }

    static void sync_file(const std::filesystem::path & path) {
        const int file = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (file < 0) { throw std::runtime_error("could not open prompt cache file for sync"); }
        const int result = ::fsync(file);
        ::close(file);
        if (result != 0) { throw std::runtime_error("could not sync prompt cache file"); }
    }
#endif

public:
    struct entry {
        std::filesystem::path path;
        uintmax_t size;
        std::filesystem::file_time_type modified;

        bool matches_request_length(size_t count) const {
            return path.filename().string().rfind("entry-" + std::to_string(count) + "-", 0) == 0;
        }
    };

    server_prompt_disk(const std::string & root, const std::string & identity, int32_t limit_mib)
        : limit(limit_mib < 0 ? std::numeric_limits<uintmax_t>::max() : uintmax_t(limit_mib) * 1024 * 1024) {
#ifdef _WIN32
        (void) root;
        (void) identity;
        throw std::runtime_error("disk prompt cache is not supported on Windows");
#else
        const std::filesystem::path base = std::filesystem::absolute(root).lexically_normal();
        ::close(open_private_directory(base));
        directory = base / ("slot-v1-" + std::to_string(std::hash<std::string>{}(identity)));
        fd = open_private_directory(directory);
        try {
            if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
                throw std::runtime_error("prompt cache configuration directory is already in use");
            }
            const auto key = directory / "identity";
            const auto status = std::filesystem::symlink_status(key);
            if (!std::filesystem::exists(status)) {
                const int key_fd = ::open(key.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                if (key_fd < 0) { throw std::runtime_error("could not create prompt cache identity"); }
                ::close(key_fd);
                std::ofstream out(key, std::ios::binary);
                out << identity;
                out.close();
                if (!out) { throw std::runtime_error("could not write prompt cache identity"); }
                sync_file(key);
                if (::fsync(fd) != 0) { throw std::runtime_error("could not sync prompt cache directory"); }
            } else {
                if (!std::filesystem::is_regular_file(status) || std::filesystem::file_size(key) != identity.size()) {
                    throw std::runtime_error("invalid prompt cache identity file");
                }
                std::ifstream in(key, std::ios::binary);
                const std::string stored((std::istreambuf_iterator<char>(in)), {});
                if (stored != identity) { throw std::runtime_error("prompt cache identity mismatch"); }
            }
            for (const auto & item : std::filesystem::directory_iterator(directory)) {
                if (item.path().filename().string().rfind("stage-", 0) == 0 &&
                    std::filesystem::is_regular_file(item.symlink_status())) {
                    std::filesystem::remove(item.path());
                }
            }
            trim(entries(), 0);
        } catch (...) {
            ::close(fd);
            throw;
        }
#endif
    }

    ~server_prompt_disk() {
#ifndef _WIN32
        ::close(fd);
#endif
    }
    server_prompt_disk(const server_prompt_disk &) = delete;
    server_prompt_disk & operator=(const server_prompt_disk &) = delete;

    std::vector<entry> entries() const {
        std::vector<entry> result;
        for (const auto & item : std::filesystem::directory_iterator(directory)) {
            const auto name = item.path().filename().string();
            if (name.rfind("entry-", 0) == 0 && std::filesystem::is_regular_file(item.symlink_status())) {
                result.push_back({ item.path(), item.file_size(), item.last_write_time() });
            }
        }
        std::sort(result.begin(), result.end(), [](const entry & a, const entry & b) {
            return a.modified > b.modified;
        });
        return result;
    }

    template<typename Writer>
    void save(uintmax_t estimated_size, size_t request_length, Writer write) {
#ifndef _WIN32
        if (estimated_size > limit) { return; }
        auto stage = (directory / "stage-XXXXXX").string();
        int stage_fd = ::mkstemp(stage.data());
        if (stage_fd < 0) { throw std::runtime_error("could not stage prompt cache entry"); }
        ::close(stage_fd);
        try {
            if (write(stage)) {
                const auto size = std::filesystem::file_size(stage);
                if (size <= limit) {
                    const auto file = std::filesystem::path(stage).filename().string();
                    const auto dest = directory / ("entry-" + std::to_string(request_length) + "-" + file.substr(6));
                    if (!std::filesystem::exists(dest)) {
                        sync_file(stage);
                        trim(entries(), size);
                        std::filesystem::rename(stage, dest);
                        if (::fsync(fd) != 0) { throw std::runtime_error("could not sync prompt cache directory"); }
                    }
                }
            }
            std::filesystem::remove(stage);
        } catch (...) {
            std::error_code ec;
            std::filesystem::remove(stage, ec);
            throw;
        }
#else
        (void) estimated_size;
        (void) request_length;
        (void) write;
#endif
    }

private:
    void trim(const std::vector<entry> & current, uintmax_t used) const {
        for (const auto & item : current) {
            if (item.size <= limit - used) {
                used += item.size;
            } else {
                std::filesystem::remove(item.path);
            }
        }
    }
};
