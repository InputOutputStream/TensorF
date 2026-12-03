#pragma once
// Sequential storage throughput probe (the profiler measured only free/total space before).
// Write: N MiB in 1 MiB blocks, fsync'd, so the number is the device and not the page cache.
// Read : the file is read back after posix_fadvise(DONTNEED). Without root the kernel may still serve
//        part of it from cache, so read_cache_possible stays true and the score uses the write rate first.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace tensorf::profile {

struct StorageIo {
    bool ok = false;
    double seq_write_mbps = 0, seq_read_mbps = 0;   // MB/s (1e6 bytes)
    bool read_cache_possible = true;
    std::uint64_t bytes = 0;
    std::string note;
};

inline StorageIo storage_probe(const std::string& dir, std::uint32_t mib = 64) {
    StorageIo r;
#if defined(__unix__) || defined(__APPLE__)
    using clk = std::chrono::steady_clock;
    const std::string path = dir + "/.tensorf_io_probe";
    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) { r.note = "cannot create probe file in " + dir; return r; }
    std::vector<char> buf(1u << 20);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = char((i * 2654435761u) >> 13);   // incompressible-ish
    const auto t0 = clk::now();
    for (std::uint32_t i = 0; i < mib; ++i)
        if (::write(fd, buf.data(), buf.size()) != (ssize_t)buf.size()) { r.note = "write failed (disk full?)"; ::close(fd); ::unlink(path.c_str()); return r; }
    ::fsync(fd);
    const double tw = std::chrono::duration<double>(clk::now() - t0).count();
#if defined(POSIX_FADV_DONTNEED)
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::lseek(fd, 0, SEEK_SET);
    const auto t1 = clk::now();
    std::uint64_t got = 0; ssize_t n;
    while ((n = ::read(fd, buf.data(), buf.size())) > 0) got += (std::uint64_t)n;
    const double tr = std::chrono::duration<double>(clk::now() - t1).count();
    ::close(fd); ::unlink(path.c_str());
    r.bytes = (std::uint64_t)mib << 20;
    if (tw > 0) r.seq_write_mbps = double(r.bytes) / 1e6 / tw;
    if (tr > 0 && got == r.bytes) r.seq_read_mbps = double(got) / 1e6 / tr;
    r.ok = r.seq_write_mbps > 0;
#else
    (void)dir; (void)mib; r.note = "not implemented on this platform";
#endif
    return r;
}

} // namespace tensorf::profile
