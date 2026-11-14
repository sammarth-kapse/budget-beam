#include "bb/ssd_reader.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace bb {

namespace {
std::runtime_error io_error(const std::string& what) {
  return std::runtime_error(what + ": " + std::strerror(errno));
}
}  // namespace

SsdReader::SsdReader(const std::string& path, size_t block) : block_(block) {
  if (block == 0 || block % 512 != 0) {
    throw std::invalid_argument("block must be a positive multiple of 512");
  }
  int flags = O_RDONLY;
#if defined(__linux__)
  flags |= O_DIRECT;
#endif
  fd_ = ::open(path.c_str(), flags);
  if (fd_ < 0) throw io_error("cannot open " + path);
#if defined(__APPLE__)
  if (::fcntl(fd_, F_NOCACHE, 1) != 0) {
    ::close(fd_);
    throw io_error("F_NOCACHE failed on " + path);
  }
#endif
  struct stat st;
  if (::fstat(fd_, &st) != 0) {
    ::close(fd_);
    throw io_error("cannot stat " + path);
  }
  file_bytes_ = static_cast<uint64_t>(st.st_size);
  if (::posix_memalign(&buffer_, block_, block_) != 0) {
    ::close(fd_);
    throw std::bad_alloc();
  }
}

SsdReader::~SsdReader() {
  std::free(buffer_);
  if (fd_ >= 0) ::close(fd_);
}

uint64_t SsdReader::timed_reads(const std::vector<uint64_t>& offsets, double* seconds) {
  using Clock = std::chrono::steady_clock;
  for (uint64_t off : offsets) {
    if (off % block_ != 0 || off + block_ > file_bytes_) {
      throw std::invalid_argument("offset " + std::to_string(off) +
                                  " is unaligned or past the end of the file");
    }
  }
  uint64_t checksum = 0;
  const auto* bytes = static_cast<const unsigned char*>(buffer_);
  for (size_t i = 0; i < offsets.size(); ++i) {
    const auto t0 = Clock::now();
    const ssize_t got = ::pread(fd_, buffer_, block_, static_cast<off_t>(offsets[i]));
    seconds[i] = std::chrono::duration<double>(Clock::now() - t0).count();
    if (got != static_cast<ssize_t>(block_)) throw io_error("short read");
    checksum += bytes[0];
  }
  return checksum;
}

}  // namespace bb
