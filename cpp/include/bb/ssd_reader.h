// Random reads that bypass the OS page cache: timed, for measuring what one
// SSD read costs (G3 tier 1), and one at a time for the SSD search (task K1-a,
// bb/ssd_searcher.h). macOS uses F_NOCACHE, Linux O_DIRECT; offsets and sizes
// must be multiples of the block size, and the buffer is block-aligned.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bb {

class SsdReader {
 public:
  // capacity: bytes of the read buffer, a multiple of `block` (0: one block).
  SsdReader(const std::string& path, size_t block, size_t capacity = 0);
  ~SsdReader();
  SsdReader(const SsdReader&) = delete;
  SsdReader& operator=(const SsdReader&) = delete;

  // Reads one block at each offset, in order, one at a time (queue depth 1).
  // seconds[i] is the wall time of read i; returns a checksum of the first
  // byte of every block so the reads cannot be optimised away.
  uint64_t timed_reads(const std::vector<uint64_t>& offsets, double* seconds);

  // One uncached read of `bytes` at `offset` (queue depth 1) into the buffer,
  // which it returns; valid until the next read.
  const void* read(uint64_t offset, size_t bytes);

  uint64_t file_bytes() const { return file_bytes_; }

 private:
  int fd_ = -1;
  size_t block_;
  size_t capacity_;
  uint64_t file_bytes_ = 0;
  void* buffer_ = nullptr;
};

}  // namespace bb
