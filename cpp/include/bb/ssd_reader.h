// Timed random reads that bypass the OS page cache, for measuring what one
// SSD read costs (G3 tier 1) and, later, for a file-backed search.
// macOS uses F_NOCACHE, Linux O_DIRECT; offsets and sizes must be multiples
// of the block size, and the buffer is block-aligned.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bb {

class SsdReader {
 public:
  SsdReader(const std::string& path, size_t block);
  ~SsdReader();
  SsdReader(const SsdReader&) = delete;
  SsdReader& operator=(const SsdReader&) = delete;

  // Reads one block at each offset, in order, one at a time (queue depth 1).
  // seconds[i] is the wall time of read i; returns a checksum of the first
  // byte of every block so the reads cannot be optimised away.
  uint64_t timed_reads(const std::vector<uint64_t>& offsets, double* seconds);

  uint64_t file_bytes() const { return file_bytes_; }

 private:
  int fd_ = -1;
  size_t block_;
  uint64_t file_bytes_ = 0;
  void* buffer_ = nullptr;
};

}  // namespace bb
