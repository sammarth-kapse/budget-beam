// The search of bb/searcher.h with every node's neighbour list read from an
// SSD file (task K1-a, docs/DECISIONS.md row 69).
//
// Each expansion does one uncached read (SsdReader: F_NOCACHE on macOS,
// O_DIRECT on Linux, queue depth 1) of the node's record and takes the
// neighbour ids from the bytes read; the in-RAM adjacency is never touched
// (the graph view it searches has adj = nullptr). Distances still come from
// the full-precision vectors in RAM, the stand-in for DiskANN's in-RAM
// compressed codes, so this is not a DiskANN reproduction: the walk is the
// in-RAM search's, step for step, and only the neighbour lists come from disk.
//
// It is a Searcher (so FeatureExtractor reads it unchanged) whose run_stage and
// finish hide the base's: callers hold an SsdSearcher, never a Searcher&, when
// they search (bb/ssd_runner.h). Expansion order, scoring, pile and top-k are
// the base's own code; only the loop that pops candidates and the neighbour
// read are copies, so the results equal the in-RAM search's (tests/test_ssd.py).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "bb/searcher.h"
#include "bb/ssd_reader.h"

namespace bb {

// Where node records sit in a node file: one record per node, padded to whole
// blocks (DiskANN's record: float32 vector, uint32 neighbour count, uint32
// neighbour ids; DiskANN packs small records several to a block and adds a
// header block, this file does neither).
struct NodeLayout {
  size_t dim = 0;
  size_t degree = 0;  // most neighbour ids a record holds (the graph's slots)
  size_t block = 4096;

  size_t record_bytes() const { return 4 * dim + 4 + 4 * degree; }
  size_t sectors() const { return (record_bytes() + block - 1) / block; }
  size_t stride() const { return sectors() * block; }
  uint64_t offset(NodeId v) const { return uint64_t(v) * stride(); }

  const float* vec(const void* record) const { return static_cast<const float*>(record); }
  uint32_t count(const void* record) const {
    uint32_t c;
    std::memcpy(&c, static_cast<const char*>(record) + 4 * dim, sizeof c);
    return c;
  }
  // 4-byte aligned: the buffer is block-aligned and 4 * dim + 4 is a multiple of 4.
  const uint32_t* ids(const void* record) const {
    return reinterpret_cast<const uint32_t*>(static_cast<const char*>(record) + 4 * dim + 4);
  }
};

class SsdSearcher : public Searcher {
 public:
  // `graph` must be single-layer (max_level 0) with adj = nullptr; `reader`
  // must hold one record (layout.stride() bytes).
  SsdSearcher(const Graph& graph, Scratch& scratch, size_t k, SsdReader& reader,
              NodeLayout layout);

  // As Searcher::run_stage and finish, each expansion reading its node's record.
  void run_stage(size_t list_size);
  void finish(size_t list_size);

  // Reads node v's record as an expansion does (writer checks and tests).
  const void* read_record(NodeId v);
  const NodeLayout& layout() const { return layout_; }

 private:
  void expand(NodeId u);

  SsdReader& reader_;
  const NodeLayout layout_;
};

}  // namespace bb
