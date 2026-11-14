// Python bindings for the uncached SSD reader.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bb/ssd_reader.h"

namespace py = pybind11;
using namespace bb;

namespace {

// Seconds per read (queue depth 1) and a checksum of the bytes read.
py::tuple timed_reads(const std::string& path, std::vector<uint64_t> offsets, size_t block) {
  py::array_t<double> seconds(offsets.size());
  uint64_t checksum = 0;
  {
    py::gil_scoped_release release;
    SsdReader reader(path, block);
    checksum = reader.timed_reads(offsets, seconds.mutable_data());
  }
  return py::make_tuple(seconds, checksum);
}

}  // namespace

void bind_disk(py::module_& m) {
  m.def("timed_reads", &timed_reads, py::arg("path"), py::arg("offsets"),
        py::arg("block") = 4096);
}
