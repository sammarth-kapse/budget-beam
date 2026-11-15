// What a plain search would return at every list size, read off one search.
//
// By the order property a plain search with list size L expands a prefix of
// the nodes a search with any larger list size expands. Before each step it
// continues only while the next node to expand ranks within the top L of
// everything scored so far. So one search at the largest list size gives, for
// every smaller L, the step at which a search at L stops, and its work and
// top-k at that step. tests/test_list_curves.py checks this against fresh
// searches.
#pragma once

#include <cstdint>
#include <vector>

#include "bb/graph.h"
#include "bb/searcher.h"

namespace bb {

// Fills column L, for k <= L <= max_list, of one query's rows: distance
// computations, expansions and top-k hits of a plain search at list size L.
// Columns below k are left untouched.
void curves_from_steps(const StepLog& log, size_t k, size_t max_list, uint32_t* ndist,
                       uint32_t* nexp, uint8_t* hits);

// The same for a batch of queries. limits[i] is query i's hit threshold.
// Outputs are (n_queries, max_list + 1).
void list_curves(const Graph& graph, const float* queries, const float* limits,
                 size_t n_queries, size_t k, size_t max_list, int threads,
                 uint32_t* ndist, uint32_t* nexp, uint8_t* hits);

}  // namespace bb
