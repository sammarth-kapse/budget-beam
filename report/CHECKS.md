# Checks: numbers quoted in the text against the records

Expected values as given with task W1; record values read by `scripts/figs/checks.py` (two decimals). A mismatch is reported, never forced.

| check | expected | record | match |
| --- | --- | --- | --- |
| headline HNSW 0.95 / 0.97 | 1.33x / 1.53x | 1.33x / 1.53x | yes |
| headline NSG 0.95 / 0.97 | 1.41x / 1.57x | 1.41x / 1.57x | yes |
| headline Vamana 0.95 / 0.97 | 1.18x / 1.49x | 1.18x / 1.49x | yes |
| headline GIST1M 0.95 / 0.97 | 1.12x / 1.17x | 1.12x / 1.17x | yes |
| default-rule count | 14 wins, 2 marginal, 3 ties, 0 losses, 2 unknown over 21 | 14 wins, 2 marginal, 3 ties, 0 losses, 2 unknown over 21 | yes |
| strongest-rival count | 3 wins, 1 marginal, 12 ties, 3 losses, 3 unknown over 22 | 3 wins, 1 marginal, 12 ties, 3 losses, 3 unknown over 22 | yes |
| T2b HNSW at 0.90 vs best one-shot | 0.98x loss | 0.98x loss | yes |
| T2b HNSW at 0.92 vs best one-shot | 0.97x loss | 0.97x loss | yes |
| T2b NSG at 0.90 vs best one-shot | 0.97x loss | 0.97x loss | yes |
| overhead per distance HNSW 0.95 / 0.97 | 1.06x / 1.06x | 1.06x / 1.06x | yes |
| overhead per distance GIST1M 0.95 / 0.97 | 1.03x / 1.03x | 1.03x / 1.03x | yes |
| msmarco1m_k1 0.95 / 0.97 | 1.74x / 1.95x | 1.74x / 1.95x | yes |
| msmarco1m_k100 0.95 / 0.97 | 1.03x / 1.12x | 1.03x / 1.12x | yes |
| real-load capacity over fixed ef HNSW | 1.59x | 1.59x | yes |
| real-load capacity over fixed ef GIST1M | 1.16x | 1.16x | yes |
| SSD 0.95 / 0.97 | 1.28x / 1.70x | 1.28x / 1.70x | yes |
| SSD best other rule at 0.99 | 0.97x tie | 0.97x tie | yes |

## Mismatches

None.
