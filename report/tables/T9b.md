| target | over fixed ef (time) | over the best other rule | over one-shot at its tuned cap | measured / modelled |
| --- | --- | --- | --- | --- |
| 0.90 | out of range | out of range | no cap reaches the target on half A | out of range |
| 0.92 | 1.02x [no interval] | no other rule in range | not timed (cap 24) | 1.14 |
| 0.95 | 1.28x [1.21, 1.36] | one-shot (staged): 1.03x [1.00, 1.17], marginal win | cap 48: 1.01x [0.98, 1.03], tie | 1.13 |
| 0.97 | 1.70x [1.59, 1.83] | one-shot: 1.10x [1.05, 1.17], win | cap 128: 1.06x [1.01, 1.13], win | 1.14 |
| 0.98 | 1.93x [1.75, 2.09] | one-shot (staged): 1.17x [1.08, 1.28], win | not timed (cap 192) | 1.13 |
| 0.99 | 1.61x [1.15, 2.10] | one-shot: 0.97x [0.80, 1.16], tie | not timed (cap 512) | 1.13 |

Real SSD reads on MS MARCO 1M with the Vamana graph (quiet machine, Nov 22): every expanded node read from the SSD, uncached, one at a time; distances from vectors in RAM, so not a DiskANN reproduction. Budget Beam over fixed ef in time at exactly equal mean recall; paired over the best other rule; paired over one-shot at the cap chosen per target on the calibration queries (tuned_caps_timed, another run); measured over modelled time (disk_check, point estimates of two runs). Milliseconds compare only within one run.
