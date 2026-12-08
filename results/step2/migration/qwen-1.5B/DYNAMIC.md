# Dynamic scenarios

`ours` re-probes the link every 32 tokens and learns from each move; `ours-static` uses the link speed measured at request start. Probe and move pauses are included in latency.

| scenario | policy | n | e2e s | vs fixed | moves (step: from->to) | move pause s | probe s |
|---|---|---|---|---|---|---|---|
| link-drop | fixed | 2 | 13.55 ± 0.12 | +0.0% | none | 0.00 | 0.00 |
| link-drop | naive | 2 | 41.56 ± 0.03 | +206.8% | 40: 16->12 | 30.01 | 0.00 |
| link-drop | ours-static | 2 | 41.55 ± 0.02 | +206.8% | 40: 16->12 | 30.01 | 0.00 |
| link-drop | ours | 2 | 14.18 ± 0.02 | +4.7% | none | 0.00 | 0.62 |
| link-recovers | fixed | 2 | 56.02 ± 0.12 | +0.0% | none | 0.00 | 0.00 |
| link-recovers | naive | 2 | 77.41 ± 0.11 | +38.2% | 40: 16->12 | 30.01 | 0.00 |
| link-recovers | ours-static | 2 | 56.17 ± 0.03 | +0.3% | none | 0.00 | 0.00 |
| link-recovers | ours | 2 | 49.75 ± 0.02 | -11.2% | 416: 16->12 | 0.30 | 0.43 |
| gpu-shift-10G | fixed | 2 | 57.18 ± 0.17 | +0.0% | none | 0.00 | 0.00 |
| gpu-shift-10G | naive | 2 | 53.66 ± 0.04 | -6.2% | 40: 16->12; 1033: 12->16 | 0.60 | 0.00 |
| gpu-shift-10G | ours-static | 2 | 53.70 ± 0.13 | -6.1% | 40: 16->12; 1033: 12->16 | 0.60 | 0.00 |
| gpu-shift-10G | ours | 2 | 53.66 ± 0.07 | -6.2% | 40: 16->12; 1033: 12->16 | 0.60 | 0.22 |
| gpu-shift-1G | fixed | 2 | 57.21 ± 0.13 | +0.0% | none | 0.00 | 0.00 |
| gpu-shift-1G | naive | 2 | 59.08 ± 0.12 | +3.3% | 40: 16->12; 1033: 12->16 | 6.03 | 0.00 |
| gpu-shift-1G | ours-static | 2 | 59.12 ± 0.05 | +3.3% | 40: 16->12 | 3.00 | 0.00 |
| gpu-shift-1G | ours | 2 | 60.27 ± 0.11 | +5.3% | 40: 16->12 | 3.00 | 1.28 |
