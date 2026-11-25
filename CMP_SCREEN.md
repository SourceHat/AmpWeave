# CMP development screens - 2026-11-25

These are development observations, not qualified comparisons. Other host GPU workloads were present during the completed mixed runs. The interrupted isolated vLLM 1,024-row run is not scored. EXL3 and AWQ are separate weight tiers.

| Engine | Weight and KV tier | Valid replies | Warm hits | Warm p95 TTFT | SLO goodput | Sampled peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| vLLM 0.34.0 | AWQ, BF16 KV | 23/23 | 5/7 | 1.77 s | 0.117 req/s | 17.50 GiB |
| SGLang 0.5.23 | AWQ, BF16 KV | 23/23 | 5/7 | 1.95 s | 0.117 req/s | 18.41 GiB |
| Tabby/ExLlamaV3 1.6.7 | EXL3, FP16 KV | 23/23 | 5/7 | 5.72 s | 0.117 req/s | 15.02 GiB |

Offered schedule: 0.125 requests/s, 180 seconds, 23 arrivals. All three miss the 1.50 s warm p95 TTFT limit. Peak memory is sampled by the launcher, including startup.

| Internal trace | Reference | Candidate | Result |
| --- | ---: | ---: | --- |
| 2K code steady decode | 3.26 tok/s | 66.53 tok/s | Marlin fails greedy parity |
| 8K computed prefill | 1145 tok/s | 2477 tok/s | Marlin remains opt-in |
| Greedy decode on Marlin (CPU vs GPU selection) | 67.11 tok/s | 71.33 tok/s | +5.4% to +7.3%, identical IDs on all traced cases in both pairs |

Internal traces used the same GPU 1 and fixed 192-step 2K code/prose inputs. Peer processes were recorded; this is not a release comparison. The compact 8K and the 14B 32K retrieval checks, as well as native tool and cancellation checks, are separately recorded under the run root.
