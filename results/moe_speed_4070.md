== LFM2.5-8B-A1B-Q4_K_M.gguf ncmoe=0
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| lfm2moe 8B.A1B Q4_K - Medium   |   4.79 GiB |     8.47 B | CUDA       |  99 |   1 |           pp512 |     8561.72 ± 416.57 |
| lfm2moe 8B.A1B Q4_K - Medium   |   4.79 GiB |     8.47 B | CUDA       |  99 |   1 |           tg128 |        182.80 ± 1.03 |
== granite-4.0-h-tiny-Q4_K_M.gguf ncmoe=0
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| granitehybrid 7B.A1B Q4_K - Medium |   3.94 GiB |     6.94 B | CUDA       |  99 |   1 |           pp512 |     6682.31 ± 169.97 |
| granitehybrid 7B.A1B Q4_K - Medium |   3.94 GiB |     6.94 B | CUDA       |  99 |   1 |           tg128 |        147.72 ± 0.09 |
== inclusionAI_Ling-mini-2.0-Q4_K_M.gguf ncmoe=8
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |  fa |            test |                  t/s |
| bailingmoe2 16B.A1B Q4_K - Medium |   9.25 GiB |    16.26 B | CUDA       |  99 |          8 |   1 |           pp512 |      766.28 ± 299.05 |
| bailingmoe2 16B.A1B Q4_K - Medium |   9.25 GiB |    16.26 B | CUDA       |  99 |          8 |   1 |           tg128 |        139.65 ± 3.69 |
== gpt-oss-20b-MXFP4.gguf ncmoe=12
| model                          |       size |     params | backend    | ngl |  n_cpu_moe |  fa |            test |                  t/s |
| gpt-oss 20B MXFP4 MoE          |  11.27 GiB |    20.91 B | CUDA       |  99 |         12 |   1 |           pp512 |       515.44 ± 44.54 |
| gpt-oss 20B MXFP4 MoE          |  11.27 GiB |    20.91 B | CUDA       |  99 |         12 |   1 |           tg128 |         37.41 ± 2.15 |
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| bailingmoe3 7.9B.A1.3B Q4_K - Medium |   4.57 GiB |     7.89 B | CUDA       |  99 |   1 |           pp512 |     4742.16 ± 897.94 |
| bailingmoe3 7.9B.A1.3B Q4_K - Medium |   4.57 GiB |     7.89 B | CUDA       |  99 |   1 |           tg128 |        154.91 ± 7.87 |
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| lfm3 1.7B Q4_K - Medium        |   1.02 GiB |     1.73 B | CUDA       |  99 |   1 |           pp512 |    12245.69 ± 534.20 |
| lfm3 1.7B Q4_K - Medium        |   1.02 GiB |     1.73 B | CUDA       |  99 |   1 |           tg128 |        174.85 ± 0.25 |
