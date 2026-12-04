IR2R navigation performance with persistent memory and retrieval

| Methods | Val Seen TL ↓ | Val Seen NE ↓ | Val Seen nDTW ↑ | Val Seen SR ↑ | Val Seen SPL ↑ | Val Seen t-nDTW ↑ | Val Unseen TL ↓ | Val Unseen NE ↓ | Val Unseen nDTW ↑ | Val Unseen SR ↑ | Val Unseen SPL ↑ | Val Unseen t-nDTW ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Memoir (GR-DUET) | 11.8 ± 0.4 | 3.0 ± 0.0 | 74.1 ± 0.3 | 72.2 ± 0.2 | 66.7 ± 0.5 | 61.9 ± 0.3 | 10.2 ± 0.2 | 2.5 ± 0.0 | 79.2 ± 0.2 | 77.6 ± 0.5 | 73.3 ± 0.1 | 66.9 ± 0.7 |
| Memoir + Mamba-2 (2 × 512)<br>(IR2R post-training, P = 20) | **11.42 ± 0.02** | 3.50 ± 0.02 | 72.06 ± 0.08 | 68.02 ± 0.21 | 63.05 ± 0.20 | 60.29 ± 0.05 | 10.43 ± 0.03 | 2.71 ± 0.01 | 77.63 ± 0.05 | 75.27 ± 0.11 | 70.73 ± 0.07 | 65.14 ± 0.08 |
| Memoir + Mamba-2 (2 × 512)<br>(pretrain-only WM, author policy, P = 10) | 12.13 ± 0.00 | 2.94 ± 0.02 | **74.17 ± 0.12** | **73.19 ± 0.20** | **67.23 ± 0.15** | 61.97 ± 0.12 | 10.28 ± 0.02 | 2.60 ± 0.02 | 78.65 ± 0.11 | 76.97 ± 0.19 | 72.60 ± 0.12 | 65.92 ± 0.30 |
| Memoir + Mamba-2 (4 × 768)<br>(IR2R post-training, P = 10) | 11.90 ± 0.06 | 3.18 ± 0.02 | 72.90 ± 0.14 | 69.67 ± 0.11 | 64.52 ± 0.06 | 60.06 ± 0.13 | 10.73 ± 0.01 | 2.69 ± 0.02 | 77.37 ± 0.11 | 75.72 ± 0.02 | 70.49 ± 0.12 | 63.50 ± 0.17 |
| Memoir + Mamba-2 (4 × 768)<br>(pretrain-only WM, author policy, P = 10) | 12.11 ± 0.03 | 2.97 ± 0.00 | 74.04 ± 0.07 | 73.00 ± 0.00 | 66.91 ± 0.08 | 61.88 ± 0.01 | **10.26 ± 0.05** | 2.58 ± 0.01 | 78.70 ± 0.09 | 77.22 ± 0.11 | 72.85 ± 0.14 | 65.84 ± 0.32 |
| Memoir + Hybrid<br>(3 Mamba-2 + 1 Attention, 768) | 12.34 ± 0.02 | 3.29 ± 0.03 | 71.87 ± 0.11 | 70.19 ± 0.21 | 64.13 ± 0.12 | 58.37 ± 0.13 | 11.32 ± 0.04 | 2.71 ± 0.04 | 76.35 ± 0.24 | 75.25 ± 0.28 | 69.79 ± 0.22 | 61.23 ± 0.59 |
| Memoir + Hybrid<br>(pretrain-only WM, author policy) | 12.17 ± 0.03 | **2.94 ± 0.02** | 74.07 ± 0.04 | 73.03 ± 0.11 | 66.86 ± 0.01 | **62.01 ± 0.04** | 10.28 ± 0.03 | 2.59 ± 0.02 | 78.62 ± 0.19 | 77.14 ± 0.23 | 72.72 ± 0.21 | 65.79 ± 0.19 |
| Memoir + Loop (R = 2)<br>(pretrain-only WM, author policy) | 12.15 ± 0.01 | 2.95 ± 0.02 | 74.05 ± 0.06 | 72.96 ± 0.11 | 66.79 ± 0.19 | 61.91 ± 0.13 | 10.29 ± 0.04 | **2.56 ± 0.02** | **78.76 ± 0.07** | **77.32 ± 0.36** | **72.92 ± 0.25** | **65.96 ± 0.24** |

Memoir (GR-DUET) gives the three-run results from Table II of Memoir v2. Bold marks the best unrounded value in each column across our seven experiments.

TL and NE are in meters. Other metrics use a 0–100 scale. Our values are mean ± sample standard deviation (n = 3) over evaluation seeds 0, 1 and 2 for each fixed checkpoint. Batch size is 4 with 1,011 seen and 2,349 unseen instructions per seed.

P is the retrieval cap. The post-trained 2 × 512 model uses P = 20. All other experiments use P = 10.

The 2 × 512 pair shares pretraining step 1,000, selected by world-model loss on train_dev. The 4 × 768 pair shares the final pretraining checkpoint at step 5,000.

The IR2R post-training checkpoints are step 15,001 for 2 × 512, step 10,103 for 4 × 768 and step 5,079 for Hybrid. The 4 × 768 model used all training tours. The other two used train_fit.

All four pretrain-only rows use the author’s IR2R policy and encoders with five imagination steps. Hybrid uses pretraining step 5,000. Loop uses step 3,000, selected by val_unseen SR across five checkpoints.

Hybrid uses three Mamba-2 layers and one causal attention layer at width 768. Loop applies the shared attention layer twice (R = 2).
