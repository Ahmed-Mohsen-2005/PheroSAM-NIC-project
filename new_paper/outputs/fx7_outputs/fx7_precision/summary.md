# fx7 (N5): precision model p_hat, 12 development scans (rules: FIXES_LOG F11)

- Bank: `bank_outlines.csv` (16287 outlines; training rows 10892, development rows 5395)
- Verdict: **PASSED: V1 (+ within-scan ranks)**

## Variants (pooled over the 12 development scans)

                                       name  regret  chosen_dice  slice_auc  outline_auc  spearman     mae  p_on_empty
variant                                                                                                               
V0                fx4's model (14 features)  0.3485       0.5385     0.8614       0.8628    0.5517  0.2523      0.2088
V1                      + within-scan ranks  0.2830       0.6040     0.8680       0.8644    0.5459  0.2524      0.1879
V2                      + within-slice gaps  0.3476       0.5394     0.8619       0.8657    0.5566  0.2512      0.2135
V3                V0 + isotonic calibration  0.3509       0.5361     0.8598       0.8625    0.5516  0.2538      0.2249
V4       two parts: P(prostate) x precision  0.3747       0.5123     0.8690       0.8597    0.5622  0.2459      0.2211
V5                   V0, weakened RUNMC x 3  0.3519       0.5351     0.8610       0.8622    0.5494  0.2527      0.2137
V6                 V1 + V2 + V4, calibrated  0.3591       0.5279     0.8771       0.8648    0.5694  0.2464      0.2256

## Rule F11, each variant against V0

variant                               name  regret_diff  ci_low  ci_high  rel_drop  better_on  worse_on      p  slice_auc_loss  passed  p_holm
     V1                + within-scan ranks      -0.0655 -0.1075  -0.0275    0.1880         11         1 0.0049         -0.0066    True  0.0293
     V2                + within-slice gaps      -0.0009 -0.0123   0.0093    0.0027          4         8 0.9097         -0.0005   False  1.0000
     V3          V0 + isotonic calibration       0.0024 -0.0145   0.0215   -0.0068          6         6 0.9697          0.0016   False  1.0000
     V4 two parts: P(prostate) x precision       0.0262 -0.0029   0.0568   -0.0753          3         9 0.0771         -0.0076   False  0.3857
     V5             V0, weakened RUNMC x 3       0.0034 -0.0133   0.0225   -0.0098          5         6 0.9292          0.0004   False  1.0000
     V6           V1 + V2 + V4, calibrated       0.0106 -0.0180   0.0381   -0.0305          4         8 0.5186         -0.0157   False  1.0000

## Per hospital

variant  site  regret  slice_auc  outline_auc  spearman    mae  p_on_empty
     V0 BIDMC  0.3908     0.8611       0.8445    0.5288 0.3206      0.1038
     V0   BMC  0.3805     0.9223       0.8938    0.6546 0.2211      0.3599
     V0    HK  0.2742     0.9718       0.9570    0.7435 0.1341      0.1997
     V1 BIDMC  0.3849     0.8635       0.8407    0.5194 0.3194      0.0854
     V1   BMC  0.2449     0.9284       0.8952    0.6299 0.2231      0.3373
     V1    HK  0.2191     0.9749       0.9590    0.7289 0.1348      0.1739
     V2 BIDMC  0.3913     0.8568       0.8516    0.5430 0.3174      0.1106
     V2   BMC  0.3838     0.9257       0.8939    0.6544 0.2216      0.3636
     V2    HK  0.2677     0.9749       0.9562    0.7310 0.1359      0.1994
     V3 BIDMC  0.4267     0.8589       0.8440    0.5296 0.3174      0.1192
     V3   BMC  0.3648     0.9236       0.8931    0.6536 0.2290      0.3763
     V3    HK  0.2611     0.9698       0.9571    0.7430 0.1383      0.2177
     V4 BIDMC  0.4280     0.8680       0.8386    0.5223 0.3167      0.1143
     V4   BMC  0.3959     0.9238       0.8961    0.6955 0.2096      0.3813
     V4    HK  0.3003     0.9687       0.9502    0.7725 0.1286      0.1954
     V5 BIDMC  0.4052     0.8602       0.8438    0.5284 0.3210      0.1073
     V5   BMC  0.3903     0.9227       0.8904    0.6442 0.2253      0.3701
     V5    HK  0.2602     0.9741       0.9616    0.7462 0.1299      0.1967
     V6 BIDMC  0.3818     0.8743       0.8423    0.5288 0.3106      0.1227
     V6   BMC  0.3908     0.9390       0.9053    0.7077 0.2150      0.3765
     V6    HK  0.3048     0.9714       0.9490    0.7615 0.1380      0.2099