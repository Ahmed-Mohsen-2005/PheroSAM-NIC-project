# Fixes fx10: the final test on 64 unseen scans (rules: FIXES_LOG F18 amendment 2)

- fx10a complete: True | fx10b complete: True

## Rules

                                           diff  ci_low  ci_high  better  worse    need      p  passed  p_holm (11 tests)
T1 hybrid colony - MedSAM2 fair          0.0656  0.0464   0.0871      57      7 43.0000 0.0000    True             0.0000
T2 hybrid colony - DV alone             -0.0000 -0.0016   0.0014      37     27 43.0000 0.3223   False             0.5573
T3 hybrid colony - hybrid random search  0.0007  0.0001   0.0013      39     25     NaN 0.0167   False             0.0666
T4 discrete - continuous                 0.0196  0.0146   0.0254      58      6 43.0000 0.0000    True             0.0000
T5 ACO - ACS (+ ACO_R)                  -0.0037 -0.0081   0.0006      22     42 43.0000 0.0182   False             0.0666
T5 ACO - GA                              0.0039 -0.0029   0.0105      36     28 43.0000 0.2786   False             0.5573
T5 ACO - SA                             -0.0128 -0.0196  -0.0064      20     44 43.0000 0.0001   False             0.0005
T5 ACO - PSO                             0.0123  0.0054   0.0200      37     27 43.0000 0.0056   False             0.0281
T5 ACO - DE                              0.0148  0.0068   0.0236      40     24 43.0000 0.0017   False             0.0100
T5 ACO - CMA-ES                          0.0223  0.0149   0.0308      52     12 43.0000 0.0000    True             0.0000
T5 ACO - random search                   0.0887  0.0740   0.1046      63      1 43.0000 0.0000    True             0.0000

- T5 'ACO is the best' (all 7): NOT PASSED
- T6 (a NIC algorithm beats DV): NO
- T7: {'best': 'DV (exact)', 'gap': 0.09712218628042356, 'ci_low': 0.08162669000791992, 'ci_high': 0.11399874408566944, 'passed': True}

                            diff  ci_low  ci_high  better  worse  need      p  passed  p_holm (8 tests)
ACO: MMAS + ACO_R (ours) -0.0226 -0.0321  -0.0141      12     52    43 0.0000   False            0.0000
ACS (+ ACO_R)            -0.0188 -0.0302  -0.0088      17     47    43 0.0000   False            0.0000
GA                       -0.0265 -0.0350  -0.0188       6     58    43 0.0000   False            0.0000
SA                       -0.0097 -0.0151  -0.0052      20     44    43 0.0001   False            0.0001
PSO                      -0.0348 -0.0457  -0.0247       8     56    43 0.0000   False            0.0000
DE                       -0.0374 -0.0474  -0.0279       4     60    43 0.0000   False            0.0000
CMA-ES                   -0.0449 -0.0558  -0.0348       4     60    43 0.0000   False            0.0000
random search            -0.1112 -0.1292  -0.0944       2     62    43 0.0000   False            0.0000

## fx10b: the final system

                                                          dice  dice_sd  hd95_median  hd95_mean  third1  third2  third3  below_05  false_slices  missed_slices  BIDMC    BMC     HK  I2CVB    UCL  set_size  prompt_outlines_used  seconds  over_opt  never-used (I2CVB+UCL)
label                                                                                                                                                                                                                                                                       
DV, true score (labels)                                  0.933    0.023        2.069      2.362   0.925   0.950   0.912         0         0.000          0.078  0.933  0.943  0.931  0.914  0.940       NaN                   NaN      NaN       NaN                   0.924
perfect per-slice choice (C3, labels)                    0.932    0.023        2.083      2.436   0.924   0.950   0.911         0         0.000          0.000  0.931  0.942  0.931  0.914  0.940       NaN                   NaN      NaN       NaN                   0.924
best tried set by true Dice (hybrid, limit)              0.844    0.076        6.255      8.714   0.880   0.932   0.864         0         5.984          0.422  0.830  0.869  0.887  0.766  0.895       NaN                   NaN      NaN       NaN                   0.817
hybrid: simulated annealing                              0.835    0.078        6.709      9.393   0.870   0.926   0.854         0         6.042          0.500  0.806  0.863  0.882  0.756  0.886     1.698                 6.266   33.446     0.004                   0.807
DV alone (C3, exact)                                     0.835    0.077        6.685      9.411   0.868   0.927   0.855         0         6.031          0.500  0.808  0.862  0.882  0.756  0.886       NaN                   NaN      NaN       NaN                   0.807
hybrid: prompt colony (ours)                             0.835    0.079        6.633      9.335   0.870   0.926   0.853         0         6.104          0.500  0.805  0.864  0.882  0.755  0.887     2.677                 6.219   72.461     0.004                   0.807
hybrid: GA                                               0.835    0.079        6.727      9.417   0.870   0.926   0.853         0         6.057          0.500  0.803  0.863  0.882  0.756  0.887     1.979                 6.385   22.860     0.004                   0.807
hybrid: random search                                    0.834    0.080        6.694      9.425   0.869   0.926   0.852         0         6.047          0.500  0.804  0.863  0.882  0.754  0.886     2.125                 6.464   60.186     0.005                   0.806
fx9-style: prompt colony (ours) (MedSAM2 outline alone)  0.815    0.084       10.130     11.919   0.880   0.923   0.873         0        10.000          0.000  0.862  0.833  0.844  0.723  0.877     1.745                   NaN   37.816     0.004                   0.783
MedSAM2, 3 key slices (vote)                             0.778    0.133       13.275     16.555   0.876   0.916   0.869         3        12.734          0.000  0.780  0.804  0.840  0.662  0.865       NaN                   NaN      NaN       NaN                   0.742
MedSAM2 fair (B3)                                        0.769    0.140       13.200     16.902   0.872   0.908   0.862         5        12.953          0.000  0.767  0.803  0.835  0.633  0.871       NaN                   NaN      NaN       NaN                   0.727
nnU-Net DA5 alone                                        0.749    0.196        7.982     12.416   0.737   0.842   0.680         5         3.531          2.328  0.524  0.843  0.756  0.638  0.837       NaN                   NaN      NaN       NaN                   0.716

## fx10a: outline choice

                                        dice  dice_sd  hd95_median  hd95_mean  third1  third2  third3  below_05  false_slices  missed_slices  BIDMC    BMC     HK  I2CVB    UCL  medsam_calls  seconds  over_opt  never-used (I2CVB+UCL)
label                                                                                                                                                                                                                                   
DV, true score (labels)                0.933    0.023        2.069      2.362   0.925   0.950   0.912         0         0.000          0.078  0.933  0.943  0.931  0.914  0.940           NaN      NaN       NaN                   0.924
perfect per-slice choice (C3, labels)  0.932    0.023        2.083      2.436   0.924   0.950   0.911         0         0.000          0.000  0.931  0.942  0.931  0.914  0.940           NaN      NaN       NaN                   0.924
DV (exact)                             0.835    0.077        6.685      9.411   0.868   0.927   0.855         0         6.031          0.500  0.808  0.862  0.882  0.756  0.886           NaN      NaN       NaN                   0.807
SA                                     0.825    0.087        8.270     12.336   0.869   0.922   0.851         0         9.872          0.394  0.802  0.861  0.880  0.725  0.885       480.484    1.989     0.009                   0.788
ACS (+ ACO_R)                          0.816    0.092        8.400     11.210   0.862   0.914   0.855         0         9.188          0.091  0.834  0.850  0.859  0.710  0.874       480.484    0.480     0.010                   0.774
ACO: MMAS + ACO_R (ours)               0.812    0.092        8.774     11.132   0.867   0.910   0.844         0         9.216          0.100  0.821  0.845  0.858  0.703  0.879       480.484    0.502     0.008                   0.772
GA                                     0.809    0.092       12.147     15.220   0.863   0.914   0.842         0        12.584          0.225  0.797  0.845  0.869  0.695  0.878       480.484    0.779     0.009                   0.767
PSO                                    0.800    0.096       12.786     14.547   0.851   0.905   0.824         0        10.253          0.678  0.803  0.841  0.853  0.680  0.866       480.484    0.654     0.007                   0.753
DE                                     0.798    0.099       14.311     16.833   0.855   0.907   0.832         0        12.044          0.319  0.763  0.842  0.869  0.675  0.870       480.484    0.711     0.011                   0.752
ACO with nudging (fx8 version)         0.797    0.096        8.757     11.546   0.849   0.898   0.827         0         9.466          0.088  0.804  0.833  0.844  0.683  0.869      1957.781   12.974     0.011                   0.756
CMA-ES                                 0.790    0.100       14.154     16.414   0.847   0.899   0.811         0        12.153          0.331  0.775  0.837  0.848  0.662  0.863       480.484    0.793     0.011                   0.741
MedSAM2, 3 key slices (vote)           0.778    0.133       13.275     16.555   0.876   0.916   0.869         3        12.734          0.000  0.780  0.804  0.840  0.662  0.865           NaN      NaN       NaN                   0.742
MedSAM2 fair (B3)                      0.769    0.140       13.200     16.902   0.872   0.908   0.862         5        12.953          0.000  0.767  0.803  0.835  0.633  0.871           NaN      NaN       NaN                   0.727
nnU-Net DA5 alone                      0.749    0.196        7.982     12.416   0.737   0.842   0.680         5         3.531          2.328  0.524  0.843  0.756  0.638  0.837           NaN      NaN       NaN                   0.716
random search                          0.724    0.110       17.574     19.287   0.808   0.858   0.761         4        14.200          0.288  0.698  0.760  0.806  0.601  0.803       480.484    0.545     0.011                   0.680
MedSAM + DA5 box                       0.702    0.190        7.701     12.344   0.670   0.789   0.620         7         3.344          2.375  0.486  0.798  0.688  0.592  0.785           NaN      NaN       NaN                   0.667
greedy path (no search)                0.644    0.144        9.942     12.228   0.713   0.727   0.581         7         9.234          0.062  0.709  0.674  0.619  0.528  0.736           NaN      NaN       NaN                   0.610
nnU-Net B1 ensemble alone              0.620    0.255        9.465     17.722   0.579   0.727   0.508        16         2.438          4.172  0.376  0.698  0.442  0.545  0.799           NaN      NaN       NaN                   0.645

## DV optimality check

                          share_runs_F_above_DV  mean_F_minus_DV
method                                                          
ACO: MMAS + ACO_R (ours)                0.00000         -0.03392
ACS (+ ACO_R)                           0.00000         -0.02497
CMA-ES                                  0.00000         -0.06809
DE                                      0.00000         -0.05680
GA                                      0.00000         -0.03872
PSO                                     0.00000         -0.05398
SA                                      0.00312         -0.01272
random search                           0.00000         -0.13914

## Anytime

                          Dice at 200  Dice at 600  Dice at 1000
method                                                          
ACO: MMAS + ACO_R (ours)        0.800        0.810         0.812
ACS (+ ACO_R)                   0.813        0.815         0.816
CMA-ES                          0.757        0.779         0.790
DE                              0.729        0.775         0.798
GA                              0.762        0.799         0.809
PSO                             0.761        0.791         0.800
SA                              0.770        0.811         0.825
random search                   0.709        0.717         0.724

## Friedman

- 200: p = 1.261e-73, CD 1.50, DV (exact) 1.55, ACS (+ ACO_R) 2.36, ACO: MMAS + ACO_R (ours) 3.17, SA 4.80, GA 5.42, PSO 5.61, CMA-ES 6.07, DE 7.53, random search 8.49
- 600: p = 6.949e-66, CD 1.50, DV (exact) 1.80, SA 3.25, ACS (+ ACO_R) 3.42, ACO: MMAS + ACO_R (ours) 3.97, GA 4.73, PSO 5.28, CMA-ES 6.77, DE 7.03, random search 8.75
- 1000: p = 5.413e-58, CD 1.50, DV (exact) 2.14, SA 2.70, ACS (+ ACO_R) 3.89, ACO: MMAS + ACO_R (ours) 4.59, GA 4.72, PSO 5.53, DE 5.66, CMA-ES 6.95, random search 8.81