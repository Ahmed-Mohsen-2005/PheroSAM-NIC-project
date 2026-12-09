# Fixes fx4: improved main experiment, 12 development scans

- Score settings (weakened RUNMC): {'kappa': 0.0, 'w_shape': 0.0, 'l_tr': 0.0}
- Equal tuning: {'hybrid ACO-DP (ours)': {'RHO': 0.1, 'BETA': 2.0}, 'per-slice MMAS (+ nudging)': {'RHO': 0.1, 'BETA': 2.0}, 'GA (+ nudging, DV start)': {'GA_POP': 20, 'GA_PMUT': 0.1}, 'simulated annealing (+ nudging, DV start)': {'SA_T0': 0.05, 'SA_T1': 0.001}, 'PSO (+ nudging, DV start)': {'PSO_W': 0.7, 'PSO_C1': 1.5, 'PSO_C2': 1.5}, 'random search (+ nudging)': {}, 'CMA-ES (extent + shared nudge)': {'CMA_SIGMA0': 0.15, 'CMA_POP': 12}, 'hybrid, no nudging': {'RHO': 0.1, 'BETA': 2.0}}
- Score gate: NOT PASSED
- Settings chosen leave-one-hospital-out: {'BIDMC': {'kappa': 0.5, 'w_shape': 0.05, 'l_tr': 0.0}, 'BMC': {'kappa': 0.0, 'w_shape': 0.0, 'l_tr': 0.0}, 'HK': {'kappa': 0.0, 'w_shape': 0.0, 'l_tr': 0.0}}
- Primary gate (new score vs MedSAM2 fair / vote / old DP): NOT PASSED {'MedSAM2 fair (B3)': True, 'MedSAM2, 3 key slices (vote)': True, 'DP [old]': False}
- Secondary gate (hybrid vs exhaustive-extent DV): NOT PASSED

## All methods

                                                  dice  dice_sd  hd95_median  hd95_mean  third1  third2  third3  below_05  false_slices  missed_slices  BIDMC    BMC     HK    evals  medsam_calls  seconds
label                                                                                                                                                                                                      
candidate-set limit (C3)                         0.915    0.048        2.760      3.001   0.900   0.929   0.888         0         0.000          0.500  0.869  0.944  0.931      NaN           NaN      NaN
candidate-set limit (C2+)                        0.902    0.064        2.973      3.591   0.893   0.915   0.869         0         0.000          0.500  0.843  0.938  0.925      NaN           NaN      NaN
perfect per-slice choice (C2+)                   0.900    0.066        2.973      4.123   0.893   0.915   0.863         0         0.000          0.250  0.836  0.938  0.924      NaN           NaN      NaN
perfect per-slice choice (C3)                    0.898    0.083        2.760      6.635   0.885   0.929   0.851         0         0.000          0.000  0.818  0.944  0.931      NaN           NaN      NaN
beam search (width 600) [new]                    0.799    0.110        8.770     10.473   0.736   0.868   0.798         0         2.083          2.333  0.688  0.826  0.884  600.000       385.250    0.594
DV, new score, RUNMC settings                    0.792    0.134        8.532     11.247   0.787   0.867   0.820         1         3.250          1.083  0.665  0.826  0.884      NaN           NaN      NaN
simulated annealing (+ nudging, DV start) [new]  0.786    0.144        9.000     11.530   0.761   0.864   0.817         1         3.167          1.917  0.647  0.826  0.884  600.000       652.883    8.008
per-slice MMAS (+ nudging) [new]                 0.786    0.144        9.000     11.530   0.761   0.864   0.817         1         3.167          1.917  0.647  0.826  0.884  600.000      1180.650    6.099
DV [new]                                         0.786    0.144        9.000     11.530   0.761   0.864   0.817         1         3.167          1.917  0.647  0.826  0.884    1.000       385.250    0.202
GA (+ nudging, DV start) [new]                   0.786    0.144        9.000     11.530   0.760   0.864   0.817         1         3.167          1.917  0.647  0.826  0.884  600.000      2599.933   12.885
PSO (+ nudging, DV start) [new]                  0.785    0.145        9.000     11.588   0.760   0.864   0.817         1         3.167          1.917  0.645  0.826  0.884  600.000      6264.067   23.225
hybrid, no nudging [new]                         0.775    0.176        9.000     11.550   0.715   0.852   0.815         1         3.083          2.617  0.615  0.826  0.884  600.000       385.250    0.334
hybrid ACO-DP (ours) [new]                       0.774    0.169        9.143     11.669   0.714   0.854   0.817         1         3.217          2.400  0.619  0.821  0.883  600.000      1139.433    5.501
exhaustive-extent DV [new]                       0.772    0.181        9.730     11.835   0.695   0.847   0.815         1         3.167          3.167  0.606  0.826  0.884  377.167       385.250    0.773
CMA-ES (extent + shared nudge) [new]             0.762    0.176        9.061     10.395   0.684   0.825   0.806         1         2.983          2.783  0.600  0.833  0.852  597.600      3035.383    9.044
old colony (E1 'ours') [old]                     0.749    0.189       15.413     15.467   0.799   0.845   0.725         2         5.133          1.467  0.546  0.828  0.873  600.000      1193.250    5.773
DP [old]                                         0.730    0.202       16.374     17.318   0.857   0.856   0.763         2         5.333          1.333  0.514  0.800  0.876    1.000       385.250    0.234
MedSAM2, 3 key slices (vote)                     0.714    0.253       12.903     17.914   0.743   0.805   0.789         2         7.417          2.000  0.530  0.786  0.826      NaN           NaN      NaN
MedSAM2 cut to consensus                         0.682    0.323        9.100     15.699   0.698   0.756   0.728         2         5.583          3.583  0.394  0.802  0.851      NaN           NaN      NaN
MedSAM2 fair (B3)                                0.666    0.318       15.006     18.546   0.698   0.756   0.728         2         7.167          3.583  0.394  0.780  0.824      NaN           NaN      NaN
random search (+ nudging) [new]                  0.631    0.179       17.137     20.695   0.637   0.762   0.628         2         9.867          0.700  0.481  0.650  0.761  600.000     16124.633   72.683
nnU-Net alone                                    0.600    0.307        9.431     11.586   0.452   0.683   0.518         3         1.417          6.667  0.346  0.655  0.798      NaN           NaN      NaN
MedSAM + nnU-Net box                             0.542    0.287       10.840     11.936   0.388   0.633   0.452         4         1.417          6.750  0.316  0.583  0.728      NaN           NaN      NaN

## Primary: new score minus each method

                                          other  ours_minus_it  ci_low  ci_high      p  better_on  worse_on  p_holm
                           MedSAM + nnU-Net box         0.2297  0.1506   0.3225 0.0005         12         0  0.0107
                      candidate-set limit (C2+)        -0.1299 -0.2244  -0.0677 0.0005          0        12  0.0107
                       candidate-set limit (C3)        -0.1424 -0.2356  -0.0780 0.0005          0        12  0.0107
                  perfect per-slice choice (C3)        -0.1254 -0.2137  -0.0667 0.0005          0        12  0.0107
                 perfect per-slice choice (C2+)        -0.1275 -0.2181  -0.0673 0.0005          0        12  0.0107
                random search (+ nudging) [new]         0.1413  0.1003   0.1841 0.0005         12         0  0.0107
                                  nnU-Net alone         0.1725  0.0869   0.2733 0.0010         11         1  0.0156
                              MedSAM2 fair (B3)         0.1063  0.0249   0.2136 0.0093         11         1  0.1392
                       MedSAM2 cut to consensus         0.0898  0.0112   0.2003 0.0425         10         2  0.5947
           CMA-ES (extent + shared nudge) [new]         0.0105 -0.0127   0.0282 0.0522         10         2  0.6792
simulated annealing (+ nudging, DV start) [new]        -0.0136 -0.0388  -0.0002 0.0625          2         6  0.7500
                   MedSAM2, 3 key slices (vote)         0.0581  0.0096   0.1117 0.1294          9         3  1.0000
                                       DP [old]         0.0423 -0.0251   0.1168 0.2334          8         4  1.0000
                   old colony (E1 'ours') [old]         0.0232 -0.0348   0.0891 0.2334          9         3  1.0000
                                       DV [new]        -0.0135 -0.0388   0.0000 0.2500          0         3  1.0000
                  beam search (width 600) [new]        -0.0271 -0.0792   0.0000 0.2500          0         3  1.0000
                  DV, new score, RUNMC settings        -0.0196 -0.0533   0.0000 0.2500          0         3  1.0000
                 GA (+ nudging, DV start) [new]        -0.0135 -0.0388   0.0000 0.3164          4         5  1.0000
               per-slice MMAS (+ nudging) [new]        -0.0135 -0.0388   0.0000 0.3438          3         4  1.0000
                     hybrid ACO-DP (ours) [new]        -0.0022 -0.0121   0.0049 0.4697          9         3  1.0000
                PSO (+ nudging, DV start) [new]        -0.0130 -0.0383   0.0007 0.5938          4         4  1.0000
                       hybrid, no nudging [new]        -0.0027 -0.0071   0.0006 0.8594          4         3  1.0000

## Secondary: hybrid minus each method

                                          other  ours_minus_it  ci_low  ci_high      p  better_on  worse_on  p_holm
                           MedSAM + nnU-Net box         0.2319  0.1524   0.3232 0.0005         12         0  0.0107
                      candidate-set limit (C2+)        -0.1276 -0.2143  -0.0689 0.0005          0        12  0.0107
                       candidate-set limit (C3)        -0.1402 -0.2254  -0.0789 0.0005          0        12  0.0107
                  perfect per-slice choice (C3)        -0.1232 -0.2038  -0.0680 0.0005          0        12  0.0107
                 perfect per-slice choice (C2+)        -0.1253 -0.2077  -0.0686 0.0005          0        12  0.0107
                random search (+ nudging) [new]         0.1435  0.1073   0.1833 0.0005         12         0  0.0107
                                  nnU-Net alone         0.1748  0.0887   0.2741 0.0010         11         1  0.0156
                  DV, new score, RUNMC settings        -0.0174 -0.0421  -0.0030 0.0068          1        11  0.1025
                  beam search (width 600) [new]        -0.0249 -0.0683  -0.0017 0.0093          1        11  0.1299
                              MedSAM2 fair (B3)         0.1086  0.0243   0.2163 0.0122         10         2  0.1587
                                       DV [new]        -0.0113 -0.0286  -0.0009 0.0425          2        10  0.5098
simulated annealing (+ nudging, DV start) [new]        -0.0114 -0.0287  -0.0011 0.0425          2        10  0.5098
               per-slice MMAS (+ nudging) [new]        -0.0113 -0.0286  -0.0009 0.0425          2        10  0.5098
                       MedSAM2 cut to consensus         0.0921  0.0102   0.2036 0.0425         10         2  0.5098
                 GA (+ nudging, DV start) [new]        -0.0113 -0.0286  -0.0009 0.0425          2        10  0.5098
           CMA-ES (extent + shared nudge) [new]         0.0127 -0.0122   0.0311 0.0425         10         2  0.5098
                PSO (+ nudging, DV start) [new]        -0.0108 -0.0282  -0.0005 0.0640          2        10  0.5098
                   MedSAM2, 3 key slices (vote)         0.0603  0.0085   0.1209 0.1099          9         3  0.5493
                       hybrid, no nudging [new]        -0.0005 -0.0053   0.0057 0.1514          2        10  0.6055
                                       DP [old]         0.0445 -0.0178   0.1174 0.2334          8         4  0.7002
                   old colony (E1 'ours') [old]         0.0255 -0.0272   0.0885 0.2661          9         3  0.7002
                     exhaustive-extent DV [new]         0.0022 -0.0049   0.0121 0.4697          3         9  0.7002

## Score diagnostic (mean Dice of DV)

G_hat_over_true    1.085
p_hat + G_hat      0.786
true p + G_hat     0.914
p_hat + true G     0.771
true p + true G    0.914