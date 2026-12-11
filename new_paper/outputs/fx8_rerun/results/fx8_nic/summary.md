# Fixes fx8: N1 + N4, 12 development scans, no DP / DV (rules: FIXES_LOG F13)

- Runs complete: True (480 of 480)
- Equal tuning: {'ACO: MMAS + ACO_R (ours)': {'RHO': 0.2, 'BETA': 2.0}, 'ACS (+ ACO_R)': {'ACS_Q0': 0.5, 'ACS_RHO': 0.1}, 'GA': {'GA_POP': 20, 'GA_PMUT': 0.05}, 'DE': {'DE_F': 0.5, 'DE_CR': 0.1}, 'PSO': {'PSO_W': 0.7, 'PSO_C1': 1.5, 'PSO_C2': 1.5}, 'SA': {'SA_T0': 0.01, 'SA_T1': 0.0001}, 'CMA-ES': {'CMA_SIGMA0': 0.15, 'CMA_POP': 12}, 'random search': {}}
- **N1: NOT PASSED** {'ACS (+ ACO_R)': False, 'GA': False, 'DE': True, 'PSO': True, 'SA': False, 'CMA-ES': True, 'random search': True}
- **N4: PASSED** (BIDMC perfect choice 0.879, rule >= 0.868)

## All methods and references (budget 1000)

                                        dice  dice_sd  hd95_median  hd95_mean  third1  third2  third3  below_05  false_slices  missed_slices  BIDMC    BMC     HK   evals  medsam_calls  seconds  over_opt
label                                                                                                                                                                                                     
perfect per-slice choice (C3, labels)  0.919    0.054        2.562      4.525   0.919   0.947   0.878         0         0.000          0.000  0.879  0.946  0.933     NaN           NaN      NaN       NaN
MedSAM2, 3 key slices (vote)           0.802    0.094       13.005     16.967   0.865   0.924   0.833         0         8.333          0.167  0.793  0.791  0.822     NaN           NaN      NaN       NaN
MedSAM2 fair (B3)                      0.798    0.089       12.900     16.560   0.865   0.919   0.825         0         8.167          0.167  0.786  0.791  0.817     NaN           NaN      NaN       NaN
SA                                     0.796    0.140       10.719     14.521   0.791   0.883   0.769         1         7.117          0.683  0.688  0.825  0.874  1000.0       824.783   15.069     0.011
ACS (+ ACO_R)                          0.775    0.133        9.437     13.741   0.751   0.874   0.766         1         5.600          0.500  0.671  0.808  0.845  1000.0      1941.233   12.921     0.017
ACO: MMAS + ACO_R (ours)               0.772    0.134        9.480     13.948   0.766   0.867   0.764         1         6.050          0.517  0.674  0.802  0.841  1000.0      1912.783   13.039     0.021
GA                                     0.769    0.126       12.352     15.501   0.758   0.872   0.741         1         8.167          0.583  0.664  0.794  0.849  1000.0      2832.500   18.008     0.009
PSO                                    0.734    0.146       11.008     14.493   0.725   0.834   0.705         1         6.900          1.033  0.621  0.762  0.818  1000.0     13580.600   70.199     0.006
DE                                     0.733    0.150       14.152     16.166   0.721   0.830   0.714         1         8.133          0.700  0.607  0.763  0.830  1000.0     10583.867   56.286     0.010
CMA-ES                                 0.721    0.141       11.698     16.425   0.704   0.830   0.701         1         8.267          0.867  0.611  0.744  0.808  1000.0     21782.033  114.014     0.015
nnU-Net DA5 alone                      0.674    0.303        9.110     13.448   0.591   0.740   0.620         2         1.500          4.750  0.367  0.816  0.839     NaN           NaN      NaN       NaN
random search                          0.651    0.142       16.649     20.221   0.661   0.775   0.682         2        10.233          0.317  0.551  0.633  0.770  1000.0     28014.483  136.835     0.007
MedSAM + DA5 box                       0.615    0.283        9.000     10.287   0.524   0.682   0.554         2         1.500          5.000  0.327  0.770  0.747     NaN           NaN      NaN       NaN
nnU-Net B1 ensemble alone              0.600    0.307        9.431     11.586   0.452   0.683   0.518         3         1.417          6.667  0.346  0.655  0.798     NaN           NaN      NaN       NaN
greedy path (no search)                0.537    0.183       12.569     15.613   0.500   0.632   0.473         5         5.583          0.500  0.416  0.514  0.681     NaN           NaN      NaN       NaN

## ACO minus each algorithm

        other  ours_minus_it  ci_low  ci_high      p  better_on  worse_on  p_holm
          PSO         0.0386  0.0236   0.0569 0.0005         12         0  0.0034
       CMA-ES         0.0514  0.0393   0.0648 0.0005         12         0  0.0034
random search         0.1209  0.0810   0.1659 0.0005         12         0  0.0034
           DE         0.0391  0.0214   0.0606 0.0010         11         1  0.0039
           SA        -0.0232 -0.0391  -0.0100 0.0093          3         9  0.0278
ACS (+ ACO_R)        -0.0027 -0.0100   0.0048 0.3394          5         7  0.6787
           GA         0.0033 -0.0099   0.0187 1.0000          5         7  1.0000

## Anytime view

                          Dice at 200  Dice at 600  Dice at 1000
method                                                          
ACO: MMAS + ACO_R (ours)        0.765        0.774         0.772
ACS (+ ACO_R)                   0.782        0.775         0.775
CMA-ES                          0.699        0.717         0.721
DE                              0.635        0.699         0.733
GA                              0.709        0.757         0.769
PSO                             0.685        0.720         0.734
SA                              0.720        0.781         0.796
random search                   0.624        0.642         0.651

## Friedman mean ranks

- 200: p = 1.77e-12, CD 3.03, ACS (+ ACO_R) 1.50, ACO: MMAS + ACO_R (ours) 1.75, SA 3.42, GA 4.33, CMA-ES 4.83, PSO 5.58, DE 7.00, random search 7.58
- 600: p = 4.156e-13, CD 3.03, SA 1.67, ACO: MMAS + ACO_R (ours) 2.42, ACS (+ ACO_R) 2.42, GA 3.58, PSO 5.50, CMA-ES 5.92, DE 6.67, random search 7.83
- 1000: p = 4.37e-12, CD 3.03, SA 1.42, ACS (+ ACO_R) 2.83, ACO: MMAS + ACO_R (ours) 3.00, GA 3.08, PSO 5.67, DE 5.75, CMA-ES 6.58, random search 7.67