# Restart study: what does a single start cost?

450 fits, restarts counted as worse optima if their loss is >1% above the fit's best.

Selected = lowest-loss restart (the reported result); single start = mean over restarts (expected result of one random start); worst = worst restart; oracle = best restart by the test metric (not usable in practice).

near/far = mean test metric of restarts within / beyond the threshold.
rho = Spearman correlation across restarts within a fit (positive: higher loss goes with higher ECE / error).

## By dataset (mean over kernels and N)

        dataset  far_frac  sel_acc  single_acc  worst_acc  oracle_acc  sel_ece  single_ece  worst_ece  oracle_ece  near_acc  far_acc  near_ece  far_ece  sel_is_best_ece  rho_loss_ece  rho_loss_err
electrical_grid     0.418    0.821       0.777      0.647       0.829    0.054       0.062      0.125       0.022     0.817    0.722     0.056    0.072            0.025         0.144         0.659
   steel_plates     0.271    0.651       0.625      0.486       0.676    0.085       0.081      0.125       0.048     0.647    0.555     0.082    0.083            0.022        -0.072         0.467
        stellar     0.453    0.768       0.718      0.549       0.819    0.091       0.080      0.162       0.029     0.763    0.642     0.091    0.080            0.008        -0.173         0.317
       truss_6d     0.691    0.808       0.772      0.644       0.827    0.068       0.070      0.152       0.026     0.807    0.754     0.068    0.074            0.092         0.237         0.656

## By dataset and N

        dataset  train_size  far_frac  sel_acc  single_acc  worst_acc  oracle_acc  sel_ece  single_ece  worst_ece  oracle_ece  near_acc  far_acc  near_ece  far_ece  sel_is_best_ece  rho_loss_ece  rho_loss_err
electrical_grid          50     0.631    0.720       0.664      0.596       0.740    0.125       0.121      0.193       0.036     0.710    0.639     0.127    0.116            0.000        -0.324         0.605
electrical_grid         100     0.462    0.802       0.745      0.623       0.810    0.049       0.068      0.148       0.028     0.796    0.687     0.054    0.084            0.033         0.308         0.697
electrical_grid         200     0.302    0.868       0.830      0.664       0.869    0.016       0.028      0.090       0.010     0.867    0.756     0.017    0.050            0.067         0.410         0.671
electrical_grid         300     0.275    0.894       0.868      0.706       0.895    0.025       0.030      0.071       0.014     0.893    0.806     0.025    0.038            0.000         0.181         0.664
   steel_plates          50     0.435    0.580       0.545      0.417       0.623    0.115       0.104      0.165       0.050     0.575    0.501     0.108    0.093            0.033        -0.210         0.544
   steel_plates         100     0.219    0.661       0.636      0.497       0.679    0.082       0.079      0.121       0.052     0.656    0.557     0.079    0.085            0.033        -0.021         0.485
   steel_plates         200     0.158    0.713       0.694      0.545       0.725    0.059       0.060      0.088       0.043     0.710    0.607     0.058    0.069            0.000         0.015         0.371
        stellar           5     0.521    0.561       0.577      0.527       0.654    0.134       0.083      0.171       0.023     0.551    0.600     0.128    0.057            0.000        -0.414        -0.224
        stellar          10     0.656    0.718       0.648      0.512       0.805    0.112       0.095      0.214       0.025     0.718    0.602     0.116    0.089            0.033        -0.442         0.301
        stellar          20     0.383    0.890       0.788      0.554       0.908    0.062       0.080      0.151       0.034     0.878    0.644     0.065    0.094            0.000         0.061         0.677
        stellar          30     0.252    0.902       0.859      0.604       0.910    0.055       0.059      0.113       0.034     0.903    0.715     0.054    0.078            0.000         0.104         0.512
       truss_6d          50     0.790    0.676       0.671      0.606       0.736    0.175       0.134      0.227       0.047     0.684    0.666     0.164    0.126            0.000        -0.386         0.234
       truss_6d         100     0.712    0.804       0.745      0.631       0.814    0.061       0.077      0.154       0.031     0.798    0.722     0.065    0.084            0.100         0.239         0.729
       truss_6d         200     0.635    0.869       0.822      0.659       0.871    0.020       0.040      0.123       0.014     0.864    0.798     0.023    0.049            0.167         0.606         0.855
       truss_6d         300     0.627    0.884       0.850      0.680       0.886    0.017       0.030      0.104       0.011     0.881    0.831     0.020    0.037            0.100         0.489         0.806

## By dataset and kernel

        dataset            kernel  far_frac  sel_acc  single_acc  worst_acc  oracle_acc  sel_ece  single_ece  worst_ece  oracle_ece  near_acc  far_acc  near_ece  far_ece  sel_is_best_ece  rho_loss_ece  rho_loss_err
electrical_grid          gaussian     0.488    0.820       0.767      0.632       0.826    0.057       0.068      0.138       0.023     0.815    0.714     0.059    0.081            0.050         0.222         0.667
electrical_grid matern_0.5_gpplus     0.302    0.821       0.792      0.673       0.831    0.049       0.053      0.102       0.021     0.817    0.737     0.051    0.057            0.025        -0.014         0.608
electrical_grid          powerexp     0.464    0.821       0.770      0.637       0.829    0.055       0.065      0.135       0.022     0.817    0.715     0.058    0.078            0.000         0.223         0.702
   steel_plates          gaussian     0.277    0.657       0.626      0.487       0.676    0.093       0.089      0.136       0.054     0.649    0.556     0.088    0.094            0.033        -0.037         0.529
   steel_plates matern_0.5_gpplus     0.215    0.640       0.629      0.510       0.674    0.075       0.069      0.110       0.040     0.643    0.557     0.070    0.069            0.033        -0.065         0.277
   steel_plates          powerexp     0.321    0.657       0.620      0.462       0.677    0.087       0.086      0.128       0.051     0.648    0.553     0.087    0.085            0.000        -0.114         0.593
        stellar          gaussian     0.509    0.753       0.705      0.541       0.816    0.100       0.088      0.182       0.031     0.745    0.640     0.103    0.086            0.025        -0.170         0.238
        stellar matern_0.5_gpplus     0.344    0.791       0.737      0.567       0.823    0.072       0.069      0.131       0.029     0.794    0.630     0.069    0.078            0.000        -0.090         0.443
        stellar          powerexp     0.506    0.758       0.712      0.540       0.818    0.100       0.082      0.173       0.027     0.749    0.655     0.101    0.076            0.000        -0.259         0.269
       truss_6d          gaussian     0.730    0.813       0.767      0.638       0.828    0.069       0.075      0.163       0.026     0.808    0.751     0.070    0.077            0.150         0.248         0.649
       truss_6d matern_0.5_gpplus     0.597    0.807       0.778      0.638       0.827    0.061       0.064      0.151       0.023     0.808    0.754     0.060    0.071            0.025         0.261         0.678
       truss_6d          powerexp     0.747    0.804       0.770      0.656       0.826    0.075       0.072      0.142       0.027     0.803    0.757     0.073    0.074            0.100         0.202         0.641
