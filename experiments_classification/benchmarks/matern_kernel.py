# Same structure as gpplus GaussianKernel/PowerExponentialKernel

import torch
from gpplus.kernels.unconstrained_kernel import UnconstrainedKernel


class MaternHalfKernel(UnconstrainedKernel):
    has_lengthscale = True
    is_stationary = True

    def forward(self, x1, x2, diag=False, **params):
        scaling_factors = torch.pow(10, self.lengthscale / 2.0)
        x1_ = x1.mul(scaling_factors)
        x2_ = x2.mul(scaling_factors)
        # covar_dist(ord=2) returns squared distances (off-diagonal entries are
        # clamped away from 0, so the square root has a finite gradient)
        sq = self.covar_dist(x1_, x2_, ord=2.0, diag=diag, **params)
        return torch.exp(-sq.clamp_min(1e-30).sqrt())
