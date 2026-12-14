"""within's fixest_dgp(dgp_type="difficult") worker and firm columns, as u32 (worker, firm) pairs."""

import sys
import numpy as np

n_obs = int(sys.argv[1])
out = sys.argv[2]
n_years, n_indiv_per_firm = 10, 23
n_indiv = max(1, round(n_obs / n_years))
n_firm = max(1, round(n_indiv / n_indiv_per_firm))
indiv = np.repeat(np.arange(n_indiv, dtype=np.uint32), n_years)[:n_obs]
firm = np.tile(np.arange(n_firm, dtype=np.uint32), n_obs // n_firm + 1)[:n_obs]
np.stack([indiv, firm], axis=1).astype("<u4").tofile(out)
print(out, n_obs, n_indiv, n_firm)
