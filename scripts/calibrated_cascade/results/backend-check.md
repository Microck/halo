| group | n | arm | ECE | Brier | AUROC | accuracy |
|---|---|---|---|---|---|---|
| control/dates | 60 | vllm |  |  |  | 0.550 ± 0.083 |
| control/dates | 60 | transformers |  |  |  | 0.528 ± 0.034 |
| control/instructions | 120 | vllm |  |  |  | 0.703 ± 0.008 |
| control/instructions | 120 | transformers |  |  |  | 0.711 ± 0.010 |
| control/plain_qa | 120 | vllm |  |  |  | 0.458 ± 0.027 |
| control/plain_qa | 120 | transformers |  |  |  | 0.464 ± 0.016 |
| qa/test | 500 | vllm | 0.076 ± 0.007 | 0.226 ± 0.002 | 0.659 ± 0.006 | 0.462 ± 0.007 |
| qa/test | 500 | transformers | 0.069 ± 0.007 | 0.225 ± 0.004 | 0.673 ± 0.013 | 0.451 ± 0.005 |
| qa/test/en | 250 | vllm | 0.074 ± 0.006 | 0.229 ± 0.007 | 0.640 ± 0.019 | 0.473 ± 0.020 |
| qa/test/en | 250 | transformers | 0.060 ± 0.017 | 0.225 ± 0.006 | 0.666 ± 0.027 | 0.463 ± 0.004 |
| qa/test/fr | 250 | vllm | 0.086 ± 0.019 | 0.223 ± 0.004 | 0.676 ± 0.014 | 0.451 ± 0.008 |
| qa/test/fr | 250 | transformers | 0.082 ± 0.029 | 0.226 ± 0.009 | 0.678 ± 0.022 | 0.439 ± 0.013 |
| task | 900 | vllm | 0.168 ± 0.005 | 0.252 ± 0.001 | 0.592 ± 0.003 | 0.356 ± 0.003 |
| task | 900 | transformers | 0.177 ± 0.008 | 0.253 ± 0.002 | 0.604 ± 0.006 | 0.355 ± 0.008 |
| workorder/fresh | 200 | vllm | 0.386 ± 0.011 | 0.294 ± 0.005 | 0.716 ± 0.027 | 0.213 ± 0.010 |
| workorder/fresh | 200 | transformers | 0.372 ± 0.008 | 0.290 ± 0.002 | 0.706 ± 0.011 | 0.225 ± 0.015 |
| workorder/fresh/en | 100 | vllm | 0.366 ± 0.021 | 0.282 ± 0.007 | 0.752 ± 0.050 | 0.247 ± 0.025 |
| workorder/fresh/en | 100 | transformers | 0.353 ± 0.019 | 0.284 ± 0.001 | 0.730 ± 0.043 | 0.257 ± 0.019 |
| workorder/fresh/fr | 100 | vllm | 0.414 ± 0.021 | 0.305 ± 0.004 | 0.666 ± 0.026 | 0.180 ± 0.024 |
| workorder/fresh/fr | 100 | transformers | 0.393 ± 0.015 | 0.295 ± 0.003 | 0.676 ± 0.038 | 0.193 ± 0.012 |
| workorder/test | 200 | vllm | 0.350 ± 0.016 | 0.277 ± 0.008 | 0.730 ± 0.026 | 0.235 ± 0.011 |
| workorder/test | 200 | transformers | 0.345 ± 0.024 | 0.286 ± 0.005 | 0.672 ± 0.038 | 0.247 ± 0.022 |
| workorder/test/en | 100 | vllm | 0.310 ± 0.011 | 0.278 ± 0.010 | 0.683 ± 0.035 | 0.287 ± 0.012 |
| workorder/test/en | 100 | transformers | 0.308 ± 0.024 | 0.279 ± 0.010 | 0.686 ± 0.059 | 0.293 ± 0.024 |
| workorder/test/fr | 100 | vllm | 0.397 ± 0.027 | 0.276 ± 0.008 | 0.789 ± 0.078 | 0.183 ± 0.009 |
| workorder/test/fr | 100 | transformers | 0.385 ± 0.028 | 0.294 ± 0.009 | 0.650 ± 0.053 | 0.200 ± 0.022 |

| vs baseline | group | ECE delta [95% CI] | Brier delta [95% CI] | accuracy delta [95% CI] |
|---|---|---|---|---|
| transformers | task | +0.011 [-0.003, +0.026] | +0.001 [-0.006, +0.009] | -0.001 [-0.013, +0.011] |
| transformers | workorder/test | -0.004 [-0.034, +0.022] | +0.009 [-0.004, +0.024] | +0.012 [-0.012, +0.035] |
| transformers | workorder/fresh | -0.013 [-0.034, +0.008] | -0.004 [-0.018, +0.011] | +0.012 [-0.003, +0.030] |
| transformers | qa/test | -0.019 [-0.042, +0.014] | -0.001 [-0.011, +0.011] | -0.011 [-0.031, +0.008] |

| hosted model | group | arm | target | escalated | accuracy | hosted-only accuracy | cost/1k | hosted-only cost/1k | saving |
|---|---|---|---|---|---|---|---|---|---|
