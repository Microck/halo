| group | n | arm | ECE | Brier | AUROC | accuracy |
|---|---|---|---|---|---|---|
| control/dates | 60 | base |  |  |  | 0.722 ± 0.016 |
| control/dates | 60 | stage1 |  |  |  | 0.706 ± 0.016 |
| control/dates | 60 | sft_only |  |  |  | 0.656 ± 0.016 |
| control/dates | 60 | final |  |  |  | 0.550 ± 0.083 |
| control/dates | 60 | conf |  |  |  | 0.561 ± 0.068 |
| control/instructions | 120 | base |  |  |  | 0.661 ± 0.016 |
| control/instructions | 120 | stage1 |  |  |  | 0.692 ± 0.018 |
| control/instructions | 120 | sft_only |  |  |  | 0.703 ± 0.004 |
| control/instructions | 120 | final |  |  |  | 0.703 ± 0.008 |
| control/instructions | 120 | conf |  |  |  | 0.717 ± 0.007 |
| control/plain_qa | 120 | base |  |  |  | 0.436 ± 0.014 |
| control/plain_qa | 120 | stage1 |  |  |  | 0.386 ± 0.010 |
| control/plain_qa | 120 | sft_only |  |  |  | 0.422 ± 0.004 |
| control/plain_qa | 120 | final |  |  |  | 0.458 ± 0.027 |
| control/plain_qa | 120 | conf |  |  |  | 0.408 ± 0.014 |
| qa/test | 500 | base | 0.537 ± 0.007 | 0.533 ± 0.006 | 0.584 ± 0.010 | 0.442 ± 0.010 |
| qa/test | 500 | stage1 | 0.266 ± 0.013 | 0.337 ± 0.004 | 0.498 ± 0.009 | 0.450 ± 0.003 |
| qa/test | 500 | sft_only | 0.421 ± 0.009 | 0.426 ± 0.008 | 0.525 ± 0.007 | 0.449 ± 0.002 |
| qa/test | 500 | final | 0.076 ± 0.007 | 0.226 ± 0.002 | 0.659 ± 0.006 | 0.462 ± 0.007 |
| qa/test | 500 | conf | 0.138 ± 0.003 | 0.267 ± 0.005 | 0.507 ± 0.022 | 0.399 ± 0.005 |
| qa/test/en | 250 | base | 0.496 ± 0.004 | 0.491 ± 0.006 | 0.613 ± 0.024 | 0.481 ± 0.002 |
| qa/test/en | 250 | stage1 | 0.288 ± 0.014 | 0.349 ± 0.007 | 0.472 ± 0.006 | 0.484 ± 0.000 |
| qa/test/en | 250 | sft_only | 0.409 ± 0.025 | 0.415 ± 0.022 | 0.540 ± 0.024 | 0.479 ± 0.004 |
| qa/test/en | 250 | final | 0.074 ± 0.006 | 0.229 ± 0.007 | 0.640 ± 0.019 | 0.473 ± 0.020 |
| qa/test/en | 250 | conf | 0.110 ± 0.009 | 0.262 ± 0.006 | 0.522 ± 0.037 | 0.440 ± 0.018 |
| qa/test/fr | 250 | base | 0.579 ± 0.017 | 0.574 ± 0.017 | 0.553 ± 0.008 | 0.403 ± 0.018 |
| qa/test/fr | 250 | stage1 | 0.259 ± 0.012 | 0.324 ± 0.012 | 0.525 ± 0.019 | 0.416 ± 0.006 |
| qa/test/fr | 250 | sft_only | 0.433 ± 0.022 | 0.437 ± 0.020 | 0.509 ± 0.025 | 0.419 ± 0.008 |
| qa/test/fr | 250 | final | 0.086 ± 0.019 | 0.223 ± 0.004 | 0.676 ± 0.014 | 0.451 ± 0.008 |
| qa/test/fr | 250 | conf | 0.181 ± 0.016 | 0.273 ± 0.004 | 0.496 ± 0.004 | 0.357 ± 0.008 |
| task | 900 | base | 0.704 ± 0.004 | 0.701 ± 0.004 | 0.474 ± 0.003 | 0.283 ± 0.001 |
| task | 900 | stage1 | 0.278 ± 0.010 | 0.336 ± 0.006 | 0.499 ± 0.008 | 0.381 ± 0.003 |
| task | 900 | sft_only | 0.463 ± 0.010 | 0.464 ± 0.009 | 0.507 ± 0.007 | 0.377 ± 0.003 |
| task | 900 | final | 0.168 ± 0.005 | 0.252 ± 0.001 | 0.592 ± 0.003 | 0.356 ± 0.003 |
| task | 900 | conf | 0.237 ± 0.004 | 0.278 ± 0.006 | 0.502 ± 0.022 | 0.306 ± 0.005 |
| workorder/fresh | 200 | base | 0.942 ± 0.005 | 0.942 ± 0.005 | 0.144 ± 0.024 | 0.083 ± 0.016 |
| workorder/fresh | 200 | stage1 | 0.338 ± 0.010 | 0.341 ± 0.008 | 0.472 ± 0.021 | 0.223 ± 0.002 |
| workorder/fresh | 200 | sft_only | 0.560 ± 0.027 | 0.552 ± 0.024 | 0.525 ± 0.018 | 0.233 ± 0.006 |
| workorder/fresh | 200 | final | 0.386 ± 0.011 | 0.294 ± 0.005 | 0.716 ± 0.027 | 0.213 ± 0.010 |
| workorder/fresh | 200 | conf | 0.361 ± 0.010 | 0.291 ± 0.008 | 0.543 ± 0.032 | 0.193 ± 0.002 |
| workorder/fresh/en | 100 | base | 0.937 ± 0.017 | 0.937 ± 0.017 | 0.153 ± 0.062 | 0.063 ± 0.009 |
| workorder/fresh/en | 100 | stage1 | 0.331 ± 0.012 | 0.344 ± 0.011 | 0.478 ± 0.029 | 0.280 ± 0.008 |
| workorder/fresh/en | 100 | sft_only | 0.523 ± 0.021 | 0.519 ± 0.018 | 0.546 ± 0.030 | 0.290 ± 0.008 |
| workorder/fresh/en | 100 | final | 0.366 ± 0.021 | 0.282 ± 0.007 | 0.752 ± 0.050 | 0.247 ± 0.025 |
| workorder/fresh/en | 100 | conf | 0.343 ± 0.022 | 0.291 ± 0.010 | 0.541 ± 0.027 | 0.227 ± 0.009 |
| workorder/fresh/fr | 100 | base | 0.947 ± 0.012 | 0.947 ± 0.012 | 0.136 ± 0.037 | 0.103 ± 0.024 |
| workorder/fresh/fr | 100 | stage1 | 0.367 ± 0.021 | 0.337 ± 0.020 | 0.454 ± 0.039 | 0.167 ± 0.005 |
| workorder/fresh/fr | 100 | sft_only | 0.597 ± 0.047 | 0.585 ± 0.042 | 0.488 ± 0.037 | 0.177 ± 0.005 |
| workorder/fresh/fr | 100 | final | 0.414 ± 0.021 | 0.305 ± 0.004 | 0.666 ± 0.026 | 0.180 ± 0.024 |
| workorder/fresh/fr | 100 | conf | 0.386 ± 0.012 | 0.290 ± 0.006 | 0.542 ± 0.057 | 0.160 ± 0.008 |
| workorder/test | 200 | base | 0.883 ± 0.005 | 0.883 ± 0.004 | 0.239 ± 0.018 | 0.087 ± 0.005 |
| workorder/test | 200 | stage1 | 0.287 ± 0.036 | 0.329 ± 0.029 | 0.516 ± 0.043 | 0.365 ± 0.004 |
| workorder/test | 200 | sft_only | 0.470 ± 0.029 | 0.471 ± 0.026 | 0.554 ± 0.018 | 0.343 ± 0.002 |
| workorder/test | 200 | final | 0.350 ± 0.016 | 0.277 ± 0.008 | 0.730 ± 0.026 | 0.235 ± 0.011 |
| workorder/test | 200 | conf | 0.364 ± 0.004 | 0.293 ± 0.007 | 0.508 ± 0.028 | 0.185 ± 0.007 |
| workorder/test/en | 100 | base | 0.910 ± 0.016 | 0.910 ± 0.016 | 0.197 ± 0.007 | 0.110 ± 0.014 |
| workorder/test/en | 100 | stage1 | 0.276 ± 0.033 | 0.322 ± 0.029 | 0.530 ± 0.052 | 0.400 ± 0.000 |
| workorder/test/en | 100 | sft_only | 0.397 ± 0.062 | 0.405 ± 0.056 | 0.602 ± 0.045 | 0.397 ± 0.009 |
| workorder/test/en | 100 | final | 0.310 ± 0.011 | 0.278 ± 0.010 | 0.683 ± 0.035 | 0.287 ± 0.012 |
| workorder/test/en | 100 | conf | 0.345 ± 0.017 | 0.290 ± 0.004 | 0.530 ± 0.015 | 0.217 ± 0.005 |
| workorder/test/fr | 100 | base | 0.857 ± 0.009 | 0.857 ± 0.009 | 0.295 ± 0.051 | 0.063 ± 0.005 |
| workorder/test/fr | 100 | stage1 | 0.320 ± 0.047 | 0.336 ± 0.029 | 0.505 ± 0.028 | 0.330 ± 0.008 |
| workorder/test/fr | 100 | sft_only | 0.543 ± 0.024 | 0.537 ± 0.021 | 0.503 ± 0.028 | 0.290 ± 0.008 |
| workorder/test/fr | 100 | final | 0.397 ± 0.027 | 0.276 ± 0.008 | 0.789 ± 0.078 | 0.183 ± 0.009 |
| workorder/test/fr | 100 | conf | 0.394 ± 0.011 | 0.297 ± 0.011 | 0.470 ± 0.048 | 0.153 ± 0.017 |

| vs baseline | group | ECE delta [95% CI] | Brier delta [95% CI] | accuracy delta [95% CI] |
|---|---|---|---|---|
| stage1 | task | -0.425 [-0.456, -0.394] | -0.366 [-0.395, -0.335] | +0.097 [+0.074, +0.120] |
| stage1 | workorder/test | -0.596 [-0.648, -0.540] | -0.554 [-0.595, -0.511] | +0.278 [+0.215, +0.338] |
| stage1 | workorder/fresh | -0.606 [-0.651, -0.557] | -0.601 [-0.636, -0.566] | +0.140 [+0.095, +0.188] |
| stage1 | qa/test | -0.277 [-0.317, -0.227] | -0.196 [-0.240, -0.152] | +0.008 [-0.017, +0.031] |
| sft_only | task | -0.241 [-0.279, -0.206] | -0.238 [-0.273, -0.203] | +0.094 [+0.071, +0.117] |
| sft_only | workorder/test | -0.413 [-0.472, -0.357] | -0.413 [-0.467, -0.360] | +0.257 [+0.195, +0.313] |
| sft_only | workorder/fresh | -0.382 [-0.428, -0.335] | -0.390 [-0.434, -0.347] | +0.150 [+0.103, +0.202] |
| sft_only | qa/test | -0.116 [-0.169, -0.065] | -0.107 [-0.157, -0.057] | +0.007 [-0.019, +0.031] |
| final | task | -0.538 [-0.563, -0.514] | -0.449 [-0.477, -0.420] | +0.073 [+0.053, +0.094] |
| final | workorder/test | -0.535 [-0.590, -0.480] | -0.606 [-0.644, -0.569] | +0.148 [+0.108, +0.192] |
| final | workorder/fresh | -0.559 [-0.610, -0.506] | -0.648 [-0.678, -0.614] | +0.130 [+0.090, +0.172] |
| final | qa/test | -0.467 [-0.512, -0.408] | -0.307 [-0.349, -0.262] | +0.020 [-0.008, +0.048] |
| conf | task | -0.469 [-0.493, -0.443] | -0.423 [-0.450, -0.395] | +0.022 [+0.001, +0.043] |
| conf | workorder/test | -0.519 [-0.573, -0.464] | -0.590 [-0.625, -0.554] | +0.098 [+0.062, +0.138] |
| conf | workorder/fresh | -0.582 [-0.640, -0.527] | -0.651 [-0.678, -0.622] | +0.110 [+0.072, +0.150] |
| conf | qa/test | -0.401 [-0.430, -0.367] | -0.265 [-0.302, -0.226] | -0.043 [-0.075, -0.013] |

| hosted model | group | arm | target | escalated | accuracy | hosted-only accuracy | cost/1k | hosted-only cost/1k | saving |
|---|---|---|---|---|---|---|---|---|---|
| nebius | task | base | matched | 1.000 | 0.844 | 0.844 | 7.71 | 7.71 | 0.0% |
| nebius | task | base | within_2pt | 1.000 | 0.844 | 0.844 | 7.71 | 7.71 | 0.0% |
| nebius | task | stage1 | matched | 1.000 | 0.844 | 0.844 | 7.71 | 7.71 | 0.0% |
| nebius | task | stage1 | within_2pt | 1.000 | 0.844 | 0.844 | 7.71 | 7.71 | 0.0% |
| nebius | task | sft_only | matched | 1.000 | 0.844 | 0.844 | 7.71 | 7.71 | 0.0% |
| nebius | task | sft_only | within_2pt | 1.000 | 0.844 | 0.844 | 7.71 | 7.71 | 0.0% |
| nebius | task | final | matched | 0.991 | 0.843 | 0.844 | 7.67 | 7.71 | 0.6% |
| nebius | task | final | within_2pt | 0.973 | 0.839 | 0.844 | 7.55 | 7.71 | 2.1% |
| nebius | task | conf | matched | 0.997 | 0.842 | 0.844 | 7.68 | 7.71 | 0.4% |
| nebius | task | conf | within_2pt | 0.996 | 0.842 | 0.844 | 7.67 | 7.71 | 0.5% |
| nebius | workorder/test | base | matched | 1.000 | 0.949 | 0.949 | 13.79 | 13.83 | 0.0% |
| nebius | workorder/test | base | within_2pt | 1.000 | 0.949 | 0.949 | 13.79 | 13.83 | 0.0% |
| nebius | workorder/test | stage1 | matched | 1.000 | 0.949 | 0.949 | 13.79 | 13.83 | 0.0% |
| nebius | workorder/test | stage1 | within_2pt | 0.979 | 0.939 | 0.949 | 13.53 | 13.83 | 2.0% |
| nebius | workorder/test | sft_only | matched | 1.000 | 0.949 | 0.949 | 13.79 | 13.83 | 0.0% |
| nebius | workorder/test | sft_only | within_2pt | 1.000 | 0.949 | 0.949 | 13.79 | 13.83 | 0.0% |
| nebius | workorder/test | final | matched | 0.974 | 0.944 | 0.949 | 13.59 | 13.83 | 1.5% |
| nebius | workorder/test | final | within_2pt | 0.960 | 0.943 | 0.949 | 13.50 | 13.83 | 2.1% |
| nebius | workorder/test | conf | matched | 0.993 | 0.945 | 0.949 | 13.67 | 13.83 | 0.8% |
| nebius | workorder/test | conf | within_2pt | 0.993 | 0.945 | 0.949 | 13.67 | 13.83 | 0.8% |
| nebius | workorder/fresh | base | matched | 1.000 | 0.966 | 0.966 | 14.60 | 14.58 | 0.0% |
| nebius | workorder/fresh | base | within_2pt | 1.000 | 0.966 | 0.966 | 14.60 | 14.58 | 0.0% |
| nebius | workorder/fresh | stage1 | matched | 1.000 | 0.966 | 0.966 | 14.60 | 14.58 | 0.0% |
| nebius | workorder/fresh | stage1 | within_2pt | 1.000 | 0.966 | 0.966 | 14.60 | 14.58 | 0.0% |
| nebius | workorder/fresh | sft_only | matched | 1.000 | 0.966 | 0.966 | 14.60 | 14.58 | 0.0% |
| nebius | workorder/fresh | sft_only | within_2pt | 1.000 | 0.966 | 0.966 | 14.60 | 14.58 | 0.0% |
| nebius | workorder/fresh | final | matched | 0.977 | 0.966 | 0.966 | 14.50 | 14.58 | 0.7% |
| nebius | workorder/fresh | final | within_2pt | 0.947 | 0.956 | 0.966 | 14.27 | 14.58 | 2.3% |
| nebius | workorder/fresh | conf | matched | 0.997 | 0.964 | 0.966 | 14.57 | 14.58 | 0.2% |
| nebius | workorder/fresh | conf | within_2pt | 0.995 | 0.962 | 0.966 | 14.55 | 14.58 | 0.3% |
| nebius | qa/test | base | matched | 1.000 | 0.754 | 0.754 | 2.52 | 2.52 | 0.0% |
| nebius | qa/test | base | within_2pt | 1.000 | 0.754 | 0.754 | 2.52 | 2.52 | 0.0% |
| nebius | qa/test | stage1 | matched | 1.000 | 0.754 | 0.754 | 2.52 | 2.52 | 0.0% |
| nebius | qa/test | stage1 | within_2pt | 1.000 | 0.754 | 0.754 | 2.52 | 2.52 | 0.0% |
| nebius | qa/test | sft_only | matched | 1.000 | 0.754 | 0.754 | 2.52 | 2.52 | 0.0% |
| nebius | qa/test | sft_only | within_2pt | 1.000 | 0.754 | 0.754 | 2.52 | 2.52 | 0.0% |
| nebius | qa/test | final | matched | 0.995 | 0.752 | 0.754 | 2.51 | 2.52 | 0.3% |
| nebius | qa/test | final | within_2pt | 0.992 | 0.750 | 0.754 | 2.50 | 2.52 | 0.6% |
| nebius | qa/test | conf | matched | 0.997 | 0.752 | 0.754 | 2.51 | 2.52 | 0.3% |
| nebius | qa/test | conf | within_2pt | 0.997 | 0.752 | 0.754 | 2.51 | 2.52 | 0.3% |
| mistral | task | base | matched | 1.000 | 0.848 | 0.848 | 6.77 | 6.75 | 0.0% |
| mistral | task | base | within_2pt | 1.000 | 0.848 | 0.848 | 6.77 | 6.75 | 0.0% |
| mistral | task | stage1 | matched | 1.000 | 0.848 | 0.848 | 6.77 | 6.75 | 0.0% |
| mistral | task | stage1 | within_2pt | 1.000 | 0.848 | 0.848 | 6.77 | 6.75 | 0.0% |
| mistral | task | sft_only | matched | 1.000 | 0.848 | 0.848 | 6.77 | 6.75 | 0.0% |
| mistral | task | sft_only | within_2pt | 1.000 | 0.848 | 0.848 | 6.77 | 6.75 | 0.0% |
| mistral | task | final | matched | 0.990 | 0.846 | 0.848 | 6.70 | 6.75 | 1.1% |
| mistral | task | final | within_2pt | 0.973 | 0.845 | 0.848 | 6.54 | 6.75 | 3.4% |
| mistral | task | conf | matched | 0.997 | 0.846 | 0.848 | 6.75 | 6.75 | 0.3% |
| mistral | task | conf | within_2pt | 0.996 | 0.845 | 0.848 | 6.74 | 6.75 | 0.5% |
| mistral | workorder/test | base | matched | 1.000 | 0.965 | 0.965 | 12.29 | 12.28 | 0.0% |
| mistral | workorder/test | base | within_2pt | 1.000 | 0.965 | 0.965 | 12.29 | 12.28 | 0.0% |
| mistral | workorder/test | stage1 | matched | 1.000 | 0.965 | 0.965 | 12.29 | 12.28 | 0.0% |
| mistral | workorder/test | stage1 | within_2pt | 0.979 | 0.954 | 0.965 | 12.05 | 12.28 | 1.9% |
| mistral | workorder/test | sft_only | matched | 1.000 | 0.965 | 0.965 | 12.29 | 12.28 | 0.0% |
| mistral | workorder/test | sft_only | within_2pt | 1.000 | 0.965 | 0.965 | 12.29 | 12.28 | 0.0% |
| mistral | workorder/test | final | matched | 0.970 | 0.958 | 0.965 | 12.02 | 12.28 | 2.2% |
| mistral | workorder/test | final | within_2pt | 0.960 | 0.962 | 0.965 | 11.93 | 12.28 | 2.9% |
| mistral | workorder/test | conf | matched | 0.993 | 0.958 | 0.965 | 12.22 | 12.28 | 0.6% |
| mistral | workorder/test | conf | within_2pt | 0.993 | 0.958 | 0.965 | 12.22 | 12.28 | 0.6% |
| mistral | workorder/fresh | base | matched | 1.000 | 0.950 | 0.950 | 11.50 | 11.48 | 0.0% |
| mistral | workorder/fresh | base | within_2pt | 1.000 | 0.950 | 0.950 | 11.50 | 11.48 | 0.0% |
| mistral | workorder/fresh | stage1 | matched | 1.000 | 0.950 | 0.950 | 11.50 | 11.48 | 0.0% |
| mistral | workorder/fresh | stage1 | within_2pt | 1.000 | 0.950 | 0.950 | 11.50 | 11.48 | 0.0% |
| mistral | workorder/fresh | sft_only | matched | 1.000 | 0.950 | 0.950 | 11.50 | 11.48 | 0.0% |
| mistral | workorder/fresh | sft_only | within_2pt | 1.000 | 0.950 | 0.950 | 11.50 | 11.48 | 0.0% |
| mistral | workorder/fresh | final | matched | 0.956 | 0.948 | 0.950 | 11.10 | 11.48 | 3.6% |
| mistral | workorder/fresh | final | within_2pt | 0.946 | 0.947 | 0.950 | 10.93 | 11.48 | 5.0% |
| mistral | workorder/fresh | conf | matched | 0.997 | 0.948 | 0.950 | 11.48 | 11.48 | 0.2% |
| mistral | workorder/fresh | conf | within_2pt | 0.995 | 0.947 | 0.950 | 11.45 | 11.48 | 0.4% |
| mistral | qa/test | base | matched | 1.000 | 0.760 | 0.760 | 2.66 | 2.66 | 0.0% |
| mistral | qa/test | base | within_2pt | 1.000 | 0.760 | 0.760 | 2.66 | 2.66 | 0.0% |
| mistral | qa/test | stage1 | matched | 1.000 | 0.760 | 0.760 | 2.66 | 2.66 | 0.0% |
| mistral | qa/test | stage1 | within_2pt | 1.000 | 0.760 | 0.760 | 2.66 | 2.66 | 0.0% |
| mistral | qa/test | sft_only | matched | 1.000 | 0.760 | 0.760 | 2.66 | 2.66 | 0.0% |
| mistral | qa/test | sft_only | within_2pt | 1.000 | 0.760 | 0.760 | 2.66 | 2.66 | 0.0% |
| mistral | qa/test | final | matched | 0.995 | 0.759 | 0.760 | 2.65 | 2.66 | 0.3% |
| mistral | qa/test | final | within_2pt | 0.965 | 0.753 | 0.760 | 2.58 | 2.66 | 2.7% |
| mistral | qa/test | conf | matched | 0.997 | 0.759 | 0.760 | 2.65 | 2.66 | 0.2% |
| mistral | qa/test | conf | within_2pt | 0.997 | 0.759 | 0.760 | 2.65 | 2.66 | 0.2% |
