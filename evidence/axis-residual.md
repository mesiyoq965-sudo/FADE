# Exploratory residual study, paired seeds 0/1/2

AP and balanced direction accuracy in percent. No movement counts as a direction miss.

| Arm | Original mAP | Stable mAP | Fracture | Text | Tail | Periosteal | Fracture LR | Fracture TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 40.224644 | 40.221491 | 56.374777 | 74.593813 | 31.438244 | 33.637341 | 0.000000 | 0.000000 |
| contrast | 40.230792 | 40.227775 | 56.397623 | 74.620151 | 31.438244 | 33.637341 | 51.096894 | 50.381697 |
| joint | 40.225257 | 40.222311 | 56.385893 | 74.587598 | 31.438244 | 33.637341 | 51.687754 | 50.402984 |
| neutral | 40.224022 | 40.220969 | 56.377019 | 74.586591 | 31.438244 | 33.637341 | 51.600317 | 50.403071 |
| separate | 40.226296 | 40.223426 | 56.377575 | 74.604235 | 31.438244 | 33.637341 | 51.898279 | 50.408335 |
| difference | 40.225781 | 40.222626 | 56.386815 | 74.590867 | 31.438244 | 33.637341 | 51.773201 | 50.392505 |
| bound | 40.227581 | 40.224479 | 56.400977 | 74.591111 | 31.438244 | 33.637341 | 51.827274 | 50.602501 |
| signed | 40.224873 | 40.221916 | 56.382827 | 74.587598 | 31.438244 | 33.637341 | 51.720280 | 50.534801 |
| routed | 40.238744 | 40.235784 | 56.385893 | 74.695499 | 31.438244 | 33.637341 | 51.687754 | 50.402984 |
| routed_image | 40.237273 | 40.234338 | 56.397623 | 74.671996 | 31.438244 | 33.637341 | 51.096894 | 50.381697 |
| routed_separate | 40.236314 | 40.233379 | 56.377575 | 74.684375 | 31.438244 | 33.637341 | 51.898279 | 50.408335 |
| routed_neutral | 40.237000 | 40.234051 | 56.377019 | 74.690419 | 31.438244 | 33.637341 | 51.600317 | 50.403071 |

| Pair | Order | Mean pp | SD pp | Wins | 0 | 1 | 2 |
|---|---|---:|---:|---:|---:|---:|---:|
| contrast_minus_single | original | +0.006148 | 0.002752 | 3 | +0.009190 | +0.003834 | +0.005420 |
| contrast_minus_single | stable | +0.006284 | 0.002691 | 3 | +0.009232 | +0.003960 | +0.005661 |
| joint_minus_single | original | +0.000613 | 0.001627 | 2 | +0.001335 | -0.001250 | +0.001753 |
| joint_minus_single | stable | +0.000820 | 0.001599 | 2 | +0.001548 | -0.001014 | +0.001925 |
| joint_minus_contrast | original | -0.005536 | 0.002131 | 0 | -0.007856 | -0.005084 | -0.003667 |
| joint_minus_contrast | stable | -0.005464 | 0.002019 | 0 | -0.007684 | -0.004973 | -0.003735 |
| neutral_minus_single | original | -0.000622 | 0.003902 | 2 | +0.002404 | -0.005026 | +0.000755 |
| neutral_minus_single | stable | -0.000522 | 0.003791 | 2 | +0.002423 | -0.004799 | +0.000810 |
| neutral_minus_contrast | original | -0.006771 | 0.002098 | 0 | -0.006787 | -0.008860 | -0.004665 |
| neutral_minus_contrast | stable | -0.006806 | 0.001954 | 0 | -0.006809 | -0.008759 | -0.004850 |
| separate_minus_single | original | +0.001652 | 0.001791 | 3 | +0.001178 | +0.000147 | +0.003633 |
| separate_minus_single | stable | +0.001935 | 0.001647 | 3 | +0.001310 | +0.000691 | +0.003803 |
| separate_minus_contrast | original | -0.004496 | 0.003191 | 0 | -0.008013 | -0.003687 | -0.001787 |
| separate_minus_contrast | stable | -0.004349 | 0.003173 | 0 | -0.007922 | -0.003269 | -0.001858 |
| difference_minus_single | original | +0.001137 | 0.001641 | 2 | +0.000452 | -0.000052 | +0.003009 |
| difference_minus_single | stable | +0.001135 | 0.001585 | 2 | +0.000468 | -0.000008 | +0.002945 |
| difference_minus_contrast | original | -0.005012 | 0.003310 | 0 | -0.008738 | -0.003886 | -0.002411 |
| difference_minus_contrast | stable | -0.005149 | 0.003193 | 0 | -0.008764 | -0.003968 | -0.002715 |
| bound_minus_single | original | +0.002937 | 0.003648 | 2 | +0.006929 | +0.002107 | -0.000223 |
| bound_minus_single | stable | +0.002988 | 0.003571 | 2 | +0.006895 | +0.002176 | -0.000108 |
| bound_minus_contrast | original | -0.003211 | 0.002123 | 0 | -0.002262 | -0.001727 | -0.005643 |
| bound_minus_contrast | stable | -0.003296 | 0.002158 | 0 | -0.002337 | -0.001784 | -0.005768 |
| signed_minus_single | original | +0.000229 | 0.002786 | 2 | +0.000920 | -0.002837 | +0.002605 |
| signed_minus_single | stable | +0.000426 | 0.002634 | 2 | +0.001086 | -0.002475 | +0.002667 |
| signed_minus_contrast | original | -0.005919 | 0.002804 | 0 | -0.008270 | -0.006671 | -0.002815 |
| signed_minus_contrast | stable | -0.005859 | 0.002624 | 0 | -0.008147 | -0.006435 | -0.002994 |
| routed_minus_single | original | +0.014100 | 0.010398 | 3 | +0.020684 | +0.019504 | +0.002113 |
| routed_minus_single | stable | +0.014294 | 0.010480 | 3 | +0.020898 | +0.019773 | +0.002210 |
| routed_minus_contrast | original | +0.007952 | 0.009972 | 2 | +0.011493 | +0.015670 | -0.003307 |
| routed_minus_contrast | stable | +0.008009 | 0.010139 | 2 | +0.011666 | +0.015813 | -0.003451 |
| routed_image_minus_single | original | +0.012629 | 0.005655 | 3 | +0.016657 | +0.015065 | +0.006164 |
| routed_image_minus_single | stable | +0.012847 | 0.005630 | 3 | +0.016893 | +0.015232 | +0.006417 |
| routed_image_minus_contrast | original | +0.006481 | 0.005313 | 3 | +0.007467 | +0.011231 | +0.000744 |
| routed_image_minus_contrast | stable | +0.006563 | 0.005343 | 3 | +0.007660 | +0.011272 | +0.000756 |
| routed_separate_minus_single | original | +0.011670 | 0.008488 | 3 | +0.019714 | +0.012497 | +0.002799 |
| routed_separate_minus_single | stable | +0.011888 | 0.008603 | 3 | +0.019784 | +0.013160 | +0.002720 |
| routed_separate_minus_contrast | original | +0.005522 | 0.007113 | 2 | +0.010523 | +0.008663 | -0.002621 |
| routed_separate_minus_contrast | stable | +0.005604 | 0.007431 | 2 | +0.010552 | +0.009200 | -0.002941 |
| routed_neutral_minus_single | original | +0.012356 | 0.009354 | 3 | +0.020045 | +0.015080 | +0.001943 |
| routed_neutral_minus_single | stable | +0.012560 | 0.009494 | 3 | +0.020303 | +0.015409 | +0.001967 |
| routed_neutral_minus_contrast | original | +0.006208 | 0.008390 | 2 | +0.010855 | +0.011246 | -0.003477 |
| routed_neutral_minus_contrast | stable | +0.006276 | 0.008635 | 2 | +0.011071 | +0.011449 | -0.003693 |
| joint_minus_neutral | original | +0.001235 | 0.002431 | 2 | -0.001069 | +0.003776 | +0.000998 |
| joint_minus_neutral | stable | +0.001342 | 0.002338 | 2 | -0.000875 | +0.003786 | +0.001115 |
| joint_minus_separate | original | -0.001040 | 0.001064 | 1 | +0.000157 | -0.001397 | -0.001880 |
| joint_minus_separate | stable | -0.001115 | 0.001175 | 1 | +0.000238 | -0.001705 | -0.001878 |
| joint_minus_difference | original | -0.000524 | 0.001218 | 1 | +0.000882 | -0.001198 | -0.001256 |
| joint_minus_difference | stable | -0.000315 | 0.001209 | 1 | +0.001080 | -0.001006 | -0.001020 |
| routed_minus_routed_separate | original | +0.002430 | 0.004049 | 2 | +0.000970 | +0.007007 | -0.000686 |
| routed_minus_routed_separate | stable | +0.002406 | 0.003733 | 2 | +0.001114 | +0.006613 | -0.000510 |
| routed_minus_routed_neutral | original | +0.001744 | 0.002333 | 3 | +0.000639 | +0.004424 | +0.000170 |
| routed_minus_routed_neutral | stable | +0.001734 | 0.002285 | 3 | +0.000595 | +0.004364 | +0.000243 |
| routed_minus_routed_image | original | +0.001472 | 0.004787 | 2 | +0.004027 | +0.004439 | -0.004051 |
| routed_minus_routed_image | stable | +0.001447 | 0.004903 | 2 | +0.004005 | +0.004541 | -0.004207 |
