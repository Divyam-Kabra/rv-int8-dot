| Variant | Instr / inference | vs best scalar | Est. energy / inference (nJ, low-mid-high overhead) | Energy ratio (mid) | Bit-exact vs reference | Accuracy |
|---|---:|---:|---|---:|:---:|---:|
| scalar_O2 | 348,460 | 0.78x | 1677 / 2722 / 4116 | 0.83x | yes | 96/100 |
| scalar_O3U | 348,274 | 0.78x | 1675 / 2720 / 4113 | 0.83x | yes | 96/100 |
| scalar_U4 | 272,556 | 1.00x | 1442 / 2259 / 3349 | 1.00x | yes | 96/100 |
| custom_O2 | 106,824 | 2.55x | 502 / 822 / 1250 | 2.75x | yes | 96/100 |
| custom_O3U | 73,801 | 3.69x | 398 / 620 / 915 | 3.65x | yes | 96/100 |
| custom_U4 | 73,197 | 3.72x | 398 / 617 / 910 | 3.66x | yes | 96/100 |

Per-stage instructions per inference:

| Stage | scalar_O2 | scalar_O3U | scalar_U4 | custom_O2 | custom_O3U | custom_U4 |
|---|---:|---:|---:|---:|---:|---:|
| im2col1 | 3,073 | 3,297 | 3,073 | 3,073 | 3,297 | 3,073 |
| conv1 | 23,699 | 23,699 | 23,572 | 18,079 | 18,079 | 18,079 |
| im2col2 | 1,505 | 1,114 | 1,505 | 1,505 | 1,114 | 1,505 |
| conv2 | 307,980 | 307,980 | 234,725 | 79,884 | 47,046 | 47,056 |
| pool | 2,006 | 2,009 | 2,006 | 2,006 | 2,009 | 2,006 |
| fc | 10,197 | 10,175 | 7,675 | 2,277 | 2,255 | 1,478 |
