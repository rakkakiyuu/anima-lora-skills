# Changelog

## 1.2.0

- Character migration starts from a shared rank and schedule. Group counts affect exposure. Review intermediate checkpoints and confirm with fresh seeds before delivery.
- Optional single-process review pauses preserve the original cosine horizon. This experimental feature retains GPU memory and needs separate evaluation capacity.
- Style evaluation pairs held-out references with baseline and candidate renders. The review CLI checks file hashes, seed separation, weight health and human ratings.
- Offline CLI tests cover both skills. Live training and visual quality remain hardware and dataset dependent.

Use the full archive for installation scripts and tests. Individual skill archives include the skill folder. Configure local model paths separately. Never publish local configuration, source images or run records.
