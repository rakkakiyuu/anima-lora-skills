# Changelog

## 1.3.1

- English, Simplified Chinese and Japanese quick starts and standalone guides for both skills.
- Clarify source grouping, local variants and the limits of automatic tag suggestions. No change to training parameters or review thresholds.

## 1.3.0

- Review dated works, visual groups and possible contamination before selecting a user-approved scope. Optional local CPU text detection requires separate weights.
- Preserve meaningful small-set variants within one split. Report exposure by work. Raw preparation now drops exact pixel duplicates by default.
- Review WD14 censor tags on final samples, correct missing and conflicting labels, and lock the reviewed captions.
- Style acceptance focuses on fidelity, image integrity and unwanted artifacts. Record prompt control separately.
- Include offline requirements, configured-interpreter checks and a Chinese walkthrough. Copy installs support CODEX_HOME.
- **Upgrade** Existing style runs remain previewable. For execution, repeat selection into a fresh directory, review the captions and freeze again. Back up local configuration before updating.

## 1.3.1

- English, Simplified Chinese and Japanese quick starts and standalone guides for both skills.
- Clarify source grouping, local variants and the limits of automatic tag suggestions. No change to training parameters or review thresholds.

## 1.3.0

- Review dated works, visual groups and possible contamination before selecting a user-approved scope. Optional local CPU text detection requires separate weights.
- Preserve meaningful small-set variants within one split. Report exposure by work. Raw preparation now drops exact pixel duplicates by default.
- Review WD14 censor tags on final samples, correct missing and conflicting labels, and lock the reviewed captions.
- Style acceptance focuses on fidelity, image integrity and unwanted artifacts. Record prompt control separately.
- Include offline requirements, configured-interpreter checks and a Chinese walkthrough. Copy installs support CODEX_HOME.
- **Upgrade** Existing style runs remain previewable. For execution, repeat selection into a fresh directory, review the captions and freeze again. Back up local configuration before updating.

## 1.2.0

- Character migration starts from a shared rank and schedule. Group counts affect exposure. Review intermediate checkpoints and confirm with fresh seeds before delivery.
- Optional single-process review pauses preserve the original cosine horizon. This experimental feature retains GPU memory and needs separate evaluation capacity.
- Style evaluation pairs held-out references with baseline and candidate renders. The review CLI checks file hashes, seed separation, weight health and human ratings.
- Offline CLI tests cover both skills. Live training and visual quality remain hardware and dataset dependent.

Use the full archive for installation scripts and tests. Individual skill archives include the skill folder. Configure local model paths separately. Never publish local configuration, source images or run records.
