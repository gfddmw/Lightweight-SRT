# Experiment and Git Cleanup Plan

**Goal:** Reclaim disk space from historical experiment artifacts and loose Git objects while preserving reproducible best checkpoints and the measured results of every completed method.

**Safety constraints:** Keep `data/` and `processed/` untouched. Do not rewrite Git commits. Preserve the user's dirty working tree. Resolve and validate every recursive-delete target inside the repository before deletion.

## Tasks

1. Inventory `work_dir/`, collect `best_dev_metrics.json`, decoder results, run metadata, logs, checkpoint sizes, and SHA-256 hashes.
2. Move one primary best checkpoint per successful experiment plus the best WLASL pretraining checkpoint into `weights/experiment_archive_20260907/checkpoints/`.
3. Move small JSON/YAML/TXT/LOG/CSV/Markdown evidence into `weights/experiment_archive_20260907/evidence/` and add a human-readable experiment ledger.
4. Verify every archived checkpoint against `SHA256SUMS.txt` before removing the remaining `work_dir/` tree.
5. Run standard Git garbage collection with immediate pruning. Do not use history rewriting tools such as `filter-repo` or `filter-branch`.
6. Recheck archive hashes, Git integrity/status, and repository disk usage.

