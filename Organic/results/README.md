# QM9 test-set results

`predictions/QM9_{target}_{model}_official.csv` hold the test-set predictions (13,083 molecules) of the 24 models reported in the paper. Columns: `id` (1-based GDB-9 index, as `gdb_id` in [`../splits/qm9_split.json`](../splits/qm9_split.json)), `y_true`, `y_pred`.

Units: μ in D, α in Bohr³, ⟨R²⟩ in Bohr², C_v in cal/(mol·K), all other targets in meV. For U₀, U, H, G and C_v the values are those used in training, i.e. with the sum of the atomic reference values subtracted (MAEs are unaffected).

`QM9_test_metrics.csv` lists n, MAE, RMSE, R² and the selected epoch, computed from these files.
