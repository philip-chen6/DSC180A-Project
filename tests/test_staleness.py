"""Checkpoint comparison and safe merged-model paths."""

import pytest

from src.staleness import comparison_row, validate_merge_path


def test_each_step_uses_its_own_baseline():
    base = {"stats": {"tokens_per_sec": 80, "accuracy": 0.8}}
    spec = {"stats": {"tokens_per_sec": 120, "accuracy": 0.79,
                       "mean_acceptance_length": 2.6, "acceptance_rate": 0.8}}
    assert comparison_row(25, base, spec)["speedup"] == 1.5
    base["stats"]["tokens_per_sec"] = 100
    assert comparison_row(50, base, spec)["speedup"] == 1.2


def test_only_checkpoint_subdirectories_may_be_cleaned(tmp_path):
    merged = tmp_path / "models" / "merged"
    assert validate_merge_path(merged / "step-25", merged) == (merged / "step-25").resolve()
    for unsafe in (merged, tmp_path / "checkpoints/step-25", merged / "../step-25", merged / "step-other"):
        with pytest.raises(ValueError, match="checkpoint subdirectory"):
            validate_merge_path(unsafe, merged)
