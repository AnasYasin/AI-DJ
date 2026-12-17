"""`slow`: the tests that build and search minutes of synthetic audio. Measured 2026-12-18 with
--durations: these 15 take about 700 of the suite's 713 s, with the tests that share their audio. CI runs them when djdata_package changed."""

import pytest

SLOW = {
    "test_exact_time_list_is_searched_at_its_time_and_presence_still_reads_the_whole_mix",
    "test_a_window_that_starts_early_is_read_from_its_real_start",
    "test_cut_adopts_and_audits_then_measures_and_labels",
    "test_locate_stage_writes_plays_with_floors_and_resumes",
    "test_pairs_stage",
    "test_both_records_measured_far_above_their_floors",
    "test_measure_tempo_label_export",
    "test_key_locked_record_is_placed_from_its_tempo",
    "test_absent_record_scores_under_the_floor_set_by_controls",
    "test_locate_mix_end_to_end",
    "test_prove_stage_proves_the_right_file_and_not_the_one_with_the_same_records",
    "test_presence_follows_a_looped_record",
    "test_speed_and_time_zero_of_a_deep_cued_fast_record",
    "test_sweep_floor_comes_from_the_controls_best_windows",
    "test_played_part_is_in_record_time",
}


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: minutes of synthetic audio, run when djdata_package changed"
    )


# A test that needs one of these is slow too: each builds minutes of synthetic audio once per file,
# 20 to 117 s (measured 2026-12-18), whichever test asks first.
SLOW_FIXTURES = {"corpus", "seam", "located", "known_mix"}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.originalname in SLOW or SLOW_FIXTURES & set(item.fixturenames):
            item.add_marker(pytest.mark.slow)
