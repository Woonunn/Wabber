import json

from experiments.e3.cloud_replay_aws import _terminal_usage_in_stop_interval


def test_final_fractional_interval_precedes_stop_acknowledgement():
    def event(ms, seconds):
        return {"message": json.dumps({
            "event_timestamp": ms,
            "attributes": {"session.id": "measured", "time_elapsed_seconds": seconds},
        })}

    rows = [event(1000, 1), event(2000, 1), event(2474, 0.47)]
    assert _terminal_usage_in_stop_interval(rows, "measured", 2.1, 2.8)
    assert not _terminal_usage_in_stop_interval([rows[0], rows[2]], "measured", 2.1, 2.8)
    assert not _terminal_usage_in_stop_interval(rows, "measured", 2.6, 2.8)
    assert not _terminal_usage_in_stop_interval(rows[:2], "measured", 1.7, 2.8)
    assert not _terminal_usage_in_stop_interval(rows, "other", 2.1, 2.8)
