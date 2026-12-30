from benchmarks.benchmark import benchmark


def test_post_freeze_fresh_process_and_isolated_export():
    result = benchmark(1000)
    assert result["restart"]["local"] == result["standalone"]["correct"] == 1000
    assert result["restart"]["attempts"] == 0
