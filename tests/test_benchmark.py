from asm.benchmark import benchmark


def test_benchmark_schema_and_percentile_ordering() -> None:
    report = benchmark(n_observations=30, state_dim=2, repeats=2, seed=1)
    assert (
        report["kalman_filter"]["p50_ms"]
        <= report["kalman_filter"]["p95_ms"]
        <= report["kalman_filter"]["p99_ms"]
    )
    assert report["adaptive_online"]["throughput_rows_per_second"] > 0
    assert report["workload"]["state_dim"] == 2
