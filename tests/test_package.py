import job_matcher


def test_package_is_importable() -> None:
    assert job_matcher.__name__ == "job_matcher"
