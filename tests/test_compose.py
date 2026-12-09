import pytest

yaml = pytest.importorskip("yaml")


def test_compose_structure():
    c = yaml.safe_load(open("docker-compose.yml", encoding="utf-8"))["services"]
    assert set(c) == {"postgres", "backend", "isolation_forest", "gmm", "mahalanobis"}
    for name, s in c.items():
        assert s["restart"] == "on-failure:3" and "healthcheck" in s, name
    assert set(c["backend"]["depends_on"]) == {"postgres", "isolation_forest", "gmm", "mahalanobis"}
    for name in ("backend", "isolation_forest", "gmm", "mahalanobis"):
        assert "/health" in " ".join(c[name]["healthcheck"]["test"])
