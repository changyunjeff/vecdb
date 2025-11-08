from __future__ import annotations

from typing import Any, Dict, List, Optional

from vecdb.ttl import ttl_cleanup

from fastapi.testclient import TestClient

from service.http_app import app


class _DummyClient:
    # Minimal duck-typed client with only the needed method
    def __init__(self, to_delete: int = 3) -> None:
        self._to_delete = int(to_delete)
        self.called = 0

    # VectorDBClient.ttl_cleanup signature: () -> int
    def ttl_cleanup(self) -> int:  # noqa: D401 - simple dummy
        self.called += 1
        return self._to_delete

    # Other methods are not needed for this test, but defined to avoid attribute errors if accessed
    def initialize(self) -> None:  # pragma: no cover
        pass

    def create_or_open_index(self) -> None:  # pragma: no cover
        pass

    def drop_index(self) -> None:  # pragma: no cover
        pass

    def optimize_index(self) -> None:  # pragma: no cover
        pass

    def upsert(self, records: List[Any]) -> Any:  # pragma: no cover
        return {"inserted": 0, "updated": 0, "failed": 0, "elapsed_ms": 0}

    def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> Any:  # pragma: no cover
        return {"inserted": 0, "updated": 0, "failed": 0, "elapsed_ms": 0}

    def delete(self, ids: List[str]) -> int:  # pragma: no cover
        return 0

    def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:  # pragma: no cover
        return 0

    def search(self, query: Any) -> List[Any]:  # pragma: no cover
        return []

    def stats(self) -> Any:  # pragma: no cover
        return {"vectors": 0, "elapsed_ms": 0, "provider": "dummy"}

    def close(self) -> None:  # pragma: no cover
        pass


def test_ttl_cleanup_delegates_and_returns_count() -> None:
    client = _DummyClient(to_delete=5)
    deleted = ttl_cleanup(client)
    assert deleted == 5
    assert client.called == 1

def test_ttl_cleanup_returns_schema() -> None:
    client = TestClient(app)
    resp = client.post("/ttl/cleanup")
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    assert body.get("message") == "未实现"
    assert "trace_id" in body
    assert isinstance(body.get("elapsed_ms"), int)
    assert body.get("attempts") == 1
    assert body.get("data") == {"deleted": 0}



