"""Tests for the documents REST API endpoints."""

from pathlib import Path

import api.endpoints.documents as documents_module
import pytest
from api.deps import get_db_session, get_index
from config import settings
from fastapi import FastAPI
from services.ingest_documents_service.document_registry import DocumentRegistry
from sqlmodel import Session
from starlette.testclient import TestClient


class FakeVectorDatabase:
    """Minimal in-memory vector database stub for document endpoint tests."""

    def __init__(self) -> None:
        self.added_chunks: list = []
        self.deleted_calls: list[tuple[str, list[str] | None]] = []

    def from_chunks(self, chunks) -> list[str]:
        self.added_chunks.extend(chunks)
        return [f"chunk-{i}" for i in range(len(chunks))]

    def delete_chunks_by_document_id(self, document_id: str, chunk_ids: list[str] | None = None) -> None:
        self.deleted_calls.append((document_id, chunk_ids))


@pytest.fixture
def fake_index() -> FakeVectorDatabase:
    """Provide a fresh fake vector database."""
    return FakeVectorDatabase()


@pytest.fixture
def docs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point settings.DOCS_PATH to an isolated temporary directory."""
    target = tmp_path / "docs"
    target.mkdir()
    monkeypatch.setattr(settings, "DOCS_PATH", target)
    return target


@pytest.fixture
def docs_client(session: Session, fake_index: FakeVectorDatabase, docs_dir: Path) -> TestClient:
    """Create a TestClient with the documents router and overridden DB/index dependencies."""
    app = FastAPI()
    app.include_router(documents_module.router)
    app.dependency_overrides[get_db_session] = lambda: session
    app.dependency_overrides[get_index] = lambda: fake_index
    return TestClient(app)


def test_upload_sanitizes_relative_path_traversal(docs_client: TestClient, docs_dir: Path, tmp_path: Path):
    response = docs_client.post(
        "/documents",
        files={"file": ("../../evil.md", b"# Evil\n\nHello", "text/markdown")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "evil.md"
    assert (docs_dir / "evil.md").is_file()
    assert not (docs_dir.parent / "evil.md").exists()
    assert not (tmp_path.parent / "evil.md").exists()


def test_upload_sanitizes_absolute_path_traversal(docs_client: TestClient, docs_dir: Path, tmp_path: Path):
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "abs.md"

    response = docs_client.post(
        "/documents",
        files={"file": (str(outside_file), b"# Abs\n\nContent", "text/markdown")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "abs.md"
    assert (docs_dir / "abs.md").is_file()
    assert not outside_file.exists()


def test_upload_duplicate_uses_sanitized_filename(docs_client: TestClient):
    first = docs_client.post(
        "/documents",
        files={"file": ("dup.md", b"# Dup\n\nFirst", "text/markdown")},
    )
    assert first.status_code == 201

    second = docs_client.post(
        "/documents",
        files={"file": ("../../dup.md", b"# Dup\n\nSecond", "text/markdown")},
    )
    assert second.status_code == 409


@pytest.mark.parametrize("bad_filename", ["/", ".."])
def test_upload_rejects_empty_or_dot_filename(docs_client: TestClient, bad_filename: str):
    response = docs_client.post(
        "/documents",
        files={"file": (bad_filename, b"# Bad", "text/markdown")},
    )

    assert response.status_code == 400


def test_upload_list_delete_lifecycle(
    docs_client: TestClient,
    docs_dir: Path,
    fake_index: FakeVectorDatabase,
):
    content = b"# Guide\n\nSome markdown content."
    upload_res = docs_client.post(
        "/documents",
        files={"file": ("guide.md", content, "text/markdown")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document_id"]
    assert (docs_dir / "guide.md").is_file()

    list_res = docs_client.get("/documents")
    assert list_res.status_code == 200
    docs = list_res.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["document_id"] == doc_id
    assert docs[0]["filename"] == "guide.md"
    assert docs[0]["size"] == len(content)
    assert docs[0]["content_type"] == "text/markdown"
    assert docs[0]["version_hash"]

    delete_res = docs_client.delete(f"/documents/{doc_id}")
    assert delete_res.status_code == 204
    assert not (docs_dir / "guide.md").exists()
    assert len(fake_index.deleted_calls) == 1
    assert fake_index.deleted_calls[0][0] == doc_id

    list_after_delete = docs_client.get("/documents")
    assert list_after_delete.status_code == 200
    assert list_after_delete.json()["documents"] == []


def test_list_documents_reads_from_registry_without_in_memory_cache(
    docs_client: TestClient,
    session: Session,
):
    assert not hasattr(documents_module, "_uploaded_documents")

    registry = DocumentRegistry(session)
    registry.upsert(
        "persisted-doc-1",
        source="/docs/persisted.md",
        filename="persisted.md",
        size=42,
        content_type="text/markdown",
        version_hash="hash-123",
        chunk_ids=["c1"],
    )

    list_res = docs_client.get("/documents")
    assert list_res.status_code == 200
    assert list_res.json()["documents"] == [
        {
            "document_id": "persisted-doc-1",
            "filename": "persisted.md",
            "size": 42,
            "content_type": "text/markdown",
            "version_hash": "hash-123",
        }
    ]

