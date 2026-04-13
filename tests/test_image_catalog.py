"""Tests for the knowledge-base image catalog."""

from unittest.mock import Mock

from rag.image_catalog import build_catalog_entry, find_relevant_catalog_image, save_image_catalog


def test_find_relevant_catalog_image_matches_result_source(tmp_path, monkeypatch):
    from rag import image_catalog

    catalog_file = tmp_path / "image_catalog.json"
    image_path = tmp_path / "hostel.jpg"
    image_path.write_bytes(b"image")

    monkeypatch.setattr(image_catalog, "RAG_IMAGE_CATALOG_FILE", catalog_file)

    entry = build_catalog_entry(
        knowledge_key="site__1.txt",
        image_path=image_path,
        source_name="Условия проживания",
        source_type="site_image",
        title="Вахтовый городок",
        search_text="общежитие проживание вахтовый городок сотрудники",
    )
    save_image_catalog([entry])

    mock_doc = Mock()
    mock_doc.metadata = {"source": "site__1.txt", "file_path": str(tmp_path / "site__1.txt")}

    match = find_relevant_catalog_image(
        [(mock_doc, 0.7)],
        "Где живут сотрудники?",
        "Сотрудники проживают в вахтовом городке.",
    )

    assert match is not None
    assert match["image_path"] == str(image_path)
