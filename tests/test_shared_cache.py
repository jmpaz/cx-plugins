from cx_plugins.providers.shared.cache import (
    get_cached_media_bytes,
    media_cache_writes_enabled,
    read_text_entry,
    store_media_bytes,
    write_text_entry,
)


def test_media_cache_is_read_only_by_default(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("CONTEXTUALIZE_MEDIA_CACHE_WRITE", raising=False)
    media_root = tmp_path / "media"
    text_root = tmp_path / "render"

    store_media_bytes(media_root, "new-image", b"image bytes")
    write_text_entry(text_root, "new-image", "A red square.")

    assert not media_cache_writes_enabled()
    assert get_cached_media_bytes(media_root, "new-image") is None
    assert read_text_entry(text_root, "new-image").value == "A red square."


def test_media_cache_write_opt_in_and_existing_reads(tmp_path, monkeypatch) -> None:
    media_root = tmp_path / "media"
    monkeypatch.setenv("CONTEXTUALIZE_MEDIA_CACHE_WRITE", "1")
    store_media_bytes(media_root, "existing-video", b"video bytes")

    monkeypatch.delenv("CONTEXTUALIZE_MEDIA_CACHE_WRITE")
    assert get_cached_media_bytes(media_root, "existing-video") == b"video bytes"
    store_media_bytes(media_root, "new-video", b"new bytes")
    assert get_cached_media_bytes(media_root, "new-video") is None
