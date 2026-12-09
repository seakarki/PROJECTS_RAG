
import hashlib

from src.rag.ingestion.load_data import (
    calculate_file_hash,
    validate_extracted_text,
)


def test_calculate_file_hash(tmp_path):
    file_path = tmp_path / "sample.txt"
    content = "Hello, this is a test document."
    file_path.write_text(content)

    result = calculate_file_hash(file_path)

    expected = hashlib.sha256(content.encode()).hexdigest()
    assert result == expected


def test_validate_extracted_text():
    valid_text = "This is a sufficiently long document for testing text validation."

    assert validate_extracted_text(valid_text) is True
    assert validate_extracted_text("") is False
    assert validate_extracted_text("Too short") is False
