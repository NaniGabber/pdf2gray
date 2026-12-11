from pathlib import Path

import pymupdf
import pytest

from main import build_parser, convert_pdf


def create_pdf(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    page.draw_rect(pymupdf.Rect(20, 20, 180, 180), color=(0, 0, 0))
    doc.save(str(path))
    doc.close()


def test_convert_pdf_creates_output(tmp_path: Path) -> None:
    input_path = tmp_path / "input.pdf"
    output_path = tmp_path / "result.pdf"
    create_pdf(input_path)

    result = convert_pdf(
        input_path,
        output_path,
        scale=1,
        block_size=3,
        progress=False,
    )

    assert result == output_path
    assert output_path.is_file()
    with pymupdf.open(str(output_path)) as output_doc:
        assert len(output_doc) == 1


def test_convert_pdf_default_output_name(tmp_path: Path) -> None:
    input_path = tmp_path / "document.pdf"
    create_pdf(input_path)

    result = convert_pdf(input_path, scale=1, block_size=3, progress=False)

    assert result == tmp_path / "document_bw.pdf"
    assert result.is_file()


def test_convert_pdf_rejects_invalid_options(tmp_path: Path) -> None:
    input_path = tmp_path / "input.pdf"
    create_pdf(input_path)

    with pytest.raises(ValueError, match="odd number"):
        convert_pdf(input_path, block_size=10, progress=False)

    with pytest.raises(ValueError, match="test page"):
        convert_pdf(input_path, test_page=2, progress=False)


def test_parser_accepts_output_option() -> None:
    args = build_parser().parse_args(["input.pdf", "-o", "output.pdf"])

    assert args.output == "output.pdf"
