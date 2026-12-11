import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from tqdm import tqdm


def convert_pdf(
    pdf: str | Path,
    output: str | Path | None = None,
    *,
    scale: float = 2.0,
    block_size: int = 11,
    c: int = 5,
    clahe: float = 2.0,
    test_page: int | None = None,
    progress: bool = True,
) -> Path:
    pdf_path = Path(pdf)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if scale <= 0:
        raise ValueError("scale must be greater than 0")
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block-size must be an odd number of at least 3")
    if clahe <= 0:
        raise ValueError("clahe must be greater than 0")

    output_path = (
        Path(output)
        if output is not None
        else pdf_path.with_name(pdf_path.stem + "_bw.pdf")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    src_doc = pymupdf.open(str(pdf_path))
    dst_doc = pymupdf.open()

    try:
        pages_count = len(src_doc)
        if test_page is not None:
            if test_page < 1 or test_page > pages_count:
                raise ValueError(
                    f"test page must be between 1 and {pages_count}"
                )
            page_range: Sequence[int] = [test_page - 1]
        else:
            page_range = range(pages_count)

        iterator = tqdm(
            page_range,
            desc="Processing",
            unit="page",
            colour="green",
            disable=not progress,
        )

        for page_num in iterator:
            page = src_doc[page_num]
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                alpha=False,
            )

            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height,
                pix.width,
                pix.n,
            )

            if pix.n == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
            elif pix.n == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            clahe_filter = cv2.createCLAHE(
                clipLimit=clahe,
                tileGridSize=(8, 8),
            )
            gray = clahe_filter.apply(gray)
            gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
            bw = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                c,
            )
            bw = cv2.morphologyEx(
                bw,
                cv2.MORPH_OPEN,
                np.ones((2, 2), np.uint8),
            )

            success, png_bytes = cv2.imencode(
                ".png",
                bw,
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )
            if not success:
                raise RuntimeError(f"Could not encode page {page_num + 1}")

            rect = pymupdf.Rect(0, 0, page.rect.width, page.rect.height)
            new_page = dst_doc.new_page(
                width=page.rect.width,
                height=page.rect.height,
            )
            new_page.insert_image(rect, stream=png_bytes.tobytes())

        dst_doc.save(str(output_path), garbage=4, deflate=True)
    finally:
        dst_doc.close()
        src_doc.close()

    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert PDF pages to black and white"
    )
    parser.add_argument("pdf", help="Path to input PDF file")
    parser.add_argument(
        "-o",
        "--output",
        help="Path to output PDF file (default: <input-name>_bw.pdf)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="Render scale (default: 2.0)",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=11,
        help="Adaptive threshold block size (odd number)",
    )
    parser.add_argument(
        "--c",
        type=int,
        default=5,
        help="Adaptive threshold C value",
    )
    parser.add_argument(
        "--clahe",
        type=float,
        default=2.0,
        help="CLAHE clipLimit",
    )
    parser.add_argument(
        "--test",
        type=int,
        metavar="PAGE",
        help="Process only one page (1-based index)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        output_path = convert_pdf(
            args.pdf,
            args.output,
            scale=args.scale,
            block_size=args.block_size,
            c=args.c,
            clahe=args.clahe,
            test_page=args.test,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
