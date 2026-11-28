"""Tach FER2013 thanh ba tap Training, PublicTest va PrivateTest.

Chuong trinh doc cot ``Usage`` trong ``data/icml_face_data.csv`` va tao:

* ``data/training/training.csv``
* ``data/publicTest/public_test.csv``
* ``data/privateTest/private_test.csv``
"""

from __future__ import annotations

import argparse
import csv
import os
from contextlib import ExitStack
from pathlib import Path


# Duong dan goc cua du an duoc suy ra tu vi tri cua tep chuong trinh.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "icml_face_data.csv"

# Anh xa gia tri trong cot Usage sang tep dau ra tuong ung.
SPLIT_PATHS = {
    "Training": PROJECT_ROOT / "data" / "training" / "training.csv",
    "PublicTest": PROJECT_ROOT / "data" / "publicTest" / "public_test.csv",
    "PrivateTest": PROJECT_ROOT / "data" / "privateTest" / "private_test.csv",
}

# FER2013 co 7 nhan cam xuc, duoc danh so tu 0 den 6.
VALID_LABELS = {str(label) for label in range(7)}
EXPECTED_PIXEL_COUNT = 48 * 48


def parse_arguments() -> argparse.Namespace:
    """Doc tham so dong lenh ma khong thuc hien viec tach du lieu."""

    parser = argparse.ArgumentParser(
        description="Tach icml_face_data.csv theo cot Usage cua FER2013."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"Tep CSV dau vao (mac dinh: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Cho phep ghi de cac tep ket qua da ton tai.",
    )
    return parser.parse_args()


def normalize_row(row: dict[str, str | None]) -> dict[str, str]:
    """Loai bo khoang trang thua trong ten cot va gia tri cua mot dong."""

    return {
        key.strip(): value.strip()
        for key, value in row.items()
        if key is not None and value is not None
    }


def validate_row(row: dict[str, str], line_number: int) -> None:
    """Kiem tra nhan, muc dich su dung va kich thuoc anh cua mot mau."""

    required_columns = {"emotion", "Usage", "pixels"}
    missing_columns = required_columns.difference(row)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dong {line_number} thieu cot: {missing}")

    if row["Usage"] not in SPLIT_PATHS:
        raise ValueError(
            f"Dong {line_number} co Usage khong hop le: {row['Usage']!r}"
        )

    if row["emotion"] not in VALID_LABELS:
        raise ValueError(
            f"Dong {line_number} co nhan emotion khong hop le: "
            f"{row['emotion']!r}"
        )

    # Moi anh FER2013 kich thuoc 48 x 48, do do phai co 2.304 pixel.
    pixels = row["pixels"].split()
    if len(pixels) != EXPECTED_PIXEL_COUNT:
        raise ValueError(
            f"Dong {line_number} co {len(pixels)} pixel; "
            f"mong doi {EXPECTED_PIXEL_COUNT}."
        )

    # Tat ca gia tri cuong do cua anh xam phai nam trong khoang [0, 255].
    try:
        pixel_values = (int(pixel) for pixel in pixels)
        if any(pixel < 0 or pixel > 255 for pixel in pixel_values):
            raise ValueError
    except ValueError as error:
        raise ValueError(
            f"Dong {line_number} chua gia tri pixel khong hop le."
        ) from error


def prepare_output_paths(overwrite: bool) -> dict[str, Path]:
    """Tao thu muc can thiet va tra ve cac duong dan tam de ghi an toan."""

    existing_files = [path for path in SPLIT_PATHS.values() if path.exists()]
    if existing_files and not overwrite:
        file_list = "\n".join(f"- {path}" for path in existing_files)
        raise FileExistsError(
            "Cac tep dau ra sau da ton tai:\n"
            f"{file_list}\n"
            "Dung --overwrite neu ban thuc su muon ghi de."
        )

    temporary_paths: dict[str, Path] = {}
    for usage, output_path in SPLIT_PATHS.items():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_paths[usage] = output_path.with_suffix(".csv.tmp")

    return temporary_paths


def split_dataset(source: Path, overwrite: bool = False) -> dict[str, int]:
    """Doc tep nguon, kiem tra tung mau va ghi vao ba tep CSV tam."""

    if not source.is_file():
        raise FileNotFoundError(f"Khong tim thay tep du lieu nguon: {source}")

    temporary_paths = prepare_output_paths(overwrite)
    counts = {usage: 0 for usage in SPLIT_PATHS}

    try:
        # ExitStack giup dong tep nguon va tat ca tep dau ra ke ca khi co loi.
        with ExitStack() as stack:
            source_file = stack.enter_context(
                source.open("r", encoding="utf-8-sig", newline="")
            )
            reader = csv.DictReader(source_file, skipinitialspace=True)

            if reader.fieldnames is None:
                raise ValueError("Tep du lieu nguon khong co dong tieu de.")

            writers: dict[str, csv.DictWriter] = {}
            for usage, temporary_path in temporary_paths.items():
                output_file = stack.enter_context(
                    temporary_path.open("w", encoding="utf-8", newline="")
                )
                writer = csv.DictWriter(
                    output_file,
                    fieldnames=["emotion", "pixels"],
                    lineterminator="\n",
                )
                writer.writeheader()
                writers[usage] = writer

            # CSV bat dau tu dong 2 vi dong 1 la tieu de.
            for line_number, raw_row in enumerate(reader, start=2):
                row = normalize_row(raw_row)
                validate_row(row, line_number)

                usage = row["Usage"]
                writers[usage].writerow(
                    {"emotion": row["emotion"], "pixels": row["pixels"]}
                )
                counts[usage] += 1

        if not all(counts.values()):
            raise ValueError(f"Co tap du lieu rong sau khi tach: {counts}")

        # Chi thay tep dich sau khi toan bo du lieu da duoc kiem tra thanh cong.
        for usage, temporary_path in temporary_paths.items():
            os.replace(temporary_path, SPLIT_PATHS[usage])

    except Exception:
        # Xoa cac tep tam neu qua trinh bi loi; khong anh huong du lieu goc.
        for temporary_path in temporary_paths.values():
            temporary_path.unlink(missing_ok=True)
        raise

    return counts


def main() -> None:
    """Dieu phoi qua trinh tach va in tom tat khi hoan thanh."""

    arguments = parse_arguments()
    counts = split_dataset(arguments.source.resolve(), arguments.overwrite)

    print("Da tach du lieu thanh cong:")
    for usage, count in counts.items():
        print(f"- {usage}: {count:,} mau -> {SPLIT_PATHS[usage]}")


if __name__ == "__main__":
    main()
