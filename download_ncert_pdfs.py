import argparse
import os
import time
from typing import Optional

import requests


def download_ncert_pdfs(
    class_num: int,
    subject_code: str,
    num_chapters: int,
    subject_name: Optional[str] = None,
) -> None:
    # Keep folder name human-friendly when provided, else use subject code.
    folder_name = subject_name.strip() if subject_name else subject_code.strip()
    os.makedirs(folder_name, exist_ok=True)

    print(f"Starting download for Class {class_num}, subject '{folder_name}'...")

    for chapter_num in range(1, num_chapters + 1):
        url = (
            f"https://ncert.nic.in/textbook/pdf/{subject_code}1{chapter_num:02d}.pdf"
        )
        output_path = os.path.join(folder_name, f"chapter_{chapter_num:02d}.pdf")

        try:
            response = requests.get(url, timeout=30)

            if response.status_code == 404:
                print(f"[SKIP] Chapter {chapter_num:02d}: 404 Not Found -> {url}")
                time.sleep(2)
                continue

            response.raise_for_status()

            with open(output_path, "wb") as pdf_file:
                pdf_file.write(response.content)

            print(f"[OK]   Chapter {chapter_num:02d} downloaded -> {output_path}")

        except requests.RequestException as exc:
            print(f"[ERR]  Chapter {chapter_num:02d} failed: {exc}")

        # Be polite to the NCERT server between requests.
        time.sleep(2)

    print("Download process completed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download NCERT chapter PDFs using subject code pattern."
    )
    parser.add_argument(
        "--class",
        dest="class_num",
        type=int,
        required=True,
        help="Class number (for user tracking/logging)",
    )
    parser.add_argument(
        "--subject-code",
        type=str,
        required=True,
        help="NCERT subject code, e.g. jesc",
    )
    parser.add_argument(
        "--chapters",
        type=int,
        required=True,
        help="Total number of chapters to attempt",
    )
    parser.add_argument(
        "--subject-name",
        type=str,
        default="",
        help="Optional folder name; defaults to subject code",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_ncert_pdfs(
        class_num=args.class_num,
        subject_code=args.subject_code.lower(),
        num_chapters=args.chapters,
        subject_name=args.subject_name,
    )
