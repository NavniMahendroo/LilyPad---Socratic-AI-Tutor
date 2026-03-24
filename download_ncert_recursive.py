import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import requests

BASE_URL = "https://ncert.nic.in/textbook/pdf"

BOOK_CODE_BY_GRADE_SUBJECT: Dict[Tuple[str, str], str] = {
    ("6", "Science"): "fecu1",
    ("6", "Maths"): "fegp1",
    ("6", "English"): "fepr1",
    ("6", "Social Science"): "fees1",
    ("7", "Science"): "gecu1",
    ("7", "Maths"): "gegp1",
    ("7", "English"): "gepr1",
    ("7", "Social Science"): "gees1",
    ("8", "Science"): "hecu1",
    ("8", "Maths"): "hegp1",
    ("8", "English"): "hepr1",
    ("8", "Social Science"): "hees1",
}

VALID_GRADES = ["6", "7", "8"]
VALID_SUBJECTS = ["Science", "Maths", "Social Science", "English"]


def build_book_codes(grade: str, subject: str) -> List[str]:
    code = BOOK_CODE_BY_GRADE_SUBJECT.get((grade, subject))
    return [code] if code else []


def chapter_url(book_code: str, chapter: int) -> str:
    return f"{BASE_URL}/{book_code}{chapter:02d}.pdf"


def download_chapters_recursive(
    session: requests.Session,
    book_code: str,
    chapter: int,
    output_dir: Path,
    timeout: int,
    delay_sec: float,
    max_probe_chapters: int,
    misses_left: int,
    found_any: bool,
) -> int:
    if chapter > max_probe_chapters or misses_left <= 0:
        return 0

    url = chapter_url(book_code, chapter)
    output_file = output_dir / f"chapter_{chapter:02d}.pdf"

    try:
        resp = session.get(url, timeout=timeout)
        if resp.status_code == 200 and resp.content.startswith(b"%PDF"):
            output_file.write_bytes(resp.content)
            print(f"[OK]  {book_code} chapter {chapter:02d} -> {output_file}")
            time.sleep(delay_sec)
            return 1 + download_chapters_recursive(
                session=session,
                book_code=book_code,
                chapter=chapter + 1,
                output_dir=output_dir,
                timeout=timeout,
                delay_sec=delay_sec,
                max_probe_chapters=max_probe_chapters,
                misses_left=3,
                found_any=True,
            )

        if resp.status_code == 404:
            print(f"[MISS] {book_code} chapter {chapter:02d} not found")
        else:
            print(f"[WARN] {book_code} chapter {chapter:02d} status={resp.status_code}")

    except requests.RequestException as exc:
        print(f"[ERR]  {book_code} chapter {chapter:02d}: {exc}")

    time.sleep(delay_sec)

    # If nothing found yet, stop quickly; if some chapters found, allow sparse trailing gaps.
    next_misses = misses_left - 1
    if not found_any and next_misses <= 1:
        return 0

    return download_chapters_recursive(
        session=session,
        book_code=book_code,
        chapter=chapter + 1,
        output_dir=output_dir,
        timeout=timeout,
        delay_sec=delay_sec,
        max_probe_chapters=max_probe_chapters,
        misses_left=next_misses,
        found_any=found_any,
    )


def scrape_all(
    grades: List[str],
    subjects: List[str],
    output_root: Path,
    timeout: int,
    delay_sec: float,
    max_probe_chapters: int,
) -> List[Tuple[str, str, str, int]]:
    output_root.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; NCERTFetcher/1.0)",
        "Accept": "application/pdf,*/*",
    })

    summary: List[Tuple[str, str, str, int]] = []

    for grade in grades:
        for subject in subjects:
            grade_subject_dir = output_root / f"grade_{grade}" / subject.replace(" ", "_")
            grade_subject_dir.mkdir(parents=True, exist_ok=True)

            matched = False
            for book_code in build_book_codes(grade, subject):
                print(f"\n[TRY] Grade {grade} | {subject} | code {book_code}")
                book_dir = grade_subject_dir / book_code
                book_dir.mkdir(parents=True, exist_ok=True)

                count = download_chapters_recursive(
                    session=session,
                    book_code=book_code,
                    chapter=1,
                    output_dir=book_dir,
                    timeout=timeout,
                    delay_sec=delay_sec,
                    max_probe_chapters=max_probe_chapters,
                    misses_left=3,
                    found_any=False,
                )

                if count > 0:
                    matched = True
                    summary.append((grade, subject, book_code, count))
                    break

            if not matched:
                print(f"[SKIP] No matching book code found for Grade {grade} {subject}")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively scrape NCERT PDFs for grades 6-8 using canonical seeded book codes only."
        )
    )
    parser.add_argument(
        "--grades",
        nargs="+",
        default=["6", "7", "8"],
        help="Grades to scrape, e.g. 6 7 8",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=["Science", "Maths", "Social Science", "English"],
        help="Subjects to scrape",
    )
    parser.add_argument(
        "--output-dir",
        default="ncert_recursive_downloads",
        help="Directory for downloaded PDFs",
    )
    parser.add_argument("--timeout", type=int, default=30, help="Request timeout in seconds")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay between requests")
    parser.add_argument(
        "--max-probe-chapters",
        type=int,
        default=30,
        help="Max chapter number to probe per book code",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grades = [g for g in args.grades if g in VALID_GRADES]
    subjects = [s for s in args.subjects if s in VALID_SUBJECTS]

    if not grades:
        raise ValueError("No valid grades provided. Use values 6, 7, 8.")
    if not subjects:
        raise ValueError(
            "No valid subjects provided. Use Science, Maths, Social Science, English."
        )

    summary = scrape_all(
        grades=grades,
        subjects=subjects,
        output_root=Path(args.output_dir),
        timeout=args.timeout,
        delay_sec=args.delay,
        max_probe_chapters=args.max_probe_chapters,
    )

    print("\n===== SUMMARY =====")
    if not summary:
        print("No books found with current patterns.")
        return

    for grade, subject, code, count in summary:
        print(f"Grade {grade} | {subject:<14} | code={code} | chapters={count}")


if __name__ == "__main__":
    main()
