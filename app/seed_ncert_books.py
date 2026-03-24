import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

BOOKS = [
    # --- CLASS 6 ---
    {"grade": "6", "subject": "Science", "book_code": "fecu1", "title": "Curiosity", "total_ch": 99},
    {"grade": "6", "subject": "Maths", "book_code": "fegp1", "title": "Ganita Prakash", "total_ch": 99},
    {"grade": "6", "subject": "English", "book_code": "fepr1", "title": "Poorvi", "total_ch": 99},
    {"grade": "6", "subject": "Social Science", "book_code": "fees1", "title": "Exploring Society", "total_ch": 99},

    # --- CLASS 7 ---
    {"grade": "7", "subject": "Science", "book_code": "gecu1", "title": "Science", "total_ch": 99},
    {"grade": "7", "subject": "Maths", "book_code": "gegp1", "title": "Ganita Prakash", "total_ch": 99},
    {"grade": "7", "subject": "English", "book_code": "gepr1", "title": "Honeycomb/Poorvi", "total_ch": 99},
    {"grade": "7", "subject": "Social Science", "book_code": "gees1", "title": "Exploring Society I", "total_ch": 99},

    # --- CLASS 8 ---
    {"grade": "8", "subject": "Science", "book_code": "hecu1", "title": "Science", "total_ch": 99},
    {"grade": "8", "subject": "Maths", "book_code": "hegp1", "title": "Ganita Prakash", "total_ch": 99},
    {"grade": "8", "subject": "English", "book_code": "hepr1", "title": "Honeydew/Poorvi", "total_ch": 99},
    {"grade": "8", "subject": "Social Science", "book_code": "hees1", "title": "Exploring Society II", "total_ch": 99},
]


def seed() -> None:
    atlas_uri = os.getenv("MONGODB_ATLAS_URI", "").strip()
    if not atlas_uri:
        raise RuntimeError("Missing MONGODB_ATLAS_URI in environment")

    client = MongoClient(atlas_uri)
    db = client[os.getenv("MONGODB_DB_NAME", "ncert_ai_tutor")]

    allowed_codes = {book["book_code"] for book in BOOKS}
    # Remove old metadata-only seed records that are not in the canonical mapping.
    db.textbooks.delete_many(
        {
            "grade": {"$in": ["6", "7", "8"]},
            "book_code": {"$exists": True, "$nin": sorted(allowed_codes)},
            "chunk_text": {"$exists": False},
        }
    )

    for book in BOOKS:
        db.textbooks.update_one({"book_code": book["book_code"]}, {"$set": book}, upsert=True)

    print("2024 NEP Book Metadata Seeded to Atlas!")


if __name__ == "__main__":
    seed()
