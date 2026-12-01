import random
import re
from copy import deepcopy
from datetime import date
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st
from PIL import Image, ImageOps


# 앱을 다시 실행해도 기록이 남도록 프로젝트 안의 CSV 파일을 사용합니다.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "trips.csv"
EXPENSE_FILE = PROJECT_DIR / "data" / "expenses.csv"
SAMPLE_TRIP_FILE = PROJECT_DIR / "data" / "sample_trips.csv"
SAMPLE_EXPENSE_FILE = PROJECT_DIR / "data" / "sample_expenses.csv"
USER_LOCATION_FILE = PROJECT_DIR / "data" / "trip_locations.csv"
SAMPLE_LOCATION_FILE = PROJECT_DIR / "data" / "sample_trip_locations.csv"
PHOTO_FILE = PROJECT_DIR / "data" / "photos.csv"
PHOTO_DIR = PROJECT_DIR / "data" / "travel_photos"
SAMPLE_PHOTO_FILE = PROJECT_DIR / "data" / "sample_photos.csv"
SAMPLE_PHOTO_DIR = PROJECT_DIR / "data" / "sample_travel_photos"
PHOTO_EXTENSIONS = ("jpg", "jpeg", "png", "webp")
TRIP_COLUMNS = [
    "trip_id",
    "destination",
    "country",
    "region",
    "start_date",
    "end_date",
    "trip_type",
    "memo",
]
EXPENSE_COLUMNS = [
    "expense_id",
    "trip_id",
    "expense_date",
    "category",
    "amount",
    "description",
]
EXPENSE_CATEGORIES = ("식비", "숙박비", "교통비", "쇼핑비", "관광비", "기타")
PHOTO_COLUMNS = ("photo_id", "destination", "travel_date", "memo", "file_path")
SAMPLE_PHOTO_COLUMNS = (
    *PHOTO_COLUMNS,
    "trip_id",
    "data_type",
    "source_title",
    "source_url",
    "creator",
    "license",
    "license_url",
    "provider",
)
LOCATION_COLUMNS = ("trip_id", "latitude", "longitude")
SAMPLE_COORDINATES = {
    "제주도": (33.4996, 126.5312),
    "부산": (35.1796, 129.0756),
    "강릉": (37.7519, 128.8761),
    "속초": (38.2070, 128.5918),
    "경주": (35.8562, 129.2247),
    "전주": (35.8242, 127.1480),
    "여수": (34.7604, 127.6622),
    "도쿄": (35.6762, 139.6503),
    "홍콩": (22.3193, 114.1694),
    "타이베이": (25.0330, 121.5654),
    "방콕": (13.7563, 100.5018),
    "다낭": (16.0544, 108.2022),
    "파리": (48.8566, 2.3522),
    "로마": (41.9028, 12.4964),
}
TRIP_DATA_TYPES = ("user", "sample")
EXPENSE_DATA_TYPES = ("user", "sample")


def load_trips() -> pd.DataFrame:
    """사용자·샘플 CSV의 여행 기록을 합쳐 읽고 검증합니다."""
    trip_frames = []
    for file_path, data_type in (
        (DATA_FILE, "user"),
        (SAMPLE_TRIP_FILE, "sample"),
    ):
        if not file_path.exists():
            continue

        stored_trips = pd.read_csv(file_path, dtype=str, keep_default_na=False)
        expected_columns = TRIP_COLUMNS + (["data_type"] if data_type == "sample" else [])
        missing_columns = [
            column for column in expected_columns if column not in stored_trips.columns
        ]
        if missing_columns:
            raise ValueError(
                f"{file_path.name}에 필요한 열이 없습니다: {', '.join(missing_columns)}"
            )
        if data_type == "sample" and not stored_trips["data_type"].eq("sample").all():
            raise ValueError("샘플 여행 데이터에 샘플이 아닌 기록이 포함되어 있습니다.")
        stored_trips = stored_trips[TRIP_COLUMNS].copy()
        stored_trips["data_type"] = data_type
        trip_frames.append(stored_trips)

    if not trip_frames:
        return pd.DataFrame(columns=TRIP_COLUMNS + ["data_type"])

    trips = pd.concat(trip_frames, ignore_index=True)
    if trips["trip_id"].eq("").any() or trips["trip_id"].duplicated().any():
        raise ValueError("여행 ID가 비어 있거나 중복되어 있습니다.")

    for column in ("start_date", "end_date"):
        parsed_dates = pd.to_datetime(trips[column], format="%Y-%m-%d", errors="coerce")
        if parsed_dates.isna().any():
            raise ValueError(f"CSV의 {column} 날짜가 YYYY-MM-DD 형식이 아닙니다.")
        trips[column] = parsed_dates.dt.strftime("%Y-%m-%d")

    if (trips["start_date"] > trips["end_date"]).any():
        raise ValueError("CSV에 종료일이 시작일보다 빠른 여행 기록이 있습니다.")
    if not trips["trip_type"].isin(("국내", "해외")).all():
        raise ValueError("CSV의 여행 유형은 국내 또는 해외여야 합니다.")
    return trips


def save_trips(trips: pd.DataFrame) -> None:
    """사용자 여행과 샘플 여행을 각자의 CSV에 저장합니다."""
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    data_types = (
        trips["data_type"]
        if "data_type" in trips.columns
        else pd.Series("user", index=trips.index)
    )
    if not data_types.isin(TRIP_DATA_TYPES).all():
        raise ValueError("알 수 없는 여행 데이터 유형입니다.")

    trips.loc[data_types == "user", TRIP_COLUMNS].to_csv(
        DATA_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    sample_trips = trips.loc[data_types == "sample", TRIP_COLUMNS].copy()
    if not sample_trips.empty:
        sample_trips["data_type"] = "sample"
        sample_trips.to_csv(
            SAMPLE_TRIP_FILE,
            index=False,
            encoding="utf-8-sig",
        )


def load_expenses(trips: pd.DataFrame) -> pd.DataFrame:
    """사용자·샘플 지출 CSV를 합쳐 읽고 여행 연결을 검증합니다."""
    expense_frames = []
    for file_path, data_type in (
        (EXPENSE_FILE, "user"),
        (SAMPLE_EXPENSE_FILE, "sample"),
    ):
        if not file_path.exists():
            continue

        stored_expenses = pd.read_csv(file_path, dtype=str, keep_default_na=False)
        expected_columns = (
            EXPENSE_COLUMNS + ["data_type"] if data_type == "sample" else EXPENSE_COLUMNS
        )
        missing_columns = [
            column for column in expected_columns if column not in stored_expenses.columns
        ]
        if missing_columns:
            raise ValueError(
                f"{file_path.name}에 필요한 열이 없습니다: {', '.join(missing_columns)}"
            )
        if (
            data_type == "sample"
            and not stored_expenses["data_type"].eq("sample").all()
        ):
            raise ValueError("샘플 지출 데이터에 샘플이 아닌 내역이 포함되어 있습니다.")
        stored_expenses = stored_expenses[EXPENSE_COLUMNS].copy()
        stored_expenses["data_type"] = data_type
        expense_frames.append(stored_expenses)

    if not expense_frames:
        return pd.DataFrame(columns=EXPENSE_COLUMNS + ["data_type"])

    expenses = pd.concat(expense_frames, ignore_index=True)
    if expenses["expense_id"].eq("").any() or expenses["expense_id"].duplicated().any():
        raise ValueError("지출 ID가 비어 있거나 중복되어 있습니다.")
    if not expenses["trip_id"].isin(trips["trip_id"]).all():
        raise ValueError("지출 CSV에 등록되지 않은 여행 ID가 포함되어 있습니다.")
    if not expenses["category"].isin(EXPENSE_CATEGORIES).all():
        raise ValueError("지출 항목은 식비, 숙박비, 교통비, 쇼핑비, 기타 중 하나여야 합니다.")

    parsed_dates = pd.to_datetime(
        expenses["expense_date"],
        format="%Y-%m-%d",
        errors="coerce",
    )
    if parsed_dates.isna().any():
        raise ValueError("지출 날짜가 YYYY-MM-DD 형식이 아닙니다.")
    expenses["expense_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # CSV의 금액도 숫자만으로 이루어졌고 0보다 큰지 확인합니다.
    valid_amounts = expenses["amount"].str.fullmatch(r"\d+")
    if not valid_amounts.all() or any(
        int(amount) <= 0 for amount in expenses["amount"]
    ):
        raise ValueError("지출 금액은 0보다 큰 정수여야 합니다.")
    return expenses


def save_expenses(expenses: pd.DataFrame) -> None:
    """사용자 지출과 샘플 지출을 각자의 CSV에 저장합니다."""
    EXPENSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    data_types = (
        expenses["data_type"]
        if "data_type" in expenses.columns
        else pd.Series("user", index=expenses.index)
    )
    if not data_types.isin(EXPENSE_DATA_TYPES).all():
        raise ValueError("알 수 없는 지출 데이터 유형입니다.")

    expenses.loc[data_types == "user", EXPENSE_COLUMNS].to_csv(
        EXPENSE_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    sample_expenses = expenses.loc[data_types == "sample", EXPENSE_COLUMNS].copy()
    if not sample_expenses.empty:
        sample_expenses["data_type"] = "sample"
        sample_expenses.to_csv(
            SAMPLE_EXPENSE_FILE,
            index=False,
            encoding="utf-8-sig",
        )


def generate_sample_data(today: date | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """최근 10년에 반복 방문이 분산된 여행과 연결 지출을 생성합니다."""
    current_date = today or date.today()
    rng = random.Random(20261201)
    domestic_destinations = (
        ("제주도", "대한민국", "제주"),
        ("부산", "대한민국", "부산"),
        ("강릉", "대한민국", "강원"),
        ("속초", "대한민국", "강원"),
        ("경주", "대한민국", "경북"),
        ("전주", "대한민국", "전북"),
        ("여수", "대한민국", "전남"),
    )
    international_destinations = (
        ("도쿄", "일본", "간토"),
        ("홍콩", "홍콩", "홍콩섬"),
        ("타이베이", "대만", "타이베이"),
        ("방콕", "태국", "방콕"),
        ("다낭", "베트남", "중부"),
        ("파리", "프랑스", "일드프랑스"),
        ("로마", "이탈리아", "라치오"),
    )
    destination_visit_targets = {
        "국내": {
            "제주도": 9,
            "부산": 8,
            "강릉": 7,
            "속초": 6,
            "경주": 5,
            "전주": 2,
            "여수": 1,
        },
        "해외": {
            "도쿄": 6,
            "홍콩": 5,
            "타이베이": 4,
            "방콕": 3,
            "다낭": 3,
            "파리": 2,
            "로마": 1,
        },
    }
    memo_options = (
        "현지 음식을 맛보고 여유롭게 둘러본 여행.",
        "걷기 좋은 거리와 풍경이 기억에 남는 여행.",
        "새로운 문화를 경험하고 사진을 많이 남긴 여행.",
        "친구와 함께 즐거운 추억을 만든 여행.",
    )
    additional_memo_options = (
        "시장 골목을 천천히 걸으며 지역의 맛을 즐긴 여행.",
        "아침 일찍 나서 한적한 명소를 둘러본 여행.",
        "바다와 산책로를 따라 느긋하게 보낸 여행.",
        "현지 카페와 작은 가게를 찾아다닌 여행.",
        "박물관과 오래된 거리를 함께 둘러본 여행.",
        "일정에 여유를 두고 즉흥적으로 즐긴 여행.",
        "계절 풍경과 야경을 함께 만끽한 여행.",
        "기차와 대중교통을 타고 동네를 탐험한 여행.",
        "맛집을 찾아다니며 새로운 메뉴를 맛본 여행.",
        "익숙한 장소에서 새로운 코스를 발견한 여행.",
        "현지 축제와 문화를 가까이서 경험한 여행.",
        "사진을 남기며 천천히 휴식한 여행.",
    )
    expense_amounts = {
        "국내": {
            "교통비": (25000, 120000),
            "숙박비": (90000, 280000),
            "식비": (30000, 110000),
            "관광비": (10000, 70000),
            "쇼핑비": (10000, 90000),
        },
        "해외": {
            "교통비": (250000, 850000),
            "숙박비": (180000, 520000),
            "식비": (50000, 180000),
            "관광비": (30000, 150000),
            "쇼핑비": (20000, 180000),
        },
    }

    trip_rows = []
    expense_rows = []
    for year in range(current_date.year - 9, current_date.year + 1):
        for trip_index in range(2):
            trip_type = "국내" if trip_index == 0 else "해외"
            destination_pool = (
                domestic_destinations
                if trip_type == "국내"
                else international_destinations
            )
            destination, country, region = destination_pool[
                (year + trip_index) % len(destination_pool)
            ]
            duration = rng.randint(2, 5)
            year_start = date(year, 1, 1)
            year_end = min(date(year, 12, 31), current_date)
            available_days = (year_end - year_start).days - duration + 2
            if available_days <= 0:
                raise ValueError(f"{year}년 샘플 여행 날짜를 생성할 수 없습니다.")
            start_date = year_start + pd.Timedelta(
                days=rng.randint(0, available_days - 1)
            ).to_pytimedelta()
            end_date = start_date + pd.Timedelta(days=duration - 1).to_pytimedelta()
            trip_id = uuid5(
                NAMESPACE_URL,
                f"travel-log-sample-trip:{year}:{trip_index}",
            ).hex
            trip_rows.append(
                {
                    "trip_id": trip_id,
                    "destination": destination,
                    "country": country,
                    "region": region,
                    "start_date": start_date.isoformat(),
                    "end_date": end_date.isoformat(),
                    "trip_type": trip_type,
                    "memo": rng.choice(memo_options),
                    "data_type": "sample",
                }
            )

            for category, (minimum, maximum) in expense_amounts[trip_type].items():
                expense_id = uuid5(
                    NAMESPACE_URL,
                    f"travel-log-sample-expense:{year}:{trip_index}:{category}",
                ).hex
                expense_date = start_date + pd.Timedelta(
                    days=rng.randint(0, duration - 1)
                ).to_pytimedelta()
                expense_rows.append(
                    {
                        "expense_id": expense_id,
                        "trip_id": trip_id,
                        "expense_date": expense_date.isoformat(),
                        "category": category,
                        "amount": str(rng.randrange(minimum // 1000, maximum // 1000 + 1) * 1000),
                        "description": f"{destination} 여행 {category}",
                        "data_type": "sample",
                    }
                )

    seen_memos = {}
    for trip in trip_rows:
        destination_memos = seen_memos.setdefault(trip["destination"], set())
        if trip["memo"] in destination_memos:
            replacement_memos = [
                memo
                for memo in additional_memo_options
                if memo not in destination_memos
            ]
            if not replacement_memos:
                raise ValueError(
                    f"{trip['destination']} 샘플 메모를 다르게 생성할 수 없습니다."
                )
            trip["memo"] = replacement_memos[0]
        destination_memos.add(trip["memo"])

    years = list(range(current_date.year - 9, current_date.year + 1))
    yearly_trip_counts = {year: 2 for year in years}
    existing_destinations = {
        year: {
            trip["destination"]
            for trip in trip_rows
            if int(trip["start_date"][:4]) == year
        }
        for year in years
    }
    destination_counts = {
        destination: sum(
            trip["destination"] == destination for trip in trip_rows
        )
        for targets in destination_visit_targets.values()
        for destination in targets
    }
    additional_trips = []
    for trip_type, targets in destination_visit_targets.items():
        for destination, target_count in targets.items():
            remaining_visits = max(
                0,
                target_count - destination_counts[destination],
            )

            available_years = [
                year for year in years if destination not in existing_destinations[year]
            ]
            for _ in range(remaining_visits):
                if not available_years:
                    raise ValueError(f"{destination} 샘플 방문 연도를 배정할 수 없습니다.")
                year_order = years[(len(additional_trips) % len(years)) :] + years[
                    : (len(additional_trips) % len(years))
                ]
                year_rank = {year: index for index, year in enumerate(year_order)}
                year = min(
                    available_years,
                    key=lambda candidate: (
                        yearly_trip_counts[candidate],
                        year_rank[candidate],
                    ),
                )
                available_years.remove(year)
                existing_destinations[year].add(destination)
                trip_index = yearly_trip_counts[year]
                yearly_trip_counts[year] += 1
                additional_trips.append(
                    (year, trip_index, trip_type, destination)
                )

    additional_rng = random.Random(20261202)
    destination_details = {
        destination: details
        for details in (*domestic_destinations, *international_destinations)
        for destination in (details[0],)
    }
    used_memos = {
        destination: {
            trip["memo"]
            for trip in trip_rows
            if trip["destination"] == destination
        }
        for destination in destination_counts
    }
    used_amounts = {}
    for expense in expense_rows:
        trip_destination = next(
            trip["destination"]
            for trip in trip_rows
            if trip["trip_id"] == expense["trip_id"]
        )
        used_amounts.setdefault(
            (trip_destination, expense["category"]),
            set(),
        ).add(int(expense["amount"]))

    for year, trip_index, trip_type, destination in additional_trips:
        _, country, region = destination_details[destination]
        duration = additional_rng.randint(2, 5)
        year_start = date(year, 1, 1)
        year_end = min(date(year, 12, 31), current_date)
        available_days = (year_end - year_start).days - duration + 2
        if available_days <= 0:
            raise ValueError(f"{year}년 샘플 여행 날짜를 생성할 수 없습니다.")
        start_date = year_start + pd.Timedelta(
            days=additional_rng.randint(0, available_days - 1)
        ).to_pytimedelta()
        end_date = start_date + pd.Timedelta(days=duration - 1).to_pytimedelta()
        memo_choices = [
            memo
            for memo in additional_memo_options
            if memo not in used_memos[destination]
        ]
        if not memo_choices:
            raise ValueError(f"{destination} 샘플 메모를 다르게 생성할 수 없습니다.")
        memo = additional_rng.choice(memo_choices)
        used_memos[destination].add(memo)
        trip_id = uuid5(
            NAMESPACE_URL,
            f"travel-log-sample-trip:{year}:{trip_index}",
        ).hex
        trip_rows.append(
            {
                "trip_id": trip_id,
                "destination": destination,
                "country": country,
                "region": region,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "trip_type": trip_type,
                "memo": memo,
                "data_type": "sample",
            }
        )

        for category, (minimum, maximum) in expense_amounts[trip_type].items():
            used_category_amounts = used_amounts.setdefault(
                (destination, category),
                set(),
            )
            amount = additional_rng.randrange(
                minimum // 1000,
                maximum // 1000 + 1,
            ) * 1000
            while amount in used_category_amounts:
                amount = additional_rng.randrange(
                    minimum // 1000,
                    maximum // 1000 + 1,
                ) * 1000
            used_category_amounts.add(amount)
            expense_id = uuid5(
                NAMESPACE_URL,
                f"travel-log-sample-expense:{year}:{trip_index}:{category}",
            ).hex
            expense_date = start_date + pd.Timedelta(
                days=additional_rng.randint(0, duration - 1)
            ).to_pytimedelta()
            expense_rows.append(
                {
                    "expense_id": expense_id,
                    "trip_id": trip_id,
                    "expense_date": expense_date.isoformat(),
                    "category": category,
                    "amount": str(amount),
                    "description": f"{destination} 여행 {category}",
                    "data_type": "sample",
                }
            )

    return pd.DataFrame(trip_rows), pd.DataFrame(expense_rows)


def create_sample_data(today: date | None = None) -> tuple[int, int]:
    """샘플 CSV가 없을 때만 두 파일을 함께 생성해 중복을 방지합니다."""
    if (
        SAMPLE_TRIP_FILE.exists()
        or SAMPLE_EXPENSE_FILE.exists()
        or SAMPLE_LOCATION_FILE.exists()
        or SAMPLE_PHOTO_FILE.exists()
    ):
        raise FileExistsError("샘플 데이터 파일이 이미 있어 중복 생성을 중단했습니다.")

    sample_trips, sample_expenses = generate_sample_data(today)
    SAMPLE_TRIP_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        sample_trips.to_csv(SAMPLE_TRIP_FILE, index=False, encoding="utf-8-sig")
        sample_expenses.to_csv(
            SAMPLE_EXPENSE_FILE,
            index=False,
            encoding="utf-8-sig",
        )
    except OSError:
        SAMPLE_TRIP_FILE.unlink(missing_ok=True)
        SAMPLE_EXPENSE_FILE.unlink(missing_ok=True)
        raise
    return len(sample_trips), len(sample_expenses)


def delete_sample_data() -> None:
    """샘플 여행·경비·좌표·사진만 지우고 실패하면 기존 데이터를 복원합니다."""
    sample_files = (
        SAMPLE_TRIP_FILE,
        SAMPLE_EXPENSE_FILE,
        SAMPLE_LOCATION_FILE,
    )
    if SAMPLE_PHOTO_FILE.exists():
        sample_photos = pd.read_csv(
            SAMPLE_PHOTO_FILE,
            dtype=str,
            keep_default_na=False,
        )
        missing_columns = [
            column for column in SAMPLE_PHOTO_COLUMNS if column not in sample_photos.columns
        ]
        if missing_columns:
            raise ValueError(
                f"{SAMPLE_PHOTO_FILE.name}에 필요한 열이 없습니다: "
                f"{', '.join(missing_columns)}"
            )
        if not sample_photos["data_type"].eq("sample").all():
            raise ValueError("샘플 사진 파일에 샘플이 아닌 사진이 포함되어 있습니다.")
        sample_photo_paths = [
            resolve_photo_path(file_path, "sample")
            for file_path in sample_photos["file_path"]
        ]
        sample_files = (*sample_files, SAMPLE_PHOTO_FILE, *sample_photo_paths)
    backups = {
        file_path: file_path.read_bytes() if file_path.exists() else None
        for file_path in sample_files
    }
    try:
        for file_path in sample_files:
            file_path.unlink(missing_ok=True)
    except OSError:
        for file_path, content in backups.items():
            if content is not None and not file_path.exists():
                file_path.write_bytes(content)
        raise


def load_trip_locations(trips: pd.DataFrame) -> pd.DataFrame:
    """실제 여행 좌표와 명시적으로 알려진 샘플 좌표를 분리해 읽습니다."""
    location_frames = []
    user_trip_ids = set(trips.loc[trips["data_type"] == "user", "trip_id"])
    sample_trips = trips[trips["data_type"] == "sample"]

    if USER_LOCATION_FILE.exists():
        user_locations = pd.read_csv(
            USER_LOCATION_FILE,
            dtype=str,
            keep_default_na=False,
        )
        missing_columns = [
            column for column in LOCATION_COLUMNS if column not in user_locations.columns
        ]
        if missing_columns:
            raise ValueError(
                f"{USER_LOCATION_FILE.name}에 필요한 열이 없습니다: "
                f"{', '.join(missing_columns)}"
            )
        user_locations = user_locations[list(LOCATION_COLUMNS)].copy()
        if (
            user_locations["trip_id"].eq("").any()
            or user_locations["trip_id"].duplicated().any()
        ):
            raise ValueError("실제 여행 좌표 ID가 비어 있거나 중복되어 있습니다.")
        if not user_locations["trip_id"].isin(user_trip_ids).all():
            raise ValueError("실제 여행 좌표 파일에 등록되지 않은 여행 ID가 있습니다.")
        location_frames.append(user_locations.assign(data_type="user"))

    if SAMPLE_LOCATION_FILE.exists():
        sample_locations = pd.read_csv(
            SAMPLE_LOCATION_FILE,
            dtype=str,
            keep_default_na=False,
        )
        expected_columns = list(LOCATION_COLUMNS) + ["data_type"]
        missing_columns = [
            column for column in expected_columns if column not in sample_locations.columns
        ]
        if missing_columns:
            raise ValueError(
                f"{SAMPLE_LOCATION_FILE.name}에 필요한 열이 없습니다: "
                f"{', '.join(missing_columns)}"
            )
        if not sample_locations["data_type"].eq("sample").all():
            raise ValueError("샘플 좌표 파일에 샘플이 아닌 위치가 포함되어 있습니다.")
        sample_locations = sample_locations[list(LOCATION_COLUMNS)].copy()
        if (
            sample_locations["trip_id"].eq("").any()
            or sample_locations["trip_id"].duplicated().any()
        ):
            raise ValueError("샘플 여행 좌표 ID가 비어 있거나 중복되어 있습니다.")
        if not sample_locations["trip_id"].isin(sample_trips["trip_id"]).all():
            raise ValueError("샘플 좌표 파일에 등록되지 않은 샘플 여행 ID가 있습니다.")
        sample_locations = sample_locations.assign(data_type="sample")
    else:
        sample_locations = pd.DataFrame(columns=list(LOCATION_COLUMNS) + ["data_type"])

    saved_sample_ids = set(sample_locations["trip_id"])
    missing_sample_locations = sample_trips[
        ~sample_trips["trip_id"].isin(saved_sample_ids)
        & sample_trips["destination"].isin(SAMPLE_COORDINATES)
    ]
    if not missing_sample_locations.empty:
        generated_locations = pd.DataFrame(
            [
                {
                    "trip_id": trip["trip_id"],
                    "latitude": str(SAMPLE_COORDINATES[trip["destination"]][0]),
                    "longitude": str(SAMPLE_COORDINATES[trip["destination"]][1]),
                    "data_type": "sample",
                }
                for _, trip in missing_sample_locations.iterrows()
            ]
        )
        sample_locations = pd.concat(
            [sample_locations, generated_locations],
            ignore_index=True,
        )
        SAMPLE_LOCATION_FILE.parent.mkdir(parents=True, exist_ok=True)
        sample_locations.to_csv(
            SAMPLE_LOCATION_FILE,
            index=False,
            encoding="utf-8-sig",
        )

    if not sample_locations.empty:
        location_frames.append(sample_locations)

    if not location_frames:
        return pd.DataFrame(columns=list(LOCATION_COLUMNS) + ["data_type"])

    locations = pd.concat(location_frames, ignore_index=True)
    if locations["trip_id"].duplicated().any():
        raise ValueError("여행 좌표 ID가 사용자·샘플 데이터 간 중복되어 있습니다.")
    for column, minimum, maximum, label in (
        ("latitude", -90, 90, "위도"),
        ("longitude", -180, 180, "경도"),
    ):
        numeric_values = pd.to_numeric(locations[column], errors="coerce")
        if numeric_values.isna().any() or not numeric_values.between(
            minimum,
            maximum,
        ).all():
            raise ValueError(f"여행 좌표의 {label} 값이 올바르지 않습니다.")
        locations[column] = numeric_values
    return locations


def save_user_locations(locations: pd.DataFrame) -> None:
    """사용자가 지정한 좌표만 실제 여행 좌표 CSV에 저장합니다."""
    USER_LOCATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    user_locations = locations.loc[
        locations["data_type"] == "user",
        list(LOCATION_COLUMNS),
    ]
    temporary_file = USER_LOCATION_FILE.with_name(
        f".{USER_LOCATION_FILE.name}.{uuid4().hex}.tmp"
    )
    try:
        user_locations.to_csv(
            temporary_file,
            index=False,
            encoding="utf-8-sig",
        )
        temporary_file.replace(USER_LOCATION_FILE)
    finally:
        temporary_file.unlink(missing_ok=True)


def resolve_photo_path(file_path: str, data_type: str = "user") -> Path:
    """사진 경로가 실제 또는 샘플 사진 전용 폴더 안에 있는지 확인합니다."""
    relative_path = Path(file_path)
    if relative_path.is_absolute():
        raise ValueError("사진 파일 경로는 프로젝트 내부 상대 경로여야 합니다.")

    if data_type == "user":
        photo_directory = PHOTO_DIR
    elif data_type == "sample":
        photo_directory = SAMPLE_PHOTO_DIR
    else:
        raise ValueError("알 수 없는 사진 데이터 유형입니다.")

    resolved_path = (PROJECT_DIR / relative_path).resolve()
    if resolved_path.parent != photo_directory.resolve():
        raise ValueError("사진 파일 경로가 사진 보관 폴더를 벗어났습니다.")
    if resolved_path.suffix.lower().lstrip(".") not in PHOTO_EXTENSIONS:
        raise ValueError("지원하지 않는 사진 파일 형식입니다.")
    return resolved_path


def delete_sample_photos() -> None:
    """샘플 사진 파일과 인덱스만 지우고 실패 시 기존 샘플을 복원합니다."""
    if not SAMPLE_PHOTO_FILE.exists():
        return

    sample_photos = pd.read_csv(
        SAMPLE_PHOTO_FILE,
        dtype=str,
        keep_default_na=False,
    )
    missing_columns = [
        column for column in SAMPLE_PHOTO_COLUMNS if column not in sample_photos.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{SAMPLE_PHOTO_FILE.name}에 필요한 열이 없습니다: "
            f"{', '.join(missing_columns)}"
        )
    if not sample_photos["data_type"].eq("sample").all():
        raise ValueError("샘플 사진 파일에 샘플이 아닌 사진이 포함되어 있습니다.")

    photo_paths = [
        resolve_photo_path(file_path, "sample")
        for file_path in sample_photos["file_path"]
    ]
    original_csv = SAMPLE_PHOTO_FILE.read_bytes()
    original_photos = {
        photo_path: photo_path.read_bytes()
        for photo_path in photo_paths
        if photo_path.exists()
    }
    try:
        for photo_path in photo_paths:
            photo_path.unlink(missing_ok=True)
        SAMPLE_PHOTO_FILE.unlink()
    except OSError:
        for photo_path, content in original_photos.items():
            if not photo_path.exists():
                photo_path.write_bytes(content)
        if not SAMPLE_PHOTO_FILE.exists():
            SAMPLE_PHOTO_FILE.write_bytes(original_csv)
        raise


def load_photos(trips: pd.DataFrame) -> pd.DataFrame:
    """사용자·샘플 사진 인덱스를 분리해 읽고 샘플 여행 연결을 확인합니다."""
    user_photos = pd.DataFrame(columns=SAMPLE_PHOTO_COLUMNS)
    if PHOTO_FILE.exists():
        user_photos = pd.read_csv(PHOTO_FILE, dtype=str, keep_default_na=False)
        missing_columns = [
            column for column in PHOTO_COLUMNS if column not in user_photos.columns
        ]
        if missing_columns:
            raise ValueError(
                f"{PHOTO_FILE.name}에 필요한 열이 없습니다: {', '.join(missing_columns)}"
            )
        user_photos = user_photos[list(PHOTO_COLUMNS)].copy()
        user_photos["trip_id"] = ""
        user_photos["data_type"] = "user"
        for column in ("source_title", "source_url", "creator", "license", "license_url", "provider"):
            user_photos[column] = ""

    sample_photos = pd.DataFrame(columns=SAMPLE_PHOTO_COLUMNS)
    if SAMPLE_PHOTO_FILE.exists():
        sample_photos = pd.read_csv(
            SAMPLE_PHOTO_FILE,
            dtype=str,
            keep_default_na=False,
        )
        missing_columns = [
            column for column in SAMPLE_PHOTO_COLUMNS if column not in sample_photos.columns
        ]
        if missing_columns:
            raise ValueError(
                f"{SAMPLE_PHOTO_FILE.name}에 필요한 열이 없습니다: "
                f"{', '.join(missing_columns)}"
            )
        if not sample_photos["data_type"].eq("sample").all():
            raise ValueError("샘플 사진 파일에 샘플이 아닌 사진이 포함되어 있습니다.")
        sample_trips = trips[trips["data_type"] == "sample"].set_index("trip_id")
        if not sample_photos["trip_id"].isin(sample_trips.index).all():
            raise ValueError("샘플 사진에 등록되지 않은 샘플 여행 ID가 포함되어 있습니다.")
        if (
            sample_photos["destination"]
            != sample_photos["trip_id"].map(sample_trips["destination"])
        ).any():
            raise ValueError("샘플 사진의 여행지가 연결된 샘플 여행과 다릅니다.")
        if (
            sample_photos["source_title"].str.strip().eq("").any()
            or sample_photos["creator"].str.strip().eq("").any()
            or sample_photos["license"].str.strip().eq("").any()
            or sample_photos["provider"].str.strip().eq("").any()
        ):
            raise ValueError("샘플 사진의 제목, 저작자, 라이선스, 출처가 필요합니다.")
        if (
            sample_photos["source_url"].str.startswith("https://").eq(False).any()
            or sample_photos["license_url"].str.startswith("https://").eq(False).any()
        ):
            raise ValueError("샘플 사진의 출처와 라이선스는 HTTPS 주소여야 합니다.")

    photos = pd.concat(
        [user_photos, sample_photos[list(SAMPLE_PHOTO_COLUMNS)]],
        ignore_index=True,
    )
    if photos["photo_id"].eq("").any() or photos["photo_id"].duplicated().any():
        raise ValueError("사진 ID가 비어 있거나 중복되어 있습니다.")
    if photos["destination"].str.strip().eq("").any():
        raise ValueError("사진첩 CSV에 여행지가 비어 있는 항목이 있습니다.")

    parsed_dates = pd.to_datetime(
        photos["travel_date"],
        format="%Y-%m-%d",
        errors="coerce",
    )
    if parsed_dates.isna().any():
        raise ValueError("사진 날짜가 YYYY-MM-DD 형식이 아닙니다.")
    photos["travel_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    sample_photos = photos[photos["data_type"] == "sample"].merge(
        trips.loc[
            trips["data_type"] == "sample",
            ["trip_id", "start_date", "end_date"],
        ],
        on="trip_id",
        how="left",
        validate="many_to_one",
    )
    if (
        (sample_photos["travel_date"] < sample_photos["start_date"])
        | (sample_photos["travel_date"] > sample_photos["end_date"])
    ).any():
        raise ValueError("샘플 사진 날짜가 연결된 여행 기간을 벗어났습니다.")
    for _, photo in photos.iterrows():
        resolve_photo_path(photo["file_path"], photo["data_type"])
    return photos


def save_photos(photos: pd.DataFrame) -> None:
    """사용자 업로드 사진 정보만 기존 사진 CSV에 저장합니다."""
    PHOTO_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = PHOTO_FILE.with_name(
        f".{PHOTO_FILE.name}.{uuid4().hex}.tmp"
    )
    try:
        user_photos = photos[photos["data_type"] == "user"]
        user_photos[list(PHOTO_COLUMNS)].to_csv(
            temporary_file,
            index=False,
            encoding="utf-8-sig",
        )
        temporary_file.replace(PHOTO_FILE)
    finally:
        temporary_file.unlink(missing_ok=True)


def parse_expense_amount(value: str) -> int | None:
    """숫자 또는 올바른 천 단위 쉼표 형식의 금액을 정수로 변환합니다."""
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)", value):
        return None

    try:
        amount = int(value.replace(",", ""))
    except ValueError:
        return None
    return amount if amount > 0 else None


st.set_page_config(
    page_title="TRAVEL LOG",
    page_icon="✈️",
    layout="wide",
)

px.defaults.color_discrete_sequence = ["#5AA9D6", "#18324B", "#85C7E8", "#D6A75D"]
travel_plotly_template = deepcopy(pio.templates["plotly_white"])
travel_plotly_template.layout.update(
    font={"size": 16, "color": "#263746"},
    legend={
        "font": {"size": 14},
        "orientation": "h",
        "x": 0.5,
        "xanchor": "center",
        "y": -0.25,
        "yanchor": "top",
    },
    margin={"l": 50, "r": 35, "t": 75, "b": 150},
)
px.defaults.template = travel_plotly_template

st.markdown(
    """
    <style>
    :root {
        --travel-ivory: #f7f5ef;
        --travel-paper: #fffefa;
        --travel-navy: #18324b;
        --travel-sky: #5aa9d6;
        --travel-sky-light: #e8f4fa;
        --travel-ink: #263746;
        --travel-muted: #71808b;
        --travel-line: #e7e5df;
 }

    [data-testid="stAppViewContainer"] {
        background: var(--travel-ivory);
        color: var(--travel-ink);
    }

    [data-testid="stHeader"] {
        background: rgba(247, 245, 239, 0.92);
    }

    .block-container {
        max-width: 1440px;
        padding: 2rem clamp(1rem, 4vw, 3.5rem) 4rem;
    }

    [data-testid="stSidebar"] {
        background: var(--travel-navy);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #eaf3f8;
    }

    .sidebar-brand {
        color: #fffefa;
        font-size: 1.35rem;
        font-weight: 750;
        letter-spacing: 0.08em;
        padding: 0.75rem 0 0.25rem;
    }

    .sidebar-link {
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 0.8rem;
        color: #edf6fb !important;
        display: block;
        font-size: 0.95rem;
        margin: 0.45rem 0;
        padding: 0.75rem 0.85rem;
        text-decoration: none !important;
        transition: background 160ms ease, border-color 160ms ease;
    }

    .sidebar-link:hover {
        background: rgba(90, 169, 214, 0.22);
        border-color: rgba(160, 218, 246, 0.65);
    }

    div[class*="st-key-travel-photo-card-"] {
        height: 600px;
        overflow-y: auto;
    }

    .travel-hero {
        background: linear-gradient(120deg, #18324b 0%, #285c7d 62%, #5aa9d6 100%);
        border-radius: 1.35rem;
        color: #fffefa;
        margin: 0.4rem 0 1.5rem;
        padding: clamp(1.5rem, 4vw, 3rem);
    }

    .travel-hero-logo {
        font-size: clamp(1.7rem, 4vw, 2.45rem);
        font-weight: 800;
        letter-spacing: 0.08em;
        margin: 0;
    }

    .travel-hero-copy {
        color: #e4f2f9;
        font-size: 1.05rem;
        margin: 0.6rem 0 0;
    }

    h1, h2, h3 {
        color: var(--travel-navy);
        letter-spacing: -0.025em;
    }

    [data-testid="stMetric"] {
        background: var(--travel-paper);
        border: 1px solid var(--travel-line);
        border-radius: 1rem;
        box-shadow: 0 5px 18px rgba(24, 50, 75, 0.045);
        padding: 1rem 1.1rem;
    }

    [data-testid="stMetricLabel"] {
        color: var(--travel-muted);
    }

    [data-testid="stMetricValue"] {
        color: var(--travel-navy);
        font-weight: 750;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--travel-paper);
        border-color: var(--travel-line);
        border-radius: 1rem;
        box-shadow: 0 5px 18px rgba(24, 50, 75, 0.04);
        padding: 0.45rem;
    }

    [data-testid="stExpander"] {
        background: var(--travel-paper);
        border: 1px solid var(--travel-line);
        border-radius: 1rem;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        border-radius: 0.7rem;
    }

    [data-testid="stBaseButton-secondary"] button,
    [data-testid="stFormSubmitButton"] button,
    [data-testid="stButton"] button {
        border-radius: 0.75rem;
        font-weight: 650;
        min-height: 2.8rem;
        transition: transform 140ms ease, box-shadow 140ms ease;
    }

    [data-testid="stFormSubmitButton"] button,
    [data-testid="stButton"] button[kind="primary"] {
        background: var(--travel-navy);
        border-color: var(--travel-navy);
        color: white;
    }

    [data-testid="stBaseButton-secondary"] button:hover,
    [data-testid="stFormSubmitButton"] button:hover,
    [data-testid="stButton"] button:hover {
        box-shadow: 0 5px 14px rgba(24, 50, 75, 0.14);
        transform: translateY(-1px);
    }

    [data-testid="stDataFrame"],
    [data-testid="stPlotlyChart"] {
        background: var(--travel-paper);
        border: 1px solid var(--travel-line);
        border-radius: 1rem;
        overflow: hidden;
        padding: 0.5rem;
    }

    [data-testid="stDivider"] {
        border-color: var(--travel-line);
        margin: 2rem 0;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 1rem 0.85rem 2.5rem;
        }

        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
        }

        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }

        .travel-hero {
            border-radius: 1rem;
        }

        [data-testid="stMetric"] {
            padding: 0.8rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="sidebar-brand">✈ TRAVEL LOG</div>', unsafe_allow_html=True)
    st.caption("나만의 여행을 차곡차곡")
    st.markdown("---")
    st.caption("빠른 메뉴")
    st.markdown(
        """
        <a class="sidebar-link" href="#travel-statistics">📊 여행 통계</a>
        <a class="sidebar-link" href="#trip-management">🧳 여행 기록</a>
        <a class="sidebar-link" href="#trip-map">🌍 여행 지도</a>
        <a class="sidebar-link" href="#expense-management">💳 지출 관리</a>
        <a class="sidebar-link" href="#regional-comparison">🗺️ 지역별 비교</a>
        <a class="sidebar-link" href="#travel-album">📷 여행 사진첩</a>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("기록은 CSV 파일에 안전하게 저장됩니다.")

st.markdown(
    """
    <div class="travel-hero">
        <p class="travel-hero-logo">✈ TRAVEL LOG</p>
        <p class="travel-hero-copy">여행의 순간과 경비를, 나만의 플래너에 담아보세요.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    trips = load_trips()
except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
    st.error(f"여행 기록 파일을 읽을 수 없습니다: {error}")
    st.stop()

try:
    expenses = load_expenses(trips)
except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
    st.error(f"지출 기록 파일을 읽을 수 없습니다: {error}")
    st.stop()

try:
    photos = load_photos(trips)
except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
    st.error(f"사진첩 파일을 읽을 수 없습니다: {error}")
    st.stop()

try:
    trip_locations = load_trip_locations(trips)
except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
    st.error(f"여행 위치 파일을 읽을 수 없습니다: {error}")
    st.stop()

user_trip_count = int((trips["data_type"] == "user").sum())
sample_trip_count = int((trips["data_type"] == "sample").sum())
sample_expense_count = int((expenses["data_type"] == "sample").sum())

st.markdown('<div id="travel-statistics"></div>', unsafe_allow_html=True)
st.divider()
st.header("📊 여행 기록 통계")
st.caption("실제 여행 기록과 가상 샘플 데이터를 구분해 여행을 분석합니다.")

sample_notice = st.session_state.pop("sample_data_notice", None)
if sample_notice:
    st.success(sample_notice)

with st.expander("가상 샘플 데이터 관리", expanded=False):
    if sample_trip_count:
        st.caption(
            f"현재 가상 샘플: 여행 {sample_trip_count}건 · "
            f"지출 {sample_expense_count}건"
        )
    elif any(
        file_path.exists()
        for file_path in (
            SAMPLE_TRIP_FILE,
            SAMPLE_EXPENSE_FILE,
            SAMPLE_LOCATION_FILE,
            SAMPLE_PHOTO_FILE,
        )
    ):
        st.warning("샘플 CSV가 일부만 존재합니다. 생성 버튼은 중복 방지를 위해 잠겨 있습니다.")
    else:
        st.caption(
            "샘플 데이터가 없습니다. 생성하면 최근 10년에 국내·해외 여행이 "
            "분산되며, 주요 여행지를 반복 방문합니다."
        )

    generate_samples_col, clear_samples_col = st.columns(2)
    with generate_samples_col:
        if st.button(
            "최근 10년 샘플 데이터 생성",
            disabled=any(
                file_path.exists()
                for file_path in (
                    SAMPLE_TRIP_FILE,
                    SAMPLE_EXPENSE_FILE,
                    SAMPLE_PHOTO_FILE,
                )
            ),
            width="stretch",
        ):
            try:
                created_trips, created_expenses = create_sample_data()
                st.session_state["sample_data_notice"] = (
                    f"가상 샘플 여행 {created_trips}건과 "
                    f"연결 지출 {created_expenses}건을 생성했습니다."
                )
                st.rerun()
            except (OSError, ValueError) as error:
                st.error(f"샘플 데이터를 생성하지 못했습니다: {error}")
    with clear_samples_col:
        confirm_sample_delete = st.checkbox(
            "가상 샘플 데이터만 삭제합니다",
            key="confirm_sample_data_delete",
            disabled=not any(
                file_path.exists()
                for file_path in (
                    SAMPLE_TRIP_FILE,
                    SAMPLE_EXPENSE_FILE,
                    SAMPLE_LOCATION_FILE,
                    SAMPLE_PHOTO_FILE,
                )
            ),
        )
        if st.button(
            "샘플 데이터 초기화",
            disabled=not confirm_sample_delete,
            width="stretch",
        ):
            try:
                delete_sample_data()
                st.session_state.pop("editing_trip_id", None)
                st.session_state.pop("editing_expense_id", None)
                st.session_state.pop("expense_trip_selector", None)
                st.session_state.pop("confirm_sample_data_delete", None)
                st.session_state["sample_data_notice"] = (
                    "가상 샘플 데이터만 삭제했습니다. 실제 여행과 지출 데이터는 유지됩니다."
                )
                st.rerun()
            except (OSError, ValueError) as error:
                st.error(f"샘플 데이터를 삭제하지 못했습니다: {error}")

statistics_scope = st.selectbox(
    "통계에 포함할 데이터",
    options=("전체 (실제 + 샘플)", "실제 여행 기록만", "가상 샘플만"),
    key="statistics_scope",
)
if statistics_scope == "실제 여행 기록만":
    statistics_trips = trips[trips["data_type"] == "user"].copy()
elif statistics_scope == "가상 샘플만":
    statistics_trips = trips[trips["data_type"] == "sample"].copy()
else:
    statistics_trips = trips.copy()
statistics_expenses = expenses[
    expenses["trip_id"].isin(statistics_trips["trip_id"])
].copy()

total_expenses = sum(int(amount) for amount in statistics_expenses["amount"])
if statistics_trips.empty:
    total_trip_days = 0
    most_visited_region = "없음"
else:
    trip_durations = (
        pd.to_datetime(statistics_trips["end_date"])
        - pd.to_datetime(statistics_trips["start_date"])
    ).dt.days + 1
    total_trip_days = int(trip_durations.sum())
    region_visits = statistics_trips["region"].value_counts()
    most_visited_regions = sorted(
        region_visits[region_visits == region_visits.max()].index.tolist()
    )
    most_visited_region = " · ".join(most_visited_regions)

domestic_trip_count = int((statistics_trips["trip_type"] == "국내").sum())
international_trip_count = int((statistics_trips["trip_type"] == "해외").sum())

summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
with summary_col1:
    st.metric("총 여행 횟수", f"{len(statistics_trips)}회")
with summary_col2:
    st.metric("누적 여행 경비", f"{total_expenses:,}원")
with summary_col3:
    st.metric("총 여행 일수", f"{total_trip_days}일")
with summary_col4:
    st.metric("가장 많이 방문한 지역", most_visited_region)
st.caption(
    f"통계 범위: {statistics_scope} · 전체 데이터에는 실제 여행 "
    f"{user_trip_count}건, 가상 샘플 {sample_trip_count}건이 있습니다."
)

type_col1, type_col2 = st.columns(2)
with type_col1:
    st.metric("국내 여행", f"{domestic_trip_count}회")
with type_col2:
    st.metric("해외 여행", f"{international_trip_count}회")
if len(statistics_trips):
    domestic_ratio = domestic_trip_count / len(statistics_trips) * 100
    international_ratio = international_trip_count / len(statistics_trips) * 100
    st.caption(
        f"국내·해외 여행 비율: 국내 {domestic_ratio:.1f}% · "
        f"해외 {international_ratio:.1f}%"
    )

if statistics_trips.empty:
    st.info("통계를 표시할 여행 기록이 없습니다. 여행을 등록하면 통계가 자동으로 업데이트됩니다.")
else:
    st.subheader("여행 유형별 횟수")
    trip_type_summary = (
        statistics_trips.groupby("trip_type")
        .size()
        .reindex(["국내", "해외"], fill_value=0)
        .rename_axis("여행 유형")
        .rename("여행 횟수")
        .reset_index()
    )
    trip_type_chart = px.bar(
        trip_type_summary,
        x="여행 유형",
        y="여행 횟수",
        color="여행 유형",
        text="여행 횟수",
        color_discrete_map={"국내": "#2563EB", "해외": "#E11D48"},
    )
    trip_type_chart.update_traces(textposition="outside")
    trip_type_chart.update_layout(
        showlegend=False,
        xaxis_title="여행 유형",
        yaxis_title="여행 횟수",
    )
    st.plotly_chart(trip_type_chart, use_container_width=True)
    st.subheader("국내·해외 여행 비율")
    trip_type_ratio_chart = px.pie(
        trip_type_summary[trip_type_summary["여행 횟수"] > 0],
        names="여행 유형",
        values="여행 횟수",
        hole=0.35,
        color_discrete_sequence=["#5AA9D6", "#18324B"],
    )
    trip_type_ratio_chart.update_traces(
        texttemplate="%{label}<br>%{percent}",
        hovertemplate="%{label}: %{value}회 (%{percent})<extra></extra>",
    )
    st.plotly_chart(trip_type_ratio_chart, use_container_width=True)

    st.subheader("지출 항목별 금액과 비율")
    category_totals = (
        statistics_expenses.assign(amount_numeric=statistics_expenses["amount"].map(int))
        .groupby("category")["amount_numeric"]
        .sum()
        .reindex(EXPENSE_CATEGORIES, fill_value=0)
    )
    category_total_amount = int(category_totals.sum())
    category_summary = pd.DataFrame(
        {
            "지출 항목": list(EXPENSE_CATEGORIES),
            "총액": [int(amount) for amount in category_totals],
            "비율": [
                amount / category_total_amount * 100 if category_total_amount else 0
                for amount in category_totals
            ],
        }
    )
    category_display = category_summary.copy()
    category_display["총액"] = category_display["총액"].map(
        lambda amount: f"{amount:,}원"
    )
    category_display["비율"] = category_display["비율"].map(
        lambda percentage: f"{percentage:.1f}%"
    )
    category_col, category_chart_col = st.columns(2)
    with category_col:
        st.dataframe(category_display, width="stretch", hide_index=True)
    with category_chart_col:
        if category_total_amount == 0:
            st.info("등록된 지출이 없어 항목별 비율 그래프를 표시할 수 없습니다.")
        else:
            category_chart = px.pie(
                category_summary[category_summary["총액"] > 0],
                names="지출 항목",
                values="총액",
                hole=0.35,
            )
            category_chart.update_traces(
                texttemplate="%{label}<br>%{percent}",
                hovertemplate="%{label}<br>%{value:,.0f}원 (%{percent})<extra></extra>",
            )
            st.plotly_chart(category_chart, use_container_width=True)

    st.subheader("월별 여행 및 지출 분석")
    trip_months = pd.to_datetime(statistics_trips["start_date"]).dt.to_period("M")
    expense_months = (
        pd.to_datetime(statistics_expenses["expense_date"]).dt.to_period("M")
        if not statistics_expenses.empty
        else pd.Series(dtype="period[M]")
    )
    first_month = min(
        [*trip_months.tolist(), *expense_months.tolist()]
    )
    last_month = max(
        [*trip_months.tolist(), *expense_months.tolist()]
    )
    all_months = pd.period_range(first_month, last_month, freq="M")

    # 여행 횟수는 시작 월 기준, 지출은 실제 지출 날짜 기준으로 월별 합계를 냅니다.
    monthly_trip_counts = trip_months.value_counts().reindex(all_months, fill_value=0)
    monthly_expense_totals = (
        statistics_expenses.assign(
            month=pd.to_datetime(statistics_expenses["expense_date"]).dt.to_period("M"),
            amount_numeric=statistics_expenses["amount"].map(int),
        )
        .groupby("month")["amount_numeric"]
        .sum()
        .reindex(all_months, fill_value=0)
        if not statistics_expenses.empty
        else pd.Series(0, index=all_months, dtype="int64")
    )
    monthly_summary = pd.DataFrame(
        {
            "월": all_months.astype(str),
            "여행 횟수": monthly_trip_counts.to_numpy(),
            "지출 금액": monthly_expense_totals.to_numpy(),
        }
    )
    monthly_display = (
        monthly_summary[monthly_summary["여행 횟수"] > 0]
        .rename(columns={"지출 금액": "지출 금액 (원)"})
        .copy()
    )
    monthly_display["지출 금액 (원)"] = monthly_display[
        "지출 금액 (원)"
    ].map(lambda amount: f"{amount:,}원")
    st.dataframe(monthly_display, width="stretch", hide_index=True)

    monthly_col1, monthly_col2 = st.columns(2)
    with monthly_col1:
        monthly_trip_chart_data = monthly_summary[
            monthly_summary["여행 횟수"] > 0
        ]
        monthly_trip_chart = px.bar(
            monthly_trip_chart_data,
            x="월",
            y="여행 횟수",
            text="여행 횟수",
            title="월별 여행 횟수 (시작일 기준)",
        )
        monthly_trip_chart.update_traces(
            texttemplate="%{y:.0f}",
            textposition="outside",
        )
        monthly_trip_chart.update_layout(
            xaxis_title="월",
            yaxis_title="여행 횟수",
        )
        st.plotly_chart(monthly_trip_chart, use_container_width=True)
    with monthly_col2:
        monthly_expense_chart_data = monthly_summary[
            monthly_summary["지출 금액"] > 0
        ]
        if monthly_expense_chart_data.empty:
            st.info("표시할 월별 지출 내역이 없습니다.")
        else:
            monthly_expense_chart = px.bar(
                monthly_expense_chart_data,
                x="월",
                y="지출 금액",
                text="지출 금액",
                title="월별 지출 금액",
            )
            monthly_expense_chart.update_traces(
                texttemplate="%{y:,.0f}원",
                textposition="outside",
                hovertemplate="%{x}<br>지출 금액: %{y:,.0f}원<extra></extra>",
            )
            monthly_expense_chart.update_layout(
                xaxis_title="월",
                yaxis_title="지출 금액 (원)",
                yaxis_tickformat=",",
            )
            st.plotly_chart(monthly_expense_chart, use_container_width=True)

    st.subheader("최근 10년간 여행 분석")
    current_year = date.today().year
    recent_years = list(range(current_year - 9, current_year + 1))
    recent_trips = statistics_trips.copy()
    recent_trips["year"] = pd.to_datetime(recent_trips["start_date"]).dt.year
    recent_trips = recent_trips[recent_trips["year"].isin(recent_years)]
    source_labels = {"user": "실제 여행", "sample": "가상 샘플"}

    yearly_counts = (
        recent_trips.groupby(["year", "data_type"])
        .size()
        .rename("여행 횟수")
        .reset_index()
    )
    yearly_count_grid = pd.MultiIndex.from_product(
        [recent_years, TRIP_DATA_TYPES],
        names=["year", "data_type"],
    ).to_frame(index=False)
    yearly_counts = yearly_count_grid.merge(
        yearly_counts,
        on=["year", "data_type"],
        how="left",
    ).fillna({"여행 횟수": 0})
    yearly_counts["여행 횟수"] = yearly_counts["여행 횟수"].astype(int)
    yearly_counts["데이터 구분"] = yearly_counts["data_type"].map(source_labels)
    yearly_counts["year"] = yearly_counts["year"].astype(str)
    yearly_col1, yearly_col2 = st.columns(2)
    with yearly_col1:
        yearly_trip_chart = px.bar(
            yearly_counts,
            x="year",
            y="여행 횟수",
            color="데이터 구분",
            barmode="stack",
            title="연도별 여행 횟수",
            labels={"year": "연도"},
            color_discrete_map={"실제 여행": "#1E3A5F", "가상 샘플": "#A8C5DA"},
        )
        yearly_trip_chart.update_xaxes(
            tickmode="array",
            tickvals=[str(year) for year in recent_years],
            ticktext=[str(year) for year in recent_years],
        )
        yearly_trip_chart.update_layout(height=500)
        st.plotly_chart(yearly_trip_chart, use_container_width=True)

    expense_trip_years = recent_trips[["trip_id", "year", "data_type"]]
    yearly_expenses = statistics_expenses[["trip_id", "amount"]].merge(
        expense_trip_years,
        on="trip_id",
        how="inner",
    )
    if yearly_expenses.empty:
        yearly_expense_totals = pd.DataFrame(
            columns=["year", "data_type", "여행 경비"]
        )
    else:
        yearly_expenses["amount_numeric"] = yearly_expenses["amount"].map(int)
        yearly_expense_totals = (
            yearly_expenses.groupby(["year", "data_type"])["amount_numeric"]
            .sum()
            .rename("여행 경비")
            .reset_index()
        )
    yearly_expense_grid = pd.MultiIndex.from_product(
        [recent_years, TRIP_DATA_TYPES],
        names=["year", "data_type"],
    ).to_frame(index=False)
    yearly_expense_totals = yearly_expense_grid.merge(
        yearly_expense_totals,
        on=["year", "data_type"],
        how="left",
    ).fillna({"여행 경비": 0})
    yearly_expense_totals["여행 경비"] = yearly_expense_totals["여행 경비"].astype(int)
    yearly_expense_totals["데이터 구분"] = yearly_expense_totals[
        "data_type"
    ].map(source_labels)
    yearly_expense_totals["year"] = yearly_expense_totals["year"].astype(str)
    with yearly_col2:
        yearly_expense_chart = px.bar(
            yearly_expense_totals,
            x="year",
            y="여행 경비",
            color="데이터 구분",
            barmode="stack",
            title="연도별 여행 경비",
            labels={"year": "연도"},
            color_discrete_map={"실제 여행": "#1E3A5F", "가상 샘플": "#A8C5DA"},
        )
        yearly_expense_chart.update_xaxes(
            tickmode="array",
            tickvals=[str(year) for year in recent_years],
            ticktext=[str(year) for year in recent_years],
        )
        yearly_expense_chart.update_layout(yaxis_tickformat=",", height=500)
        yearly_expense_chart.update_traces(
            hovertemplate="%{x}년<br>%{fullData.name}: %{y:,.0f}원<extra></extra>"
        )
        st.plotly_chart(yearly_expense_chart, use_container_width=True)

    destination_counts = (
        recent_trips.groupby(["destination", "data_type"])
        .size()
        .rename("방문 횟수")
        .reset_index()
    )
    if not destination_counts.empty:
        destination_totals = (
            recent_trips.groupby("destination")
            .agg(
                방문_횟수=("trip_id", "size"),
                실제_여행=("data_type", lambda values: int(values.eq("user").sum())),
                가상_샘플=("data_type", lambda values: int(values.eq("sample").sum())),
            )
            .reset_index()
            .sort_values(
                ["방문_횟수", "destination"],
                ascending=[False, True],
            )
            .head(10)
            .rename(
                columns={
                    "destination": "여행지",
                    "방문_횟수": "방문 횟수",
                    "실제_여행": "실제 여행",
                    "가상_샘플": "가상 샘플",
                }
            )
        )
        destination_totals.insert(0, "순위", range(1, len(destination_totals) + 1))
        st.subheader("가장 많이 방문한 여행지 TOP 10")
        st.dataframe(destination_totals, width="stretch", hide_index=True)

        top_destinations = set(
            destination_totals["여행지"].tolist()
        )
        destination_counts["데이터 구분"] = destination_counts["data_type"].map(
            source_labels
        )
        destination_counts = destination_counts[
            destination_counts["destination"].isin(top_destinations)
        ]
        destination_chart = px.bar(
            destination_counts,
            x="방문 횟수",
            y="destination",
            color="데이터 구분",
            barmode="stack",
            orientation="h",
            title="여행지별 방문 횟수 (최근 10년)",
            labels={"destination": "여행지"},
            color_discrete_map={"실제 여행": "#1E3A5F", "가상 샘플": "#A8C5DA"},
        )
        destination_chart.update_yaxes(autorange="reversed")
        destination_chart.update_traces(width=0.8)
        destination_chart.update_layout(height=max(520, len(destination_counts) * 34))
        st.plotly_chart(destination_chart, use_container_width=True)

st.markdown('<div id="trip-management"></div>', unsafe_allow_html=True)
st.divider()
st.header("🧳 여행 기록 관리")
st.caption("다녀온 곳을 기록하고, 다음 여행을 위한 메모를 남겨보세요.")

with st.expander("새 여행 기록 추가", expanded=True):
    with st.form("add_trip_form", clear_on_submit=True):
        destination = st.text_input("여행지", placeholder="예: 오사카")
        country_col, region_col = st.columns(2)
        with country_col:
            country = st.text_input("국가", placeholder="예: 일본")
        with region_col:
            region = st.text_input("지역", placeholder="예: 간사이")

        date_col1, date_col2 = st.columns(2)
        with date_col1:
            start_date = st.date_input("여행 시작일", value=date.today())
        with date_col2:
            end_date = st.date_input("여행 종료일", value=date.today())

        trip_type = st.radio("여행 유형", ("국내", "해외"), horizontal=True)
        memo = st.text_area("여행 메모", placeholder="여행에 대한 메모를 남겨 보세요.")
        add_submitted = st.form_submit_button("여행 기록 저장")

    if add_submitted:
        if not destination.strip() or not country.strip() or not region.strip():
            st.error("여행지, 국가, 지역을 모두 입력해 주세요.")
        elif start_date > end_date:
            st.error("여행 종료일은 시작일보다 빠를 수 없습니다.")
        else:
            new_trip = {
                # UUID는 각 여행 기록에 중복되지 않는 ID를 자동으로 만들어 줍니다.
                "trip_id": uuid4().hex,
                "destination": destination.strip(),
                "country": country.strip(),
                "region": region.strip(),
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "trip_type": trip_type,
                "memo": memo.strip(),
                "data_type": "user",
            }
            updated_trips = pd.concat(
                [trips, pd.DataFrame([new_trip])],
                ignore_index=True,
            )
            try:
                save_trips(updated_trips)
                trips = updated_trips
                st.success("여행 기록을 저장했습니다.")
            except OSError as error:
                st.error(f"여행 기록을 저장하지 못했습니다: {error}")

if not trips.empty:
    st.subheader("저장된 여행 목록")
    trip_totals = expenses.groupby("trip_id")["amount"].apply(
        lambda amounts: sum(int(amount) for amount in amounts)
    )
    sorted_trips = trips.sort_values(
        ["start_date", "end_date"],
        ascending=False,
    )
    trip_years = sorted(
        pd.to_datetime(sorted_trips["start_date"]).dt.year.unique(),
        reverse=True,
    )
    year_options = ["전체"] + [str(year) for year in trip_years]
    year_col, page_col = st.columns([2, 1])
    with year_col:
        selected_trip_year = st.selectbox(
            "연도별 보기",
            options=year_options,
            key="trip_list_year_filter",
        )

    previous_trip_year = st.session_state.get("previous_trip_list_year")
    if previous_trip_year != selected_trip_year:
        st.session_state["trip_list_page"] = 1
        st.session_state["previous_trip_list_year"] = selected_trip_year

    filtered_trips = sorted_trips
    if selected_trip_year != "전체":
        filtered_trips = sorted_trips[
            sorted_trips["start_date"].str.startswith(selected_trip_year)
        ]

    trips_per_page = 10
    page_count = max(1, (len(filtered_trips) + trips_per_page - 1) // trips_per_page)
    current_trip_page = min(
        max(int(st.session_state.get("trip_list_page", 1)), 1),
        page_count,
    )
    st.session_state["trip_list_page"] = current_trip_page
    with page_col:
        current_trip_page = st.selectbox(
            "페이지",
            options=range(1, page_count + 1),
            format_func=lambda page: f"{page} / {page_count}",
            key="trip_list_page",
        )

    first_trip_index = (current_trip_page - 1) * trips_per_page
    visible_trips = filtered_trips.iloc[
        first_trip_index : first_trip_index + trips_per_page
    ]
    for _, trip in visible_trips.iterrows():
        with st.expander(
            f"📍 {trip['destination']} · {trip['start_date']} — "
            f"{trip['end_date']} · {trip['trip_type']}",
            expanded=False,
        ):
            st.caption(f"🌏 {trip['country']} · {trip['region']}")
            if trip["data_type"] == "sample":
                st.caption("🧪 가상 샘플 데이터")
            duration_days = (
                date.fromisoformat(trip["end_date"])
                - date.fromisoformat(trip["start_date"])
            ).days + 1
            detail_col1, detail_col2 = st.columns(2)
            with detail_col1:
                st.metric(
                    "총지출",
                    f"{int(trip_totals.get(trip['trip_id'], 0)):,}원",
                )
            with detail_col2:
                st.metric("여행 기간", f"{duration_days}일")
            if trip["memo"]:
                st.write(trip["memo"])

    trip_ids = trips["trip_id"].tolist()
    trip_labels = {
        row["trip_id"]: (
            f'{"🧪 샘플 · " if row["data_type"] == "sample" else ""}'
            f'{row["destination"]} ({row["start_date"]})'
        )
        for _, row in trips.iterrows()
    }
    selected_trip_id = st.selectbox(
        "수정하거나 삭제할 여행 기록",
        options=trip_ids,
        format_func=lambda trip_id: trip_labels[trip_id],
    )
    selected_trip_is_sample = (
        trips.loc[trips["trip_id"] == selected_trip_id, "data_type"].iloc[0]
        == "sample"
    )
    if selected_trip_is_sample:
        st.info("가상 샘플 여행은 읽기 전용입니다. 샘플 데이터 관리에서만 초기화할 수 있습니다.")
    edit_col, delete_col = st.columns(2)
    with edit_col:
        if st.button(
            "선택 기록 수정",
            disabled=selected_trip_is_sample,
            width="stretch",
        ):
            st.session_state["editing_trip_id"] = selected_trip_id
            st.session_state["edit_form_version"] = (
                st.session_state.get("edit_form_version", 0) + 1
            )
            st.rerun()

    with delete_col:
        confirm_delete = st.checkbox(
            "선택한 여행 기록을 삭제합니다",
            key=f"confirm_delete_{selected_trip_id}",
            disabled=selected_trip_is_sample,
        )
        if st.button(
            "선택 기록 삭제",
            disabled=not confirm_delete or selected_trip_is_sample,
            width="stretch",
        ):
            updated_trips = trips[trips["trip_id"] != selected_trip_id]
            updated_expenses = expenses[expenses["trip_id"] != selected_trip_id]
            updated_locations = trip_locations[
                trip_locations["trip_id"] != selected_trip_id
            ]
            try:
                # 여행을 삭제하면 그 여행에 연결된 지출도 함께 정리합니다.
                save_expenses(updated_expenses)
                save_trips(updated_trips)
                save_user_locations(updated_locations)
                trips = updated_trips
                expenses = updated_expenses
                trip_locations = updated_locations
                if st.session_state.get("editing_trip_id") == selected_trip_id:
                    st.session_state.pop("editing_trip_id", None)
                st.session_state.pop("editing_expense_id", None)
                st.success("여행 기록을 삭제했습니다.")
            except OSError as error:
                st.error(f"여행 기록을 삭제하지 못했습니다: {error}")

    editing_trip_id = st.session_state.get("editing_trip_id")
    if (
        editing_trip_id in trip_ids
        and trips.loc[trips["trip_id"] == editing_trip_id, "data_type"].iloc[0]
        == "user"
    ):
        trip = trips.loc[trips["trip_id"] == editing_trip_id].iloc[0]
        edit_form_version = st.session_state.get("edit_form_version", 0)
        st.subheader(f"여행 기록 수정: {trip['destination']}")
        with st.form(f"edit_trip_form_{editing_trip_id}"):
            edited_destination = st.text_input(
                "여행지",
                value=trip["destination"],
                key=f"edit_destination_{editing_trip_id}_{edit_form_version}",
            )
            edited_country_col, edited_region_col = st.columns(2)
            with edited_country_col:
                edited_country = st.text_input(
                    "국가",
                    value=trip["country"],
                    key=f"edit_country_{editing_trip_id}_{edit_form_version}",
                )
            with edited_region_col:
                edited_region = st.text_input(
                    "지역",
                    value=trip["region"],
                    key=f"edit_region_{editing_trip_id}_{edit_form_version}",
                )

            edited_date_col1, edited_date_col2 = st.columns(2)
            with edited_date_col1:
                edited_start_date = st.date_input(
                    "여행 시작일",
                    value=date.fromisoformat(trip["start_date"]),
                    key=f"edit_start_date_{editing_trip_id}_{edit_form_version}",
                )
            with edited_date_col2:
                edited_end_date = st.date_input(
                    "여행 종료일",
                    value=date.fromisoformat(trip["end_date"]),
                    key=f"edit_end_date_{editing_trip_id}_{edit_form_version}",
                )

            edited_trip_type = st.radio(
                "여행 유형",
                ("국내", "해외"),
                index=("국내", "해외").index(trip["trip_type"]),
                horizontal=True,
                key=f"edit_trip_type_{editing_trip_id}_{edit_form_version}",
            )
            edited_memo = st.text_area(
                "여행 메모",
                value=trip["memo"],
                key=f"edit_memo_{editing_trip_id}_{edit_form_version}",
            )
            edit_submitted = st.form_submit_button("수정 내용 저장")

        cancel_col, _ = st.columns(2)
        with cancel_col:
            cancel_edit = st.button("수정 취소")

        if cancel_edit:
            st.session_state.pop("editing_trip_id", None)
            st.rerun()

        if edit_submitted:
            if not edited_destination.strip() or not edited_country.strip() or not edited_region.strip():
                st.error("여행지, 국가, 지역을 모두 입력해 주세요.")
            elif edited_start_date > edited_end_date:
                st.error("여행 종료일은 시작일보다 빠를 수 없습니다.")
            else:
                updated_trip = {
                    "destination": edited_destination.strip(),
                    "country": edited_country.strip(),
                    "region": edited_region.strip(),
                    "start_date": edited_start_date.isoformat(),
                    "end_date": edited_end_date.isoformat(),
                    "trip_type": edited_trip_type,
                    "memo": edited_memo.strip(),
                }
                updated_trips = trips.copy()
                for column, value in updated_trip.items():
                    updated_trips.loc[
                        updated_trips["trip_id"] == editing_trip_id,
                        column,
                    ] = value
                try:
                    save_trips(updated_trips)
                    trips = updated_trips
                    st.session_state.pop("editing_trip_id", None)
                    st.success("여행 기록을 수정했습니다.")
                except OSError as error:
                    st.error(f"여행 기록을 수정하지 못했습니다: {error}")
else:
    st.info("저장된 여행 기록이 없습니다. 위에서 첫 여행을 추가해 보세요.")

st.markdown('<div id="trip-map"></div>', unsafe_allow_html=True)
st.divider()
st.header("🌍 TRIP MAP · 여행 지도")
st.caption(
    "등록한 여행지를 세계지도에서 확인하고, 마커를 선택해 여행 기록을 살펴보세요. "
    "핀의 숫자는 실제·샘플을 합산한 전체 방문 횟수입니다."
)

visited_country_count = int(trips["country"].nunique()) if not trips.empty else 0
visited_city_count = (
    int(trips[["country", "destination"]].drop_duplicates().shape[0])
    if not trips.empty
    else 0
)
mapped_trip_ids = set(trip_locations["trip_id"])
unlocated_trips = trips[
    (trips["data_type"] == "user") & ~trips["trip_id"].isin(mapped_trip_ids)
]

map_metric1, map_metric2, map_metric3, map_metric4 = st.columns(4)
with map_metric1:
    st.metric("방문 국가", f"{visited_country_count}개")
with map_metric2:
    st.metric("방문 도시·여행지", f"{visited_city_count}곳")
with map_metric3:
    st.metric("지도에 표시된 여행", f"{len(mapped_trip_ids)}건")
with map_metric4:
    st.metric("좌표 미등록 여행", f"{len(unlocated_trips)}건")

if not unlocated_trips.empty:
    st.info(
        "좌표가 없는 실제 여행은 위치를 추측해 표시하지 않습니다. "
        "아래에서 여행을 선택하고 위도·경도를 직접 입력해 지도에 추가할 수 있습니다."
    )
    location_trip_labels = {
        row["trip_id"]: f'{row["destination"]} · {row["country"]} ({row["start_date"]})'
        for _, row in unlocated_trips.iterrows()
    }
    with st.expander("좌표가 없는 여행에 위치 지정", expanded=True):
        location_trip_id = st.selectbox(
            "위치를 지정할 여행",
            options=unlocated_trips["trip_id"].tolist(),
            format_func=lambda trip_id: location_trip_labels[trip_id],
            key="location_trip_selector",
        )
        with st.form(f"set_trip_location_{location_trip_id}"):
            latitude_value = st.text_input(
                "위도",
                placeholder="예: 33.4996",
                help="북위는 양수, 남위는 음수입니다. -90부터 90까지 입력하세요.",
            )
            longitude_value = st.text_input(
                "경도",
                placeholder="예: 126.5312",
                help="동경은 양수, 서경은 음수입니다. -180부터 180까지 입력하세요.",
            )
            save_location_submitted = st.form_submit_button("지도 위치 저장")

        if save_location_submitted:
            try:
                latitude = float(latitude_value)
                longitude = float(longitude_value)
                if not -90 <= latitude <= 90:
                    raise ValueError("위도는 -90에서 90 사이로 입력해 주세요.")
                if not -180 <= longitude <= 180:
                    raise ValueError("경도는 -180에서 180 사이로 입력해 주세요.")
            except ValueError as error:
                st.error(str(error) or "위도와 경도를 숫자로 입력해 주세요.")
            else:
                updated_locations = pd.concat(
                    [
                        trip_locations,
                        pd.DataFrame(
                            [
                                {
                                    "trip_id": location_trip_id,
                                    "latitude": latitude,
                                    "longitude": longitude,
                                    "data_type": "user",
                                }
                            ]
                        ),
                    ],
                    ignore_index=True,
                )
                try:
                    save_user_locations(updated_locations)
                    st.session_state.pop("map_selected_trip_id", None)
                    st.rerun()
                except OSError as error:
                    st.error(f"지도 위치를 저장하지 못했습니다: {error}")

map_filter_col1, map_filter_col2 = st.columns([2, 1])
with map_filter_col1:
    map_search = st.text_input(
        "여행지 검색",
        placeholder="여행지, 국가 또는 지역 검색",
        key="trip_map_search",
    ).strip().casefold()
with map_filter_col2:
    map_trip_types = st.multiselect(
        "여행 유형",
        options=["국내", "해외"],
        default=["국내", "해외"],
        key="trip_map_types",
    )

map_trips = trips.merge(
    trip_locations,
    on=["trip_id", "data_type"],
    how="inner",
)
destination_visit_counts = trips.groupby("destination").size()
map_trips["방문 횟수"] = map_trips["destination"].map(destination_visit_counts)
if map_search:
    searchable_text = (
        map_trips["destination"].str.casefold()
        + " "
        + map_trips["country"].str.casefold()
        + " "
        + map_trips["region"].str.casefold()
    )
    map_trips = map_trips[searchable_text.str.contains(map_search, regex=False)]
map_trips = map_trips[map_trips["trip_type"].isin(map_trip_types)]

if map_trips.empty:
    if trips.empty:
        st.info("지도에 표시할 여행 기록이 없습니다. 여행을 등록해 보세요.")
    elif not map_trip_types:
        st.info("지도에 표시할 여행 유형을 선택해 주세요.")
    else:
        st.info("검색 조건에 맞는 좌표 등록 여행이 없습니다.")
else:
    map_trips = map_trips.copy()
    map_trips["데이터 유형"] = map_trips["data_type"].map(
        {"user": "실제 여행", "sample": "가상 샘플"}
    )
    map_trips["여행 유형"] = map_trips["trip_type"]
    map_trips["여행 기간"] = (
        map_trips["start_date"] + " — " + map_trips["end_date"]
    )
    map_trips["_pin_symbol"] = map_trips["data_type"].map(
        {"user": "circle", "sample": "diamond"}
    )
    duplicate_positions = map_trips.groupby(
        ["latitude", "longitude"],
        sort=False,
    ).cumcount()
    overlap_symbols = ("square", "triangle-up", "cross", "star", "hexagon")
    overlapping = duplicate_positions > 0
    map_trips.loc[overlapping, "_pin_symbol"] = duplicate_positions[overlapping].map(
        lambda position: overlap_symbols[(position - 1) % len(overlap_symbols)]
    )
    visible_trip_ids = map_trips["trip_id"].tolist()
    selected_map_trip_id = st.session_state.get(
        "trip_map_detail_selector",
        st.session_state.get("map_selected_trip_id"),
    )
    if selected_map_trip_id not in visible_trip_ids:
        selected_map_trip_id = visible_trip_ids[0]

    world_map = px.scatter_geo(
        map_trips,
        lat="latitude",
        lon="longitude",
        color="여행 유형",
        symbol="_pin_symbol",
        symbol_map={
            symbol: symbol
            for symbol in (
                "circle",
                "diamond",
                *overlap_symbols,
            )
        },
        custom_data=["trip_id"],
        hover_name="destination",
        hover_data={
            "country": True,
            "region": True,
            "여행 기간": True,
            "방문 횟수": True,
            "_pin_symbol": False,
            "latitude": False,
            "longitude": False,
            "trip_id": False,
            "여행 유형": False,
            "데이터 유형": True,
        },
        color_discrete_map={"국내": "#2563EB", "해외": "#E11D48"},
        projection="natural earth",
        title="여행 위치 · 마커를 선택해 상세 기록 확인",
    )
    world_map.update_traces(
        showlegend=False,
        marker={
            "size": 16,
            "opacity": 1,
            "line": {"color": "#FFFFFF", "width": 2.5},
        },
    )
    world_map.add_scattergeo(
        lat=map_trips["latitude"],
        lon=map_trips["longitude"],
        mode="markers",
        marker={
            "size": 5,
            "color": "#FFFFFF",
            "line": {"color": "#18324B", "width": 1},
        },
        customdata=map_trips[["trip_id", "destination", "start_date"]].to_numpy(),
        hovertemplate="%{customdata[1]} · %{customdata[2]}<extra></extra>",
        showlegend=False,
    )
    selected_map_trip = map_trips.loc[
        map_trips["trip_id"] == selected_map_trip_id
    ].iloc[0]
    world_map.add_scattergeo(
        lat=[selected_map_trip["latitude"]],
        lon=[selected_map_trip["longitude"]],
        mode="markers",
        marker={
            "size": 21,
            "color": "#F59E0B",
            "symbol": "circle",
            "line": {"color": "#FFFFFF", "width": 3},
        },
        customdata=[[selected_map_trip_id]],
        hovertemplate=(
            f"{selected_map_trip['destination']} · "
            f"{selected_map_trip['start_date']}<extra>선택한 여행</extra>"
        ),
        showlegend=False,
    )
    world_map.add_scattergeo(
        lat=[selected_map_trip["latitude"]],
        lon=[selected_map_trip["longitude"]],
        mode="markers",
        marker={
            "size": 6,
            "color": "#FFFFFF",
            "line": {"color": "#18324B", "width": 1},
        },
        customdata=[[selected_map_trip_id]],
        hoverinfo="skip",
        showlegend=False,
    )
    destination_map_labels = map_trips.drop_duplicates(
        ["destination", "latitude", "longitude"]
    )
    world_map.add_scattergeo(
        lat=destination_map_labels["latitude"],
        lon=destination_map_labels["longitude"],
        mode="text",
        text=destination_map_labels["방문 횟수"].map(lambda count: f"{count}회"),
        textposition="top center",
        textfont={"size": 12, "color": "#18324B"},
        hoverinfo="skip",
        showlegend=False,
    )
    world_map.update_geos(
        showland=True,
        landcolor="#F1EFE8",
        showcountries=True,
        countrycolor="#D5D4CD",
        showocean=True,
        oceancolor="#E8F4FA",
        showlakes=True,
        lakecolor="#E8F4FA",
        bgcolor="#FFFEFA",
    )
    world_map.update_layout(
        height=600,
        margin={"l": 0, "r": 0, "t": 55, "b": 90},
        legend_title_text="여행 유형 · 데이터",
    )
    map_col, legend_col = st.columns([4, 1])
    with map_col:
        map_event = st.plotly_chart(
            world_map,
            use_container_width=True,
            config={"scrollZoom": True, "displaylogo": False},
            on_select="rerun",
            selection_mode="points",
            key="trip_map_chart",
        )
    with legend_col:
        st.markdown("#### 핀 범례")
        for label, color in (
            ("국내 여행", "#2563EB"),
            ("해외 여행", "#E11D48"),
            ("선택한 여행지", "#F59E0B"),
        ):
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:0.6rem;'
                f'margin:0.75rem 0;color:#263746">'
                f'<span style="display:inline-block;width:15px;height:15px;'
                f'flex:none;background:{color};border:2px solid #fff;'
                f'border-radius:50%;box-shadow:0 0 0 1px #71808b"></span>'
                f'<span>{label}</span></div>',
                unsafe_allow_html=True,
            )
        st.caption("같은 위치에 겹치는 여행은 핀 모양을 달리 표시합니다.")

    selected_map_trip_id = st.session_state.get(
        "trip_map_detail_selector",
        st.session_state.get("map_selected_trip_id"),
    )
    if selected_map_trip_id not in visible_trip_ids:
        selected_map_trip_id = visible_trip_ids[0]
    try:
        selected_points = map_event.selection.points
    except (AttributeError, KeyError, TypeError):
        selected_points = []
    if selected_points:
        selected_custom_data = selected_points[-1].get("customdata")
        if isinstance(selected_custom_data, (list, tuple)) and selected_custom_data:
            clicked_trip_id = str(selected_custom_data[0])
            if clicked_trip_id in visible_trip_ids:
                st.session_state["map_selected_trip_id"] = clicked_trip_id
                if clicked_trip_id != selected_map_trip_id:
                    st.session_state["trip_map_detail_selector"] = clicked_trip_id
                    st.rerun()

    selected_map_trip_id = st.selectbox(
        "지도 기록 상세 보기",
        options=visible_trip_ids,
        index=visible_trip_ids.index(selected_map_trip_id),
        format_func=lambda trip_id: (
            f'{map_trips.loc[map_trips["trip_id"] == trip_id, "destination"].iloc[0]} · '
            f'{map_trips.loc[map_trips["trip_id"] == trip_id, "start_date"].iloc[0]}'
        ),
        key="trip_map_detail_selector",
    )
    st.session_state["map_selected_trip_id"] = selected_map_trip_id
    selected_map_trip = map_trips.loc[
        map_trips["trip_id"] == selected_map_trip_id
    ].iloc[0]
    selected_trip_expenses = expenses[
        expenses["trip_id"] == selected_map_trip_id
    ]
    selected_trip_total = sum(
        int(amount) for amount in selected_trip_expenses["amount"]
    )
    st.subheader(
        f"📍 {selected_map_trip['destination']} · {selected_map_trip['country']}"
    )
    detail_col1, detail_col2, detail_col3 = st.columns(3)
    with detail_col1:
        st.metric("여행 유형", selected_map_trip["trip_type"])
    with detail_col2:
        st.metric("총경비", f"{selected_trip_total:,}원")
    with detail_col3:
        st.metric(
            "방문 횟수",
            f"{int((trips['destination'] == selected_map_trip['destination']).sum())}회",
        )
    st.caption(
        f"📅 {selected_map_trip['start_date']} — {selected_map_trip['end_date']} · "
        f"{selected_map_trip['region']} · "
        f"{'가상 샘플' if selected_map_trip['data_type'] == 'sample' else '실제 여행'}"
    )
    if selected_map_trip["memo"]:
        st.write(selected_map_trip["memo"])

    linked_photos = photos[
        (photos["destination"] == selected_map_trip["destination"])
        & (photos["travel_date"] >= selected_map_trip["start_date"])
        & (photos["travel_date"] <= selected_map_trip["end_date"])
    ]
    if linked_photos.empty:
        st.caption("이 여행 기간에 등록된 사진첩 사진이 없습니다.")
    else:
        st.markdown("**여행 사진**")
        photo_columns = st.columns(min(3, len(linked_photos)))
        for photo_index, (_, photo) in enumerate(linked_photos.iterrows()):
            photo_path = resolve_photo_path(
                photo["file_path"],
                photo["data_type"],
            )
            with photo_columns[photo_index % len(photo_columns)]:
                if photo_path.is_file():
                    st.image(str(photo_path), caption=photo["travel_date"], width="stretch")
                else:
                    st.error(f"사진 파일을 찾을 수 없습니다: {photo_path.name}")
                if photo["data_type"] == "sample":
                    st.caption(f"샘플 · {photo['license']} · {photo['creator']}")
                else:
                    st.caption("실제 업로드")

st.markdown('<div id="expense-management"></div>', unsafe_allow_html=True)
st.divider()
st.header("💳 여행 지출 관리")
st.caption("여행에 연결된 지출을 기록하고 예산 흐름을 관리합니다.")

expense_notice = st.session_state.pop("expense_notice", None)
if expense_notice:
    st.success(expense_notice)

if trips.empty:
    st.info("지출을 기록하려면 먼저 여행 기록을 추가해 주세요.")
else:
    trip_labels = {
        row["trip_id"]: (
            f'{"🧪 샘플 · " if row["data_type"] == "sample" else ""}'
            f'{row["destination"]} ({row["start_date"]})'
        )
        for _, row in trips.iterrows()
    }
    expense_trip_id = st.selectbox(
        "지출을 기록할 여행",
        options=trips["trip_id"].tolist(),
        format_func=lambda trip_id: trip_labels[trip_id],
        key="expense_trip_selector",
    )
    selected_trip = trips.loc[trips["trip_id"] == expense_trip_id].iloc[0]

    selected_expense_trip_is_sample = selected_trip["data_type"] == "sample"
    if selected_expense_trip_is_sample:
        st.info("가상 샘플 여행과 연결된 지출은 읽기 전용입니다.")
    else:
        with st.expander("새 지출 추가", expanded=True):
            with st.form("add_expense_form", clear_on_submit=True):
                expense_date = st.date_input(
                    "지출 날짜",
                    value=date.fromisoformat(selected_trip["start_date"]),
                )
                expense_category = st.selectbox("지출 항목", EXPENSE_CATEGORIES)
                expense_amount = st.text_input(
                    "지출 금액 (원)",
                    value="1,000",
                    placeholder="예: 1,000,000",
                    help="숫자만 입력하고, 천 단위 쉼표는 선택적으로 사용할 수 있습니다.",
                )
                expense_description = st.text_area(
                    "지출 상세 내용 또는 메모",
                    placeholder="예: 저녁 식사",
                )
                add_expense_submitted = st.form_submit_button("지출 저장")

            if add_expense_submitted:
                parsed_expense_amount = parse_expense_amount(expense_amount)
                if parsed_expense_amount is None:
                    st.error("금액은 0보다 큰 숫자로 입력해 주세요. 예: 1,000,000")
                else:
                    new_expense = {
                        "expense_id": uuid4().hex,
                        "trip_id": expense_trip_id,
                        "expense_date": expense_date.isoformat(),
                        "category": expense_category,
                        "amount": str(parsed_expense_amount),
                        "description": expense_description.strip(),
                        "data_type": "user",
                    }
                    updated_expenses = pd.concat(
                        [expenses, pd.DataFrame([new_expense])],
                        ignore_index=True,
                    )
                    try:
                        save_expenses(updated_expenses)
                        expenses = updated_expenses
                        st.session_state["expense_notice"] = "지출 내역을 저장했습니다."
                        st.rerun()
                    except (OSError, ValueError) as error:
                        st.error(f"지출 내역을 저장하지 못했습니다: {error}")

    trip_expenses = expenses[expenses["trip_id"] == expense_trip_id].copy()
    trip_total = (
        sum(int(amount) for amount in trip_expenses["amount"])
    )
    st.metric(f"{selected_trip['destination']} 총지출", f"{trip_total:,}원")

    if trip_expenses.empty:
        st.info("선택한 여행에 등록된 지출이 없습니다.")
    else:
        st.subheader("저장된 지출 내역")
        display_expenses = trip_expenses.drop(columns=["trip_id"]).copy()
        display_expenses["amount"] = display_expenses["amount"].map(
            lambda amount: f"{int(amount):,}원"
        )
        display_expenses = display_expenses.rename(
            columns={
                "expense_id": "지출 ID",
                "expense_date": "지출 날짜",
                "category": "항목",
                "amount": "금액",
                "description": "상세 내용 또는 메모",
            }
        )
        st.dataframe(
            display_expenses.sort_values("지출 날짜", ascending=False),
            width="stretch",
            hide_index=True,
        )

        expense_labels = {
            row["expense_id"]: f'{row["expense_date"]} · {row["category"]} · '
            f'{int(row["amount"]):,}원'
            for _, row in trip_expenses.iterrows()
        }
        selected_expense_id = st.selectbox(
            "수정하거나 삭제할 지출 내역",
            options=trip_expenses["expense_id"].tolist(),
            format_func=lambda expense_id: expense_labels[expense_id],
        )
        expense_edit_col, expense_delete_col = st.columns(2)
        with expense_edit_col:
            if st.button(
                "선택 지출 수정",
                disabled=selected_expense_trip_is_sample,
                width="stretch",
            ):
                st.session_state["editing_expense_id"] = selected_expense_id
                st.session_state["expense_form_version"] = (
                    st.session_state.get("expense_form_version", 0) + 1
                )
                st.rerun()

        with expense_delete_col:
            confirm_expense_delete = st.checkbox(
                "선택한 지출 내역을 삭제합니다",
                key=f"confirm_expense_delete_{selected_expense_id}",
                disabled=selected_expense_trip_is_sample,
            )
            if st.button(
                "선택 지출 삭제",
                disabled=not confirm_expense_delete or selected_expense_trip_is_sample,
                width="stretch",
            ):
                updated_expenses = expenses[
                    expenses["expense_id"] != selected_expense_id
                ]
                try:
                    save_expenses(updated_expenses)
                    expenses = updated_expenses
                    if st.session_state.get("editing_expense_id") == selected_expense_id:
                        st.session_state.pop("editing_expense_id", None)
                    st.session_state["expense_notice"] = "지출 내역을 삭제했습니다."
                    st.rerun()
                except OSError as error:
                    st.error(f"지출 내역을 삭제하지 못했습니다: {error}")

        editing_expense_id = st.session_state.get("editing_expense_id")
        if (
            not selected_expense_trip_is_sample
            and editing_expense_id in trip_expenses["expense_id"].tolist()
        ):
            expense = trip_expenses.loc[
                trip_expenses["expense_id"] == editing_expense_id
            ].iloc[0]
            expense_form_version = st.session_state.get("expense_form_version", 0)
            st.subheader("지출 내역 수정")
            with st.form(f"edit_expense_form_{editing_expense_id}"):
                edited_expense_date = st.date_input(
                    "지출 날짜",
                    value=date.fromisoformat(expense["expense_date"]),
                    key=f"edit_expense_date_{editing_expense_id}_{expense_form_version}",
                )
                edited_expense_category = st.selectbox(
                    "지출 항목",
                    EXPENSE_CATEGORIES,
                    index=EXPENSE_CATEGORIES.index(expense["category"]),
                    key=f"edit_expense_category_{editing_expense_id}_{expense_form_version}",
                )
                edited_expense_amount = st.text_input(
                    "지출 금액 (원)",
                    value=f"{int(expense['amount']):,}",
                    placeholder="예: 1,000,000",
                    help="숫자만 입력하고, 천 단위 쉼표는 선택적으로 사용할 수 있습니다.",
                    key=f"edit_expense_amount_{editing_expense_id}_{expense_form_version}",
                )
                edited_expense_description = st.text_area(
                    "지출 상세 내용 또는 메모",
                    value=expense["description"],
                    key=f"edit_expense_description_{editing_expense_id}_{expense_form_version}",
                )
                edit_expense_submitted = st.form_submit_button("지출 수정 저장")

            if edit_expense_submitted:
                parsed_edited_amount = parse_expense_amount(edited_expense_amount)
                if parsed_edited_amount is None:
                    st.error("금액은 0보다 큰 숫자로 입력해 주세요. 예: 1,000,000")
                else:
                    updated_expenses = expenses.copy()
                    expense_row = updated_expenses["expense_id"] == editing_expense_id
                    updated_expenses.loc[expense_row, "expense_date"] = (
                        edited_expense_date.isoformat()
                    )
                    updated_expenses.loc[
                        expense_row,
                        "category",
                    ] = edited_expense_category
                    updated_expenses.loc[expense_row, "amount"] = str(
                        parsed_edited_amount
                    )
                    updated_expenses.loc[expense_row, "description"] = (
                        edited_expense_description.strip()
                    )
                    try:
                        save_expenses(updated_expenses)
                        expenses = updated_expenses
                        st.session_state.pop("editing_expense_id", None)
                        st.session_state["expense_notice"] = "지출 내역을 수정했습니다."
                        st.rerun()
                    except OSError as error:
                        st.error(f"지출 내역을 수정하지 못했습니다: {error}")

st.markdown('<div id="regional-comparison"></div>', unsafe_allow_html=True)
st.divider()
st.header("🗺️ 지역별 여행 경비 비교")
st.caption("지역별 지출과 평균 여행 경비를 나란히 비교해 보세요.")

if trips.empty:
    st.info("경비를 비교할 여행 기록이 없습니다. 먼저 여행을 등록해 주세요.")
else:
    # 여행 ID로 지출을 합쳐 각 여행 기록의 총액을 계산합니다.
    expense_totals = expenses.groupby("trip_id")["amount"].apply(
        lambda amounts: sum(int(amount) for amount in amounts)
    )
    trip_costs = trips[["trip_id", "destination", "region", "start_date"]].copy()
    trip_costs["total_expenses"] = (
        trip_costs["trip_id"].map(expense_totals).fillna(0).astype("int64")
    )

    available_regions = sorted(trip_costs["region"].unique().tolist())
    selected_regions = st.multiselect(
        "비교할 지역",
        options=available_regions,
        default=available_regions,
        help="여러 지역을 선택해 여행지별 지출과 지역 평균을 비교할 수 있습니다.",
    )

    if not selected_regions:
        st.info("비교할 지역을 하나 이상 선택해 주세요.")
    else:
        filtered_trips = trip_costs[
            trip_costs["region"].isin(selected_regions)
        ].copy()

        # 지역 평균은 해당 지역의 여행별 총액 평균이며, 지출이 없는 여행은 0원으로 포함합니다.
        regional_costs = (
            filtered_trips.groupby("region")["total_expenses"]
            .agg(total_expenses="sum", average_expenses="mean", trip_count="count")
            .reset_index()
            .sort_values("region")
        )
        regional_display = regional_costs.rename(
            columns={
                "region": "지역",
                "total_expenses": "총지출",
                "average_expenses": "평균 여행 경비",
                "trip_count": "여행 횟수",
            }
        ).copy()
        regional_display["총지출"] = regional_display["총지출"].map(
            lambda amount: f"{amount:,}원"
        )
        regional_display["평균 여행 경비"] = regional_display[
            "평균 여행 경비"
        ].map(lambda amount: f"{amount:,.2f}원")
        st.subheader("지역별 평균 여행 경비")
        st.dataframe(regional_display, width="stretch", hide_index=True)
        regional_average_chart = px.bar(
            regional_costs.sort_values("average_expenses", ascending=False),
            x="average_expenses",
            y="region",
            orientation="h",
            labels={
                "region": "지역",
                "average_expenses": "평균 여행 경비 (원)",
            },
            text="average_expenses",
        )
        regional_average_chart.update_traces(
            texttemplate="%{x:,.0f}원",
            textposition="outside",
            hovertemplate="%{y}<br>평균 여행 경비: %{x:,.0f}원<extra></extra>",
        )
        regional_average_chart.update_yaxes(autorange="reversed")
        regional_average_chart.update_layout(
            xaxis_title="평균 여행 경비 (원)",
            yaxis_title="지역",
            xaxis_tickformat=",",
            height=max(360, len(regional_costs) * 44),
        )
        st.plotly_chart(regional_average_chart, use_container_width=True)

        st.subheader("여행지별 총지출 비교")
        destination_costs = (
            filtered_trips.groupby(
                ["destination", "region"],
                as_index=False,
            )["total_expenses"]
            .sum()
            .sort_values("total_expenses", ascending=False)
        )
        destination_costs["여행지 (지역)"] = destination_costs.apply(
            lambda row: f"{row['destination']} ({row['region']})",
            axis=1,
        )
        bar_chart = px.bar(
            destination_costs,
            x="여행지 (지역)",
            y="total_expenses",
            labels={
                "여행지 (지역)": "여행지",
                "total_expenses": "총지출 (원)",
            },
            text="total_expenses",
        )
        bar_chart.update_traces(
            texttemplate="%{text:,.0f}원",
            textposition="outside",
            hovertemplate="%{x}<br>총지출: %{y:,.0f}원<extra></extra>",
        )
        bar_chart.update_layout(
            xaxis_title="여행지",
            yaxis_title="총지출 (원)",
            yaxis_tickformat=",",
        )
        st.plotly_chart(bar_chart, use_container_width=True)

        st.subheader("항목별 지출 비율")
        filtered_trip_ids = filtered_trips["trip_id"]
        category_expenses = expenses[
            expenses["trip_id"].isin(filtered_trip_ids)
        ].copy()
        if category_expenses.empty:
            st.info("선택한 지역에는 등록된 지출 내역이 없어 항목별 비율을 표시할 수 없습니다.")
        else:
            category_expenses["amount"] = category_expenses["amount"].map(int)
            category_totals = (
                category_expenses.groupby("category", as_index=False)["amount"]
                .sum()
                .sort_values("amount", ascending=False)
            )
            pie_chart = px.pie(
                category_totals,
                names="category",
                values="amount",
                hole=0.35,
                labels={"category": "지출 항목", "amount": "지출 금액 (원)"},
            )
            pie_chart.update_traces(
                texttemplate="%{label}<br>%{percent}",
                hovertemplate="%{label}<br>%{value:,.0f}원 (%{percent})<extra></extra>",
            )
            st.plotly_chart(pie_chart, use_container_width=True)

st.markdown('<div id="travel-album"></div>', unsafe_allow_html=True)
st.divider()
st.header("📷 여행 사진첩")
st.caption("사진과 함께 여행지의 순간을 기록하고, 여행지별로 다시 만나보세요.")

with st.expander("새 여행 사진 추가", expanded=True):
    with st.form("add_photo_form", clear_on_submit=True):
        uploaded_photos = st.file_uploader(
            "여행 사진 업로드",
            type=list(PHOTO_EXTENSIONS),
            accept_multiple_files=True,
            help="JPG, JPEG, PNG, WEBP 사진을 여러 장 선택할 수 있습니다.",
        )
        photo_destination = st.text_input(
            "여행지",
            placeholder="예: 제주도, 부산, 강릉",
        )
        photo_date = st.date_input("여행 날짜", value=date.today())
        photo_memo = st.text_area(
            "여행 메모",
            placeholder="사진과 함께 남기고 싶은 메모를 작성해 보세요.",
        )
        add_photos_submitted = st.form_submit_button("사진첩에 저장")

    if add_photos_submitted:
        if not uploaded_photos:
            st.error("사진을 한 장 이상 업로드해 주세요.")
        elif not photo_destination.strip():
            st.error("여행지를 입력해 주세요.")
        else:
            invalid_photos = [
                uploaded_photo.name
                for uploaded_photo in uploaded_photos
                if Path(uploaded_photo.name).suffix.lower().lstrip(".")
                not in PHOTO_EXTENSIONS
            ]
            if invalid_photos:
                st.error("JPG, JPEG, PNG, WEBP 형식의 사진만 저장할 수 있습니다.")
            else:
                new_photo_rows = []
                saved_photo_paths = []
                try:
                    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
                    for uploaded_photo in uploaded_photos:
                        extension = Path(uploaded_photo.name).suffix.lower().lstrip(".")
                        photo_id = uuid4().hex
                        relative_path = Path("data") / "travel_photos" / (
                            f"{photo_id}.{extension}"
                        )
                        photo_path = resolve_photo_path(str(relative_path))
                        photo_path.write_bytes(uploaded_photo.getvalue())
                        saved_photo_paths.append(photo_path)
                        new_photo_rows.append(
                            {
                                "photo_id": photo_id,
                                "destination": photo_destination.strip(),
                                "travel_date": photo_date.isoformat(),
                                "memo": photo_memo.strip(),
                                "file_path": relative_path.as_posix(),
                                "trip_id": "",
                                "data_type": "user",
                                "source_title": "",
                                "source_url": "",
                                "creator": "",
                                "license": "",
                                "license_url": "",
                                "provider": "",
                            }
                        )

                    updated_photos = pd.concat(
                        [photos, pd.DataFrame(new_photo_rows)],
                        ignore_index=True,
                    )
                    save_photos(updated_photos)
                    photos = updated_photos
                    st.success(f"사진 {len(new_photo_rows)}장을 사진첩에 저장했습니다.")
                except OSError as error:
                    cleanup_errors = []
                    for photo_path in saved_photo_paths:
                        try:
                            photo_path.unlink(missing_ok=True)
                        except OSError as cleanup_error:
                            cleanup_errors.append(str(cleanup_error))
                    cleanup_notice = (
                        f" 임시 사진 정리 중 오류: {'; '.join(cleanup_errors)}"
                        if cleanup_errors
                        else ""
                    )
                    st.error(f"사진을 저장하지 못했습니다: {error}{cleanup_notice}")

sample_photo_count = int((photos["data_type"] == "sample").sum())
with st.expander("가상 샘플 사진 관리", expanded=False):
    if sample_photo_count:
        st.caption(f"현재 가상 샘플 사진: {sample_photo_count}장")
    else:
        st.caption("가상 샘플 사진이 없습니다.")

    confirm_sample_photo_delete = st.checkbox(
        "가상 샘플 사진만 초기화합니다",
        key="confirm_sample_photo_delete",
        disabled=not SAMPLE_PHOTO_FILE.exists(),
    )
    if st.button(
        "샘플 사진 초기화",
        disabled=not confirm_sample_photo_delete,
        width="stretch",
    ):
        try:
            delete_sample_photos()
            photos = photos[photos["data_type"] == "user"].copy()
            st.session_state.pop("confirm_sample_photo_delete", None)
            st.session_state["photo_source_filter"] = "전체"
            st.session_state["photo_destination_filter"] = "전체"
            st.success("가상 샘플 사진만 초기화했습니다. 실제 업로드 사진은 유지됩니다.")
            st.rerun()
        except (OSError, ValueError) as error:
            st.error(f"샘플 사진을 초기화하지 못했습니다: {error}")

if photos.empty:
    st.info("저장된 여행 사진이 없습니다. 위에서 첫 사진을 추가해 보세요.")
else:
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        selected_source = st.selectbox(
            "사진 구분",
            options=("전체", "실제 업로드", "가상 샘플"),
            key="photo_source_filter",
        )
    source_values = {
        "실제 업로드": "user",
        "가상 샘플": "sample",
    }
    visible_photos = photos
    if selected_source != "전체":
        visible_photos = visible_photos[
            visible_photos["data_type"] == source_values[selected_source]
        ]
    with filter_col2:
        destinations = sorted(photos["destination"].unique().tolist())
        selected_destination = st.selectbox(
            "여행지별 사진 보기",
            options=["전체", *destinations],
            key="photo_destination_filter",
        )
    if selected_destination != "전체":
        visible_photos = visible_photos[
            visible_photos["destination"] == selected_destination
        ]
    if visible_photos.empty:
        st.info("선택한 사진 구분과 여행지에 해당하는 사진이 없습니다.")

    photo_cards = st.columns(3)
    for photo_index, (_, photo) in enumerate(
        visible_photos.sort_values(
            ["travel_date", "photo_id"],
            ascending=[False, False],
        ).iterrows()
    ):
        with photo_cards[photo_index % len(photo_cards)]:
            with st.container(
                border=True,
                key=f"travel-photo-card-{photo['photo_id']}",
            ):
                photo_path = resolve_photo_path(
                    photo["file_path"],
                    photo["data_type"],
                )
                if photo_path.is_file():
                    with Image.open(photo_path) as source_image:
                        oriented_image = ImageOps.exif_transpose(source_image)
                        st.image(oriented_image.copy(), width="stretch")
                else:
                    st.error(f"사진 파일을 찾을 수 없습니다: {photo_path.name}")
                st.markdown(f"#### 📍 {photo['destination']}")
                st.caption(f"📅 {photo['travel_date']}")
                if photo["memo"]:
                    st.write(photo["memo"])
                else:
                    st.caption("메모 없음")
                if photo["data_type"] == "sample":
                    st.caption(
                        f"🧪 가상 샘플 · © {photo['creator']} · "
                        f"{photo['license']} · {photo['provider']}"
                    )
                    source_col, license_col = st.columns(2)
                    with source_col:
                        st.link_button(
                            "이미지 출처",
                            photo["source_url"],
                            width="stretch",
                        )
                    with license_col:
                        st.link_button(
                            "라이선스",
                            photo["license_url"],
                            width="stretch",
                        )
                else:
                    st.caption("📷 실제 업로드")

                if st.button(
                    "사진 삭제",
                    key=f"delete_photo_{photo['photo_id']}",
                    disabled=photo["data_type"] == "sample",
                    width="stretch",
                ):
                    try:
                        photo_path = resolve_photo_path(
                            photo["file_path"],
                            photo["data_type"],
                        )
                        original_photo = (
                            photo_path.read_bytes() if photo_path.is_file() else None
                        )
                        updated_photos = photos[
                            photos["photo_id"] != photo["photo_id"]
                        ]
                        if photo_path.is_file():
                            photo_path.unlink()
                        try:
                            save_photos(updated_photos)
                        except OSError:
                            if original_photo is not None:
                                photo_path.write_bytes(original_photo)
                            raise
                        photos = updated_photos
                        st.success("사진을 삭제했습니다.")
                        st.rerun()
                    except OSError as error:
                        st.error(f"사진을 삭제하지 못했습니다: {error}")
