
import csv
import shutil
from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

HOLIDAY_FILE = DATA_DIR / "indonesia_holidays.csv"
EVENT_FILE = DATA_DIR / "bandung_events.csv"
SCHOOL_FILE = DATA_DIR / "school_holidays.csv"


SOURCE_2026 = (
    "https://www.setneg.go.id/baca/index/"
    "inilah_skb_3_menteri_libur_nasional_dan_cuti_bersama_2026"
)

SOURCE_2027 = (
    "https://setneg.go.id/baca/index/"
    "inilah_skb_3_menteri_libur_nasional_dan_cuti_bersama_2027"
)


# ==========================================
# 2. OFFICIAL NATIONAL HOLIDAYS
# ==========================================

HOLIDAYS = [

    # --------------------------------------
    # 2026 NATIONAL HOLIDAYS
    # --------------------------------------

    ("2026-01-01", "national_holiday", "Tahun Baru 2026"),
    ("2026-01-16", "national_holiday", "Isra Mikraj"),
    ("2026-02-17", "national_holiday", "Tahun Baru Imlek"),
    ("2026-03-19", "national_holiday", "Hari Suci Nyepi"),
    ("2026-03-21", "national_holiday", "Idul Fitri 1447 H"),
    ("2026-03-22", "national_holiday", "Idul Fitri 1447 H"),
    ("2026-04-03", "national_holiday", "Wafat Yesus Kristus"),
    ("2026-04-05", "national_holiday", "Hari Kebangkitan Yesus Kristus"),
    ("2026-05-01", "national_holiday", "Hari Buruh Internasional"),
    ("2026-05-14", "national_holiday", "Kenaikan Yesus Kristus"),
    ("2026-05-27", "national_holiday", "Idul Adha 1447 H"),
    ("2026-05-31", "national_holiday", "Hari Raya Waisak"),
    ("2026-06-01", "national_holiday", "Hari Lahir Pancasila"),
    ("2026-06-16", "national_holiday", "Tahun Baru Islam 1448 H"),
    ("2026-08-17", "national_holiday", "Hari Kemerdekaan RI"),
    ("2026-08-25", "national_holiday", "Maulid Nabi Muhammad"),
    ("2026-12-25", "national_holiday", "Hari Natal"),

    # --------------------------------------
    # 2026 JOINT LEAVE
    # --------------------------------------

    ("2026-02-16", "joint_leave", "Cuti Bersama Imlek"),
    ("2026-03-18", "joint_leave", "Cuti Bersama Nyepi"),
    ("2026-03-20", "joint_leave", "Cuti Bersama Idul Fitri"),
    ("2026-03-23", "joint_leave", "Cuti Bersama Idul Fitri"),
    ("2026-03-24", "joint_leave", "Cuti Bersama Idul Fitri"),
    ("2026-05-15", "joint_leave", "Cuti Bersama Kenaikan Yesus Kristus"),
    ("2026-05-28", "joint_leave", "Cuti Bersama Idul Adha"),
    ("2026-12-24", "joint_leave", "Cuti Bersama Natal"),

    # --------------------------------------
    # 2027 NATIONAL HOLIDAYS
    # --------------------------------------

    ("2027-01-01", "national_holiday", "Tahun Baru 2027"),
    ("2027-01-05", "national_holiday", "Isra Mikraj"),
    ("2027-02-06", "national_holiday", "Tahun Baru Imlek"),
    ("2027-03-08", "national_holiday", "Hari Suci Nyepi"),
    ("2027-03-10", "national_holiday", "Idul Fitri 1448 H"),
    ("2027-03-11", "national_holiday", "Idul Fitri 1448 H"),
    ("2027-03-26", "national_holiday", "Wafat Yesus Kristus"),
    ("2027-03-28", "national_holiday", "Hari Kebangkitan Yesus Kristus"),
    ("2027-05-01", "national_holiday", "Hari Buruh Internasional"),
    ("2027-05-06", "national_holiday", "Kenaikan Yesus Kristus"),
    ("2027-05-17", "national_holiday", "Idul Adha 1448 H"),
    ("2027-05-20", "national_holiday", "Hari Raya Waisak"),
    ("2027-06-01", "national_holiday", "Hari Lahir Pancasila"),
    ("2027-06-06", "national_holiday", "Tahun Baru Islam 1449 H"),
    ("2027-08-15", "national_holiday", "Maulid Nabi Muhammad"),
    ("2027-08-17", "national_holiday", "Hari Kemerdekaan RI"),
    ("2027-12-25", "national_holiday", "Hari Natal"),
    ("2027-12-26", "national_holiday", "Isra Mikraj"),

    # --------------------------------------
    # 2027 JOINT LEAVE
    # --------------------------------------

    ("2027-02-05", "joint_leave", "Cuti Bersama Imlek"),
    ("2027-03-09", "joint_leave", "Cuti Bersama Idul Fitri"),
    ("2027-03-12", "joint_leave", "Cuti Bersama Idul Fitri"),
    ("2027-03-15", "joint_leave", "Cuti Bersama Idul Fitri"),
    ("2027-03-25", "joint_leave", "Cuti Bersama Wafat Yesus Kristus"),
    ("2027-05-18", "joint_leave", "Cuti Bersama Idul Adha"),
    ("2027-05-19", "joint_leave", "Cuti Bersama Waisak"),
    ("2027-12-24", "joint_leave", "Cuti Bersama Natal"),
]


# ==========================================
# 3. CREATE HOLIDAY CSV
# ==========================================

def create_holidays():

    rows = []

    for date, calendar_type, name in HOLIDAYS:

        year = int(date[:4])

        source = (
            SOURCE_2026
            if year == 2026
            else SOURCE_2027
        )

        rows.append({
            "date": date,
            "year": year,
            "calendar_type": calendar_type,
            "name": name,
            "source_url": source,
            "verification_status": "official_skb",
        })

    if HOLIDAY_FILE.exists():

        backup = HOLIDAY_FILE.with_suffix(
            ".csv.bak"
        )

        shutil.copy2(
            HOLIDAY_FILE,
            backup
        )

        print("Previous holiday data backed up.")

    with open(
        HOLIDAY_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "date",
                "year",
                "calendar_type",
                "name",
                "source_url",
                "verification_status",
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Holiday records created: {len(rows)}"
    )


# ==========================================
# 4. CREATE EMPTY EVENT TEMPLATE
# ==========================================

def create_events():

    if EVENT_FILE.exists():

        print("Existing event file preserved.")
        return

    columns = [
        "event_id",
        "event_name",
        "start_datetime",
        "end_datetime",
        "category",
        "venue_name",
        "latitude",
        "longitude",
        "scale",
        "source_url",
        "verification_status",
        "notes",
    ]

    with open(
        EVENT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(columns)

    print("Empty Bandung event template created.")


# ==========================================
# 5. CREATE SCHOOL HOLIDAY TEMPLATE
# ==========================================

def create_school_holidays():

    if SCHOOL_FILE.exists():

        print("Existing school holiday file preserved.")
        return

    columns = [
        "start_date",
        "end_date",
        "holiday_name",
        "region",
        "source_url",
        "verification_status",
    ]

    with open(
        SCHOOL_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(columns)

    print("Empty school holiday template created.")


# ==========================================
# 6. MAIN
# ==========================================

def main():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("================================")
    print("CALENDAR INITIALIZATION")
    print("================================")

    create_holidays()
    create_events()
    create_school_holidays()

    print("\nCALENDAR INITIALIZATION COMPLETED")


if __name__ == "__main__":
    main()
