"""
Modul penarik dan parser data prakiraan cuaca publik BMKG (tingkat kelurahan/adm4).
Bagian dari proyek UdaRain — Kontributor: Rixq
"""

import logging
import math
from typing import Tuple, Optional
import pandas as pd
import requests

logger = logging.getLogger(__name__)

BMKG_BASE_URL = "https://api.bmkg.go.id/publik/prakiraan-cuaca"
REQUIRED_COLUMNS = [
    "timestamp",
    "cuaca_desc",
    "suhu",
    "kelembapan",
    "kecepatan_angin",
]

# Referensi kode wilayah (adm4) & koordinat sekitar Kota Depok untuk digunakan di UI (Kevin)
DEPOK_LOCATIONS = {
    "Pondok Cina (UI Depok)": {
        "adm4": "32.76.06.1004",
        "lat": -6.3647,
        "lon": 106.8286,
    },
    "Kukusan (Beji)": {
        "adm4": "32.76.06.1005",
        "lat": -6.3694,
        "lon": 106.8161,
    },
    "Beji (Pusat Kecamatan)": {
        "adm4": "32.76.06.1001",
        "lat": -6.3775,
        "lon": 106.8194,
    },
    "Kemiri Muka (Margonda)": {
        "adm4": "32.76.06.1003",
        "lat": -6.3746,
        "lon": 106.8328,
    },
    "Pancoran Mas": {
        "adm4": "32.76.01.1001",
        "lat": -6.3944,
        "lon": 106.8169,
    },
}

# Akses cepat 8 kota besar Indonesia lengkap dengan koordinat & kode wilayah BMKG (adm4)
INDONESIA_MAJOR_CITIES = {
    "Depok": {
        "name": "Depok",
        "label": "Depok, Jawa Barat",
        "admin1": "Jawa Barat",
        "admin2": "Kota Depok",
        "lat": -6.3647,
        "lon": 106.8286,
        "adm4": "32.76.06.1004",
        "bmkg_station": "Pondok Cina, Depok",
    },
    "Jakarta": {
        "name": "Jakarta",
        "label": "Jakarta Pusat, DKI Jakarta",
        "admin1": "DKI Jakarta",
        "admin2": "Kota Jakarta Pusat",
        "lat": -6.1754,
        "lon": 106.8272,
        "adm4": "31.71.01.1001",
        "bmkg_station": "Gambir, Jakarta Pusat",
    },
    "Bandung": {
        "name": "Bandung",
        "label": "Bandung, Jawa Barat",
        "admin1": "Jawa Barat",
        "admin2": "Kota Bandung",
        "lat": -6.9175,
        "lon": 107.6191,
        "adm4": "32.73.05.1001",
        "bmkg_station": "Braga, Bandung",
    },
    "Surabaya": {
        "name": "Surabaya",
        "label": "Surabaya, Jawa Timur",
        "admin1": "Jawa Timur",
        "admin2": "Kota Surabaya",
        "lat": -7.2575,
        "lon": 112.7521,
        "adm4": "35.78.07.1001",
        "bmkg_station": "Genteng, Surabaya",
    },
    "Medan": {
        "name": "Medan",
        "label": "Medan, Sumatera Utara",
        "admin1": "Sumatera Utara",
        "admin2": "Kota Medan",
        "lat": 3.5952,
        "lon": 98.6722,
        "adm4": "12.71.06.1001",
        "bmkg_station": "Kesawan, Medan",
    },
    "Yogyakarta": {
        "name": "Yogyakarta",
        "label": "Yogyakarta, DI Yogyakarta",
        "admin1": "DI Yogyakarta",
        "admin2": "Kota Yogyakarta",
        "lat": -7.7956,
        "lon": 110.3695,
        "adm4": "34.71.05.1001",
        "bmkg_station": "Sosromenduran, Yogyakarta",
    },
    "Denpasar": {
        "name": "Denpasar",
        "label": "Denpasar, Bali",
        "admin1": "Bali",
        "admin2": "Kota Denpasar",
        "lat": -8.6705,
        "lon": 115.2126,
        "adm4": "51.71.03.1001",
        "bmkg_station": "Dauh Puri, Denpasar",
    },
    "Makassar": {
        "name": "Makassar",
        "label": "Makassar, Sulawesi Selatan",
        "admin1": "Sulawesi Selatan",
        "admin2": "Kota Makassar",
        "lat": -5.1477,
        "lon": 119.4327,
        "adm4": "73.71.02.1001",
        "bmkg_station": "Losari, Makassar",
    },
}

# Daftar kecamatan akurat untuk 8 kota besar Indonesia (koordinat & kode ADM4 BMKG)
CITY_KECAMATAN_PRESETS = {
    "Depok": [
        {"name": "Beji (Pondok Cina / UI)", "lat": -6.3647, "lon": 106.8286, "adm4": "32.76.06.1004"},
        {"name": "Pancoran Mas", "lat": -6.3944, "lon": 106.8169, "adm4": "32.76.01.1001"},
        {"name": "Sukmajaya", "lat": -6.3852, "lon": 106.8435, "adm4": "32.76.05.1001"},
        {"name": "Cimanggis", "lat": -6.3672, "lon": 106.8744, "adm4": "32.76.02.1001"},
        {"name": "Cinere", "lat": -6.3375, "lon": 106.7831, "adm4": "32.76.09.1001"},
        {"name": "Sawangan", "lat": -6.4025, "lon": 106.7667, "adm4": "32.76.03.1001"},
        {"name": "Limo", "lat": -6.3658, "lon": 106.7745, "adm4": "32.76.04.1001"},
        {"name": "Tapos", "lat": -6.4256, "lon": 106.8832, "adm4": "32.76.10.1001"},
        {"name": "Cilodong", "lat": -6.4342, "lon": 106.8414, "adm4": "32.76.08.1001"},
        {"name": "Cipayung", "lat": -6.4231, "lon": 106.8056, "adm4": "32.76.07.1001"},
        {"name": "Bojongsari", "lat": -6.4044, "lon": 106.7422, "adm4": "32.76.11.1001"},
    ],
    "Jakarta": [
        {"name": "Gambir (Jakarta Pusat)", "lat": -6.1754, "lon": 106.8272, "adm4": "31.71.01.1001"},
        {"name": "Menteng (Jakarta Pusat)", "lat": -6.1950, "lon": 106.8342, "adm4": "31.71.06.1001"},
        {"name": "Kebayoran Baru (Jakarta Selatan)", "lat": -6.2442, "lon": 106.7997, "adm4": "31.74.07.1001"},
        {"name": "Setiabudi (Jakarta Selatan)", "lat": -6.2165, "lon": 106.8304, "adm4": "31.74.02.1001"},
        {"name": "Cilandak (Jakarta Selatan)", "lat": -6.2906, "lon": 106.7972, "adm4": "31.74.06.1001"},
        {"name": "Tebet (Jakarta Selatan)", "lat": -6.2317, "lon": 106.8511, "adm4": "31.74.01.1001"},
        {"name": "Grogol Petamburan (Jakarta Barat)", "lat": -6.1667, "lon": 106.7894, "adm4": "31.73.02.1001"},
        {"name": "Kelapa Gading (Jakarta Utara)", "lat": -6.1586, "lon": 106.9056, "adm4": "31.72.06.1001"},
        {"name": "Penjaringan (Jakarta Utara)", "lat": -6.1264, "lon": 106.7911, "adm4": "31.72.01.1001"},
        {"name": "Matraman (Jakarta Timur)", "lat": -6.2039, "lon": 106.8639, "adm4": "31.75.01.1001"},
    ],
    "Bandung": [
        {"name": "Sumur Bandung (Braga)", "lat": -6.9175, "lon": 107.6191, "adm4": "32.73.05.1001"},
        {"name": "Coblong (Dago / ITB)", "lat": -6.8895, "lon": 107.6107, "adm4": "32.73.02.1001"},
        {"name": "Bandung Wetan", "lat": -6.9025, "lon": 107.6188, "adm4": "32.73.09.1001"},
        {"name": "Sukasari", "lat": -6.8664, "lon": 107.5886, "adm4": "32.73.01.1001"},
        {"name": "Cidadap", "lat": -6.8631, "lon": 107.6061, "adm4": "32.73.08.1001"},
        {"name": "Cicendo", "lat": -6.9044, "lon": 107.5944, "adm4": "32.73.06.1001"},
        {"name": "Lengkong", "lat": -6.9297, "lon": 107.6247, "adm4": "32.73.13.1001"},
        {"name": "Buahbatu", "lat": -6.9497, "lon": 107.6531, "adm4": "32.73.22.1001"},
        {"name": "Antapani", "lat": -6.9164, "lon": 107.6611, "adm4": "32.73.20.1001"},
    ],
    "Surabaya": [
        {"name": "Genteng", "lat": -7.2575, "lon": 112.7521, "adm4": "35.78.07.1001"},
        {"name": "Gubeng", "lat": -7.2747, "lon": 112.7564, "adm4": "35.78.08.1001"},
        {"name": "Tegalsari", "lat": -7.2722, "lon": 112.7397, "adm4": "35.78.05.1001"},
        {"name": "Wonokromo", "lat": -7.2994, "lon": 112.7375, "adm4": "35.78.04.1001"},
        {"name": "Sukolilo (ITS)", "lat": -7.2892, "lon": 112.7944, "adm4": "35.78.09.1001"},
        {"name": "Rungkut", "lat": -7.3186, "lon": 112.7850, "adm4": "35.78.03.1001"},
        {"name": "Mulyorejo", "lat": -7.2650, "lon": 112.7908, "adm4": "35.78.26.1001"},
        {"name": "Wiyung", "lat": -7.3136, "lon": 112.6961, "adm4": "35.78.20.1001"},
    ],
    "Medan": [
        {"name": "Medan Barat (Kesawan)", "lat": 3.5952, "lon": 98.6722, "adm4": "12.71.06.1001"},
        {"name": "Medan Baru (USU)", "lat": 3.5685, "lon": 98.6562, "adm4": "12.71.17.1001"},
        {"name": "Medan Johor", "lat": 3.5322, "lon": 98.6758, "adm4": "12.71.11.1001"},
        {"name": "Medan Polonia", "lat": 3.5625, "lon": 98.6761, "adm4": "12.71.16.1001"},
        {"name": "Medan Kota", "lat": 3.5750, "lon": 98.6908, "adm4": "12.71.01.1001"},
        {"name": "Medan Petisah", "lat": 3.5928, "lon": 98.6606, "adm4": "12.71.19.1001"},
        {"name": "Medan Maimun", "lat": 3.5719, "lon": 98.6819, "adm4": "12.71.15.1001"},
        {"name": "Medan Helvetia", "lat": 3.6064, "lon": 98.6367, "adm4": "12.71.03.1001"},
        {"name": "Medan Sunggal", "lat": 3.5836, "lon": 98.6228, "adm4": "12.71.02.1001"},
        {"name": "Medan Timur", "lat": 3.6061, "lon": 98.6844, "adm4": "12.71.18.1001"},
        {"name": "Medan Selayang", "lat": 3.5494, "lon": 98.6311, "adm4": "12.71.21.1001"},
        {"name": "Medan Amplas", "lat": 3.5397, "lon": 98.7128, "adm4": "12.71.09.1001"},
    ],
    "Yogyakarta": [
        {"name": "Gedongtengen (Malioboro)", "lat": -7.7956, "lon": 110.3695, "adm4": "34.71.05.1001"},
        {"name": "Gondokusuman", "lat": -7.7831, "lon": 110.3814, "adm4": "34.71.03.1001"},
        {"name": "Jetis", "lat": -7.7825, "lon": 110.3647, "adm4": "34.71.02.1001"},
        {"name": "Danurejan", "lat": -7.7911, "lon": 110.3736, "adm4": "34.71.04.1001"},
        {"name": "Kraton", "lat": -7.8086, "lon": 110.3636, "adm4": "34.71.09.1001"},
        {"name": "Kotagede", "lat": -7.8264, "lon": 110.3994, "adm4": "34.71.14.1001"},
        {"name": "Umbulharjo", "lat": -7.8136, "lon": 110.3886, "adm4": "34.71.13.1001"},
        {"name": "Depok (Sleman / UGM)", "lat": -7.7689, "lon": 110.3900, "adm4": "34.04.07.2001"},
    ],
    "Denpasar": [
        {"name": "Denpasar Barat (Dauh Puri)", "lat": -8.6705, "lon": 115.2126, "adm4": "51.71.03.1001"},
        {"name": "Denpasar Selatan (Sanur)", "lat": -8.7069, "lon": 115.2328, "adm4": "51.71.01.1001"},
        {"name": "Denpasar Timur", "lat": -8.6478, "lon": 115.2431, "adm4": "51.71.02.1001"},
        {"name": "Denpasar Utara", "lat": -8.6361, "lon": 115.2119, "adm4": "51.71.04.1001"},
        {"name": "Kuta (Badung)", "lat": -8.7222, "lon": 115.1711, "adm4": "51.03.01.1001"},
        {"name": "Ubud (Gianyar)", "lat": -8.5069, "lon": 115.2625, "adm4": "51.04.05.1001"},
    ],
    "Makassar": [
        {"name": "Ujung Pandang (Losari)", "lat": -5.1477, "lon": 119.4327, "adm4": "73.71.02.1001"},
        {"name": "Panakkukang", "lat": -5.1544, "lon": 119.4494, "adm4": "73.71.09.1001"},
        {"name": "Rappocini", "lat": -5.1725, "lon": 119.4389, "adm4": "73.71.13.1001"},
        {"name": "Tamalate", "lat": -5.1825, "lon": 119.4136, "adm4": "73.71.10.1001"},
        {"name": "Tamalanrea (UNHAS)", "lat": -5.1342, "lon": 119.4892, "adm4": "73.71.14.1001"},
        {"name": "Makassar", "lat": -5.1431, "lon": 119.4239, "adm4": "73.71.03.1001"},
        {"name": "Mariso", "lat": -5.1589, "lon": 119.4083, "adm4": "73.71.01.1001"},
    ],
}

# Katalog tambahan kode wilayah BMKG (adm4) untuk pencarian kota-kota utama lainnya di Indonesia
_EXTRA_BMKG_CITIES = [
    {"keywords": ("semarang",), "adm4": "33.74.01.1001", "station": "Semarang Tengah, Semarang", "lat": -6.9667, "lon": 110.4167},
    {"keywords": ("bogor",), "adm4": "32.71.03.1001", "station": "Paledang, Bogor", "lat": -6.5971, "lon": 106.8060},
    {"keywords": ("tangerang selatan", "serpong", "bintaro", "ciputat"), "adm4": "36.74.01.1001", "station": "Serpong, Tangerang Selatan", "lat": -6.2886, "lon": 106.7179},
    {"keywords": ("tangerang",), "adm4": "36.71.01.1001", "station": "Sukasari, Tangerang", "lat": -6.1783, "lon": 106.6319},
    {"keywords": ("bekasi",), "adm4": "32.75.01.1001", "station": "Bekasi Jaya, Bekasi", "lat": -6.2383, "lon": 106.9756},
    {"keywords": ("malang",), "adm4": "35.73.02.1001", "station": "Klojen, Malang", "lat": -7.9797, "lon": 112.6304},
    {"keywords": ("solo", "surakarta"), "adm4": "33.72.03.1001", "station": "Sriwedari, Surakarta", "lat": -7.5755, "lon": 110.8243},
    {"keywords": ("palembang",), "adm4": "16.71.06.1001", "station": "Ilir Timur I, Palembang", "lat": -2.9761, "lon": 104.7754},
    {"keywords": ("balikpapan",), "adm4": "64.71.03.1001", "station": "Balikpapan Kota, Balikpapan", "lat": -1.2379, "lon": 116.8529},
    {"keywords": ("samarinda",), "adm4": "64.72.03.1001", "station": "Samarinda Ulu, Samarinda", "lat": -0.4948, "lon": 117.1436},
    {"keywords": ("banjarmasin",), "adm4": "63.71.05.1001", "station": "Banjarmasin Tengah, Banjarmasin", "lat": -3.3194, "lon": 114.5908},
    {"keywords": ("pontianak",), "adm4": "61.71.05.1001", "station": "Pontianak Kota, Pontianak", "lat": -0.0263, "lon": 109.3425},
    {"keywords": ("manado",), "adm4": "71.71.05.1001", "station": "Wenang, Manado", "lat": 1.4748, "lon": 124.8421},
    {"keywords": ("padang",), "adm4": "13.71.03.1001", "station": "Padang Barat, Padang", "lat": -0.9471, "lon": 100.4172},
    {"keywords": ("pekanbaru",), "adm4": "14.71.02.1001", "station": "Pekanbaru Kota, Pekanbaru", "lat": 0.5071, "lon": 101.4478},
    {"keywords": ("bandar lampung", "lampung"), "adm4": "18.71.01.1001", "station": "Kedaton, Bandar Lampung", "lat": -5.3971, "lon": 105.2668},
    {"keywords": ("batam",), "adm4": "21.71.06.1001", "station": "Lubuk Baja, Batam", "lat": 1.1301, "lon": 104.0529},
    {"keywords": ("mataram", "lombok"), "adm4": "52.71.02.1001", "station": "Mataram, Mataram", "lat": -8.5833, "lon": 116.1167},
    {"keywords": ("kupang",), "adm4": "53.71.04.1001", "station": "Oebobo, Kupang", "lat": -10.1772, "lon": 123.6070},
    {"keywords": ("jayapura",), "adm4": "91.71.01.1001", "station": "Jayapura Utara, Jayapura", "lat": -2.5337, "lon": 140.7181},
    {"keywords": ("banda aceh", "aceh"), "adm4": "11.71.01.1001", "station": "Baiturrahman, Banda Aceh", "lat": 5.5483, "lon": 95.3238},
    {"keywords": ("jambi",), "adm4": "15.71.01.1001", "station": "Telanaipura, Jambi", "lat": -1.6101, "lon": 103.6131},
    {"keywords": ("serang",), "adm4": "36.73.01.1001", "station": "Serang, Serang", "lat": -6.1200, "lon": 106.1503},
    {"keywords": ("cirebon",), "adm4": "32.74.03.1001", "station": "Kejaksan, Cirebon", "lat": -6.7063, "lon": 108.5570},
    {"keywords": ("ambon",), "adm4": "81.71.02.1001", "station": "Sirimau, Ambon", "lat": -3.6954, "lon": 128.1814},
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Menghitung jarak (km) antara dua koordinat geografis."""
    radius_km = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2) ** 2
    )
    return 2 * radius_km * math.asin(math.sqrt(a))


def resolve_bmkg_adm4(
    name: str = "",
    admin1: str = "",
    admin2: str = "",
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    max_distance_km: float = 22.0,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Mencocokkan lokasi pencarian dengan kode wilayah BMKG (adm4) yang tersedia.

    Returns
    -------
    tuple[Optional[str], Optional[str]]
        (adm4_code, nama_stasiun_referensi) atau (None, None) jika di luar jangkauan pemetaan.
    """
    search_blob = " ".join(part for part in (name, admin2, admin1) if part).casefold()

    # 1. Cek kecocokan spesifik kelurahan di Depok terlebih dahulu
    for depok_name, info in DEPOK_LOCATIONS.items():
        if depok_name.casefold().split(" (")[0] in search_blob:
            return info["adm4"], depok_name

    # 2. Cek kecocokan nama pada 8 kota utama
    for city_key, info in INDONESIA_MAJOR_CITIES.items():
        if city_key.casefold() in search_blob:
            return info["adm4"], info["bmkg_station"]

    # 3. Cek kecocokan nama pada katalog kota Indonesia tambahan
    for entry in _EXTRA_BMKG_CITIES:
        if any(kw in search_blob for kw in entry["keywords"]):
            return entry["adm4"], entry["station"]

    # 4. Fallback berbasis kedekatan koordinat (maksimal max_distance_km) agar tetap akurat
    if lat is not None and lon is not None:
        candidates = [
            (info["adm4"], info["bmkg_station"], info["lat"], info["lon"])
            for info in INDONESIA_MAJOR_CITIES.values()
        ] + [
            (entry["adm4"], entry["station"], entry["lat"], entry["lon"])
            for entry in _EXTRA_BMKG_CITIES
        ]
        nearest = min(
            candidates,
            key=lambda item: _haversine_km(lat, lon, item[2], item[3]),
        )
        if _haversine_km(lat, lon, nearest[2], nearest[3]) <= max_distance_km:
            return nearest[0], nearest[1]

    return None, None


def _empty_bmkg_dataframe() -> pd.DataFrame:
    """Mengembalikan DataFrame kosong dengan skema kolom standar BMKG."""
    return pd.DataFrame(columns=REQUIRED_COLUMNS)


def fetch_bmkg_with_status(
    adm4_code: str, timeout: int = 10
) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Menarik data prakiraan cuaca BMKG beserta pesan status/peringatan untuk UI.

    Parameters
    ----------
    adm4_code : str
        Kode wilayah tingkat kelurahan/desa Kemendagri (contoh: '32.76.06.1004').
    timeout : int, default=10
        Batas waktu tunggu HTTP request dalam detik.

    Returns
    -------
    tuple[pd.DataFrame, Optional[str]]
        (DataFrame hasil parsing, pesan error/peringatan jika gagal atau None jika sukses)
    """
    if not adm4_code or not isinstance(adm4_code, str):
        return _empty_bmkg_dataframe(), "Kode wilayah adm4 BMKG tidak valid."

    headers = {
        "User-Agent": "UdaRain-Dashboard/1.0 (Academic-Project)",
        "Accept": "application/json",
    }

    try:
        response = requests.get(
            BMKG_BASE_URL,
            params={"adm4": adm4_code.strip()},
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()

        data_list = payload.get("data", [])
        if not data_list or not isinstance(data_list, list):
            return (
                _empty_bmkg_dataframe(),
                f"Data prakiraan BMKG kosong untuk kode wilayah {adm4_code}.",
            )

        # Struktur JSON BMKG: data[0]["cuaca"] adalah list of lists (per hari -> per 3 jam)
        cuaca_nested = data_list[0].get("cuaca", [])
        records = []

        for daily_block in cuaca_nested:
            if not isinstance(daily_block, list):
                continue
            for item in daily_block:
                if not isinstance(item, dict):
                    continue

                # Prioritaskan local_datetime (sudah dalam WIB / Asia/Jakarta)
                raw_time = item.get("local_datetime") or item.get("datetime")
                if not raw_time:
                    continue

                records.append(
                    {
                        "timestamp": raw_time,
                        "cuaca_desc": item.get("weather_desc", "Tidak Diketahui"),
                        "suhu": item.get("t"),
                        "kelembapan": item.get("hu"),
                        "kecepatan_angin": item.get("ws"),
                    }
                )

        if not records:
            return (
                _empty_bmkg_dataframe(),
                "Format jadwal cuaca BMKG tidak ditemukan dalam respons API.",
            )

        df = pd.DataFrame(records)

        # Konversi tipe data & standardisasi timestamp (WIB naive agar cocok dengan Open-Meteo)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        if df["timestamp"].dt.tz is not None:
            df["timestamp"] = (
                df["timestamp"].dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
            )

        for numeric_col in ["suhu", "kelembapan", "kecepatan_angin"]:
            df[numeric_col] = pd.to_numeric(df[numeric_col], errors="coerce")

        df = (
            df.dropna(subset=["timestamp"])
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        return df[REQUIRED_COLUMNS], None

    except requests.exceptions.Timeout:
        msg = "Koneksi ke server BMKG timeout. Menampilkan prediksi model internal saja."
        logger.warning(msg)
        return _empty_bmkg_dataframe(), msg
    except requests.exceptions.RequestException as exc:
        msg = f"Gagal menghubungi API BMKG ({exc.__class__.__name__})."
        logger.warning(msg)
        return _empty_bmkg_dataframe(), msg
    except (ValueError, KeyError, TypeError) as exc:
        msg = f"Gagal mem-parsing data JSON BMKG: {exc}"
        logger.error(msg)
        return _empty_bmkg_dataframe(), msg


def get_bmkg_forecast(adm4_code: str, timeout: int = 10) -> pd.DataFrame:
    """
    Kontrak fungsi utama sesuai Master Blueprint.
    Mengambil & mem-parsing prakiraan cuaca BMKG menjadi DataFrame bersih.

    Parameters
    ----------
    adm4_code : str
        Kode wilayah tingkat kelurahan (misal '32.76.06.1004' untuk Pondok Cina).
    timeout : int, default=10
        Batas waktu request HTTP dalam detik.

    Returns
    -------
    pd.DataFrame
        Kolom: ['timestamp', 'cuaca_desc', 'suhu', 'kelembapan', 'kecepatan_angin'].
        Mengembalikan DataFrame kosong berkolom sama jika API BMKG gagal/down.
    """
    df, _ = fetch_bmkg_with_status(adm4_code=adm4_code, timeout=timeout)
    return df


if __name__ == "__main__":
    sample_adm4 = DEPOK_LOCATIONS["Pondok Cina (UI Depok)"]["adm4"]
    df_bmkg, warning_msg = fetch_bmkg_with_status(sample_adm4)
    if warning_msg:
        print(f"[PERINGATAN]: {warning_msg}")
    print(f"Jumlah baris data BMKG: {len(df_bmkg)}")
    print(df_bmkg.head(8))
