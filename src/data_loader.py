import sqlite3
from pathlib import Path
import pandas as pd
import requests

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "udarain_cache.db"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
NOMINATIM_HEADERS = {
    "User-Agent": "UdaRain-Dashboard/2.0 (Academic-Project; Indonesia-Weather-AQ)",
    "Accept-Language": "id,en;q=0.8",
}


def _extract_id_address_parts(address: dict, fallback_name: str = "") -> dict:
    """Mengekstrak komponen alamat Indonesia (kelurahan, kecamatan, kota, provinsi) dari Nominatim."""
    kelurahan = (
        address.get("village")
        or address.get("suburb")
        or address.get("neighbourhood")
        or address.get("hamlet")
        or ""
    ).strip()
    kecamatan = (
        address.get("city_district")
        or address.get("district")
        or address.get("municipality")
        or address.get("suburb")
        or ""
    ).strip()
    kota = (
        address.get("city")
        or address.get("town")
        or address.get("county")
        or address.get("regency")
        or ""
    ).strip()
    provinsi = (address.get("state") or address.get("region") or "").strip()

    primary = kecamatan or kelurahan or kota or fallback_name.strip()
    parts: list[str] = []
    for part in (kelurahan if kelurahan and kelurahan.casefold() != primary.casefold() else "", primary, kota, provinsi):
        if part and part.casefold() not in {p.casefold() for p in parts}:
            parts.append(part)

    return {
        "name": primary or fallback_name.strip() or "Lokasi Terpilih",
        "kecamatan": kecamatan,
        "admin2": kota,
        "admin1": provinsi,
        "label": ", ".join(parts) if parts else fallback_name.strip(),
    }


def search_indonesia_locations(
    query: str,
    count: int = 8,
    timeout: int = 10,
) -> list[dict]:
    """
    Mencari kota, kecamatan, kelurahan, atau alamat di seluruh Indonesia.
    Menggabungkan Open-Meteo Geocoding API (countryCode='ID') dan Nominatim OSM
    agar hasil pencarian presisi hingga tingkat kecamatan/kelurahan.
    """
    cleaned = (query or "").strip()
    if len(cleaned) < 2:
        return []

    locations: list[dict] = []
    seen: set[tuple[str, float, float]] = set()

    def _add_location(entry: dict) -> None:
        lat_f = round(float(entry["lat"]), 4)
        lon_f = round(float(entry["lon"]), 4)
        dedup_key = (entry["label"].casefold(), round(lat_f, 2), round(lon_f, 2))
        if dedup_key in seen:
            return
        seen.add(dedup_key)
        entry["lat"] = lat_f
        entry["lon"] = lon_f
        locations.append(entry)

    # 1. Open-Meteo Geocoding API (cepat, resmi, filter Indonesia)
    try:
        params = {
            "name": cleaned,
            "count": max(1, min(int(count), 20)),
            "language": "id",
            "format": "json",
            "countryCode": "ID",
        }
        response = requests.get(GEOCODING_URL, params=params, timeout=timeout)
        response.raise_for_status()
        raw_results = response.json().get("results") or []

        for item in raw_results:
            if (item.get("country_code") or "").upper() != "ID":
                continue
            name = (item.get("name") or "").strip()
            lat = item.get("latitude")
            lon = item.get("longitude")
            if not name or lat is None or lon is None:
                continue

            admin1 = (item.get("admin1") or "").strip()
            admin2 = (item.get("admin2") or "").strip()
            admin3 = (item.get("admin3") or "").strip()
            parts = [name]
            for region in (admin3, admin2, admin1):
                if region and region.casefold() not in {p.casefold() for p in parts}:
                    parts.append(region)

            _add_location(
                {
                    "name": name,
                    "kecamatan": admin3,
                    "admin1": admin1,
                    "admin2": admin2,
                    "admin3": admin3,
                    "label": ", ".join(parts),
                    "lat": float(lat),
                    "lon": float(lon),
                    "country_code": "ID",
                    "timezone": item.get("timezone") or "Asia/Jakarta",
                }
            )
    except requests.RequestException:
        pass

    # 2. Nominatim OSM untuk hasil spesifik tingkat kecamatan / kelurahan / alamat jalan
    try:
        nom_params = {
            "q": cleaned,
            "countrycodes": "id",
            "format": "jsonv2",
            "addressdetails": 1,
            "limit": max(1, min(int(count), 10)),
        }
        r_nom = requests.get(
            NOMINATIM_SEARCH_URL,
            params=nom_params,
            headers=NOMINATIM_HEADERS,
            timeout=min(timeout, 8),
        )
        r_nom.raise_for_status()
        for item in r_nom.json() or []:
            lat = item.get("lat")
            lon = item.get("lon")
            if lat is None or lon is None:
                continue
            addr = item.get("address") or {}
            fallback = (item.get("name") or item.get("display_name") or "").split(",")[0]
            parsed = _extract_id_address_parts(addr, fallback_name=fallback)
            _add_location(
                {
                    "name": parsed["name"],
                    "kecamatan": parsed["kecamatan"],
                    "admin1": parsed["admin1"],
                    "admin2": parsed["admin2"],
                    "admin3": parsed["kecamatan"],
                    "label": parsed["label"],
                    "lat": float(lat),
                    "lon": float(lon),
                    "country_code": "ID",
                    "timezone": "Asia/Jakarta",
                }
            )
    except requests.RequestException:
        pass

    return locations[: max(count, 10)]


def search_kecamatan_in_city(
    city_name: str,
    admin1: str = "",
    limit: int = 15,
    timeout: int = 8,
) -> list[dict]:
    """Mengambil daftar kecamatan di dalam sebuah kota/kabupaten Indonesia via Nominatim OSM."""
    cleaned_city = (city_name or "").strip()
    if not cleaned_city:
        return []

    query = f"kecamatan {cleaned_city}, {admin1}, Indonesia" if admin1 else f"kecamatan {cleaned_city}, Indonesia"
    try:
        r = requests.get(
            NOMINATIM_SEARCH_URL,
            params={
                "q": query,
                "countrycodes": "id",
                "format": "jsonv2",
                "addressdetails": 1,
                "limit": limit,
            },
            headers=NOMINATIM_HEADERS,
            timeout=timeout,
        )
        r.raise_for_status()
        items = r.json() or []
    except requests.RequestException:
        return []

    results: list[dict] = []
    seen_names: set[str] = set()
    for item in items:
        lat = item.get("lat")
        lon = item.get("lon")
        if lat is None or lon is None:
            continue
        raw_name = (item.get("name") or "").strip()
        if not raw_name:
            continue
        clean_name = raw_name.replace("Kecamatan ", "").strip()
        if clean_name.casefold() in seen_names or clean_name.casefold() == cleaned_city.casefold():
            continue
        seen_names.add(clean_name.casefold())
        addr = item.get("address") or {}
        prov = (addr.get("state") or admin1 or "").strip()
        results.append(
            {
                "name": clean_name,
                "kecamatan": clean_name,
                "admin1": prov,
                "admin2": cleaned_city,
                "label": f"Kec. {clean_name}, {cleaned_city}" + (f", {prov}" if prov else ""),
                "lat": round(float(lat), 4),
                "lon": round(float(lon), 4),
            }
        )
    return sorted(results, key=lambda x: x["name"])


def reverse_geocode_indonesia(lat: float, lon: float, timeout: int = 8) -> dict:
    """Mengubah koordinat GPS pengguna menjadi nama kecamatan, kota, dan provinsi di Indonesia."""
    fallback = {
        "name": "Lokasi Anda",
        "kecamatan": "",
        "admin1": "Indonesia",
        "admin2": "",
        "label": f"Lokasi Anda ({lat:.4f}, {lon:.4f})",
        "lat": round(float(lat), 4),
        "lon": round(float(lon), 4),
    }
    try:
        r = requests.get(
            NOMINATIM_REVERSE_URL,
            params={
                "lat": lat,
                "lon": lon,
                "format": "jsonv2",
                "addressdetails": 1,
                "zoom": 14,
            },
            headers=NOMINATIM_HEADERS,
            timeout=timeout,
        )
        r.raise_for_status()
        payload = r.json() or {}
        addr = payload.get("address") or {}
        if not addr:
            return fallback
        parsed = _extract_id_address_parts(addr, fallback_name="Lokasi Anda")
        return {
            "name": parsed["name"],
            "kecamatan": parsed["kecamatan"],
            "admin1": parsed["admin1"] or "Indonesia",
            "admin2": parsed["admin2"],
            "label": parsed["label"],
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
        }
    except requests.RequestException:
        return fallback


def fetch_open_meteo_history(
    lat: float = -6.3645,
    lon: float = 106.8287,
    start_date: str = "2023-01-01",
    end_date: str = "2026-11-12",
) -> pd.DataFrame:
    """Menarik dan menggabungkan data historis kualitas udara & cuaca per jam."""
    air_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    air_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "pm2_5,pm10,us_aqi",
        "domains": "cams_global",
        "timezone": "Asia/Jakarta",
    }
    r_air = requests.get(air_url, params=air_params, timeout=60)
    r_air.raise_for_status()
    df_air = pd.DataFrame(r_air.json()["hourly"])

    weather_url = "https://archive-api.open-meteo.com/v1/archive"
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m",
        "timezone": "Asia/Jakarta",
    }
    r_weather = requests.get(weather_url, params=weather_params, timeout=60)
    r_weather.raise_for_status()
    df_weather = pd.DataFrame(r_weather.json()["hourly"])

    df = pd.merge(df_air, df_weather, on="time", how="inner")
    df["time"] = pd.to_datetime(df["time"])
    return df


def fetch_open_meteo_current(
    lat: float = -6.3645,
    lon: float = 106.8287,
    past_days: int = 2,
    forecast_days: int = 1,
) -> pd.DataFrame:
    """Menarik data 48 jam terakhir + 24 jam ke depan untuk inferensi model & UI."""
    air_params = {
        "latitude": lat,
        "longitude": lon,
        "past_days": past_days,
        "forecast_days": forecast_days,
        "hourly": "pm2_5,pm10,us_aqi",
        "domains": "cams_global",
        "timezone": "Asia/Jakarta",
    }
    r_air = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params=air_params,
        timeout=30,
    )
    r_air.raise_for_status()
    df_air = pd.DataFrame(r_air.json()["hourly"])

    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "past_days": past_days,
        "forecast_days": forecast_days,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m",
        "timezone": "Asia/Jakarta",
    }
    r_weather = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params=weather_params,
        timeout=30,
    )
    r_weather.raise_for_status()
    df_weather = pd.DataFrame(r_weather.json()["hourly"])

    df = pd.merge(df_air, df_weather, on="time", how="inner")
    df["time"] = pd.to_datetime(df["time"])
    return df


def save_to_sqlite(df: pd.DataFrame, table_name: str = "historical_depok") -> None:
    """Menyimpan DataFrame ke database SQLite lokal."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False)


def load_from_sqlite(table_name: str = "historical_depok") -> pd.DataFrame:
    """Membaca DataFrame dari database SQLite lokal."""
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
    df["time"] = pd.to_datetime(df["time"])
    return df


if __name__ == "__main__":
    print("Mengunduh data historis Depok (2023 - 2026)...")
    df_hist = fetch_open_meteo_history()
    save_to_sqlite(df_hist, "historical_depok")
    print(f"Selesai! Total {len(df_hist)} baris tersimpan ke {DB_PATH}")
    print(df_hist.tail(3))