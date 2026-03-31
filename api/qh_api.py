from datetime import date, datetime
from typing import Any, Dict, Optional, Union

import requests

BASE_URL = "https://qh-api.corp.hertshtengroup.com/api"
TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0b2tlbl90eXBlIjoiYWNjZXNzIiwiZXhwIjoyMDQzNzQyOTgzLCJpYXQiOjE3MjgzODI5ODMsImp0aSI6ImFiNDRkODA3M2Y2OTQwYTc5YzYzZGFkNjI1NDkyZDc2IiwidXNlcl9pZCI6Nzd9.oOeM6-e9yEobZBqecZgHusF-g_38bz2sBVEsqAU_TQk"


def get_daily_marketdata(
    qh_code: str,
    t: datetime,
    from_t: Optional[datetime] = None,
    limit: int = 1000,
    offset: int = 0,
    token: str = TOKEN,
) -> Dict[str, Any]:
    if from_t is None:
        from_t = t

    payload = {
        "datetime__lte": t.isoformat(),
        "datetime__gte": from_t.isoformat(),
        "limit": limit,
        "offset": offset,
        "qhcode": qh_code,
    }

    url = f"{BASE_URL}/dailymarketdata/"
    response = requests.get(
        url, headers=_get_headers(token), params=payload, verify=False
    )
    return _handle_response(response)


def get_economies(token: str = TOKEN) -> list[str]:
    url = f"{BASE_URL}/economies/"
    response = requests.get(url, headers=_get_headers(token), verify=False)
    return _handle_response(response)


def get_economies_premiums(
    economies: Optional[list[str]] = None, token: str = TOKEN
) -> dict:
    payload = {"economies": _to_string_list(economies)}

    url = f"{BASE_URL}/economies/premiums/"
    response = requests.get(
        url, headers=_get_headers(token), params=payload, verify=False
    )
    return _handle_response(response)


def get_ohlc_products(token: str = TOKEN) -> list[str]:
    """Returns a list of all products available on QH."""
    url = f"{BASE_URL}/ohlc/products/"
    response = requests.get(url, headers=_get_headers(token), verify=False)
    return _handle_response(response)


def get_fairvalue(products: Optional[list[str]] = None, token: str = TOKEN) -> dict:
    """Returns the current fair value of the given products."""
    payload = {"products": _to_string_list(products)}

    url = f"{BASE_URL}/fairvalue/"
    response = requests.get(
        url, headers=_get_headers(token), params=payload, verify=False
    )
    return _handle_response(response)


def get_gtc(
    products: Optional[list[str]] = None, t: Optional[date] = None, token: str = TOKEN
) -> dict:
    payload = {"products": _to_string_list(products)}

    if t is not None:
        payload["date"] = t.isoformat()

    url = f"{BASE_URL}/gtc/"
    response = requests.get(
        url, headers=_get_headers(token), params=payload, verify=False
    )
    return _handle_response(response)


def get_ohlc(
    products: list[str], time_intervals: Union[list[str], str], token: str = TOKEN
) -> dict:
    if isinstance(time_intervals, str):
        time_intervals = [time_intervals] * len(products)

    payload = {
        "products": _to_string_list(products),
        "timeIntervals": _to_string_list(time_intervals),
    }

    url = f"{BASE_URL}/ohlc/"
    response = requests.get(
        url, headers=_get_headers(token), params=payload, verify=False
    )
    return _handle_response(response)


def get_ohlc_v2(
    products: list[str],
    time_intervals: Union[list[str], str],
    count: Optional[int] = None,
    end_date_unix: Optional[int] = None,
    token: str = TOKEN,
) -> dict:
    if isinstance(time_intervals, str):
        time_intervals = [time_intervals] * len(products)

    payload = {
        "instruments": _to_string_list(products),
        "interval": _to_string_list(time_intervals),
        "count": count,
        "end": end_date_unix,
    }

    url = f"{BASE_URL}/v2/ohlc/"
    response = requests.get(
        url, headers=_get_headers(token), params=payload, verify=False
    )
    return _handle_response(response)


def get_tas(products: list[str], dates: list[date], token: str = TOKEN) -> dict:
    payload = {
        "products": ",".join(products),
        "dates": ",".join(x.isoformat() for x in dates),
    }

    url = f"{BASE_URL}/tas/"
    response = requests.get(
        url, headers=_get_headers(token), params=payload, verify=False
    )
    return _handle_response(response)


def get_tas_products(token: str = TOKEN) -> dict:
    url = f"{BASE_URL}/tas/products/"
    response = requests.get(url, headers=_get_headers(token), verify=False)
    return _handle_response(response)


def _to_string_list(x: Optional[list[str]] = None) -> str:
    return "*" if x is None else ",".join(x)


def _get_headers(token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _handle_response(response: requests.Response) -> Union[dict, list]:
    if response.status_code == 200:
        return response.json()
    else:
        return {
            "error": f"Request failed with status code {response.status_code}",
            "response_body": response.text,
            "url": response.url,
            "headers": dict(response.headers),
        }
