"""Alignment of weather series to satellite acquisition dates."""

from __future__ import annotations

import math
from datetime import date as _date, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .base import WeatherSeries

ANTECEDENT_WINDOWS: Tuple[int, ...] = (0, 3, 7, 14, 30)

SUM_VARIABLES = frozenset({
    "precipitation_sum",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
})


def aggregation_rule(variable: str) -> str:
    return "sum" if variable in SUM_VARIABLES else "mean"


def _parse_date(text: str) -> _date:
    clean = str(text).strip()[:10]
    y, m, d = (int(p) for p in clean.split("-"))
    return _date(y, m, d)


def window_dates(acq_date: str, window_days: int) -> List[str]:
    """Calendar dates covered by a window relative to an acquisition date."""
    acq = _parse_date(acq_date)
    if window_days <= 0:
        return [acq.isoformat()]
    return [(acq - timedelta(days=k)).isoformat() for k in range(window_days, 0, -1)]


def aggregate_window(
    series: WeatherSeries, variable: str, dates: Sequence[str]
) -> Dict[str, Any]:
    """Aggregate one variable over explicit dates (None/NaN-safe)."""
    values = series.daily.get(variable)
    rule = aggregation_rule(variable)
    if values is None:
        return {"variable": variable, "rule": rule, "value": None, "n_obs": 0,
                "n_dates": len(dates), "available": False}
    index = {d: i for i, d in enumerate(series.dates)}
    picked = [
        values[index[d]]
        for d in dates
        if d in index and index[d] < len(values)
    ]
    finite = [float(v) for v in picked if v is not None and math.isfinite(float(v))]
    if not finite:
        return {"variable": variable, "rule": rule, "value": None, "n_obs": 0,
                "n_dates": len(dates), "available": True}
    agg = sum(finite) if rule == "sum" else sum(finite) / len(finite)
    return {
        "variable": variable,
        "rule": rule,
        "value": round(float(agg), 4),
        "n_obs": len(finite),
        "n_dates": len(dates),
        "available": True,
    }


def aggregate_series_for_date(
    series: WeatherSeries,
    acq_date: str,
    windows: Iterable[int] = ANTECEDENT_WINDOWS,
    variables: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    var_list = list(variables) if variables is not None else sorted(series.daily.keys())
    clean_date = _parse_date(acq_date).isoformat()
    out_windows: Dict[str, Any] = {}
    for w in windows:
        dates = window_dates(clean_date, int(w))
        out_windows[str(int(w))] = {
            "dates": dates,
            "aggregates": {v: aggregate_window(series, v, dates) for v in var_list},
        }
    return {
        "acquisition_date": clean_date,
        "windows": out_windows,
        "note": (
            "window 0 = acquisition day; k > 0 = the k days strictly preceding "
            "acquisition. Acquisition-day weather alone is not sufficient "
            "evidence of crop response."
        ),
    }


def aggregate_series_for_dates(
    series: WeatherSeries,
    acq_dates: Sequence[str],
    windows: Iterable[int] = ANTECEDENT_WINDOWS,
    variables: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    return {
        d: aggregate_series_for_date(series, d, windows=windows, variables=variables)
        for d in acq_dates
    }
