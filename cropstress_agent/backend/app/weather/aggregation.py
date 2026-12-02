"""Alignment of weather series to satellite acquisition dates.

Provides configurable antecedent windows (acquisition day, previous 3/7/14/30
days) with explicit per-variable aggregation rules. Weather on the
acquisition date alone is never treated as sufficient evidence of crop
response — the windows exist precisely so antecedent conditions are visible
alongside the observation.

Missing daily values are ignored in aggregates (never interpolated); an
aggregate over an all-missing window is ``None`` with ``n_obs = 0``.
"""

from __future__ import annotations

from datetime import date as _date, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .base import WeatherSeries

# Window semantics: 0 = the acquisition day itself; k > 0 = the k days
# strictly preceding the acquisition date.
ANTECEDENT_WINDOWS: Tuple[int, ...] = (0, 3, 7, 14, 30)

# Per-variable aggregation rule. Sums for accumulative quantities, means
# otherwise (including derived VPD).
SUM_VARIABLES = frozenset({
    "precipitation_sum",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
})


def aggregation_rule(variable: str) -> str:
    return "sum" if variable in SUM_VARIABLES else "mean"


def _parse_date(text: str) -> _date:
    y, m, d = (int(p) for p in str(text).split("-"))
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
    """Aggregate one variable over explicit dates (None-safe)."""
    values = series.daily.get(variable)
    rule = aggregation_rule(variable)
    if values is None:
        return {"variable": variable, "rule": rule, "value": None, "n_obs": 0,
                "n_dates": len(dates), "available": False}
    index = {d: i for i, d in enumerate(series.dates)}
    picked = [values[index[d]] for d in dates if d in index]
    finite = [v for v in picked if v is not None]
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
    """Window aggregates for one acquisition date.

    Returns ``{window_days: {variable: aggregate-record}}`` under
    ``"windows"``, plus the requested window list and a reminder that the
    acquisition-day window alone is not sufficient crop-response evidence.
    """
    var_list = list(variables) if variables else sorted(series.daily.keys())
    out_windows: Dict[str, Any] = {}
    for w in windows:
        dates = window_dates(acq_date, int(w))
        out_windows[str(int(w))] = {
            "dates": dates,
            "aggregates": {v: aggregate_window(series, v, dates) for v in var_list},
        }
    return {
        "acquisition_date": acq_date,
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
    """Batch variant keyed by acquisition date."""
    return {
        d: aggregate_series_for_date(series, d, windows=windows, variables=variables)
        for d in acq_dates
    }
