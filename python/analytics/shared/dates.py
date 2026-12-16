"""Date parsing and range helpers shared by analytics scripts."""
from __future__ import annotations

import datetime as dt
from typing import List


def _parse_date(s: str) -> dt.date:
    return dt.date.fromisoformat(str(s))

def _daterange(d0: dt.date, d1: dt.date) -> List[dt.date]:
    if d1 < d0:
        raise SystemExit("--date-to must be >= --date-from")
    n = (d1 - d0).days
    return [d0 + dt.timedelta(days=i) for i in range(n + 1)]
