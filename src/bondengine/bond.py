"""Immutable bond specification and input validation."""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import math

from bondengine.business_days import normalize_business_day_convention
from bondengine.daycount import normalize_convention
from bondengine.schedule import SUPPORTED_FREQUENCIES


@dataclass(frozen=True)
class Bond:
    """Immutable fixed-rate or zero-coupon bond contract (end_of_month=False by default); e.g. Bond(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 0.06, 1)."""

    issue: datetime.date
    maturity: datetime.date
    coupon_rate: float
    frequency: int
    face_value: float = 100.0
    day_count_convention: str = "30/360 US"
    end_of_month: bool = False
    business_day_convention: str = "Unadjusted"
    holidays: frozenset[datetime.date] = frozenset()

    def __post_init__(self) -> None:
        """Validate and canonicalize all bond parameters on construction; e.g. Bond(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 0.06, 1)."""
        if isinstance(self.issue, datetime.datetime) or not isinstance(self.issue, datetime.date):
            raise TypeError(f"issue must be datetime.date (not datetime), got {type(self.issue).__name__}")
        if isinstance(self.maturity, datetime.datetime) or not isinstance(self.maturity, datetime.date):
            raise TypeError(f"maturity must be datetime.date (not datetime), got {type(self.maturity).__name__}")
        if self.issue >= self.maturity:
            raise ValueError(
                f"issue date ({self.issue.isoformat()}) must be strictly before maturity date ({self.maturity.isoformat()})"
            )

        if isinstance(self.coupon_rate, bool) or not isinstance(self.coupon_rate, (int, float)):
            raise TypeError(f"coupon_rate must be numeric, got {type(self.coupon_rate).__name__}")
        if not math.isfinite(self.coupon_rate) or self.coupon_rate < 0:
            raise ValueError(f"coupon_rate must be finite and >= 0, got {self.coupon_rate}")

        if isinstance(self.frequency, bool) or not isinstance(self.frequency, int):
            raise TypeError(f"frequency must be int in {SUPPORTED_FREQUENCIES}, got {type(self.frequency).__name__}")
        if self.frequency not in SUPPORTED_FREQUENCIES:
            raise ValueError(f"frequency must be one of {SUPPORTED_FREQUENCIES}, got {self.frequency}")

        if isinstance(self.face_value, bool) or not isinstance(self.face_value, (int, float)):
            raise TypeError(f"face_value must be numeric, got {type(self.face_value).__name__}")
        if not math.isfinite(self.face_value) or self.face_value <= 0:
            raise ValueError(f"face_value must be finite and > 0, got {self.face_value}")

        if not isinstance(self.end_of_month, bool):
            raise TypeError(f"end_of_month must be bool, got {type(self.end_of_month).__name__}")

        if isinstance(self.holidays, (str, bytes)):
            raise TypeError("holidays must be an iterable of datetime.date, not str or bytes")
        validated_holidays: set[datetime.date] = set()
        for item in self.holidays:
            if isinstance(item, datetime.datetime) or not isinstance(item, datetime.date):
                raise TypeError(f"holiday must be datetime.date (not datetime), got {type(item).__name__}")
            validated_holidays.add(item)

        object.__setattr__(self, "coupon_rate", float(self.coupon_rate))
        object.__setattr__(self, "face_value", float(self.face_value))
        object.__setattr__(self, "day_count_convention", normalize_convention(self.day_count_convention))
        object.__setattr__(
            self,
            "business_day_convention",
            normalize_business_day_convention(self.business_day_convention),
        )
        object.__setattr__(self, "holidays", frozenset(validated_holidays))
