"""Where the sun is over Earth, and how strong.

The Astronomical Almanac's low-precision formulas: the declination within 0.01 degree and the equation of time within
0.05 minute from 1950 to 2050, with 1361 W/m2 at one astronomical unit (Kopp and Lean 2011, doi:10.1029/2010GL045777)
over the square of the almanac's distance.  WRF's ``radconst``, which the radiation carries, moves the sun along a circle
from a fixed 22 March on a 365-day year: its declination is up to 1.2 degrees off, and its 1370 W/m2 is 0.7 % too strong.

:func:`sun_clock` keeps WRF's formulas where they stand and hands them a substitute day and hour, as the regional engine
does (gpuwm.core.solar.almanac_words): the day on which WRF's circle, with its tilt of 23.5 degrees, has the almanac's
declination, and the hour moved by the difference of the two equations of time.  With the correction ``sun`` off
(:mod:`arwen_global.corrections`) both functions return WRF's own words.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import math

SOLAR_CONSTANT_W_M2 = 1361.0
#: The tilt WRF's radconst holds, degrees.
WRF_TILT_DEG = 23.5
_J2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)


def wrf_clock(valid_time: datetime) -> tuple[float, float]:
    """WRF's hour of the UTC day and zero-based fractional day of the year."""
    hour = (valid_time.hour + valid_time.minute / 60.0 + valid_time.second / 3600.0
            + valid_time.microsecond / 3.6e9)
    return hour, valid_time.timetuple().tm_yday - 1.0 + hour / 24.0


def _days(valid_time: datetime) -> float:
    moment = valid_time.replace(tzinfo=timezone.utc) if valid_time.tzinfo is None else valid_time
    return (moment - _J2000).total_seconds() / 86400.0


def almanac(valid_time: datetime) -> tuple[float, float, float, float]:
    """(declination in radians, equation of time in minutes, distance in astronomical units, ecliptic longitude in
    radians) at ``valid_time`` (UTC when it names no zone)."""
    days = _days(valid_time)
    mean = 280.460 + 0.9856474 * days
    anomaly = math.radians(357.528 + 0.9856003 * days)
    longitude = math.radians(mean + 1.915 * math.sin(anomaly) + 0.020 * math.sin(2.0 * anomaly))
    tilt = math.radians(23.439 - 4.0e-7 * days)
    ascension = math.degrees(math.atan2(math.cos(tilt) * math.sin(longitude), math.cos(longitude)))
    distance = 1.00014 - 0.01671 * math.cos(anomaly) - 0.00014 * math.cos(2.0 * anomaly)
    return (math.asin(math.sin(tilt) * math.sin(longitude)),
            4.0 * ((mean - ascension + 180.0) % 360.0 - 180.0), distance, longitude)


def _wrf_equation_of_time_min(julian: float) -> float:
    da = 2.0 * math.pi * (julian - 1.0) / 365.0
    return 229.18 * (0.000075 + 0.001868 * math.cos(da) - 0.032077 * math.sin(da)
                     - 0.014615 * math.cos(2.0 * da) - 0.04089 * math.sin(2.0 * da))


def sun_clock(valid_time: datetime) -> tuple[float, float]:
    """(hour, julian) to read WRF's declination, equation of time and hour angle at."""
    from .corrections import enabled

    hour, julian = wrf_clock(valid_time)
    if not enabled("sun"):
        return hour, julian
    declination, minutes, _, longitude = almanac(valid_time)
    angle = math.asin(math.sin(declination) / math.sin(math.radians(WRF_TILT_DEG)))
    if math.cos(longitude) < 0.0:
        angle = math.pi - angle
    day = (80.0 + (math.degrees(angle) % 360.0) * 365.0 / 360.0) % 365.0
    return hour + (minutes - _wrf_equation_of_time_min(day)) / 60.0, day


def solar_constant(valid_time: datetime) -> float:
    """Sunlight facing the sun at the top of the air, W/m2."""
    return SOLAR_CONSTANT_W_M2 / almanac(valid_time)[2] ** 2


@lru_cache(maxsize=None)
def almanac_radiation_class(parent: type) -> type:
    """The carried radiation ``parent`` under the almanac's sun: its two sun methods, and nothing else."""

    class AlmanacSunRadiation(parent):
        @staticmethod
        def _solar_constant(valid_time) -> float:
            return solar_constant(valid_time)

        def _cosine_zenith(self, valid_time, *, hour_offset_seconds=0.0):
            # The parent's statements at the pair of words that gives the almanac's sun.
            hour, day = sun_clock(valid_time)
            return super()._cosine_zenith(_Words(hour, day), hour_offset_seconds=hour_offset_seconds)

    AlmanacSunRadiation.__name__ = f"AlmanacSun{parent.__name__}"
    AlmanacSunRadiation.__qualname__ = AlmanacSunRadiation.__name__
    return AlmanacSunRadiation


class _Words:
    """An instant whose hour of the day and day of the year read as given (the fields the parent forms them from)."""

    minute = second = microsecond = 0

    def __init__(self, hour: float, day: float):
        self.hour, self.tm_yday = hour, day + 1.0 - hour / 24.0

    def timetuple(self):
        return self
