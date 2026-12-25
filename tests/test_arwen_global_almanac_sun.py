"""The sun a plain run radiates with is over the right latitude, at the right hour and as strong as measured.

The instants are the U.S. Naval Observatory's for 2024 and 2026 (Earth's Seasons, UTC): the declination is zero at an
equinox and the tilt at a solstice.  WRF's radconst, which the radiation carries, fails every one of them.
"""
from datetime import datetime, timezone
import math

import numpy as np
import pytest

from arwen_global import corrections, turbo
from arwen_global.clock import solar_declination_and_equation_of_time
from arwen_global.core.rrtmgp import RRTMGPRadiation
from arwen_global.sun import almanac, almanac_radiation_class, sun_clock, wrf_clock
from arwen_global.world.sun import WorldSun

EQUINOXES = (datetime(2024, 3, 20, 3, 6), datetime(2024, 9, 22, 12, 44), datetime(2026, 3, 20, 14, 46),
             datetime(2026, 9, 23, 0, 5))
SOLSTICES = ((datetime(2024, 6, 20, 20, 51), 1), (datetime(2024, 12, 21, 9, 21), -1),
             (datetime(2026, 6, 21, 8, 25), 1), (datetime(2026, 12, 21, 20, 50), -1))
#: (instant, distance in astronomical units): perihelion and aphelion.
DISTANCES = ((datetime(2024, 1, 3, 0, 39), 0.98331), (datetime(2024, 7, 5, 5, 6), 1.01673),
             (datetime(2026, 1, 3, 17, 16), 0.98330), (datetime(2026, 7, 6, 17, 31), 1.01664))


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    for name, _ in corrections.CORRECTIONS.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(turbo, '_EARLIER_PATH', False)


def test_the_declination_is_right_at_every_season():
    for when in EQUINOXES:
        got = math.degrees(solar_declination_and_equation_of_time(when.replace(tzinfo=timezone.utc))[0])
        assert abs(got) < 0.01, (when, got)
    for when, sign in SOLSTICES:
        got = math.degrees(solar_declination_and_equation_of_time(when.replace(tzinfo=timezone.utc))[0])
        assert got == pytest.approx(sign * 23.436, abs=0.01), when


def test_the_strength_is_1361_over_the_distance_squared():
    for when, distance in DISTANCES:
        assert almanac_radiation_class(RRTMGPRadiation)._solar_constant(when) == pytest.approx(1361.0 / distance ** 2, abs=0.6)


def test_the_equation_of_time_is_the_almanacs():
    # Minutes at 12 UTC: the February minimum, the November maximum.
    for when, minutes in ((datetime(2026, 2, 11, 12), -14.2), (datetime(2026, 11, 3, 12), 16.4)):
        got = solar_declination_and_equation_of_time(when.replace(tzinfo=timezone.utc))[1]
        assert got == pytest.approx(minutes, abs=0.1)


def test_every_reader_of_the_sun_has_the_same_one(monkeypatch):
    import sys
    from arwen_global.physics import radiation_between
    monkeypatch.setitem(sys.modules, 'cupy', np)
    lat = np.linspace(-89.5, 89.5, 180, dtype=np.float32)[:, None] * np.ones((1, 90), np.float32)
    lon = np.linspace(-180, 176, 90, dtype=np.float32)[None, :] * np.ones((180, 1), np.float32)
    radiation = object.__new__(almanac_radiation_class(RRTMGPRadiation))
    radiation.latitude_deg, radiation.longitude_deg = lat, lon
    for when in (datetime(2026, 9, 29, 12), datetime(2026, 12, 20, 3), datetime(2024, 2, 29, 21)):
        declination, minutes, _, _ = almanac(when)
        hour = when.hour + minutes / 60.0
        angle = np.deg2rad(15.0 * hour + lon.astype(np.float64) - 180.0)
        want = (np.sin(np.deg2rad(lat)) * math.sin(declination)
                + np.cos(np.deg2rad(lat)) * math.cos(declination) * np.cos(angle))
        for got in (radiation._cosine_zenith(when), radiation_between.cosine_zenith(np, lat, lon, when),
                    WorldSun(brightness=1.1).cosine_zenith(lat, lon, when)):
            assert np.abs(got - want).max() < 3e-6


def test_the_suite_radiates_with_it_and_a_run_that_keeps_wrfs_words_does_not(monkeypatch):
    """The class the native suite builds its radiation from, taken where the suite builds it."""
    from test_radiation_between import _exchange, _options, _sun_modules
    from arwen_global.physics.native_suite import ArwenCudaColumnSuite

    def built():
        modules, seen = _sun_modules(), []
        module = modules['arwen_global.core.rrtmgp']
        stock = module.RRTMGPRadiation

        class Seen(stock):
            def __init__(self, *args, **kwargs):
                seen.append(type(self))
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(module, 'RRTMGPRadiation', Seen)
        ArwenCudaColumnSuite(_options(), array_module=np, modules=modules).step(_exchange())
        monkeypatch.setattr(module, 'RRTMGPRadiation', stock)
        return seen[0].__name__

    when = datetime(2026, 9, 29, 12)
    assert built() == 'AlmanacSunSeen'
    monkeypatch.setenv('ARWEN_GLOBAL_FIX_SUN', '0')
    assert built() == 'Seen'
    assert sun_clock(when) == wrf_clock(when)
    monkeypatch.setenv('GPUWM_NUMERICS', 'strict')
    assert not corrections.enabled('sun')
