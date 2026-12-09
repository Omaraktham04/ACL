"""Entity lexicon built from the same CSV files that were loaded into the graph.

It knows every driver, constructor, circuit and race, the seasons each driver
and constructor took part in, and the aliases a user may type (surname, full
name, driver code, compact team names such as "redbull", city names...).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import DATA_DIR
from .text import norm

# --- curated aliases --------------------------------------------------------
DRIVER_NICKNAMES = {          # alias -> driverRef
    "checo": "perez", "schumi": "michael_schumacher", "nando": "alonso",
    "kimi": "raikkonen", "lewis": "hamilton", "lando": "norris",
}
CONSTRUCTOR_ALIASES = {       # alias -> constructorRef
    "mercedes amg": "mercedes", "mercedes amg petronas": "mercedes", "merc": "mercedes", "amg": "mercedes",
    "silver arrows": "mercedes",
    "red bull racing": "red_bull", "rbr": "red_bull", "redbull": "red_bull", "red bull honda": "red_bull",
    "oracle red bull": "red_bull",
    "scuderia ferrari": "ferrari", "scuderia": "ferrari", "prancing horse": "ferrari",
    "alpha tauri": "alphatauri", "scuderia alphatauri": "alphatauri",
    "racing bulls": "rb", "visa cash app rb": "rb", "vcarb": "rb", "vcarb f1": "rb",
    "kick sauber": "sauber", "stake": "sauber", "stake f1": "sauber",
    "aston": "aston_martin", "astonmartin": "aston_martin",
    "haas": "haas", "haas f1": "haas", "alpine": "alpine", "alpine f1": "alpine",
    "mclaren f1": "mclaren", "mclaren mercedes": "mclaren",
    "williams racing": "williams", "toro rosso": "toro_rosso", "tororosso": "toro_rosso", "str": "toro_rosso",
    "force india": "force_india", "forceindia": "force_india", "racing point": "racing_point",
    "racingpoint": "racing_point", "alfa romeo": "alfa", "alfaromeo": "alfa", "alfa": "alfa",
    "bmw sauber": "bmw_sauber", "brawn gp": "brawn", "renault f1": "renault",
}
CIRCUIT_ALIASES = {           # alias -> circuitRef
    "cota": "americas", "circuit of the americas": "americas", "austin": "americas",
    "interlagos": "interlagos", "jose carlos pace": "interlagos",
    "spa": "spa", "spa francorchamps": "spa", "francorchamps": "spa",
    "monaco": "monaco", "monte carlo": "monaco",
    "imola": "imola", "enzo e dino ferrari": "imola",
    "albert park": "albert_park", "melbourne": "albert_park",
    "red bull ring": "red_bull_ring", "spielberg": "red_bull_ring", "a1 ring": "red_bull_ring",
    "gilles villeneuve": "villeneuve", "montreal": "villeneuve",
    "catalunya": "catalunya", "barcelona": "catalunya", "montmelo": "catalunya",
    "marina bay": "marina_bay", "yas marina": "yas_marina", "yas island": "yas_marina",
    "losail": "losail", "lusail": "losail", "paul ricard": "ricard", "le castellet": "ricard",
    "hockenheim": "hockenheimring", "nurburgring": "nurburgring", "magny cours": "magny_cours",
    "jeddah corniche": "jeddah", "las vegas": "vegas", "vegas": "vegas",
    "hermanos rodriguez": "rodriguez", "mexico city": "rodriguez",
    "portimao": "portimao", "algarve": "portimao", "sakhir": "bahrain",
    "baku city": "baku", "shanghai": "shanghai", "sepang": "sepang", "suzuka": "suzuka",
    "zandvoort": "zandvoort", "hungaroring": "hungaroring", "silverstone": "silverstone",
    "monza": "monza", "istanbul park": "istanbul", "sochi": "sochi", "mugello": "mugello",
}
# race-name aliases: country / city words -> adjective base used in race names
RACE_ALIASES = {
    "britain": "british", "great britain": "british", "uk": "british", "england": "british",
    "germany": "german", "italy": "italian", "brazil": "brazilian|sao paulo", "mexico": "mexican|mexico city",
    "usa": "united states", "us": "united states", "america": "united states", "austin": "united states",
    "cota": "united states", "spain": "spanish", "japan": "japanese", "china": "chinese",
    "hungary": "hungarian", "belgium": "belgian", "austria": "austrian", "netherlands": "dutch",
    "holland": "dutch", "canada": "canadian", "france": "french", "australia": "australian",
    "russia": "russian", "turkey": "turkish", "portugal": "portuguese", "malaysia": "malaysian",
    "korea": "korean", "india": "indian", "europe": "european", "saudi": "saudi arabian",
    "saudi arabia": "saudi arabian", "jeddah": "saudi arabian", "uae": "abu dhabi", "yas marina": "abu dhabi",
    "switzerland": "swiss", "argentina": "argentine", "south africa": "south african",
    "sweden": "swedish", "morocco": "moroccan", "imola": "emilia romagna|san marino",
    "silverstone": "british", "monza": "italian", "suzuka": "japanese", "interlagos": "brazilian|sao paulo",
    "spa": "belgian", "zandvoort": "dutch", "hungaroring": "hungarian", "baku": "azerbaijan|european",
    "sakhir": "bahrain|sakhir", "melbourne": "australian", "montreal": "canadian", "barcelona": "spanish",
    "shanghai": "chinese", "sepang": "malaysian", "sochi": "russian", "losail": "qatar", "lusail": "qatar",
    "vegas": "las vegas", "marina bay": "singapore", "hockenheim": "german", "nurburgring": "german|eifel|european|luxembourg",
}
# the same event under another official name in some seasons ("the 2023 Brazilian GP" is the
# 2023 São Paulo Grand Prix); used only when the named race does not exist in that season
RACE_EQUIVALENTS = {
    "Brazilian Grand Prix": {"São Paulo Grand Prix"}, "São Paulo Grand Prix": {"Brazilian Grand Prix"},
    "Mexican Grand Prix": {"Mexico City Grand Prix"}, "Mexico City Grand Prix": {"Mexican Grand Prix"},
    "San Marino Grand Prix": {"Emilia Romagna Grand Prix"}, "Emilia Romagna Grand Prix": {"San Marino Grand Prix"},
    "Azerbaijan Grand Prix": {"European Grand Prix"},
}
# famous team names that are also somebody's surname: prefer the constructor
CONSTRUCTOR_FIRST = {"williams", "mclaren", "brabham", "ferrari", "lotus", "stewart", "prost",
                     "surtees", "fittipaldi", "penske", "hesketh", "tyrrell", "jordan", "minardi", "arrows",
                     "ligier", "march", "shadow", "ensign", "theodore", "kojima", "amon", "eagle", "porsche",
                     "maserati", "cooper", "vanwall", "bugatti", "lola", "toleman", "zakspeed", "osella",
                     "alfa romeo", "honda", "toyota", "renault", "sauber", "haas", "red bull", "jaguar", "spyker"}

GENERIC_CIRCUIT_WORDS = {"circuit", "international", "autodromo", "grand", "prix", "street", "nazionale",
                         "di", "de", "del", "da", "do", "park", "city", "the", "autodrom", "ring"}


@dataclass
class Driver:
    id: int
    ref: str
    forename: str
    surname: str
    code: str
    nationality: str
    dob: str
    years: list[int] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.forename} {self.surname}"

    @property
    def label(self) -> str:
        span = f"{self.years[0]}–{self.years[-1]}" if self.years else "no race starts"
        return f"{self.name} ({span})"


@dataclass
class Constructor:
    id: int
    ref: str
    name: str
    nationality: str
    years: list[int] = field(default_factory=list)

    @property
    def label(self) -> str:
        span = f"{self.years[0]}–{self.years[-1]}" if self.years else ""
        return f"{self.name} ({span})" if span else self.name


@dataclass
class Circuit:
    id: int
    ref: str
    name: str
    location: str
    country: str

    @property
    def label(self) -> str:
        return f"{self.name} ({self.location}, {self.country})"


@dataclass
class Race:
    id: int
    year: int
    round: int
    name: str
    date: str
    circuit_id: int

    @property
    def label(self) -> str:
        return f"{self.year} {self.name}"


def _read(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / f"{name}.csv", dtype=str, keep_default_na=False, encoding="utf-8")


class Lexicon:
    def __init__(self, data_dir: Path | str = DATA_DIR):
        data_dir = Path(data_dir)
        drivers = _read(data_dir, "drivers")
        cons = _read(data_dir, "constructors")
        circ = _read(data_dir, "circuits")
        races = _read(data_dir, "races")
        res = _read(data_dir, "results")[["raceId", "driverId", "constructorId"]]

        race_year = dict(zip(races.raceId.astype(int), races.year.astype(int)))
        res = res.assign(year=res.raceId.astype(int).map(race_year))
        d_years = res.groupby(res.driverId.astype(int)).year.apply(lambda s: sorted(set(s))).to_dict()
        self.driver_starts = res.groupby(res.driverId.astype(int)).raceId.nunique().to_dict()
        c_years = res.groupby(res.constructorId.astype(int)).year.apply(lambda s: sorted(set(s))).to_dict()
        self.driver_constructor_years = res.assign(d=res.driverId.astype(int), c=res.constructorId.astype(int)) \
            .groupby(["d", "c"]).year.apply(lambda s: sorted(set(s))).to_dict()

        clean = lambda v: "" if v in ("\\N", None) else str(v).strip()  # noqa: E731
        self.drivers = {int(r.driverId): Driver(int(r.driverId), r.driverRef, clean(r.forename), clean(r.surname),
                                                clean(r.code), clean(r.nationality), clean(r.dob),
                                                d_years.get(int(r.driverId), []))
                        for r in drivers.itertuples()}
        self.constructors = {int(r.constructorId): Constructor(int(r.constructorId), r.constructorRef, clean(r.name),
                                                               clean(r.nationality), c_years.get(int(r.constructorId), []))
                             for r in cons.itertuples()}
        self.circuits = {int(r.circuitId): Circuit(int(r.circuitId), r.circuitRef, clean(r.name), clean(r.location),
                                                   clean(r.country)) for r in circ.itertuples()}
        self.races = {int(r.raceId): Race(int(r.raceId), int(r.year), int(r.round), clean(r.name), clean(r.date)[:10],
                                          int(r.circuitId)) for r in races.itertuples()}
        self.seasons = sorted({r.year for r in self.races.values()})
        self.min_year, self.max_year = self.seasons[0], self.seasons[-1]
        self.race_by_name_year: dict[tuple[str, int], list[int]] = defaultdict(list)
        self.race_by_circuit_year: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.race_names: dict[str, set[str]] = defaultdict(set)  # normalised base -> full names
        for r in self.races.values():
            self.race_by_name_year[(r.name, r.year)].append(r.id)
            self.race_by_circuit_year[(r.circuit_id, r.year)].append(r.id)
            self.race_names[norm(r.name.replace("Grand Prix", ""))].add(r.name)
        self._build_aliases()

    # ------------------------------------------------------------------
    def _add(self, alias: str, etype: str, value) -> None:
        a = norm(alias)
        if a:
            self.alias[a].add((etype, value))
            self.max_ngram = max(self.max_ngram, len(a.split()))

    def _build_aliases(self) -> None:
        self.alias: dict[str, set] = defaultdict(set)
        self.max_ngram = 1
        self.codes: dict[str, set[int]] = defaultdict(set)
        ref_driver = {d.ref: d.id for d in self.drivers.values()}
        for d in self.drivers.values():
            self._add(d.name, "driver", d.id)
            self._add(d.surname, "driver", d.id)
            self._add(d.ref.replace("_", " "), "driver", d.id)
            if d.code:
                self.codes[d.code.upper()].add(d.id)
        for alias, ref in DRIVER_NICKNAMES.items():
            if ref in ref_driver:
                self._add(alias, "driver", ref_driver[ref])
        # a forename that belongs to exactly one driver also names him ("Lando", "Ralf", "Valtteri")
        by_fore = defaultdict(set)
        for d in self.drivers.values():
            if d.forename:
                by_fore[norm(d.forename)].add(d.id)
        from .entities import COMMON_WORDS  # noqa: WPS433 (shared stop list)
        for fore, ids in by_fore.items():
            if len(ids) == 1 and len(fore) >= 4 and fore not in COMMON_WORDS and fore not in self.alias:
                self._add(fore, "driver", next(iter(ids)))
        # a forename shared by several drivers ("Michael", "Max", "George") is only a candidate list:
        # it counts when written with a capital letter, and the usual season / 90%-share / ask rules pick one
        self.shared_forenames: dict[str, list[int]] = {
            fore: sorted(ids) for fore, ids in by_fore.items()
            if len(ids) >= 2 and len(fore) >= 3 and fore not in COMMON_WORDS}
        ref_con = {c.ref: c.id for c in self.constructors.values()}
        for c in self.constructors.values():
            n = norm(c.name)
            self._add(n, "constructor", c.id)
            self._add(n.replace(" ", ""), "constructor", c.id)
            short = " ".join(w for w in n.split() if w not in {"f1", "team", "racing"})
            if short and short != n and len(short) >= 3 and short not in {"point", "bull", "rb"}:
                self._add(short, "constructor", c.id)
            self._add(c.ref.replace("_", " "), "constructor", c.id)
        for alias, ref in CONSTRUCTOR_ALIASES.items():
            if ref in ref_con:
                self._add(alias, "constructor", ref_con[ref])
        ref_circ = {c.ref: c.id for c in self.circuits.values()}
        by_country = defaultdict(set)
        for c in self.circuits.values():
            self._add(c.name, "circuit", c.id)
            core = " ".join(w for w in norm(c.name).split() if w not in GENERIC_CIRCUIT_WORDS)
            if core:
                self._add(core, "circuit", c.id)
            self._add(c.location, "circuit", c.id)
            self._add(c.ref.replace("_", " "), "circuit", c.id)
            by_country[norm(c.country)].add(c.id)
        for country, ids in by_country.items():  # a country names a circuit only if it has one
            if len(ids) == 1 and country not in self.alias:
                self._add(country, "circuit", next(iter(ids)))
        for alias, ref in CIRCUIT_ALIASES.items():
            if ref in ref_circ:
                self._add(alias, "circuit", ref_circ[ref])
        for base, names in self.race_names.items():
            for full in names:
                self._add(base, "race_name", full)
        for alias, bases in RACE_ALIASES.items():
            for base in bases.split("|"):
                for full in self.race_names.get(norm(base), ()):
                    self._add(alias, "race_name", full)

    # ------------------------------------------------------------------
    def label(self, etype: str, value) -> str:
        if etype == "driver":
            return self.drivers[value].name
        if etype == "constructor":
            return self.constructors[value].name
        if etype == "circuit":
            return self.circuits[value].name
        if etype == "race":
            return self.races[value].label
        return str(value)

    def dominant_driver(self, ids, share: float = 0.9) -> int | None:
        """The driver with at least ``share`` of all race starts among ``ids``
        (e.g. Lewis Hamilton vs Duncan Hamilton), else None (e.g. Schumacher)."""
        starts = {i: self.driver_starts.get(i, 0) for i in ids}
        total = sum(starts.values())
        if not total:
            return None
        best = max(starts, key=starts.get)
        return best if starts[best] >= share * total else None

    def drivers_in_years(self, ids, start: int | None, end: int | None) -> list[int]:
        out = []
        for i in ids:
            ys = self.drivers[i].years
            if any((start is None or y >= start) and (end is None or y <= end) for y in ys):
                out.append(i)
        return out

    def constructors_in_years(self, ids, start: int | None, end: int | None) -> list[int]:
        out = []
        for i in ids:
            ys = self.constructors[i].years
            if any((start is None or y >= start) and (end is None or y <= end) for y in ys):
                out.append(i)
        return out

    def races_for(self, names: set[str] | list[str], year: int) -> list[int]:
        out = []
        for n in names:
            out.extend(self.race_by_name_year.get((n, year), []))
        return sorted(set(out))


@lru_cache(maxsize=2)
def get_lexicon(data_dir: str | None = None) -> Lexicon:
    return Lexicon(Path(data_dir) if data_dir else DATA_DIR)
