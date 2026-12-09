"""Library of parameterised Cypher templates (the language model never writes Cypher).

Conventions
* Only the Milestone 2 schema is used, with its relationship directions:
  (Race)-[:AT_CIRCUIT]->(Circuit), (Race)-[:IN_SEASON]->(Season),
  (Result|Qualifying|PitStop)-[:FOR_RACE]->(Race), (Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver),
  (Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor), (Result)-[:HAS_STATUS]->(Status).
* Every value from the user arrives as a query parameter ($driver_id, $race_id ...);
  user text is never concatenated into Cypher.
* Every template returns named columns and ends with LIMIT or an aggregation.
* Optional filters use the "$p IS NULL OR ..." idiom, so one template answers
  many questions (career vs one season vs a range, all drivers vs one driver).
* ``$before_date`` (a date) restricts a template to races strictly before a
  given race; the prediction explainer uses it for pre-race graph facts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

FINISHED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"
YEAR_FILTER = "($start_year IS NULL OR r.year >= $start_year) AND ($end_year IS NULL OR r.year <= $end_year)"
DATE_FILTER = "($before_date IS NULL OR r.date < $before_date)"


@dataclass
class Template:
    id: str
    intent: str
    description: str
    cypher: str
    params: list[str]
    scope: str
    hops: str
    graph_cypher: str | None = None          # returns nodes/rels for the subgraph view
    key_columns: list[str] = field(default_factory=list)   # facts an answer must contain

    @property
    def graphical(self) -> bool:
        return self.graph_cypher is not None


T: dict[str, Template] = {}


def _add(t: Template) -> None:
    T[t.id] = t


# ---------------------------------------------------------------- driver performance
_add(Template(
    "driver_season_stats", "driver_season_stats",
    "Points, wins, podiums, races and best finish of one driver (season, range or career).",
    f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEAR_FILTER} AND {DATE_FILTER}
WITH d, r, s,
     sum(res.points) AS race_points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS race_wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS race_podiums,
     min(res.position) AS race_best
RETURN d.forename + ' ' + d.surname AS driver,
       min(s.year) AS first_season,
       max(s.year) AS last_season,
       count(r) AS races,
       sum(race_points) AS points,
       sum(race_wins) AS wins,
       sum(race_podiums) AS podiums,
       min(race_best) AS best_finish""",
    ["driver_id", "start_year", "end_year", "before_date"],
    "Grand Prix results only: points are the race points in the results table, so sprint-race points and "
    "historic dropped-score rules are not included and totals can differ from official championship standings.",
    "Driver<-Result->Race->Season (3 hops)",
    key_columns=["driver", "points", "wins", "podiums", "races"],
))

_add(Template(
    "driver_circuit_record", "driver_circuit_record",
    "A driver's starts, wins, podiums, average and best finish at one circuit.",
    f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit_id}})
WHERE {YEAR_FILTER} AND {DATE_FILTER}
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
WITH d, c, r,
     count(res) AS entries,
     sum(res.positionOrder) AS order_sum,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS race_wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS race_podiums,
     min(res.position) AS race_best,
     sum(res.points) AS race_points
RETURN d.forename + ' ' + d.surname AS driver,
       c.circuit_name AS circuit,
       min(r.year) AS first_year,
       max(r.year) AS last_year,
       count(r) AS race_starts,
       sum(race_wins) AS wins,
       sum(race_podiums) AS podiums,
       round(toFloat(sum(order_sum)) / sum(entries), 2) AS avg_finish_position,
       min(race_best) AS best_finish,
       sum(race_points) AS points""",
    ["driver_id", "circuit_id", "start_year", "end_year", "before_date"],
    "Counts races the driver started at this circuit (non-qualifiers and withdrawals excluded); the average "
    "finishing position uses the final classification order, so retirements count at the back.",
    "Driver<-Result->Race->Circuit, Result->Status (4 hops)",
    key_columns=["driver", "circuit", "race_starts", "wins", "podiums", "avg_finish_position"],
))

# ---------------------------------------------------------------- constructor performance
_add(Template(
    "constructor_season_stats", "constructor_season_stats",
    "Points, wins, podium finishes and races of one constructor (season, range or overall).",
    f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEAR_FILTER} AND {DATE_FILTER}
WITH c, r, s,
     count(res) AS race_entries,
     sum(res.points) AS race_points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS race_wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS race_podiums
RETURN c.constructor_name AS constructor,
       min(s.year) AS first_season,
       max(s.year) AS last_season,
       count(r) AS races,
       sum(race_entries) AS car_entries,
       sum(race_points) AS points,
       sum(race_wins) AS wins,
       sum(race_podiums) AS podium_finishes""",
    ["constructor_id", "start_year", "end_year", "before_date"],
    "Sum of the race points scored by the team's cars in Grand Prix results; sprint points and championship "
    "penalties are not included, so totals can differ from official constructors' standings. A podium finish "
    "is counted per car.",
    "Constructor<-Result->Race->Season (3 hops)",
    key_columns=["constructor", "points", "wins", "podium_finishes"],
))

_add(Template(
    "constructor_reliability", "constructor_reliability",
    "Entries, classified finishes, non-finishes and finish rate of a constructor.",
    f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)
WHERE {YEAR_FILTER} AND {DATE_FILTER}
MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH c, count(res) AS entries,
     sum(CASE WHEN {FINISHED} THEN 1 ELSE 0 END) AS classified_finishes,
     min(r.year) AS first_season, max(r.year) AS last_season
RETURN c.constructor_name AS constructor, first_season, last_season, entries, classified_finishes,
       entries - classified_finishes AS not_classified,
       round(toFloat(classified_finishes) / entries, 3) AS finish_rate""",
    ["constructor_id", "start_year", "end_year", "before_date"],
    "A classified finish is a result with status 'Finished' or '+N Lap(s)'; every other status (accidents, "
    "mechanical failures, disqualifications) counts as not classified. Rates are per car entry.",
    "Constructor<-Result->Race, Result->Status (3 hops)",
    key_columns=["constructor", "entries", "classified_finishes", "finish_rate"],
))

_add(Template(
    "constructor_nonfinish_reasons", "constructor_reliability",
    "The most frequent non-finish statuses of a constructor.",
    f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)
WHERE {YEAR_FILTER} AND {DATE_FILTER}
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT {FINISHED}
RETURN st.status AS non_finish_reason, count(*) AS times
ORDER BY times DESC, non_finish_reason ASC
LIMIT 5""",
    ["constructor_id", "start_year", "end_year", "before_date"],
    "Top five non-finish statuses recorded for the team's cars.",
    "Constructor<-Result->Race, Result->Status (3 hops)",
    key_columns=["non_finish_reason", "times"],
))

# ---------------------------------------------------------------- head-to-head
_add(Template(
    "h2h_teammates", "head_to_head",
    "Two drivers in the races where they drove for the same constructor.",
    """
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(a:Result)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(b:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver2_id})
MATCH (a)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(b)
WHERE ($constructor_id IS NULL OR c.constructorId = $constructor_id)
  AND ($start_year IS NULL OR r.year >= $start_year) AND ($end_year IS NULL OR r.year <= $end_year)
WITH d1, d2, c, r,
     sum(CASE WHEN a.positionOrder - b.positionOrder < 0 THEN 1 ELSE 0 END) AS race_ahead_1,
     sum(CASE WHEN b.positionOrder - a.positionOrder < 0 THEN 1 ELSE 0 END) AS race_ahead_2
WITH d1, d2, c, count(r) AS shared_races, sum(race_ahead_1) AS ahead_1, sum(race_ahead_2) AS ahead_2,
     min(r.year) AS first_season, max(r.year) AS last_season
RETURN d1.forename + ' ' + d1.surname AS driver_1,
       d2.forename + ' ' + d2.surname AS driver_2,
       c.constructor_name AS constructor, first_season, last_season, shared_races,
       ahead_1 AS driver_1_finished_ahead, ahead_2 AS driver_2_finished_ahead
ORDER BY shared_races DESC, constructor ASC
LIMIT 5""",
    ["driver_id", "driver2_id", "constructor_id", "start_year", "end_year"],
    "Team-mate comparison: only races where both drivers drove for the same constructor; 'finished ahead' "
    "means a smaller final classification order (a retirement counts as finishing behind).",
    "Driver<-Result->Race<-Result->Driver, Result->Constructor<-Result (5 hops)",
    key_columns=["driver_1", "driver_2", "shared_races", "driver_1_finished_ahead", "driver_2_finished_ahead"],
))

_add(Template(
    "h2h_all_races", "head_to_head",
    "Two drivers in every race both entered (used when they were never team-mates).",
    """
MATCH (d1:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(a:Result)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(b:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver2_id})
WHERE ($start_year IS NULL OR r.year >= $start_year) AND ($end_year IS NULL OR r.year <= $end_year)
WITH d1, d2, r,
     sum(CASE WHEN a.positionOrder - b.positionOrder < 0 THEN 1 ELSE 0 END) AS race_ahead_1,
     sum(CASE WHEN b.positionOrder - a.positionOrder < 0 THEN 1 ELSE 0 END) AS race_ahead_2
RETURN d1.forename + ' ' + d1.surname AS driver_1,
       d2.forename + ' ' + d2.surname AS driver_2,
       'any team (never team-mates in this period)' AS constructor,
       min(r.year) AS first_season, max(r.year) AS last_season,
       count(r) AS shared_races,
       sum(race_ahead_1) AS driver_1_finished_ahead,
       sum(race_ahead_2) AS driver_2_finished_ahead""",
    ["driver_id", "driver2_id", "start_year", "end_year"],
    "The two drivers were not team-mates in this period, so this compares every race both entered, "
    "whatever car each drove; 'finished ahead' compares the final classification order.",
    "Driver<-Result->Race<-Result->Driver (4 hops)",
    key_columns=["driver_1", "driver_2", "shared_races", "driver_1_finished_ahead", "driver_2_finished_ahead"],
))

# ---------------------------------------------------------------- race and circuit facts
_add(Template(
    "race_result", "race_result",
    "Winner and podium of one race with team, grid slot and points.",
    """
MATCH (s:Season)<-[:IN_SEASON]-(r:Race {raceId: $race_id})-[:AT_CIRCUIT]->(c:Circuit)
MATCH (r)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(t:Constructor)
WHERE res.position IS NOT NULL AND res.position <= $top_n
RETURN s.year AS season, r.name AS race, r.date AS date, c.circuit_name AS circuit,
       res.position AS position, d.forename + ' ' + d.surname AS driver,
       t.constructor_name AS constructor, res.grid AS grid, res.points AS points
ORDER BY position ASC, driver ASC
LIMIT 10""",
    ["race_id", "top_n"],
    "Official finishing positions of this Grand Prix (top three unless more were asked for).",
    "Season<-Race->Circuit, Race<-Result->Driver, Result->Constructor (5 hops)",
    graph_cypher="""
MATCH (s:Season)<-[i:IN_SEASON]-(r:Race {raceId: $race_id})-[a:AT_CIRCUIT]->(c:Circuit)
MATCH (r)<-[f:FOR_RACE]-(res:Result)-[b:BY_DRIVER]->(d:Driver)
MATCH (res)-[fc:FOR_CONSTRUCTOR]->(t:Constructor)
WHERE res.position IS NOT NULL AND res.position <= $top_n
RETURN s, r, c, res, d, t, i, a, f, b, fc
LIMIT 10""",
    key_columns=["position", "driver", "constructor"],
))

_add(Template(
    "circuit_info", "circuit_info",
    "Location of a circuit and the championship races it has held.",
    """
MATCH (c:Circuit {circuitId: $circuit_id})
OPTIONAL MATCH (c)<-[:AT_CIRCUIT]-(r:Race)
WITH c, r.name AS gp, count(r) AS n, min(r.year) AS fy, max(r.year) AS ly
WITH c, sum(n) AS races_held, min(fy) AS first_year, max(ly) AS last_year, collect(gp) AS names
RETURN c.circuit_name AS circuit, c.circuit_loc AS location, c.circuit_country AS country,
       c.lat AS latitude, c.lng AS longitude, races_held, first_year, last_year,
       names AS grand_prix_names""",
    ["circuit_id"],
    "World Championship races held at the circuit in the dataset.",
    "Circuit<-Race (1 hop)",
    key_columns=["circuit", "location", "country", "races_held", "first_year", "last_year"],
))

_add(Template(
    "circuit_top_winners", "circuit_info",
    "Drivers with the most wins at a circuit.",
    """
MATCH (c:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.position = 1
WITH d, r, count(res) AS n
RETURN d.forename + ' ' + d.surname AS driver, count(r) AS wins_at_circuit, max(r.year) AS last_win
ORDER BY wins_at_circuit DESC, last_win DESC, driver ASC
LIMIT 5""",
    ["circuit_id"],
    "Race wins at this circuit (all Grands Prix held there).",
    "Circuit<-Race<-Result->Driver (3 hops)",
    key_columns=["driver", "wins_at_circuit"],
))

# ---------------------------------------------------------------- qualifying and grid
_add(Template(
    "qualifying_stats", "qualifying_stats",
    "Pole positions, Q3 appearances and average qualifying position of a driver.",
    f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEAR_FILTER} AND {DATE_FILTER}
WITH d, r, s,
     count(q) AS entries,
     sum(q.position) AS position_sum,
     sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS poles,
     sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3,
     min(q.position) AS best
RETURN d.forename + ' ' + d.surname AS driver,
       min(s.year) AS first_season,
       max(s.year) AS last_season,
       count(r) AS qualifying_sessions,
       sum(poles) AS pole_positions,
       sum(q3) AS q3_appearances,
       round(toFloat(sum(position_sum)) / sum(entries), 2) AS avg_qualifying_position,
       min(best) AS best_qualifying_position""",
    ["driver_id", "start_year", "end_year", "before_date"],
    "Qualifying data starts in 1994 and the Q1/Q2/Q3 format in 2006; a pole is qualifying position 1 "
    "(grid penalties are not applied) and a Q3 appearance is a recorded Q3 lap time.",
    "Driver<-Qualifying->Race->Season (3 hops)",
    key_columns=["driver", "pole_positions", "q3_appearances", "avg_qualifying_position"],
))

def _grid_template(tid: str, order: str, what: str) -> Template:
    return Template(
        tid, "grid_gains",
        f"Drivers who {what} the most places between grid and finish in one race.",
        f"""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race {{raceId: $race_id}})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.grid > 0 AND res.position IS NOT NULL
RETURN r.name AS race, s.year AS season, d.forename + ' ' + d.surname AS driver,
       res.grid AS grid, res.position AS finish, res.grid - res.position AS places_gained
ORDER BY places_gained {order}, finish ASC, driver ASC
LIMIT 5""",
        ["race_id"],
        "Places gained = grid slot minus finishing position (negative = places lost), for classified finishers "
        "who started from a grid slot; pit-lane starters and retirements are not included.",
        "Season<-Race<-Result->Driver (3 hops)",
        graph_cypher=f"""
MATCH (s:Season)<-[i:IN_SEASON]-(r:Race {{raceId: $race_id}})<-[f:FOR_RACE]-(res:Result)-[b:BY_DRIVER]->(d:Driver)
WHERE res.grid > 0 AND res.position IS NOT NULL
WITH s, i, r, f, res, b, d, res.grid - res.position AS places_gained, res.position AS finish,
     d.forename + ' ' + d.surname AS driver
ORDER BY places_gained {order}, finish ASC, driver ASC
LIMIT 5
RETURN s, r, res, d, i, f, b""",
        key_columns=["driver", "grid", "finish", "places_gained"],
    )


_add(_grid_template("grid_gains", "DESC", "gained"))
_add(_grid_template("grid_losses", "ASC", "lost"))

_add(Template(
    "grid_gains_driver", "grid_gains",
    "Grid slot, finish and places gained of one driver in one race.",
    """
MATCH (s:Season)<-[:IN_SEASON]-(r:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id})
MATCH (res)-[:HAS_STATUS]->(st:Status)
RETURN r.name AS race, s.year AS season, d.forename + ' ' + d.surname AS driver,
       res.grid AS grid, res.position AS finish, res.positionText AS classification, st.status AS status,
       CASE WHEN res.position IS NOT NULL AND res.grid > 0 THEN res.grid - res.position END AS places_gained
LIMIT 3""",
    ["race_id", "driver_id"],
    "Places gained = grid slot minus finishing position; it is empty when the driver did not finish or started "
    "from the pit lane (grid 0).",
    "Season<-Race<-Result->Driver, Result->Status (4 hops)",
    key_columns=["driver", "grid", "finish", "places_gained"],
))

# ---------------------------------------------------------------- pit stops
_add(Template(
    "pit_stops_fastest", "pit_stops",
    "The quickest pit stops of a race.",
    """
MATCH (s:Season)<-[:IN_SEASON]-(r:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE ($driver_id IS NULL OR d.driverId = $driver_id) AND p.milliseconds IS NOT NULL
RETURN r.name AS race, s.year AS season, d.forename + ' ' + d.surname AS driver,
       p.stop AS stop_number, p.lap AS lap, p.duration AS duration_seconds, p.milliseconds AS milliseconds
ORDER BY milliseconds ASC, driver ASC, lap ASC
LIMIT 5""",
    ["race_id", "driver_id"],
    "Pit-stop data starts in 2011; the duration is the time from pit-lane entry to exit, not the stationary time.",
    "Season<-Race<-PitStop->Driver (3 hops)",
    graph_cypher="""
MATCH (s:Season)<-[i:IN_SEASON]-(r:Race {raceId: $race_id})<-[f:FOR_RACE]-(p:PitStop)-[b:BY_DRIVER]->(d:Driver)
WHERE ($driver_id IS NULL OR d.driverId = $driver_id) AND p.milliseconds IS NOT NULL
WITH s, i, r, f, p, b, d, p.milliseconds AS ms
ORDER BY ms ASC
LIMIT 5
RETURN s, r, p, d, i, f, b""",
    key_columns=["driver", "duration_seconds", "lap"],
))

_add(Template(
    "pit_stops_summary", "pit_stops",
    "Total pit stops of a race, the number of drivers who stopped and the average per driver.",
    """
MATCH (s:Season)<-[:IN_SEASON]-(r:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WITH r, s, d, count(p) AS stops
RETURN r.name AS race, s.year AS season,
       count(d) AS drivers_who_stopped, sum(stops) AS total_stops,
       round(toFloat(sum(stops)) / count(d), 2) AS avg_stops_per_driver,
       max(stops) AS most_stops_by_one_driver""",
    ["race_id"],
    "Pit-stop data starts in 2011; counts are the stops recorded in the timing data (drivers who never pitted "
    "do not appear).",
    "Season<-Race<-PitStop->Driver (3 hops)",
    key_columns=["total_stops", "drivers_who_stopped", "avg_stops_per_driver"],
))

_add(Template(
    "pit_stops_by_driver", "pit_stops",
    "Number of pit stops of each driver (or of one driver) in a race.",
    """
MATCH (s:Season)<-[:IN_SEASON]-(r:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE ($driver_id IS NULL OR d.driverId = $driver_id)
RETURN r.name AS race, s.year AS season, d.forename + ' ' + d.surname AS driver,
       count(p) AS stops, min(p.lap) AS first_stop_lap, max(p.lap) AS last_stop_lap
ORDER BY stops DESC, driver ASC
LIMIT 25""",
    ["race_id", "driver_id"],
    "Pit-stop data starts in 2011; laps are the laps on which the driver entered the pit lane.",
    "Season<-Race<-PitStop->Driver (3 hops)",
    key_columns=["driver", "stops"],
))

# ---------------------------------------------------------------- season and history
_add(Template(
    "season_summary", "season_summary",
    "Races and drivers in a season and the five drivers with the most race points.",
    """
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(r:Race)
WITH s, count(r) AS races
MATCH (s)<-[:IN_SEASON]-(:Race)<-[:FOR_RACE]-(:Result)-[:BY_DRIVER]->(dd:Driver)
WITH s, races, dd, count(*) AS n
WITH s, races, count(dd) AS drivers
MATCH (s)<-[:IN_SEASON]-(:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WITH s, races, drivers, d, sum(res.points) AS points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins
RETURN s.year AS season, races, drivers, d.forename + ' ' + d.surname AS driver, points, wins
ORDER BY points DESC, wins DESC, driver ASC
LIMIT 5""",
    ["year"],
    "Ranking by the sum of Grand Prix race points in the results table; sprint points and historic "
    "dropped-score rules are not applied, so the leader here can differ from the official champion.",
    "Season<-Race<-Result->Driver (3 hops)",
    key_columns=["season", "races", "drivers", "driver", "points"],
))

# A driver's main team in a season = the constructor with most entries (ties: lowest id).
# key = entries * 1000 + (999 - constructorId); max(key) picks it and 999 - key % 1000 decodes the id.
_MAIN_TEAM = """
MATCH (d:Driver)<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(:Season {year: $year_from})
MATCH (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor)
WITH d, c1.constructorId AS cid1, count(r1) AS n1
WITH d, max(n1 * 1000 + (999 - cid1)) AS key1
MATCH (d)<-[:BY_DRIVER]-(r2:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(:Season {year: $year_to})
MATCH (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WITH d, key1, c2.constructorId AS cid2, count(r2) AS n2
WITH d, key1, max(n2 * 1000 + (999 - cid2)) AS key2
WITH d, 999 - key1 % 1000 AS from_id, 999 - key2 % 1000 AS to_id
WHERE from_id <> to_id"""

_add(Template(
    "team_changes", "team_changes",
    "Drivers whose main constructor differs between two seasons.",
    _MAIN_TEAM + """
MATCH (c1:Constructor {constructorId: from_id}), (c2:Constructor {constructorId: to_id})
RETURN d.forename + ' ' + d.surname AS driver,
       c1.constructor_name AS team_in_first_season,
       c2.constructor_name AS team_in_second_season
ORDER BY driver ASC
LIMIT 30""",
    ["year_from", "year_to"],
    "A driver's team in a season is the constructor he drove for most often; a renamed team (for example "
    "Racing Point to Aston Martin) is a different constructor in the data, so it counts as a change.",
    "Driver<-Result->Race->Season, Result->Constructor (4 hops)",
    graph_cypher=_MAIN_TEAM + """
MATCH (d)<-[:BY_DRIVER]-(res0:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE c.constructorId IN [from_id, to_id]
MATCH (res0)-[:FOR_RACE]->(r0:Race)
WHERE r0.year IN [$year_from, $year_to]
WITH d, c, r0.year AS yr, min(r0.date) AS first_date
MATCH (d)<-[b:BY_DRIVER]-(res:Result)-[f:FOR_CONSTRUCTOR]->(c)
MATCH (res)-[fr:FOR_RACE]->(r:Race)-[i:IN_SEASON]->(s:Season)
WHERE r.date = first_date
RETURN d, res, c, r, s, b, f, fr, i
LIMIT 40""",
    key_columns=["driver", "team_in_first_season", "team_in_second_season"],
))

_add(Template(
    "driver_teams", "driver_teams",
    "Constructors a driver raced for, with first/last season and races.",
    """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (res)-[:FOR_RACE]->(r:Race)
WHERE ($start_year IS NULL OR r.year >= $start_year) AND ($end_year IS NULL OR r.year <= $end_year)
WITH d, c, r, count(res) AS n
WITH d, c, min(r.year) AS first_season, max(r.year) AS last_season, count(r) AS races
RETURN d.forename + ' ' + d.surname AS driver, c.constructor_name AS constructor,
       first_season, last_season, races
ORDER BY first_season ASC, constructor ASC
LIMIT 20""",
    ["driver_id", "start_year", "end_year"],
    "Constructors from the driver's Grand Prix entries; first and last season are the years with at least "
    "one entry for that team.",
    "Driver<-Result->Constructor, Result->Race (3 hops)",
    graph_cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res0:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (res0)-[:FOR_RACE]->(r0:Race)
WHERE ($start_year IS NULL OR r0.year >= $start_year) AND ($end_year IS NULL OR r0.year <= $end_year)
WITH d, c, min(r0.date) AS first_date
MATCH (d)<-[b:BY_DRIVER]-(res:Result)-[f:FOR_CONSTRUCTOR]->(c)
MATCH (res)-[fr:FOR_RACE]->(r:Race)
WHERE r.date = first_date
RETURN d, res, c, r, b, f, fr
LIMIT 20""",
    key_columns=["constructor", "first_season", "last_season", "races"],
))

# intent -> templates run for it (in order); head_to_head falls back to all races
INTENT_TEMPLATES = {
    "driver_season_stats": ["driver_season_stats"],
    "driver_circuit_record": ["driver_circuit_record"],
    "constructor_season_stats": ["constructor_season_stats"],
    "constructor_reliability": ["constructor_reliability", "constructor_nonfinish_reasons"],
    "head_to_head": ["h2h_teammates"],
    "race_result": ["race_result"],
    "circuit_info": ["circuit_info", "circuit_top_winners"],
    "qualifying_stats": ["qualifying_stats"],
    "grid_gains": ["grid_gains"],
    "pit_stops": ["pit_stops_fastest", "pit_stops_summary"],
    "season_summary": ["season_summary"],
    "team_changes": ["team_changes"],
    "driver_teams": ["driver_teams"],
}
FALLBACK = {"h2h_teammates": "h2h_all_races"}


def params_for(template_id: str, slots: dict, message_flags: dict | None = None) -> dict:
    """Map resolved slots onto the template's query parameters."""
    flags = message_flags or {}
    season = slots.get("season") or (None, None)
    p = {
        "driver_id": slots.get("driver"),
        "driver2_id": slots.get("driver2"),
        "constructor_id": slots.get("constructor"),
        "circuit_id": slots.get("circuit"),
        "race_id": slots.get("race"),
        "start_year": season[0],
        "end_year": season[1],
        "before_date": slots.get("before_date"),
        "year": slots.get("year"),
        "year_from": (slots.get("year_pair") or (None, None))[0],
        "year_to": (slots.get("year_pair") or (None, None))[1],
        "top_n": int(flags.get("top_n", 3)),
    }
    return {k: p[k] for k in T[template_id].params}


def templates_for(intent: str, slots: dict, flags: dict | None = None) -> list[str]:
    flags = flags or {}
    ids = list(INTENT_TEMPLATES.get(intent, []))
    if intent == "grid_gains":
        ids = ["grid_gains_driver"] if slots.get("driver") else (["grid_losses"] if flags.get("lost") else ["grid_gains"])
    if intent == "pit_stops" and slots.get("driver"):
        ids = ["pit_stops_by_driver", "pit_stops_fastest"]
    return ids
