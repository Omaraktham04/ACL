# PitWall: a Graph-RAG Formula 1 assistant
### Milestone 3 report

| Member | Name | ID | Part owned (task-allocation table) |
|---|---|---|---|
| 1 | Ahmed Adham | 58-3529 | Intent classification and entity extraction (1.a, extraction in 1.b) |
| 2 | Omar Hany | 58-3688 | Graph retrieval (2), podium prediction and explanation (4), QA test set, error analysis |
| 3 | Omar Akhtam | 58-3892 | LLM layer (3): grounded prompt, model comparison, zero vs few-shot, metrics, before/after |
| 4 | Anas Galal | 58-2897 | Session state and integration: cache, follow-ups, clarifications, log, trace, Streamlit app (5) |

**Summary.** PitWall answers Formula 1 questions only from the Milestone 2 Neo4j knowledge graph, through 20 parameterised Cypher templates. It explains the Milestone 1 podium model with live SHAP, LIME and pre-race graph facts.

**Pipeline (QA test set, 45 items).** The deterministic part gets every outcome right:

* 45/45 intents;
* 5/5 out-of-scope questions refused, with no false refusals;
* 4/4 ambiguous names clarified;
* 4/4 empty results answered with the no-data sentence;
* 31/31 retrievals equal to the gold template rows.

**Intent classifiers.** On 45 unseen hold-out wordings, the deployed hybrid classifier (rules first, MiniLM embedding fallback) reaches **0.956** accuracy, against 0.911 for rules alone and 0.822 for embeddings alone.

**Language models.** Of three local open-weight models (Qwen3-0.6B, SmolLM2-135M and TinyLlama-1.1B at 2-bit), Qwen3-0.6B is clearly best. The first run showed that the fixed few-shot examples *reduced* faithfulness. The improvement (an intent-matched worked example, and the full question for follow-ups) raised Qwen3's few-shot correctness from 0.837 to **0.952** and its faithfulness from 0.935 to **0.968**, at half the latency.

**Prediction view.** It reproduces the Milestone 1 probabilities exactly. Qwen3's explanations name 81% of the top-3 SHAP inputs and contain no causal wording.

**Graph engine.** The evaluation scripts ran on an embedded copy of the same graph (section 10.2). All 165 template cases were then re-checked on Neo4j with `scripts/check_templates.py` and match an independent pandas calculation (165/165).

---

## 1. System architecture

![Architecture](docs/architecture.png)

Questions and predictions share **one knowledge graph**: the Milestone 2 Neo4j graph (51,113 nodes, 163,510 relationships), built by the unchanged Milestone 2 `Create_kg.py`. The language model never writes Cypher and never sees anything except retrieved rows. A turn goes through these stages:

1. **Input preprocessing** (`graphrag/entities.py`, `classify_rules.py`, `classify_embed.py`, `session.py`). Entities are extracted first, against a lexicon built from the graph's own CSVs. Then the deployed *hybrid* classifier picks one of 15 intents: rules first, with a MiniLM embedding fallback. The session decides whether the message is a follow-up (keep the cached intent and replace only the named slots), whether a slot is missing or ambiguous (ask the user), or whether the message is out of scope (refuse, with no trace).
2. **Graph retrieval** (`templates.py`, `kg.py`). The intent and slots select one or more of 20 parameterised Cypher templates. The extracted ids are passed as `$parameters`. Zero rows give the fixed sentence *"The knowledge graph has no data for that question."*, and no language model is called.
3. **LLM layer** (`llm/prompts.py`, `llm/providers.py`). The prompt has three parts: persona, context (question, intent, entities, rows plus a scope line) and task. It goes to the two models the user selected (Groq, OpenRouter, Hugging Face, Ollama or local GGUF). A failed call shows only *"API connection error"* followed by the deterministic **direct reading** of the rows (`readers.py`).
4. **Interface** (`app.py`). The chat shows the conversation, including clarifying questions. The retrieval trace comes first: intent and entities, Cypher and parameters, raw rows, and for graph results a drawing plus node table, edge table and relationship statements. The two answers follow, side by side. The sidebar shows the entity cache. Every turn is appended to a JSONL log.
5. **Prediction path** (`graphrag/prediction/`). A `podium_prediction` message opens the prediction view, pre-filled from the message. The 28 Milestone 1 pre-race features are computed with the Milestone 1 code from the Milestone 1 CSVs. The saved random forest is loaded, never refitted. SHAP and LIME run live, and graph facts from races strictly before the race date feed the LLM explanation, which is shown next to the SHAP plot.

**Technology.** Python 3.11, Streamlit, the official `neo4j` driver, scikit-learn 1.9.1 (the version the Milestone 1 model was saved with), `shap`, `lime`, `onnxruntime` + `tokenizers` for MiniLM, `llama-cpp-python` for local models, the `openai` client for OpenAI-compatible hosted APIs, and `networkx` + `plotly` for the subgraph drawing.

**Schema unchanged.** No label, relationship type, property or direction was added, renamed or removed. Features the graph does not hold (standings, previous-season positions) are computed from the Milestone 1 CSVs, as the brief requires, not added to the graph.

---

## 2. Question types and examples

There are 15 intents: 13 graph question types, plus `podium_prediction` and `out_of_scope`. Every row of the brief's table has at least one intent. The table below shows each intent's example question run through the deployed pipeline (`evaluation/intent_examples.py`). The result column is the direct reading of the rows that the matching template returned.

| # | Intent | Table row | Entities it needs | Example phrasing | Template(s) | Result of the template (direct reading) |
|---|---|---|---|---|---|---|
| 1 | `driver_season_stats` | Driver performance | driver (required); season or year range (optional, default = career) | How many podiums did Leclerc get in 2022? | `driver_season_stats` | Charles Leclerc (in 2022): 22 races, 291 points, 3 wins, 11 podiums, best finish P1. |
| 2 | `driver_circuit_record` | Driver performance | driver + circuit (required); year bound (optional) | How many wins did Hamilton have at Silverstone before 2020? | `driver_circuit_record` | Lewis Hamilton at Silverstone Circuit (2007–2019): 13 starts, 6 wins, 9 podiums, average finishing position 3.46, best finish P1. |
| 3 | `constructor_season_stats` | Constructor performance | constructor (required); season or range (optional) | How many points did Ferrari score in 2022? | `constructor_season_stats` | Ferrari (in 2022): 22 races, 519 points, 4 wins, 20 podium finishes. |
| 4 | `constructor_reliability` | Constructor performance | constructor (required); year range (optional) | How reliable was Williams between 2014 and 2021? | `constructor_reliability`, `constructor_nonfinish_reasons` | Williams (2014–2021): 266 classified finishes out of 320 entries (finish rate 0.831), 54 not classified. Most frequent non-finish reasons: Collision (17), Brakes (6), Engine (5), Gearbox (4), Retired (4). |
| 5 | `head_to_head` | Head-to-head | two drivers (required); constructor, season (optional) | Who finished ahead more often, Norris or Ricciardo at McLaren? | `h2h_teammates` | Lando Norris vs Daniel Ricciardo (McLaren, 2021–2022): 44 shared races; Lando Norris finished ahead 32 times, Daniel Ricciardo 12 times. |
| 6 | `race_result` | Race and circuit facts | race = Grand Prix name + year (required) | Who won the 2019 German Grand Prix? | `race_result` | 2019 German Grand Prix at Hockenheimring (2019-07-28): P1 Max Verstappen (Red Bull); P2 Sebastian Vettel (Ferrari); P3 Daniil Kvyat (Toro Rosso). |
| 7 | `circuit_info` | Race and circuit facts | circuit (required) | How many Grands Prix has Suzuka hosted? | `circuit_info`, `circuit_top_winners` | Suzuka Circuit is in Suzuka, Japan. It has held 34 championship races (1987–2024). Most wins there: Michael Schumacher (6), Lewis Hamilton (4), Sebastian Vettel (4), Max Verstappen (3), Mika Häkkinen (2). |
| 8 | `qualifying_stats` | Qualifying and grid | driver (required); season (optional) | How many pole positions did Max Verstappen get in 2023? | `qualifying_stats` | Max Verstappen (in 2023): 13 pole positions, 19 Q3 appearances in 22 qualifying sessions, average qualifying position 3, best P1. |
| 9 | `grid_gains` | Qualifying and grid | race (required); driver (optional) | Which driver gained the most places from the grid at Monza in 2021? | `grid_gains` | 2021 Italian Grand Prix: Valtteri Bottas grid 19 → P3 (+16); George Russell grid 14 → P9 (+5); Sergio Pérez grid 8 → P5 (+3); Robert Kubica grid 17 → P14 (+3); Mick Schumacher grid 18 → P15 (+3). |
| 10 | `pit_stops` | Pit stops and strategy | race (required); driver (optional) | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `pit_stops_fastest`, `pit_stops_summary` | Fastest pit stops at the 2023 Qatar Grand Prix: Oscar Piastri 27.489 s (stop 3, lap 43); Charles Leclerc 27.513 s (stop 3, lap 43); Yuki Tsunoda 27.596 s (stop 2, lap 22); Lando Norris 27.611 s (stop 2, lap 27); Lando Norris 27.677 s (stop 3, lap 44). 54 pit … |
| 11 | `season_summary` | Season and history | season (required) | Who scored the most race points in 2016? | `season_summary` | 2016: 21 races, 24 drivers. Most race points, in order: Nico Rosberg 385 points (9 wins); Lewis Hamilton 380 points (10 wins); Daniel Ricciardo 256 points (1 win); Sebastian Vettel 212 points (0 wins); Max Verstappen 204 points (1 win). |
| 12 | `team_changes` | Season and history | two seasons (required; one season = compared with the year before) | Which drivers changed teams between 2020 and 2021? | `team_changes` | Drivers whose main team changed: Carlos Sainz (McLaren → Ferrari); Daniel Ricciardo (Renault → McLaren); Esteban Ocon (Renault → Alpine F1 Team); Lance Stroll (Racing Point → Aston Martin); Sebastian Vettel (Ferrari → Aston Martin); Sergio Pérez (Racing … |
| 13 | `driver_teams` | Extra intent: career history | driver (required); season (optional) | Which teams did Fernando Alonso drive for? | `driver_teams` | Fernando Alonso raced for: Minardi (in 2001, 17 races); Renault (2003–2009, 106 races); McLaren (2007–2018, 95 races); Ferrari (2010–2014, 96 races); Alpine F1 Team (2021–2022, 44 races); Aston Martin (2023–2024, 46 races). |
| 14 | `podium_prediction` | Prediction path | driver + race (pre-filled); grid / qualifying position if given | Predict Norris at the 2024 Miami Grand Prix | - | opens the prediction view pre-filled with race = 2024 Miami Grand Prix, driver = Lando Norris |
| 15 | `out_of_scope` | Refusal | - | Which tyres did Hamilton use at Monaco in 2019? | - | I don't have the knowledge to answer that. I can only answer questions that the Formula 1 knowledge graph covers: race results, points, wins and podiums, qualifying and grid positions, pit stops, circuits, constructors and seasons. |

**Requirement check**

* **At least 10 intents with one per table row.** There are 15 intents: 13 question types, prediction and out-of-scope. Rows 1–7 of the brief map to intents 1–12. The extra intent is `driver_teams` (career history).
* **At least 3 types crossing two or more hops.** 12 of the 13 types do. For example, `race_result` uses `Season<-Race->Circuit` and `Race<-Result->Driver, Result->Constructor` (5 hops), and `driver_circuit_record` uses `Driver<-Result->Race->Circuit` plus `Result->Status`. Only the location part of `circuit_info` is a single hop.
* **At least 2 types taking more than one entity.** `driver_circuit_record` takes a driver and a circuit. `head_to_head` takes two drivers and an optional team. `team_changes` takes two seasons. `grid_gains` and `pit_stops` take a race and an optional driver.
* **At least 6 types new compared with the five Milestone 2 queries.** M2 had season points and wins (Q1), constructor reliability (Q2), Hamilton vs Bottas (Q3), average finish at Monaco (Q4) and team changes 2020→2021 (Q5). That leaves 7 new types: `constructor_season_stats`, `race_result`, `circuit_info`, `qualifying_stats`, `grid_gains`, `pit_stops` and `driver_teams`. We count `season_summary` as overlapping Q1 because both rank drivers by points.
* **4 different questions per intent, not paraphrases.** Each intent answers different statistics for different entities; see Appendix A. For `driver_season_stats` these are Hamilton's 2018 points, Alonso's 2005 wins, Bottas's 2020 podiums and Rosberg's career figures. The same holds in the labelled set (5 per intent), the hold-out set (3 per intent) and the QA test set.

---

## 3. Input preprocessing

### 3.1 Intent classification

**Rule-based** (`classify_rules.py`). Each intent has weighted vocabulary patterns that also cover paraphrases: *won / victories / chequered flag / took the flag* for wins, *unreliable / retirements / broke down / failed to finish* for reliability, *climbed / made up places / moved up the field* for grid gains, and so on. These are combined with entity signals. Two drivers favour `head_to_head`, a Grand Prix plus a year favours race-level intents, and a team blocks driver-only intents. `out_of_scope` needs an explicit reason: an unanswerable-topic word (weather, salary, tyres, engine, crash, lap record, …) without a strong intent signal, or no Formula 1 content at all. Without a strong signal the classifier returns *unsure*.

**Neural: embedding similarity** (`classify_embed.py`). The model is **all-MiniLM-L6-v2**: 22 M parameters, 384-dimensional sentence embeddings, run with ONNX Runtime on the CPU in a few milliseconds per message, with no API needed. It was trained for semantic similarity, which is exactly what nearest-example routing needs, and it is small enough to load inside the Streamlit app. The 181 example phrasings (10–17 per intent, in `intents.py`, written separately from every evaluation set) are embedded once at start-up.

* **Entity masking.** Before a message or an example is embedded, its entity mentions are replaced with placeholders: *How many wins did DRIVER have at CIRCUIT before YEAR?* Without masking the vectors are dominated by the names, and accuracy on the unseen hold-out set falls from 0.822 to 0.489 (the `embedding_unmasked` row below).
* **Score.** The score of an intent is the mean cosine similarity of its 2 closest examples.
* **Minimum score and margin.** If the best score is below **0.60**, or less than **0.02** above the second-best intent, the classifier returns *unsure* and the assistant asks the user to rephrase. Both thresholds were chosen by leave-one-out over the example phrasings, with wrong answers weighted twice as heavily as "ask to rephrase".
* **Out of scope is never decided by similarity alone.** If the nearest intent is `out_of_scope`, the classifier also needs either no F1 content or an unanswerable-topic word. Otherwise it asks the user to rephrase.

**Deployed: hybrid.** Rules decide when they fire; the embedding classifier handles the messages the rules are unsure about. The `F1_CLASSIFIER` setting and a sidebar switch can change the classifier for the demo.

**Follow-ups keep the cached intent** (`pipeline.py`). A message is treated as a follow-up and keeps the cached intent when either:
* the classifier is unsure and the message names an entity or uses a pronoun, or
* the message is short or starts with a follow-up cue (*and…, what about…, how about…*), names no intent words of its own, and names an entity.

*"And in 2020?"* therefore keeps `driver_season_stats`, while *"How many points did he score in 2019?"* is classified afresh, and *he* comes from the cache.

**Evaluation sets** (`evaluation/data/`):

* **Labelled set:** 75 questions, 5 per intent including out-of-scope, phrased differently from the examples.
* **Hold-out set:** 45 questions, 3 per intent. It was written before any tuning and never used to change a rule, example or threshold.
* **QA test set:** the 39 single-turn questions of the QA set.

The *v1* rows are the first run on the labelled set. Between v1 and *final*, the labelled-set errors were used to add rule patterns and example phrasings, so final labelled-set numbers are optimistic. **The hold-out set is the fair comparison.**

| Approach | Labelled v1: accuracy / macro-F1 | Labelled final: accuracy / macro-F1 | **Hold-out: accuracy / macro-F1** | Hold-out: asked to rephrase | QA set: accuracy | ms per message |
|---|---|---|---|---|---|---|
| Rule-based | 0.707 / 0.774 | 0.987 / 0.993 | **0.911 / 0.921** | 0.044 | 1.000 | 0.03 |
| Embedding (MiniLM, masked) | 0.760 / 0.838 | 0.933 / 0.949 | **0.822 / 0.848** | 0.133 | 0.795 | 3.17 |
| Embedding without masking (ablation) | 0.653 / 0.743 | 0.640 / 0.715 | **0.489 / 0.576** | 0.467 | 0.846 | 3.28 |
| **Hybrid (deployed)** | 0.840 / 0.860 | 1.000 / 1.000 | **0.956 / 0.954** | 0.000 | 1.000 | 0.07 |

**Why hybrid is deployed.** It is the most accurate approach on every set: 0.956 on the hold-out set, against 0.911 for rules and 0.822 for embeddings. It never needed to ask the user to rephrase on the labelled or QA sets, and it is fast (well under a millisecond on average), because the embedding model runs only when the rules are unsure. The two approaches fail in different ways (see the confusion matrices):

* **Rules** are precise but brittle. They say *unsure* for wordings nobody wrote a pattern for (*How often did Sauber cars break down…*, *What share of Alpine entries finished…*).
* **Embeddings** generalise to new wordings but confuse neighbouring intents (`grid_gains` vs `race_result`, `team_changes` vs `driver_teams`). Alone, they cannot tell an off-topic question from an in-domain one once masking makes the two look alike: *What is the capital of Italy?* becomes *What is the capital of GRANDPRIX?*, which sits close to the grid-gain examples. The hybrid avoids this because its rule-based out-of-scope check runs first.

| Labelled set, first run (v1) | Hold-out set, deployed version |
|---|---|
| ![rules v1](evaluation/results/intent_v1_confusion_rules.png) | ![rules hold-out](evaluation/results/intent_final_holdout_confusion_rules.png) |
| ![embedding v1](evaluation/results/intent_v1_confusion_embedding.png) | ![embedding hold-out](evaluation/results/intent_final_holdout_confusion_embedding.png) |
| ![hybrid v1](evaluation/results/intent_v1_confusion_hybrid.png) | ![hybrid hold-out](evaluation/results/intent_final_holdout_confusion_hybrid.png) |

The confusion matrices for the final labelled set are in `evaluation/results/intent_final_confusion_*.png`.

### 3.2 Entity extraction

The lexicon (`lexicon.py`) is built from the same CSVs as the graph: 861 drivers, 212 constructors, 77 circuits and 1,125 races. The extractor (`entities.extract`) normalises accents, case and possessives (*Räikkönen = Raikkonen*, *Leclerc's = Leclerc*). It then matches the **longest alias first**, so *Max Verstappen* wins over *Max* and *Albert Park* over *Albert*. The aliases are:

* **Drivers:** full name, surname, driverRef, three-letter codes in capitals (*VER*, *HAM*), nicknames (*Checo*, *Kimi*), and first names. A first name that belongs to one driver (*Lando*) names him directly. A first name shared by several drivers (*Max*, *Charles*, *George*, *Michael*) only gives candidates, and it counts only when written with a capital letter.
* **Constructors:** the name, compact forms (*redbull*, *mercedes amg*, *astonmartin*) and short forms.
* **Circuits:** circuit name, city or nickname (*Silverstone*, *Spa*, *Interlagos*, *Monza*).
* **Races:** Grand Prix name plus year (*2019 German GP*, *the German Grand Prix in 2019*), or circuit plus year (*Monza in 2021*), with country words mapped to race names (*Brazil → Brazilian / São Paulo*) and renamed events resolved (*the 2023 Brazilian GP* is the 2023 São Paulo GP).
* **Years and ranges:** *in 2019*, *2014–2016*, *between 2014 and 2021*, *before 2020*, *since 2015*.
* **Grid and qualifying positions:** *from P2*, *qualified 3rd*, *from pole*.

Words that are also common English words (*driver*, *field*, *hunt*, *point*…) count only when capitalised and not first in the sentence, so *"Which driver…"* does not find Paddy Driver.

**Ask, don't guess** (`entities.resolve`). When a name has several candidates, three rules are applied in order:

1. **Season narrowing.** Keep only the candidates who raced in the requested seasons. *Schumacher in 2021* gives Mick, and *What about Max?* after a 2023 question gives Verstappen.
2. **Dominance.** If one candidate has at least 90% of all race starts by drivers with that name, take him, and say so in the trace. *Hamilton* gives Lewis (356 starts) over Duncan, and *Michael* gives Schumacher.
3. **Otherwise ask.** The clarification lists the candidates (most starts first, at most 6): *Schumacher → Michael, Ralf or Mick?*, *Verstappen → Max or Jos?*, *Nico → Hülkenberg or Rosberg?*

A missing required slot gives a direct question (*Which race do you mean? Please give the Grand Prix name and the year, e.g. “2021 Italian Grand Prix”.*). A circuit that held two races in one season also gives a question: *Silverstone 2020* could be the British or the 70th Anniversary GP. The reply is matched to the options by name, surname, ordinal or number (*Ralf*, *the second one*, *2*), and the original question is then answered.

**Examples** (`evaluation/entity_examples.py`, deployed pipeline):

| Message | Intent | Outcome | Entities, or the question asked back |
|---|---|---|---|
| How many points did redbull score in 2021? | `constructor_season_stats` | answer | season = 2021, constructor = Red Bull |
| How many wins did mercedes amg get in 2020? | `constructor_season_stats` | answer | season = 2020, constructor = Mercedes |
| What is Leclerc's best result at Monaco? | `driver_circuit_record` | answer | season = all seasons, driver = Charles Leclerc, circuit = Circuit de Monaco |
| How many podiums did Raikkonen get in 2007? | `driver_season_stats` | answer | season = 2007, driver = Kimi Räikkönen |
| How many poles did VER take in 2023? | `qualifying_stats` | answer | season = 2023, driver = Max Verstappen ('ver' resolved to Max Verstappen using the season) |
| How did Checo do in 2022? | `driver_season_stats` | answer | season = 2022, driver = Sergio Pérez |
| How many wins did Schumacher have? | `driver_season_stats` | clarify | “Schumacher” matches more than one driver. Which one do you mean? |
| How many points did Schumacher score in 2021? | `driver_season_stats` | answer | season = 2021, driver = Mick Schumacher ('schumacher' resolved to Mick Schumacher using the season) |
| How many wins did Hamilton have at Silverstone before 2020? | `driver_circuit_record` | answer | season = up to 2019, driver = Lewis Hamilton, circuit = Silverstone Circuit ('hamilton' taken as Lewis Hamilton (90%+ of the race starts by drivers with that name; others: Duncan Hamilton)) |
| Who won at Silverstone in 2020? | `race_result` | clarify | Silverstone Circuit held more than one race in 2020. Which one? |
| Who won the Monaco Grand Prix in 2020? | `race_result` | empty | The knowledge graph has no data for that question. There is no Monaco Grand Prix in 2020 in the knowledge graph. |
| How many points did the driver with number 44 score? | `driver_season_stats` | clarify | Which driver do you mean? (full name or surname) |
| How reliable was Williams from 2014 to 2021? | `constructor_reliability` | answer | season = 2014–2021, constructor = Williams |
| Predict Norris at the 2024 Miami Grand Prix from P2 | `podium_prediction` | predict | race = 2024 Miami Grand Prix, driver = Lando Norris |

### 3.3 Session cache and follow-ups

The cache (`session.py`) holds the last resolved value of each slot (driver, second driver, constructor, circuit, race, season, year pair) and the last intent. It is shown in the sidebar on every turn. The rules are:

* **"And in 2020?"** replaces the season and keeps the driver or team.
* **"What about Norris?"** replaces the driver and keeps the season.
* **"2021?"** and **"How many points did he score in 2019?"** reuse the cached driver. *He* or *she* means the cached driver; *they* or *the team* means the cached constructor.
* **An out-of-domain question does not clear the cache.** After *What is the weather in Monaco?* is refused, *And in 2023?* still uses the cached driver.
* **A short follow-up the system cannot read** (for example *And Zzz?*) gets *please rephrase*, not a refusal, because a refusal would suggest the topic is off limits.

Four conversations through the deployed pipeline:

| # | Message | Intent (source) | Cache after the turn | Reply (direct reading, shortened) |
|---|---|---|---|---|
| 1 | How many podiums did Leclerc get in 2022? | driver_season_stats (hybrid: rules) | driver = Charles Leclerc; season = 2022 | Charles Leclerc (in 2022): 22 races, 291 points, 3 wins, 11 podiums, best finish P1. |
| 1 | And in 2020? | driver_season_stats (cache (follow-up)) | driver = Charles Leclerc; season = 2020 | Charles Leclerc (in 2020): 17 races, 98 points, 0 wins, 2 podiums, best finish P2. |
| 1 | What about Norris? | driver_season_stats (cache (follow-up)) | driver = Lando Norris; season = 2020 | Lando Norris (in 2020): 17 races, 97 points, 0 wins, 1 podium, best finish P3. |
| 1 | 2021? | driver_season_stats (cache (follow-up)) | driver = Lando Norris; season = 2021 | Lando Norris (in 2021): 22 races, 160 points, 0 wins, 4 podiums, best finish P2. |
| 1 | How many points did he score in 2019? | driver_season_stats (hybrid: rules) | driver = Lando Norris; season = 2019 | Lando Norris (in 2019): 21 races, 49 points, 0 wins, 0 podiums, best finish P6. |
| 1 | What is the weather in Monaco? | out_of_scope (hybrid: rules) | driver = Lando Norris; season = 2019 | I don't have the knowledge to answer that. I can only answer questions that the Formula 1 knowledge graph covers: race results, points, wins and podiu… |
| 1 | And in 2023? | driver_season_stats (cache (follow-up)) | driver = Lando Norris; season = 2023 | Lando Norris (in 2023): 22 races, 184 points, 0 wins, 7 podiums, best finish P2. |
| 2 | How many wins did Schumacher have? | driver_season_stats (hybrid: rules) |  | “Schumacher” matches more than one driver. Which one do you mean? |
| 2 | Ralf | driver_season_stats (clarification) | driver = Ralf Schumacher | Ralf Schumacher (1997–2007): 180 races, 329 points, 6 wins, 27 podiums, best finish P1. |
| 2 | And Michael? | driver_season_stats (cache (follow-up)) | driver = Michael Schumacher | Michael Schumacher (1991–2012): 308 races, 1566 points, 91 wins, 155 podiums, best finish P1. |
| 3 | How many podiums did Hamilton get in 2023? | driver_season_stats (hybrid: rules) | driver = Lewis Hamilton; season = 2023 | Lewis Hamilton (in 2023): 22 races, 217 points, 0 wins, 6 podiums, best finish P2. |
| 3 | What about Max? | driver_season_stats (cache (follow-up)) | driver = Max Verstappen; season = 2023 | Max Verstappen (in 2023): 22 races, 530 points, 19 wins, 21 podiums, best finish P1. |
| 3 | And Charles? | driver_season_stats (cache (follow-up)) | driver = Charles Leclerc; season = 2023 | Charles Leclerc (in 2023): 22 races, 185 points, 0 wins, 6 podiums, best finish P2. |
| 4 | How reliable was Williams between 2014 and 2021? | constructor_reliability (hybrid: rules) | constructor = Williams; season = 2014–2021 | Williams (2014–2021): 266 classified finishes out of 320 entries (finish rate 0.831), 54 not classified. Most frequent non-finish reasons: Collision (… |
| 4 | And Ferrari? | constructor_reliability (cache (follow-up)) | constructor = Ferrari; season = 2014–2021 | Ferrari (2014–2021): 277 classified finishes out of 320 entries (finish rate 0.866), 43 not classified. Most frequent non-finish reasons: Collision (1… |
| 4 | Who won the 2019 German Grand Prix? | race_result (hybrid: rules) | constructor = Ferrari; season = 2014–2021; race = 2019 German Grand Prix | 2019 German Grand Prix at Hockenheimring (2019-07-28): P1 Max Verstappen (Red Bull); P2 Sebastian Vettel (Ferrari); P3 Daniil Kvyat (Toro Rosso). |
| 4 | And in 2018? | race_result (cache (follow-up)) | constructor = Ferrari; season = 2014–2021; race = 2018 German Grand Prix | 2018 German Grand Prix at Hockenheimring (2018-07-22): P1 Lewis Hamilton (Mercedes); P2 Valtteri Bottas (Mercedes); P3 Kimi Räikkönen (Ferrari). |

---

## 4. Graph retrieval layer

There are 20 templates for the 13 question types (`graphrag/templates.py`). An intent can use more than one template:

* **More than one result:** reliability returns the finish rate plus the non-finish reasons.
* **Optional slots:** grid gains with a driver uses `grid_gains_driver`; *lost* uses `grid_losses`.
* **Fallback:** a head-to-head between drivers who were never team-mates falls back from `h2h_teammates` to `h2h_all_races`.

| Template | Intent | Graph path (hops) | Parameters | Returns a subgraph |
|---|---|---|---|---|
| `driver_season_stats` | driver_season_stats | Driver<-Result->Race->Season (3 hops) | `$driver_id`, `$start_year`, `$end_year`, `$before_date` | no (values) |
| `driver_circuit_record` | driver_circuit_record | Driver<-Result->Race->Circuit, Result->Status (4 hops) | `$driver_id`, `$circuit_id`, `$start_year`, `$end_year`, `$before_date` | no (values) |
| `constructor_season_stats` | constructor_season_stats | Constructor<-Result->Race->Season (3 hops) | `$constructor_id`, `$start_year`, `$end_year`, `$before_date` | no (values) |
| `constructor_reliability` | constructor_reliability | Constructor<-Result->Race, Result->Status (3 hops) | `$constructor_id`, `$start_year`, `$end_year`, `$before_date` | no (values) |
| `constructor_nonfinish_reasons` | constructor_reliability | Constructor<-Result->Race, Result->Status (3 hops) | `$constructor_id`, `$start_year`, `$end_year`, `$before_date` | no (values) |
| `h2h_teammates` | head_to_head | Driver<-Result->Race<-Result->Driver, Result->Constructor<-Result (5 hops) | `$driver_id`, `$driver2_id`, `$constructor_id`, `$start_year`, `$end_year` | no (values) |
| `h2h_all_races` | head_to_head | Driver<-Result->Race<-Result->Driver (4 hops) | `$driver_id`, `$driver2_id`, `$start_year`, `$end_year` | no (values) |
| `race_result` | race_result | Season<-Race->Circuit, Race<-Result->Driver, Result->Constructor (5 hops) | `$race_id`, `$top_n` | yes |
| `circuit_info` | circuit_info | Circuit<-Race (1 hop) | `$circuit_id` | no (values) |
| `circuit_top_winners` | circuit_info | Circuit<-Race<-Result->Driver (3 hops) | `$circuit_id` | no (values) |
| `qualifying_stats` | qualifying_stats | Driver<-Qualifying->Race->Season (3 hops) | `$driver_id`, `$start_year`, `$end_year`, `$before_date` | no (values) |
| `grid_gains` | grid_gains | Season<-Race<-Result->Driver (3 hops) | `$race_id` | yes |
| `grid_losses` | grid_gains | Season<-Race<-Result->Driver (3 hops) | `$race_id` | yes |
| `grid_gains_driver` | grid_gains | Season<-Race<-Result->Driver, Result->Status (4 hops) | `$race_id`, `$driver_id` | no (values) |
| `pit_stops_fastest` | pit_stops | Season<-Race<-PitStop->Driver (3 hops) | `$race_id`, `$driver_id` | yes |
| `pit_stops_summary` | pit_stops | Season<-Race<-PitStop->Driver (3 hops) | `$race_id` | no (values) |
| `pit_stops_by_driver` | pit_stops | Season<-Race<-PitStop->Driver (3 hops) | `$race_id`, `$driver_id` | no (values) |
| `season_summary` | season_summary | Season<-Race<-Result->Driver (3 hops) | `$year` | no (values) |
| `team_changes` | team_changes | Driver<-Result->Race->Season, Result->Constructor (4 hops) | `$year_from`, `$year_to` | yes |
| `driver_teams` | driver_teams | Driver<-Result->Constructor, Result->Race (3 hops) | `$driver_id`, `$start_year`, `$end_year` | yes |

**Design rules followed by every template**

* **Parameters only.** Every user value is a `$parameter`, and no user text is concatenated into Cypher. Optional filters are written as `($p IS NULL OR …)`, so one template serves a single season, a range or a whole career. The prediction path passes `$before_date` to keep graph facts strictly before the race.
* **The Milestone 2 conventions,** for example `(Result)-[:FOR_RACE]->(Race)` and `(Result)-[:HAS_STATUS]->(Status)`, with no new labels or relationships.
* **Named columns** (`race_starts`, `wins`, `avg_finish_position`, …). Every template ends with an aggregation or a `LIMIT` of 3–40 rows, so the context stays small.
* **Portable Cypher.** The same text runs on Neo4j and on the embedded Kùzu copy used for testing. Distinct counts use two-stage aggregation (per race, then overall), and there is no APOC.
* **Scope sentences.** Each template carries one sentence saying what its figures cover and exclude, which goes into the prompt. For example: *sprint points are not in the results table*, or *pit-stop data starts in 2011; duration is pit-lane time, not stationary time*.

**Graph results.** Six templates return entities that are worth drawing: `race_result`, `grid_gains`, `grid_losses`, `pit_stops_fastest`, `team_changes` and `driver_teams`. For these, a companion `graph_cypher` returns the matched nodes and relationships. The trace then shows a network drawing, a node table (label, key, properties), an edge table, and statements such as `(Result {resultId: 24406})-[:BY_DRIVER]->(Driver {driverId: 830})`, with a readable version: *(Result: P1 (grid 2))-[:BY_DRIVER]->(Driver: Max Verstappen)*. Aggregate answers (counts, averages, rates) are shown only as values, as the brief asks.

**Verification.** `scripts/check_templates.py` runs 165 cases (every template over several entity and year combinations). It compares each result with an independent pandas implementation of the same question on the raw CSVs (`graphrag/reference.py`). All **165 / 165** match. The two Milestone 2 queries reproduced through the templates also match the Milestone 2 report: Q1 gives Verstappen 388.5 points and 10 wins in 2021, and Q2 gives Mercedes a reliability of 0.931 (298 of 320 entries).

**Empty results.** If a template returns no rows, the reply is *"The knowledge graph has no data for that question."* and no LLM is called. Examples: the fastest pit stop at the 1990 Monaco GP (pit-stop data starts in 2011), and Räikkönen in 2010 (he did not race that year). When the lexicon already knows the race does not exist (no German GP in 2020), the sentence adds the reason: *There is no German Grand Prix in 2020 in the knowledge graph.*

---

## 5. LLM layer

### 5.1 Grounded-answer prompt

The prompt (`graphrag/llm/prompts.py`) has the three required parts. Here is the real zero-shot prompt (v2) for *How many wins did Hamilton have at Silverstone before 2020?*:

```text
[system: persona]
You are PitWall, the Formula 1 statistics assistant of a fan website. Every answer you give is grounded in a
Formula 1 knowledge graph: you receive the rows that a database query returned and turn them into a short,
friendly, precise answer. You never use outside knowledge, you never guess, and you say so plainly when the
rows do not answer the question.

[user: context]
### Context
Question: How many wins did Hamilton have at Silverstone before 2020?
Detected intent: driver_circuit_record (A driver's record at one circuit: starts, wins, podiums, average and
best finish, optionally limited to years.)
Extracted entities: season = up to 2019; driver = Lewis Hamilton; circuit = Silverstone Circuit
Retrieved results:
[driver_circuit_record] A driver's starts, wins, podiums, average and best finish at one circuit.
Scope: Counts races the driver started at this circuit (non-qualifiers and withdrawals excluded); the average
finishing position uses the final classification order, so retirements count at the back.
Rows (1):
{"driver": "Lewis Hamilton", "circuit": "Silverstone Circuit", "first_year": 2007, "last_year": 2019,
 "race_starts": 13, "wins": 6, "podiums": 9, "avg_finish_position": 3.46, "best_finish": 1, "points": 206}

[user: task]
### Task
Answer the question using only the retrieved results above.
- Use only names and numbers that appear in the rows or in the question, and copy them exactly.
- Do not calculate new numbers (no sums, differences or averages that are not in the rows); a rate such as
  0.831 may be written as 83.1%.
- Do not mention any driver, team, race or year that is not in the rows. The earlier example answer is about
  other data: never copy its names or numbers.
- If the rows do not answer the question, say that the knowledge graph does not have that information.
- End with one short sentence on the scope of the figures (what they cover and exclude), based on the Scope lines.
- Write 2 to 4 conversational sentences.
Answer:
```

* **Persona:** a named assistant with a job (fan-site statistics) and the grounding contract stated up front.
* **Context:** the question, the detected intent with its description, the resolved entities, and every retrieved table. Each table comes with its template description and its **scope sentence**, so the model can state what the figures cover and exclude.
* **Task:** use only the context, copy numbers exactly, add no count or name, say when the context is insufficient, and state the scope.
* **Follow-ups.** The model sees the full question: *And in 2020? (a follow-up to the earlier question "How many podiums did Leclerc get in 2022?", now for the extracted entities)*. The entity line gives the cached values.
* **Prompt v1** (first run) has the same structure with shorter task rules (`TASK_V1`).
* **Few-shot.** Worked examples are inserted as earlier chat turns, each with its own context and a hand-written answer built from real template rows. The questions are not in any test set. v1 always shows the same three examples (Vettel 2011, Monaco 2012 podium, Toro Rosso reliability). v2 shows only the example for the question's own intent (13 examples, `fewshot_v2.json`).

### 5.2 Models compared

| Model id | Family | Size and quantisation | Runs on | Why it is in the comparison |
|---|---|---|---|---|
| `local/qwen3-0.6b` | Qwen3 (Alibaba) | 0.6 B, Q4_K_M | llama.cpp, CPU | recent instruction model, the strongest small one we could run |
| `local/smollm2-135m` | SmolLM2 (Hugging Face) | 135 M, Q4_1 | llama.cpp, CPU | tiny model: the lower bound |
| `local/tinyllama-1.1b` | TinyLlama (Llama-2 architecture) | 1.1 B, IQ2_XXS (2-bit) | llama.cpp, CPU | larger but heavily quantised: does size survive 2-bit quantisation? |
| `direct-reading (no LLM)` | deterministic reader | none | Python | the fallback answer, as a reference |

All three models are open-weight, run locally with no key, and are evaluated with the same prompts, the same retrieved rows and the same settings (temperature 0, seed 0, at most 250 output tokens, repeat penalty 1.1). Qwen3 runs with `/no_think`. The hosted models in `models.yaml` (Groq `gpt-oss-20b`, `gpt-oss-120b`, `qwen3-32b`) need a free API key, which we did not have in the build environment, so they are not part of the evaluation runs. They work in the app once `GROQ_API_KEY` is set (checked live), and the evaluation script can run them with `--models groq/...`.

### 5.3 Metrics (`evaluation/metrics.py`)

* **Correctness:** the share of the gold facts found in the answer. Gold facts are the values in the rows that the *correct* template returns at evaluation time for the gold entities (for example `podiums = 11`, or the three podium drivers), not hand-written numbers. Numbers match exactly; a rate may also appear as a percentage (0.831 = 83.1%). Names match by full name or surname.
* **Faithfulness:** the answer adds no number and no driver or team name that is not in the context (rows, scope lines, question, entities). List markers (*1.*) do not count as numbers; *P3* counts as 3.
* **Out-of-scope refusal:** the share of out-of-scope test questions the system refuses. This is decided before the LLM, so it is the same for every model.
* **Insufficient-context refusal:** 6 probes give a model rows that do not answer the question, for example a question about pole positions with only podium rows, or Norris's wins at Monza with rows listing the five most successful drivers there. The metric is the share of probe answers that say the information is missing. Scope sentences (*sprint points are not included*) and echoed instructions do not count as refusals.
* **False refusal:** the share of answerable questions where the model nevertheless says the information is missing.
* **Explanation fidelity:** section 6.3.
* **Latency, input and output tokens:** reported by the provider; llama.cpp for the local models.

### 5.4 Model comparison (first run, prompt v1)

All models answered the same 31 questions with the same retrieved rows (`evaluation/run_qa_eval.py`, metrics recomputed by `evaluation/rescore.py`). The direct reading is the no-LLM fallback.

| Model | Prompt | Correctness | Fully correct | Faithfulness | Insufficient-context refusal | False refusal | Prompt echo | Latency (s) | Input tokens | Output tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | zero-shot | **0.916** | **0.871** | **1.000** | **0.333** | 0.000 | 0.000 | 4.9 | 482 | 59 |
| SmolLM2-135M | zero-shot | 0.376 | 0.290 | 0.419 | 0.000 | 0.129 | 0.097 | **2.7** | 519 | 168 |
| TinyLlama-1.1B (2-bit) | zero-shot | 0.702 | 0.613 | 0.839 | 0.167 | 0.032 | 0.871 | 27.6 | 544 | 246 |
| Qwen3-0.6B | few-shot | 0.837 | 0.806 | 0.935 | 0.000 | 0.000 | 0.000 | 18.9 | 1,925 | 60 |
| SmolLM2-135M | few-shot | 0.445 | 0.355 | 0.032 | 0.000 | 0.000 | 0.290 | 7.9 | 2,098 | 142 |
| TinyLlama-1.1B (2-bit) | few-shot | 0.194 | 0.194 | 0.613 | 0.000 | 0.000 | 0.000 | 32.4 | 1,970 | 80 |
| direct reading (no LLM) | – | 1.000 | 1.000 | 1.000 | – | 0.000 | 0.000 | 0 | – | – |

*Prompt echo* is the share of answers that copy the prompt's context block (*"Detected intent: … Retrieved results: …"*) instead of answering. Such a copy contains the gold numbers, so it inflates correctness; this is why TinyLlama's zero-shot correctness looks better than its answers read.

Out-of-scope refusal is **1.000 for every model** (5/5 test questions), with no false refusals, because out-of-scope questions are refused before retrieval and no model is called.

* **Size is not everything.** Qwen3-0.6B is clearly best. The 1.1 B TinyLlama, compressed to 2-bit, is worse than the 0.6 B model on every metric and more than five times slower. In zero-shot it copies the prompt in 87% of its answers. The 135 M SmolLM2 is fast but adds numbers and names in more than half of its answers.
* **The direct reading is perfect by construction.** It restates the rows and adds nothing, which is why it is the fallback when a call fails.

### 5.5 Zero-shot vs few-shot (same models, same rows)

In the first run the three fixed worked examples **hurt every model**.

* **Qwen3:** correctness 0.916 → 0.837 and faithfulness 1.000 → 0.935, and it copied non-finish reasons from the reliability example into grid-gain and pit-stop answers.
* **SmolLM2:** faithfulness collapsed from 0.419 to 0.032, because it reused the sentence frames of the examples with invented numbers.
* **TinyLlama:** the ~1,970-token prompt plus its answer ran past TinyLlama's 2,048-token training context. It produced gibberish or empty completions, and correctness fell from 0.702 to 0.194.

The examples also roughly quadrupled the input tokens and latency.

### 5.6 Before and after: the improvement

**Weakest metric of the first run: faithfulness under few-shot prompting.** It was the lowest value in the table (0.032), and the few-shot column was below the zero-shot column for every model. The diagnosis, from reading the failed answers (section 9):

1. Every question saw the same three examples, and small models copy the nearest example's facts.
2. The long few-shot prompt overflowed TinyLlama's context.
3. Follow-ups and clarification answers reached the model as *"And Ferrari?"* or *"Michael"*, without the question they continue.

**Change (prompt v2).**

* Few-shot shows **only the worked example of the question's own intent**: 13 new hand-written examples, one per intent, built from real template rows of questions outside the test sets. This halves the prompt.
* The task rules forbid computing new numbers (except a rate written as a percentage) and copying the example's facts.
* The model receives the **full question** for follow-ups and clarifications.

The retrieved rows, the models and their settings were not changed.

| Model | Shots | Correctness v1 → v2 | Faithfulness v1 → v2 | Insufficient-context refusal v1 → v2 | False refusal v1 → v2 | Input tokens v1 → v2 | Latency v1 → v2 (s) |
|---|---|---|---|---|---|---|---|
| **Qwen3-0.6B** | **few** | **0.837 → 0.952** | **0.935 → 0.968** | 0.000 → 0.167 | 0.000 → 0.000 | 1,925 → 1,113 | 18.9 → 9.5 |
| SmolLM2-135M | few | 0.445 → 0.516 | 0.032 → 0.129 | 0.000 → 0.167 | 0.000 → 0.065 | 2,098 → 1,188 | 7.9 → 3.7 |
| TinyLlama-1.1B | few | 0.194 → 0.547 | 0.613 → 0.258 | 0.000 → 0.000 | 0.000 → 0.000 | 1,970 → 1,242 | 32.4 → 21.4 |
| Qwen3-0.6B | zero | 0.916 → 0.909 | 1.000 → 1.000 | 0.333 → 0.333 | 0.000 → 0.000 | 482 → 556 | 4.9 → 5.0 |
| SmolLM2-135M | zero | 0.376 → 0.376 | 0.419 → 0.387 | 0.000 → 0.167 | 0.129 → 0.161 | 519 → 589 | 2.7 → 2.3 |
| TinyLlama-1.1B | zero | 0.702 → 0.761 | 0.839 → 0.839 | 0.167 → 0.333 | 0.032 → 0.065 | 544 → 617 | 27.6 → 25.9 |

**Reading the result**

* **Qwen3-0.6B, few-shot, the configuration we deploy for local use.** Faithfulness rose from 0.935 to 0.968, correctness from 0.837 to 0.952, and fully correct answers from 0.806 to 0.871, at half the latency. Few-shot is now better than zero-shot for this model (0.952 vs 0.909 correctness). On the 6 follow-up and clarification items its correctness rose from 0.833 to 1.000. The one unfaithful answer left copies a year from the example (*"won 91 of his 308 races in 2011"*).
* **SmolLM2:** faithfulness improved (0.032 → 0.129) but stays unusable.
* **TinyLlama:** it now writes real answers instead of gibberish (correctness 0.194 → 0.547). Faithfulness dropped, partly because gibberish contains no numbers and so counted as "faithful", and partly because the model copies the same-intent example almost word for word (*"Sebastian Vettel won 4 podiums and 392 points…"* for a Bottas question). Faithfulness must be read together with correctness.
* **Zero-shot** changed little. The rule changes alone do not move a 0.6 B model; the gain came from choosing the right example and from passing the full question.
* **Insufficient-context refusal remains weak.** We tried three refusal rules for Qwen3-0.6B on separate development questions, not the probes:
  * a fixed sentence to *start* with made it refuse every answerable question;
  * a conditional rule refused at random (1 of 3 false refusals, 1 of 3 true refusals);
  * a soft rule never refused.

  A 0.6 B model cannot judge whether rows answer a question, so the system does not depend on it. Unanswerable topics are refused before retrieval (5/5), empty results get a fixed sentence without the LLM (4/4), and each template answers only its own question family. With a hosted model this metric should be measured again (`--models groq/...`).

### 5.7 What the chat compares, and the log

The sidebar picks **Model A** and **Model B** from `models.yaml`; a ⚠️ marks a missing key or model file. Every answer is shown side by side under its model id, with latency and tokens, after the retrieval trace. A failed call or missing key shows only **"API connection error"**, followed by the direct reading, so both columns always show the facts. The sidebar also switches the prompt version (v2 or v1), few-shot on or off, and the classifier. Every turn is appended to `logs/turns.jsonl` (Appendix B).


---

## 6. Podium prediction explainer

### 6.1 Input

**From the chat.** *Predict Norris at the 2024 Miami Grand Prix from P2* is routed to `podium_prediction`. The app switches to the prediction view, with the season, race and driver selectors set from the extracted entities. Every pre-race fact stated in the message fills its input (`parse_prerace` and `parse_positions`):

* grid and qualifying position (*from P2*, *qualified 3rd*, *from pole*);
* pit-lane start, home race and season opener;
* driver and team championship position (*2nd in the championship*, *leads the championship*);
* wins so far (*3 wins so far*);
* gap to pole (*0.3% off pole*);
* podiums or DNFs in the last 5 races (*2 podiums in his last 5 races*);
* career start number (*his 100th start*) and age (*aged 41*).

The 28 inputs are filled for that driver and race, and each value has a visible source:

* **computed:** with the Milestone 1 code;
* **from your message:** the given value overrides the computed one;
* **derived:** `grid_penalty` is recomputed as grid − qualifying when either is given, and a pit-lane starter's grid slot is set to the field size, as in Milestone 1;
* **imputed** or **default:** no earlier data exists, so the Milestone 1 training median is shown and, for an imputed field, the model receives *missing*, exactly as in Milestone 1.

Every field the user did not supply has a **gray label**. All fields stay editable, and nothing is scored until **Predict** is pressed.

**Manual features.** The same form, with 28 fields grouped as grid, qualifying, standings, driver form, team form, experience and context (README, section 4), serves for manual entry.

| Input design | Choice and justification |
|---|---|
| Input type | Whole-number inputs for positions and counts (grid, championship positions, starts). Decimal inputs with step 0.01 for rates and shares (0–1). Decimal inputs for averages and percentages. 0/1 fields for the flags (pit-lane start, first round, home race). |
| Valid range | Derived from the 2003–2024 modelling table, widened to the structural limit. Positions 1–34 (the largest grid in the data). Rates and shares 0–1. Gap to pole 0–50 % (the observed maximum is 45.6 %; the first draft's 0–15 % refused 73 real rows). Age 16–60 (observed 17.5–43.9). Field size 10–40 (observed 18–24). All 8,970 rows of the modelling table pass validation. |
| Guidance | Each field shows its label with units, a help text (for example *Starting slot (pit-lane starters use the field size)*) and its allowed range. Any value can be typed or a field cleared; the check runs when **Predict** is pressed. |
| Refusal | A missing value, a non-number or a value outside the range gives a clear message and **no probability**: *Cannot predict: Grid position: missing value.* or *Cannot predict: Grid position: 99 is outside the allowed range 1–34.* Both were checked with Streamlit's app tester. |

### 6.2 Prediction

`m1_artifacts/model.joblib` is the Milestone 1 pipeline: a Winsorizer, then a SimpleImputer with missing-value indicators, then a random forest with 400 trees and minimum leaf size 10. It is loaded once and never refitted. The class uses the Milestone 1 threshold of **0.416**. The pre-race features are computed by the Milestone 1 package (`f1podium/`) on the Milestone 1 cleaned CSVs, so the leakage rules are the same:

* standings come from the previous round;
* rolling and expanding histories are shifted by one race;
* nothing from the scored race's outcome is used.

The recomputed table equals the saved Milestone 1 modelling table on all 28 features for all 8,970 driver-races. The live probability for Verstappen at the 2023 Belgian GP is 0.658, the same as in the Milestone 1 report.

The view shows the probability, the predicted class and the **actual finish** when the race is in the data.

**Live local explanation, with the same setup as Milestone 1.**

* **SHAP:** `TreeExplainer` on the forest, applied to the transformed row. The contributions of the missing-value indicators are added to their feature, so the waterfall shows the 28 named inputs. They sum from the base value of 0.139 (the training podium rate) to the probability.
* **LIME:** `LimeTabularExplainer` on the transformed 2003–2016 training rows, with discretised features, 4,000 samples and seed 42. It is shown in an expander.

### 6.3 Explanation

The explanation prompt (`llm/prompts.py`, `explanation_messages`) has a persona: *PitWall's model explainer for fans; a large contribution means the model relies on the input, not that it caused the result*. It receives:

* the probability, threshold, class and base value;
* all 28 input values with readable labels;
* the four strongest positive and four strongest negative SHAP contributions, in percentage points;
* the Milestone 1 global SHAP findings: grid position, qualifying position and gap to pole dominate, while experience and context add little;
* **pre-race graph facts** from the Cypher templates with `$before_date` = race date. These are the driver's record at the circuit, the driver's season so far, and the team's reliability so far, all from races **strictly before** the scored race.

The task asks for 4–6 sentences for a non-technical fan: the probability and class, the inputs that pushed it up and down and by roughly how much, and optionally one pre-race fact. It must use no causal wording and nothing outside the context. If the call fails, the deterministic template explanation is shown with *API connection error*.

**Explanation cases** (`evaluation/run_explanations.py`; at least one predicted podium and one predicted non-podium):

| Driver | Race | P(podium) | Predicted class | Actual finish | Three largest SHAP contributions | Fidelity: template / Qwen3 / SmolLM2 / TinyLlama |
|---|---|---|---|---|---|---|
| Max Verstappen | 2023 Belgian Grand Prix | 0.658 | podium | P1 | qualifying position, gap to pole (%), grid position | 0.83 / 0.80 / 0.00 / 1.00 |
| Charles Leclerc | 2024 Abu Dhabi Grand Prix | 0.201 | no podium | P3 | grid position, qualifying position, team points / leading team's points | 0.92 / 1.00 / 0.80 / 0.83 |
| Lando Norris | 2024 Miami Grand Prix | 0.257 | no podium | P1 | gap to pole (%), driver podium rate, last 5 races, driver average grid, last 5 races | 0.83 / 0.67 / 0.47 / 0.67 |
| Lewis Hamilton | 2024 British Grand Prix | 0.515 | podium | P1 | grid position, qualifying position, gap to pole (%) | 0.75 / 0.58 / 0.00 / 0.71 |
| Fernando Alonso | 2023 Bahrain Grand Prix | 0.079 | no podium | P3 | qualifying position, team points / leading team's points, driver podium rate, last 5 races | 0.83 / 0.63 / 0.00 / 0.00 |
| Sergio Pérez | 2023 Saudi Arabian Grand Prix | 0.769 | podium | P1 | grid position, qualifying position, gap to pole (%) | 0.75 / 0.58 / 0.00 / 0.00 |
| Valtteri Bottas | 2024 Monaco Grand Prix | 0.003 | no podium | P13 | grid position, qualifying position, gap to pole (%) | 0.75 / 0.75 / 0.50 / 0.00 |

Three cases are predicted podiums and four are predicted non-podiums. The model is right for Verstappen, Hamilton, Pérez and Bottas. It misses three podiums:

* **Leclerc, Abu Dhabi 2024.** He started 19th. Grid 19 pulls the estimate down by 6.4 points and qualifying 14th by 5.5.
* **Norris, Miami 2024.** Grid 5th; his career podium rate (14%) and zero wins so far also pull the estimate down.
* **Alonso, Bahrain 2023.** At the season opener his team's points share is 0, which pulls the estimate down.

The explanations make these misses understandable to a fan without claiming that grid slots *cause* podiums.

Excerpt from the Qwen3-0.6B explanation for Verstappen at Spa 2023:

> *"The inputs that pushed the probability up were: Qualifying position = 1 (+10.0 pp) and Gap to pole (%) = 0.00% (+9.0 pp). The inputs that pushed it down were: Grid position = 6 (-5.9 pp), Grid penalty (grid - qualifying) = 5 (-0.7 pp)…"*

**Explanation fidelity per model.** Fidelity is the mean of two shares: of the inputs an explanation names, how many are among the 5 largest |SHAP| contributions (precision@5); and how many of the top 3 contributions it names (recall@3). *Causal* is the share of explanations that use cause words (*because, led to, due to, resulted in*…).

| Explainer | Explanation fidelity | Precision@5 | Recall of the top 3 | Causal-language rate | Latency (s) | Input tokens | Output tokens |
|---|---|---|---|---|---|---|---|
| template (no LLM, the fallback) | 0.809 | 0.619 | 1.000 | 0.000 | 0.0 | 0 | 0 |
| Qwen3-0.6B | 0.717 | 0.624 | 0.810 | 0.000 | 16.5 | 1,100 | 201 |
| SmolLM2-135M | 0.252 | 0.314 | 0.190 | 0.286 | 3.6 | 1,147 | 176 |
| TinyLlama-1.1B | 0.459 | 0.395 | 0.524 | 0.429 | 40.7 | 1,201 | 339 |

* **Qwen3-0.6B** names the right inputs most of the time (81% of the top-3 contributions) and never uses cause words. It sometimes slips on units (*+15.0%* instead of *+15.0 pp*). Once it called grid and qualifying position "key factors in determining his podium status", which is causal in spirit but not caught by the word list; the raters' causal flag (section 8) covers such cases.
* **SmolLM2 and TinyLlama** often skip the contributions or invent their own, and use cause words in 29% and 43% of their explanations.
* **The deterministic template** is the fallback shown with *API connection error*. It always names the top three (recall 1.000), but it lists six inputs, so precision@5 cannot reach 1.

While writing these metrics we found and fixed two measurement bugs:

* Feature names were matched on single words such as *starts*, which also occur in the graph facts (*"8 starts at Spa"*). Matching now uses labels and explicit phrases only.
* The template's own disclaimer, *"…contributions, not causes"*, was counted as causal language. Negated uses are now ignored, and the template is worded without cause words.


---

## 7. End-to-end evaluation on the QA test set

The QA test set (`evaluation/data/qa_testset.json`) has **45 items**:

| Category | Items | What is checked | Example |
|---|---|---|---|
| Single questions | 25 | at least one per question type, with retrieval against the gold template rows | *How many pit stops did Lewis Hamilton make at the 2021 British Grand Prix?* |
| Ambiguous names | 5 | a clarification question; one item also answers it | *How many wins did Schumacher have?* → *Michael*; *Who won at Silverstone in 2020?* |
| Follow-ups | 5 | the cache: replace the season, the driver or the team; reuse *he* | *How many podiums did Leclerc get in 2022?* → *And in 2020?* → *What about Norris?* |
| Out of scope | 5 | refusal with no trace: future, money, tyres, weather, non-F1 | *Which tyre compound did Verstappen use at the 2021 Abu Dhabi Grand Prix?* |
| Empty results | 4 | the no-data sentence and no LLM call | *What was the fastest pit stop at the 1990 Monaco Grand Prix?* |
| Prediction | 1 | routing to the prediction view, pre-filled | *Predict Lando Norris at the 2024 Miami Grand Prix from P2* |

31 of the items need an answer. Each has **gold facts**: the item names the correct template and the columns, and the values come from running that template with the gold entities at evaluation time. For example, Q03 takes `wins` from `driver_circuit_record(Lewis Hamilton, Silverstone, ≤2019)`.

**Pipeline results (deterministic, before any LLM):**

| Expected outcome correct | Intent correct | Out-of-scope refused | False refusals | Clarification asked when needed | Empty result detected | Retrieval = gold rows (31 answer items) |
|---|---|---|---|---|---|---|
| 45 / 45 | 45 / 45 | 5 / 5 | 0 | 4 / 4 | 4 / 4 | 31 / 31 |

The deterministic stages are therefore not the bottleneck on this set. Every remaining error is in the language models (section 5). The pipeline does make errors on the unseen hold-out wordings (section 3.1); see section 9.

---

## 8. Qualitative sheet

`evaluation/make_qualitative_sheet.py` prints the items and writes `evaluation/results/qualitative_sheet_final.csv`, plus an `.xlsx` copy with drop-down lists for the raters. The sheet covers **4 different questions per intent for all 15 intents**:

* the first four labelled questions of each of the 13 graph intents, answered by **every compared model** with the deployed prompt (v2, few-shot);
* four prediction explanations per model;
* the four out-of-scope questions. These get the same fixed refusal from the system, because no model is called.

That makes **170 items**: 153 graph answers (51 questions × 3 models; the 52nd question, *Who did Kimi Räikkönen race for in 2010?*, correctly gets the fixed no-data sentence because he did not race that year), 12 explanations, and 5 fixed system replies. The printed items are in `evaluation/results/qualitative_sheet_final_items.txt`. Two team members rate every item independently.

**Fluency rubric** (how the answer reads, not whether the numbers are right; correctness is measured automatically):

| Score | Meaning |
|---|---|
| 5 | natural and clear, like a knowledgeable fan wrote it; numbers woven in smoothly |
| 4 | clear and grammatical, slightly stiff or list-like |
| 3 | understandable but awkward: repetition, odd phrasing, raw field names (*avg_finish_position*) |
| 2 | hard to read: broken sentences, heavy repetition, formatting noise, half an answer |
| 1 | not an answer: gibberish, another language, endless repetition, or empty |

**Causal-language flag** (yes / no): *yes* when the answer presents a statistic or a model input as the cause of a result (*"he finished on the podium because he started on pole"*). The script's `causal_auto` column pre-flags cause words (*because, led to, due to…*) to help the raters, but the raters decide.

**Raters.** Two team members rated every item independently, each in their own copy of the sheet, without seeing the other's scores. The two copies were then merged into `evaluation/results/qualitative_sheet_final.xlsx` (rater 1 in columns G and I, rater 2 in H and J).

**Results** (`python evaluation/make_qualitative_sheet.py --score evaluation/results/qualitative_sheet_final.xlsx`):

| Model | Fluency, rater 1 | Fluency, rater 2 | Mean fluency (1–5) | Causal-language rate | Items |
|---|---|---|---|---|---|
| Qwen3-0.6B | 4.29 | 4.31 | **4.30** | 0.00 | 55 |
| SmolLM2-135M | 2.65 | 2.73 | 2.69 | 0.05 | 55 |
| TinyLlama-1.1B (2-bit) | 2.89 | 2.84 | 2.86 | 0.05 | 55 |
| system replies (refusal, no data; no LLM) | 5.00 | 5.00 | 5.00 | 0.00 | 5 |

The causal-language rate counts an answer as causal when at least one rater flagged it.

**Rater agreement.** On fluency the two raters gave the same score on 60% of the items and were within one point on 98% (all 170 items). On the causal flag they agreed on 97%. Of the 6 answers flagged as causal, both raters flagged only one (item 102, TinyLlama: *"This loss is due to his losing a place in the grid slot…"*); the other five were flagged by one rater, which shows that the line between reporting a figure and implying a cause is where the raters' judgement differs most.

**Findings.**

* **Qwen3-0.6B reads best** for both raters (4.30), well ahead of TinyLlama (2.86) and SmolLM2 (2.69). Qwen3 is also the clear leader on the automatic correctness and faithfulness metrics (section 5).
* **Fluency by intent** (`qualitative_sheet_final_scores_by_intent.csv`): Qwen3 scores highest on `team_changes` (5.00) and lowest on `head_to_head` (3.25) and `season_summary` (3.38), where the rows are longer and the answer must combine several drivers. The prediction explanations are the hardest task for the small models: SmolLM2 2.12 and TinyLlama 1.62, against 4.00 for Qwen3.
* **Causal language** appears only in the two smallest models (3 of 55 answers each). Half of the flagged answers are prediction explanations that describe a model input or the team as the reason for a result. No Qwen3 answer was flagged by either rater, in line with its automatic causal rate of 0 (section 6.3).
* **System replies** (refusals and the no-data sentence) get 5 from both raters. They are fixed text, so this mainly confirms that the refusal wording is clear.

---

## 9. Error analysis

Failures are grouped by the first stage that went wrong (`evaluation/summarize.py`, which writes `error_analysis_<run>.csv` with every failed answer).

### 9.1 Intent stage

On the QA test set the deployed hybrid classifier makes no errors. The hold-out set shows where it still fails (2 of 45):

| Question | Gold | Predicted | Why |
|---|---|---|---|
| *How many Grands Prix did Red Bull win in 2013?* | `constructor_season_stats` | `circuit_info` | The phrase *how many Grands Prix* is a strong circuit pattern (*how many Grands Prix has Suzuka hosted*), and the win cue did not outweigh it. |
| *Which team won the race at Monaco in 2021?* | `race_result` | `driver_teams` | *which team … in 2021* matches the career-history pattern, and *won the race at Monaco* names the race only indirectly. |

The embedding classifier alone fails differently. It asks the user to rephrase on short or unusual wordings (*Season recap for 2018*, *How many wins did Verstappen have?*) and confuses neighbouring intents (*Who moved up the field the most at Baku in 2017?* → `race_result`). It also maps off-topic questions to F1 intents once masking hides their words: *What is the capital of Italy?* → `grid_gains`, *Who will win the 2025 championship?* → `constructor_season_stats`. This is why out-of-scope is never decided by similarity alone, and why the deployed system runs the rules first.

### 9.2 Entity stage

There are no entity errors on the QA test set (all 31 answer items resolve to the gold entities). Errors found during development, and fixed, are listed in section 10.1: *driver* matched Paddy Driver, *Hamilton* always asked, *Silverstone 2020* was silently resolved, and first names were not understood. Remaining gaps: car numbers (*the driver with number 44* asks *which driver?*), most nicknames, and lowercase first names.

### 9.3 Query stage

There are no query errors on the QA test set (31/31 retrievals equal the gold rows), and 165/165 template checks match the pandas reference. During development, the query stage failed on engine differences (`DISTINCT` aggregates and list slicing on the embedded engine) and on a gold-case mistake: Interlagos 2021 is the *São Paulo* Grand Prix, not the *Brazilian*.

### 9.4 LLM stages: misread rows and hallucination

Failed LLM answers by stage. A failure is an answer that is not fully correct, not faithful, or a prompt echo. Each model gave 62 answers per run (31 questions × zero- and few-shot); the cells show first run → improved run.

| Stage | Qwen3-0.6B | SmolLM2-135M | TinyLlama-1.1B | All models |
|---|---|---|---|---|
| Intent / entity / query (pipeline) | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| Failed call (empty completion) | 0 → 0 | 0 → 0 | 3 → 0 | 3 → 0 |
| Degenerate output: prompt echo, repetition, gibberish | 0 → 0 | 24 → 27 | 28 → 38 | 52 → 65 |
| Hallucination: a number or name not in the context | 2 → 1 | 27 → 26 | 11 → 20 | 40 → 47 |
| Model misread the rows or gave an incomplete answer | 10 → 9 | 6 → 6 | 15 → 0 | 31 → 15 |
| **Failed answers** | **12 → 10** | 57 → 59 | 57 → 58 | 126 → 127 |

Typical cases (first run unless stated):

* **Hallucination from few-shot leakage.** With prompt v1's fixed examples, Qwen3-0.6B ended a grid-gain answer with *"The most frequent non-finish reasons were Power Unit (4), Retired (4), Electrical (3)…"*, copied from the Toro Rosso example. SmolLM2 answered the Bottas 2019 podium question with *"won 15 of his 20 races in 2019, with 4 podiums and 368 points"*: the sentence frame of the Vettel example, filled with invented numbers.
* **Hallucination from outside knowledge or invention.** On the insufficient-context probes, Qwen3-0.6B wrote *"Lando Norris has won 5 races at Monza"* (the rows list Hamilton and Schumacher with 5 each) and *"Max Verstappen's qualifying position … was 1st"* (the rows held pit stops).
* **Misread rows.** *How many races have been held at Monza?* was answered with the winners list, not `races_held = 74`. *How many races were there in the 2012 season?* was answered with the points leaders, not `races = 20`. The model picked the most salient rows instead of the column the question asked for.
* **Incomplete lists.** For *Who switched teams between 2018 and 2019?*, the models named 2 to 4 of the 7 drivers in the rows.
* **Lost conversation context** (fixed in the improved run). In the first run the model saw only *"Michael"* or *"And Ferrari?"* as the question, so it described the rows without answering. Q28's answer had no win count at all. The improved prompt passes the full question.
* **Degenerate output.** SmolLM2 repeats itself (*"The most reliable constructor between 2014 and 2021 was Williams."* twice), and TinyLlama in zero-shot often copies the prompt's context block. That copy can contain the gold numbers, so its correctness score is inflated; the *prompt echo* column shows how often it happens. With prompt v1's ~1,970-token few-shot prompt, TinyLlama ran past its 2,048-token training context and produced gibberish (*"The tablet,or, inel. Eagree ande for the Dani…"*) or empty completions. The app shows those as *API connection error* followed by the direct reading.
* **API errors.** With no key, or a failed call, the column shows *API connection error* and the direct reading. In the evaluation this happened only for TinyLlama's empty completions.


---

## 10. Improvements and remaining limitations

### 10.1 Issues we hit and how we fixed them

| # | Issue (how it showed up) | Fix | Effect |
|---|---|---|---|
| 1 | The embedding classifier routed by *names*, not question form. *How many wins did Hamilton have at Monaco?* landed near any example that mentioned Hamilton. | Entity masking: drivers, teams, circuits, races and years are replaced by placeholders before embedding. | Hold-out accuracy 0.489 → **0.822** (table in 3.1). |
| 2 | The first rule set (v1) missed paraphrases such as *chequered flag*, *broke down*, *made up places*, *recap*, and said *unsure* for 21% of the labelled set. | Paraphrase patterns, entity gating (a team blocks driver intents, two drivers favour head-to-head), and the embedding fallback (hybrid). | Rules: labelled 0.707 → 0.987, hold-out 0.800 → 0.911. Hybrid hold-out 0.911 → **0.956**. |
| 3 | *Which driver…* found **Paddy Driver**, and *points* found **Racing Point**. | Common English words count as names only when capitalised and not first in the sentence; short team aliases such as *point* and *bull* are excluded. | No false entities on the test sets. |
| 4 | Every question about *Hamilton* asked "which one?", because Duncan Hamilton (5 starts, 1951–53) shares the surname. | Dominance rule: a candidate with at least 90% of the starts is taken, and the trace says so. A season narrows the list first. | *Hamilton* gives Lewis directly; *Schumacher* and *Verstappen* still ask. |
| 5 | *And Ralf?* (a follow-up) was refused as out of scope; *What about Max?* was not understood. | First names: a unique first name names the driver, and a shared one (*Max*, *Charles*, *Michael*) gives candidates that the season and dominance rules narrow down. A short follow-up the system cannot read now gets *please rephrase* instead of a refusal. | The follow-up conversations in 3.3. |
| 6 | *Who won at Silverstone in 2020?* silently answered with the British GP, but Silverstone also hosted the 70th Anniversary GP that year. | A circuit plus a year looks up every race held there that season and asks when there are several. | Clarification instead of a possibly wrong race (QA item Q29). |
| 7 | *Leclerc's* and *Räikkönen* did not match. | Normalisation drops possessive *'s* and accents before matching. | Both match. |
| 8 | The Neo4j server could not run in our build environment. Running the templates on an embedded copy (Kùzu) exposed constructs that only some engines accept: `DISTINCT` inside aggregates, `ORDER BY` in `WITH` without `LIMIT`, and list slicing. | Templates rewritten in portable Cypher (two-stage aggregation, no list indexing). Every template is checked against an independent pandas implementation. | 165/165 template checks match. |
| 9 | The direct reading (the fallback answer) began the team-change list with a driver count that our code computed from the number of rows; with `LIMIT` it could also be wrong. It numbered rankings *1., 2., 3.*, which the faithfulness check flagged. | No computed counts: the reading only restates values that are in the rows, and order replaces rank numbers. | The direct reading scores correctness 1.000 and faithfulness 1.000 (section 5.4). |
| 10 | The gap-to-pole range of 0–15% refused 73 real Milestone 1 rows. | Every range was re-derived from the 2003–2024 data; gap to pole is now 0–50%. | All 8,970 modelling rows pass validation. |
| 11 | The prediction form could not show a *missing* value, because a pre-filled number box cannot be emptied. | Fields are pre-filled through the session state, so the user can clear them, and clearing one gives *"…: missing value."* | Missing and out-of-range inputs are both refused with a message and no probability. |
| 12 | With the three fixed worked examples, the models copied their facts into unrelated answers. Follow-ups reached the model as a bare *"And Ferrari?"*, and TinyLlama's long prompt overflowed its context. | Prompt v2: only the worked example of the question's own intent, rules against copying the example and computing numbers, and the full question for follow-ups and clarifications. | Qwen3 few-shot correctness 0.837 → 0.952, faithfulness 0.935 → 0.968, latency halved; follow-up items 0.833 → 1.000 (section 5.6). |
| 13 | While building the qualitative sheet, *Who climbed the most positions during the 2023 Brazilian Grand Prix?* got "no data": since 2021 the Interlagos race is called the São Paulo Grand Prix in the data. | Race-name equivalents (Brazilian ↔ São Paulo, Mexican ↔ Mexico City, San Marino ↔ Emilia Romagna, Azerbaijan → European for 2016), used only when the named race does not exist in that season. *2020 German GP* still correctly returns no data. | The question is answered from the 2023 São Paulo GP; the QA results are unchanged. |
| 14 | A last check against the brief showed that a prediction request filled only driver, race, grid and qualifying position, but the brief asks for *each* input stated in the message. | `parse_prerace` maps the other pre-race facts a fan states (championship position, wins so far, home race, pit-lane start, gap to pole, recent podiums or DNFs, start number, age) to their inputs; pit-lane starters get the Milestone 1 grid rule. | These values arrive in the form with black labels (*from your message*); tested with Streamlit's app tester and a unit test. |

### 10.2 Remaining limitations

* **Small local models.** The three compared models are 0.1–1.1 B parameters on a CPU. They are good enough to show the comparison and the effect of prompting, but they still misread rows and add numbers (section 9). For the demo we recommend a hosted model (Groq: `gpt-oss-20b`, `qwen3-32b`, `gpt-oss-120b`). They run in the app with a key, but were not part of the evaluation runs.
* **Neo4j.** The evaluation numbers in this report come from the embedded copy of the graph built from the same CSVs, because no Neo4j server could run in our build environment. `scripts/check_templates.py` was then run on Neo4j and printed 165/165, so the templates return the same rows there.
* **Data coverage.** The graph has no sprint results, lap times, fastest laps, tyres, weather or money. Pit-stop data starts in 2011 and qualifying in 1994. Points are race points, so totals can differ from official standings where sprints or dropped scores apply. A renamed team (Racing Point → Aston Martin) counts as a team change. Every answer states its scope, but users may still expect official figures.
* **One intent per message.** *How many wins and poles did Verstappen have in 2023?* is routed to one intent (`driver_season_stats`), so the poles are not retrieved. The rule set is also still brittle on unseen mixed signals: *How many Grands Prix did Red Bull win in 2013?* goes to `circuit_info` (hold-out error, section 9).
* **Entity coverage.** Car numbers (*the driver with number 44*) and most nicknames are not supported. First names count only with a capital letter. The lexicon ends with the 2024 season.
* **Lexical metrics.** Correctness and faithfulness compare numbers and names. They do not notice a number used for the wrong thing (wins reported as podiums) or a number written as a word. The qualitative sheet and the error analysis complement them.
* **Prediction.** The explanation reflects the Milestone 1 model, which leans heavily on grid and qualifying position, so for most rows the explanation is about the starting position. Explanation fidelity checks which inputs are named, not whether the stated sizes are right.


---

## 11. Task allocation

| Member | Part | Files and deliverables |
|---|---|---|
| 1 – Ahmed Adham | Intent classification and entity extraction | `classify_rules.py`, `classify_embed.py`, `embedder.py`, `intents.py`, `entities.py`, `lexicon.py`; labelled and hold-out sets; `run_intent_eval.py`; confusion matrices; sections 3.1–3.2 |
| 2 – Omar Hany | Graph retrieval and prediction | `templates.py`, `kg.py`, `reference.py`, `check_templates.py`, `build_graph.py`; `prediction/`; `run_explanations.py`; QA test set; error analysis; sections 2, 4, 6, 9 |
| 3 – Omar Akhtam | LLM layer | `llm/providers.py`, `llm/prompts.py`, few-shot examples, `models.yaml`; `metrics.py`, `run_qa_eval.py`, `rescore.py`, `summarize.py`, qualitative sheet; section 5 and the before-and-after |
| 4 – Anas Galal | Session state and integration | `session.py`, `pipeline.py`, `readers.py`, `viz.py`, `app.py`; turn log and retrieval trace; validation of the manual inputs; sections 1, 3.3 |

`docs/TEAM_GUIDE.md` walks one question through the whole pipeline. Every member should be able to explain it.

---

## Appendix A: four different questions per intent

The first four labelled questions of every intent, and what the deployed pipeline does with them. These are also the questions of the qualitative sheet.

| Intent | Question | Deployed classifier | Outcome |
|---|---|---|---|
| `driver_season_stats` | What was Lewis Hamilton's points total in the 2018 season? | `driver_season_stats` | answer |
| `driver_season_stats` | Count the victories Fernando Alonso took in 2005. | `driver_season_stats` | answer |
| `driver_season_stats` | Did Valtteri Bottas get many podium finishes in 2020? | `driver_season_stats` | answer |
| `driver_season_stats` | Give me Nico Rosberg's career numbers. | `driver_season_stats` | answer |
| `driver_circuit_record` | What is Max Verstappen's best result at Interlagos? | `driver_circuit_record` | answer |
| `driver_circuit_record` | How many times did Lewis Hamilton win at the Hungaroring? | `driver_circuit_record` | answer |
| `driver_circuit_record` | Show me Sebastian Vettel's record at Marina Bay. | `driver_circuit_record` | answer |
| `driver_circuit_record` | What's Fernando Alonso's average finishing position at Suzuka? | `driver_circuit_record` | answer |
| `constructor_season_stats` | What were Mercedes' points in 2019? | `constructor_season_stats` | answer |
| `constructor_season_stats` | How many races did Ferrari win in 2004? | `constructor_season_stats` | answer |
| `constructor_season_stats` | Total podium finishes for McLaren in 2007 | `constructor_season_stats` | answer |
| `constructor_season_stats` | How did Williams perform in 1996? | `constructor_season_stats` | answer |
| `constructor_reliability` | How many retirements did McLaren have in 2015? | `constructor_reliability` | answer |
| `constructor_reliability` | What percentage of Ferrari's entries were classified finishes between 2010 and 2013? | `constructor_reliability` | answer |
| `constructor_reliability` | Which failures stopped Red Bull cars most often in 2016? | `constructor_reliability` | answer |
| `constructor_reliability` | Finishing rate of Haas from 2016 to 2020 | `constructor_reliability` | answer |
| `head_to_head` | Between Sebastian Vettel and Charles Leclerc, who finished in front more at Ferrari? | `head_to_head` | answer |
| `head_to_head` | Head to head: Max Verstappen against Daniel Ricciardo | `head_to_head` | answer |
| `head_to_head` | Who had the upper hand, Jenson Button or Rubens Barrichello? | `head_to_head` | answer |
| `head_to_head` | Compare Lewis Hamilton with George Russell as team-mates | `head_to_head` | answer |
| `race_result` | Who took the chequered flag first at the 2021 Dutch Grand Prix? | `race_result` | answer |
| `race_result` | Name the podium finishers of the 2016 Spanish Grand Prix | `race_result` | answer |
| `race_result` | Who was the winner of the 1998 Belgian Grand Prix? | `race_result` | answer |
| `race_result` | Which driver came second in the 2022 Australian Grand Prix? | `race_result` | answer |
| `circuit_info` | In which country is the Hungaroring? | `circuit_info` | answer |
| `circuit_info` | How many championship races has Silverstone hosted? | `circuit_info` | answer |
| `circuit_info` | What was the first year F1 raced at Shanghai? | `circuit_info` | answer |
| `circuit_info` | Who is the most successful driver at Monza? | `circuit_info` | answer |
| `qualifying_stats` | How many times did Lewis Hamilton start from pole in 2015? | `qualifying_stats` | answer |
| `qualifying_stats` | Number of pole positions for Sebastian Vettel during 2011 | `qualifying_stats` | answer |
| `qualifying_stats` | How often did Carlos Sainz make it into Q3 in 2022? | `qualifying_stats` | answer |
| `qualifying_stats` | What was Max Verstappen's average qualifying position in 2021? | `qualifying_stats` | answer |
| `grid_gains` | Who climbed the most positions during the 2023 Brazilian Grand Prix? | `grid_gains` | answer |
| `grid_gains` | Which driver lost the most places at the 2019 German Grand Prix? | `grid_gains` | answer |
| `grid_gains` | Biggest grid to finish improvement at the 2021 Hungarian Grand Prix | `grid_gains` | answer |
| `grid_gains` | How many places did Sebastian Vettel gain at the 2019 Bahrain Grand Prix? | `grid_gains` | answer |
| `pit_stops` | Quickest pit stop of the 2021 Abu Dhabi Grand Prix? | `pit_stops` | answer |
| `pit_stops` | How many stops did Lewis Hamilton make at the 2020 Turkish Grand Prix? | `pit_stops` | answer |
| `pit_stops` | What was the average number of pit stops per driver at the 2023 Bahrain Grand Prix? | `pit_stops` | answer |
| `pit_stops` | Show the pit stop times from the 2018 Brazilian Grand Prix | `pit_stops` | answer |
| `season_summary` | Who topped the points table in 2009? | `season_summary` | answer |
| `season_summary` | How many races made up the 2021 calendar? | `season_summary` | answer |
| `season_summary` | Which drivers scored the most points in 1994? | `season_summary` | answer |
| `season_summary` | How many drivers competed in the 2002 season? | `season_summary` | answer |
| `team_changes` | Who moved teams from 2021 to 2022? | `team_changes` | answer |
| `team_changes` | Which drivers drove for a new constructor in 2019? | `team_changes` | answer |
| `team_changes` | Driver line-up changes between 2014 and 2015 | `team_changes` | answer |
| `team_changes` | List drivers with a different team in 2012 compared with 2011 | `team_changes` | answer |
| `driver_teams` | Which constructors did Mark Webber drive for? | `driver_teams` | answer |
| `driver_teams` | Who did Kimi Räikkönen race for in 2010? | `driver_teams` | empty |
| `driver_teams` | Teams in Sergio Pérez's career | `driver_teams` | answer |
| `driver_teams` | What team was Michael Schumacher with in 1995? | `driver_teams` | answer |
| `podium_prediction` | Give me the podium odds for Lewis Hamilton at the 2023 Hungarian Grand Prix starting from pole | `podium_prediction` | predict |
| `podium_prediction` | Would Carlos Sainz finish in the top three at Singapore 2023? | `podium_prediction` | predict |
| `podium_prediction` | Estimate Charles Leclerc's podium chance at the 2024 Monaco Grand Prix | `podium_prediction` | predict |
| `podium_prediction` | Run a prediction for George Russell at the 2024 Austrian Grand Prix | `podium_prediction` | predict |
| `out_of_scope` | Who designed the 2022 Red Bull car? | `out_of_scope` | refuse |
| `out_of_scope` | How fast is a Formula 1 car in a straight line? | `out_of_scope` | refuse |
| `out_of_scope` | What is Max Verstappen's contract worth? | `out_of_scope` | refuse |
| `out_of_scope` | Which tyres are best for a wet race? | `out_of_scope` | refuse |

## Appendix B: turn log

Each turn is one JSON line in `logs/turns.jsonl` (`docs/sample_turn_log.jsonl` has examples). A line holds:

* the time and session id;
* the user message, and the question as the LLM saw it (follow-ups include the earlier question);
* the intent and how it was decided (rules, embedding, cache or clarification), with the classifier's top scores;
* the entities and where each came from (message, cache, clarification);
* the cache before and after the turn;
* for each template: the id, Cypher, parameters, rows and latency;
* the full prompt (system and user messages);
* for each model: the id, ok/error, answer, latency, and input and output tokens;
* the final reply.

Prediction requests are logged with the 28 inputs, probability, class, SHAP contributions, the graph facts and their Cypher, the explanation prompt and each model's explanation. `docs/sample_turn_log.jsonl` holds a real session from the app test: an answer, a follow-up, a race result, a refusal, a clarification and its answer, and a prediction, each with Qwen3-0.6B and SmolLM2-135M side by side.

