# PitWall: Formula 1 Graph-RAG assistant (Milestone 3)

PitWall answers questions about Formula 1 (1950–2024) from the **Milestone 2 Neo4j knowledge graph**. It also explains the **Milestone 1 podium model's** predictions in plain language.

* **Chat view.** Each question goes through five steps: intent and entities, then a parameterised Cypher template, then the rows from Neo4j, then grounded answers from **two language models side by side**, then a retrieval trace. The trace shows the intent, entities, template, Cypher, parameters, rows, and the subgraph as a drawing plus node and edge tables.
* **Prediction view.** You get pre-race inputs, the saved Milestone 1 random forest, a live SHAP waterfall (and LIME), and an LLM explanation. The explanation draws on the SHAP values, the Milestone 1 global findings and knowledge-graph facts from races *before* the scored race.

The written report is [`REPORT.md`](REPORT.md); `python scripts/build_report_pdf.py` exports it to PDF. The architecture diagram is [`docs/architecture.png`](docs/architecture.png), and [`docs/TEAM_GUIDE.md`](docs/TEAM_GUIDE.md) walks one question through the whole pipeline for each team member's part.

---

## 1. Quick start

```bash
# Python 3.11+
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py --only embedder         # 90 MB, for the intent classifier
```

**Neo4j (the Milestone 2 graph).** Start your Neo4j database (Neo4j Desktop, Docker or Aura). Then:

```bash
cp config.example.txt kg/config.txt      # edit: URI, USERNAME, PASSWORD (same format as Milestone 2)
python scripts/build_graph.py            # runs the unchanged Milestone 2 kg/Create_kg.py on data/*.csv
# expected last line: Done. The graph now has 51,113 nodes and 163,510 relationships.
python scripts/check_templates.py        # all template cases must match an independent pandas calculation
```

Skip `build_graph.py` if your database already holds the Milestone 2 graph. Settings can also come from the environment variables `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE`.

**Language models.** Choose any of these:

| Option | What to do |
|---|---|
| Groq (free tier, recommended for the demo) | `cp .env.example .env` and set `GROQ_API_KEY=...` (key from console.groq.com) |
| OpenRouter / Hugging Face | set `OPENROUTER_API_KEY` / `HF_TOKEN` in `.env`, enable the model in `models.yaml` |
| Local open-weight models (no key) | `pip install llama-cpp-python` then `python scripts/download_models.py` |
| Ollama | `ollama pull llama3.2:3b`, enable `ollama/llama3.2-3b` in `models.yaml` |

The sidebar picks the two models (Model A and Model B), the prompt version and few-shot on or off. The defaults are the improved configuration from the report: prompt v2 with the intent-matched worked example.

Keys live only in environment variables or the git-ignored `.env`. They are never written to the repository. If the key is missing or a call fails, the column shows **"API connection error"** followed by a direct reading of the retrieved rows, so the facts are still visible.

**Run**

```bash
streamlit run app.py
```

Try: *How many podiums did Leclerc get in 2022?* → *And in 2020?* → *What about Norris?* → *How many points did he score in 2019?*. Also try *How many wins did Schumacher have?* (asks which Schumacher), *What is the weather in Monaco?* (refused), and *Predict Norris at the 2024 Miami Grand Prix from P2* (opens the prediction view).

## 2. Repository layout

```
app.py                      Streamlit interface (chat view + prediction view)
models.yaml                 language-model registry (providers, ids, families, sizes)
graphrag/                   the assistant
  lexicon.py, entities.py   entity lexicon + extraction (aliases, codes, accents, years, grid/quali)
  classify_rules.py         rule-based intent classifier
  classify_embed.py         embedding classifier (all-MiniLM-L6-v2, min-score + margin)
  embedder.py               ONNX MiniLM sentence embeddings
  intents.py                intent definitions + embedding examples
  session.py                entity cache, cached intent, clarification state
  templates.py              20 parameterised Cypher templates (13 question types)
  kg.py                     Neo4j access (+ Kùzu test harness), subgraph -> tables
  readers.py                direct reading of rows (fallback answer) + prompt context
  llm/providers.py          Groq / OpenRouter / HF / Ollama / local GGUF behind one call
  llm/prompts.py            persona + context + task prompt, few-shot, explanation prompt
  pipeline.py               one conversational turn end to end + JSONL turn log
  prediction/               M1 features (same code and rules), model + SHAP/LIME, explanation
  reference.py              independent pandas version of every template (for checking)
f1podium/                   Milestone 1 package (unchanged; needed to load the model)
m1_artifacts/               Milestone 1 model.joblib, feature_spec.json, modelling table, cleaned CSVs
kg/                         Milestone 2 Create_kg.py, queries.txt (unchanged), config.example.txt
data/                       the 9 Milestone 2 CSVs (graph source and entity lexicon)
evaluation/                 test sets, evaluation scripts, results (tables, confusion matrices)
scripts/                    build_graph, check_templates, download_models, build_test_graph, build_fewshot, build_report_pdf
tests/                      pytest suite
docs/                       architecture diagram, team guide, sample turn log, report style
```

## 3. Knowledge graph: schema unchanged

The assistant uses the Milestone 2 graph exactly as built by `kg/Create_kg.py`, which is the submitted Milestone 2 file, unchanged. No label, relationship type, property or direction is renamed or added.

| Nodes | Relationships |
|---|---|
| Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying, PitStop | `(Race)-[:AT_CIRCUIT]->(Circuit)`, `(Race)-[:IN_SEASON]->(Season)`, `(Result\|Qualifying\|PitStop)-[:FOR_RACE]->(Race)`, `(Result\|Qualifying\|PitStop)-[:BY_DRIVER]->(Driver)`, `(Result\|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)`, `(Result)-[:HAS_STATUS]->(Status)` |

Templates take every user value as a `$parameter`, return named columns, and end with `LIMIT` or an aggregation. The language model never writes Cypher.

## 4. Pre-race features (prediction view)

The prediction view computes the 28 Milestone 1 inputs from the **Milestone 1 CSVs** (`m1_artifacts/clean/`). It uses the **Milestone 1 code** (`f1podium.entries` + `f1podium.features`), so the leakage rules are identical. Standings come from the previous round, every rolling or expanding history is shifted by one race, and nothing from the scored race's outcome is used. For every 2003–2024 driver-race, the recomputed table matches the saved Milestone 1 modelling table on all 28 features. The live probability equals the Milestone 1 batch score; Verstappen at Spa 2023 gives 0.658.

| Group | Feature | Meaning (all known before the start) |
|---|---|---|
| Grid | `grid_pos` | starting slot (pit-lane starters = field size) |
| | `pitlane_start` | 1 if the car starts from the pit lane |
| Qualifying | `quali_pos` | qualifying position |
| | `quali_gap_pct` | best qualifying lap vs pole lap, % |
| | `grid_penalty` | grid_pos − quali_pos |
| | `teammate_quali_diff` | own qualifying position − team-mate's |
| Standings (after the previous round) | `drv_pts_share`, `con_pts_share` | driver / team points ÷ leader's points |
| | `drv_champ_pos`, `con_champ_pos` | championship positions |
| | `drv_season_wins` | wins so far this season |
| | `prev_season_drv_pos`, `prev_season_con_pos` | final positions last season |
| | `first_round` | 1 for the season opener |
| Driver form (previous 5 races) | `drv_podium_rate_5`, `drv_avg_finish_5`, `drv_dnf_rate_5`, `drv_avg_grid_5` | podium rate, average finish, DNF rate, average grid |
| Team form | `con_podium_rate_5`, `con_best_finish_5`, `con_mech_dnf_rate_10` | podium rate (5), average best finish (5), mechanical DNF rate (10) |
| Experience | `drv_prior_starts`, `drv_career_podium_rate`, `drv_circuit_starts`, `drv_circuit_podium_rate`, `driver_age` | starts and podium rates before the race; age on race day |
| Context | `home_race`, `field_size` | circuit in the driver's country; cars in the race |

Pre-race facts stated in a chat message override the computed features. These cover grid and qualifying position (*from P2*, *qualified 3rd*), pit-lane start, home race, season opener, championship positions (*2nd in the championship*), wins so far, gap to pole (*0.3% off pole*), podiums or DNFs in the last 5 races, the career start number and age. `grid_penalty` is recomputed from them, and a pit-lane starter's grid slot becomes the field size, as in Milestone 1. Features the user did not supply are shown with **gray labels**. They are either computed from earlier races, or the Milestone 1 training median when nothing earlier exists, in which case the model imputes the value exactly as in Milestone 1. A missing value or one outside the allowed range shows an error instead of a probability. The allowed ranges are listed under each field and come from the data, for example grid 1–34 and rates 0–1.

## 5. What the assistant refuses

The assistant answers only the 13 graph question types (see the report). It replies *"I don't have the knowledge to answer that…"* to every other question, for example:

* data the graph does not hold: weather, salaries or contracts, tyres and compounds, engines and power units, team principals, sponsors and liveries, car design, top speed, lap times, lap records, fastest laps, laps led, overtakes, crashes, penalties, safety cars, sprint races
* the future and opinions: *who will win…*, *greatest driver of all time*, *should…*
* anything that is not Formula 1: recipes, other sports, general knowledge, coding

A message is never refused only because it looks similar to an out-of-scope example. It also needs an unanswerable-topic word or no Formula 1 content at all. Ambiguous or missing entities trigger a clarification question, for example *Schumacher → Michael, Ralf or Mick?*. When the template returns nothing, the reply is *"The knowledge graph has no data for that question."*, and no language model is called.

## 6. Evaluation (reproduce the report)

```bash
python evaluation/run_intent_eval.py --tag final                       # classifier comparison + confusion matrices
python evaluation/intent_examples.py                                   # example per intent + its template result
python evaluation/entity_examples.py                                   # entity extraction + follow-up examples
python evaluation/run_qa_eval.py --tag baseline --configs zero-v1,few-v1
python evaluation/rescore.py --tag baseline                            # same metric code for every run
python evaluation/run_qa_eval.py --tag improved --configs zero-v2,few-v2
python evaluation/rescore.py --tag improved
python evaluation/run_explanations.py --tag final                      # 7 prediction explanation cases
python evaluation/make_qualitative_sheet.py --tag final                # prints the items, writes the sheet for two raters
python evaluation/make_qualitative_sheet.py --score evaluation/results/qualitative_sheet_final.xlsx
python evaluation/summarize.py                                         # tables + error analysis by stage
```

`evaluation/README.md` describes every test set, script and output file. Add `--models groq/gpt-oss-20b,groq/qwen3-32b,groq/gpt-oss-120b` to the QA and explanation scripts to compare hosted models as well.

**Note on the evaluation environment.** The numbers in `REPORT.md` were produced in a container where no Neo4j server could run, so the scripts ran with `--engine kuzu`. That engine is an embedded copy of the same graph, built by `scripts/build_test_graph.py`: the same CSVs, the Milestone 2 conversion code imported from `kg/Create_kg.py`, the same 51,113 nodes and 163,510 relationships, and the same template text. `python scripts/check_templates.py` compares every template on Neo4j with an independent pandas calculation (165 cases); on our Neo4j it prints `165/165`. Without `--engine kuzu`, every script above runs on Neo4j.

## 7. Logs

Every turn is appended to `logs/turns.jsonl`. Each line holds the user message, intent, entities, template, Cypher and parameters, retrieved rows, prompt, each model's answer, latency and token counts. Prediction requests are logged with their inputs, probability, SHAP contributions, graph facts and explanation prompt. A short sample is in `docs/sample_turn_log.jsonl`.

## 8. Tests

```bash
pip install pytest kuzu && python scripts/build_test_graph.py && pytest -q
```
