"""PitWall - Formula 1 Graph-RAG assistant (Milestone 3).

Run:  streamlit run app.py
"""
from __future__ import annotations

import base64
import json
import os
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from graphrag.config import LOG_DIR, ROOT, load_registry
from graphrag.intents import DESCRIPTIONS
from graphrag.lexicon import get_lexicon
from graphrag.llm.prompts import DEFAULT_FEWSHOT, DEFAULT_TASK, explanation_messages
from graphrag.llm.providers import API_ERROR, chat, has_credentials
from graphrag.pipeline import Assistant
from graphrag.session import Session
from graphrag.templates import T

DEPLOYED_CLASSIFIER = os.environ.get("F1_CLASSIFIER", "hybrid")   # chosen in evaluation (REPORT.md, section 4.1)

st.set_page_config(page_title="PitWall – F1 Graph-RAG assistant", page_icon="🏎", layout="wide")


def image_data_uri(path: Path) -> str:
    data = path.read_bytes()
    mime = "image/webp" if path.suffix.lower() == ".webp" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


BACKGROUND_URI = image_data_uri(ROOT / "bg.jpg")

st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{
    background:
        linear-gradient(135deg, rgba(5, 12, 22, 0.94), rgba(11, 20, 32, 0.76)),
        url("{BACKGROUND_URI}") center / cover fixed no-repeat;
}}
[data-testid="stHeader"] {{
    background: transparent;
}}
[data-testid="stSidebar"] {{
    background: rgba(8, 12, 18, 0.94);
    border-right: 1px solid rgba(255, 255, 255, 0.10);
}}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    max-width: 100%;
}}
.pitwall-logo {{
    width: 100%;
    height: 82px;
    display: flex;
    align-items: center;
    margin: 0 0 0.15rem;
    padding: 8px 10px 8px 0;
}}
.pitwall-logo img {{
    width: 100%;
    max-height: 66px;
    object-fit: contain;
    object-position: left center;
}}
[data-testid="stMainBlockContainer"] {{
    background: rgba(6, 12, 20, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
    margin-top: 1.25rem;
    margin-bottom: 1.25rem;
    padding-top: 1.25rem;
    box-shadow: 0 18px 60px rgba(0, 0, 0, 0.28);
    backdrop-filter: blur(10px);
}}
[data-testid="stChatMessage"] {{
    background: rgba(14, 24, 37, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
}}
[data-testid="stChatInput"] {{
    border-radius: 8px;
}}
[data-testid="stExpander"] {{
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 8px;
}}
button[kind="primary"] {{
    background: #e10600;
    border: 1px solid #ff3b35;
}}
@media (max-width: 768px) {{
    [data-testid="stMainBlockContainer"] {{
        margin: 0;
        border-radius: 0;
        border-left: 0;
        border-right: 0;
    }}
}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the entity lexicon ...")
def lexicon():
    return get_lexicon()


@st.cache_resource(show_spinner="Connecting to the knowledge graph ...")
def graph():
    engine = os.environ.get("F1_GRAPH_ENGINE", "neo4j")
    try:
        if engine == "kuzu":
            from graphrag.kg import KuzuKG
            kg = KuzuKG(os.environ.get("F1_KUZU_PATH", str(ROOT / ".kuzu_graph")))
        else:
            from graphrag.kg import KG
            kg = KG()
        ok, msg = kg.ping()
        return (kg if ok else None), ok, msg
    except Exception as exc:  # noqa: BLE001
        return None, False, f"{type(exc).__name__}: {exc}"[:200]


@st.cache_resource(show_spinner="Loading the embedding classifier ...")
def embed_classifier():
    from graphrag.classify_embed import EmbeddingClassifier
    return EmbeddingClassifier(lexicon())


@st.cache_resource(show_spinner="Loading the Milestone 1 podium model ...")
def podium_model():
    from graphrag.prediction.model import get_model
    return get_model()


def registry():
    return [s for s in load_registry() if s.enabled]


def log_event(record: dict):
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "turns.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("session", Session())
ss.setdefault("turns", [])
ss.setdefault("view", "Chat")
ss.setdefault("pred_prefill", {})
if "next_view" in ss:
    ss.view = ss.pop("next_view")

lex = lexicon()
kg, kg_ok, kg_msg = graph()
specs = registry()
spec_by_id = {s.id: s for s in specs}

# ---------------------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    LOGO_URI = image_data_uri(ROOT / "logo.webp")
    st.markdown(f'<div class="pitwall-logo"><img src="{LOGO_URI}" alt="F1 PitWall logo"></div>',
                unsafe_allow_html=True)
    st.title("PitWall")
    st.caption("Formula 1 Graph-RAG assistant · Milestone 3")
    st.radio("View", ["Chat", "Podium prediction"], key="view", horizontal=True)
    st.divider()
    st.subheader("Knowledge graph")
    (st.success if kg_ok else st.error)(kg_msg)
    st.subheader("Language models")

    def _fmt(mid):
        s = spec_by_id[mid]
        return f"{mid}  {'✅' if has_credentials(s) else '⚠️'}"

    ids = [s.id for s in specs]
    usable = [s.id for s in specs if has_credentials(s)]
    default_a = next((i for i in usable if i.startswith("groq/")), usable[0] if usable else ids[0])
    default_b = next((i for i in usable if i != default_a), default_a)
    model_a = st.selectbox("Model A", ids, index=ids.index(default_a), format_func=_fmt)
    model_b = st.selectbox("Model B", ids, index=ids.index(default_b), format_func=_fmt)
    st.caption("⚠️ = no API key / model file: that column will show the direct reading of the results.")
    fewshot = st.toggle("Few-shot prompt", value=DEFAULT_FEWSHOT,
                        help="Adds worked example answers before the question (v1: three fixed examples; "
                             "v2: the example for the question's own intent).")
    task = st.selectbox("Prompt version", ["v2", "v1"], index=0 if DEFAULT_TASK == "v2" else 1,
                        help="v2 = the improved prompt from the before/after experiment.")
    st.subheader("Intent classifier")
    clf_options = ["hybrid", "rules", "embedding"]
    clf_choice = st.radio("Classifier", clf_options, horizontal=True, index=clf_options.index(DEPLOYED_CLASSIFIER),
                          help="hybrid (deployed) = rules first, embedding similarity only when no rule fires. "
                               "See REPORT.md, intent classification.")
    st.subheader("Entity cache")
    cache = ss.session.cache_view(lex)
    if cache:
        st.table(pd.DataFrame({"slot": list(cache), "value": [str(v) for v in cache.values()]}).set_index("slot"))
    else:
        st.caption("empty")
    if ss.session.last_intent:
        st.caption(f"Cached intent: `{ss.session.last_intent}`")
    if st.button("New conversation", width="stretch"):
        ss.session = Session()
        ss.turns = []
        ss.pop("pred_result", None)
        st.rerun()
    log_file = LOG_DIR / "turns.jsonl"
    shown = log_file.relative_to(ROOT) if log_file.is_relative_to(ROOT) else log_file
    st.caption(f"Every turn is logged to `{shown}`.")


def assistant() -> Assistant:
    return Assistant(lex, kg, classifier=clf_choice,
                     embed_clf=embed_classifier() if clf_choice in ("embedding", "hybrid") else None)


# ---------------------------------------------------------------------------
# chat view
# ---------------------------------------------------------------------------
def show_trace(turn):
    with st.expander("Retrieval trace", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Intent:** `{turn.intent}` — {DESCRIPTIONS.get(turn.intent, '')}")
            st.markdown(f"**Classified by:** {turn.intent_source}")
            if turn.classifier.get("top3"):
                st.caption("Top scores: " + ", ".join(f"{k} {v}" for k, v in turn.classifier["top3"]))
        with c2:
            ents = [{"slot": k, "value": str(v), "source": turn.slot_sources.get(k, "")} for k, v in turn.entities.items()]
            st.markdown("**Entities**")
            if ents:
                st.dataframe(pd.DataFrame(ents), hide_index=True, width="stretch")
            for n in turn.notes:
                st.caption(n)
        if turn.kg is None:
            return
        for r in turn.kg.retrievals:
            t = T[r.template_id]
            st.markdown(f"**Template `{r.template_id}`** — {t.description}  \n"
                        f"Hops: {t.hops} · {len(r.rows)} rows · {r.ms} ms"
                        + (f" · fallback for `{r.fallback_from}`" if r.fallback_from else ""))
            st.code(r.cypher, language="cypher")
            st.markdown("Parameters")
            st.json(r.params, expanded=False)
            if r.rows:
                st.dataframe(pd.DataFrame(r.rows), hide_index=True, width="stretch")
            else:
                st.caption("No rows returned.")
            if r.graph and r.graph.get("nodes"):
                from graphrag.viz import edge_table, graph_figure, node_table

                st.markdown("**Retrieved subgraph**")
                fig = graph_figure(r.graph)
                if fig is not None:
                    st.plotly_chart(fig, width="stretch", key=f"g_{id(turn)}_{r.template_id}")
                g1, g2 = st.columns(2)
                with g1:
                    st.caption("Nodes")
                    st.dataframe(node_table(r.graph), hide_index=True, width="stretch")
                with g2:
                    st.caption("Edges")
                    st.dataframe(edge_table(r.graph), hide_index=True, width="stretch")
                st.caption("Relationship statements")
                st.code("\n".join(e["statement"] for e in r.graph["edges"][:60]), language="cypher")
            st.markdown(f"*Scope:* {t.scope}")


def show_turn(i: int, turn):
    with st.chat_message("user"):
        st.write(turn.message)
    with st.chat_message("assistant"):
        if turn.kind == "answer":
            show_trace(turn)                      # the retrieval trace comes before the answers
            cols = st.columns(max(1, len(turn.answers)))
            for col, a in zip(cols, turn.answers):
                with col:
                    st.markdown(f"**{a.model_id}**")
                    if a.ok:
                        st.markdown(a.text)
                        st.caption(f"{a.latency_s:.1f} s · {a.input_tokens} in / {a.output_tokens} out tokens")
                    else:
                        st.warning(API_ERROR)
                        st.markdown(a.text)
        elif turn.kind == "clarify":
            st.markdown(turn.reply)
            if turn.clarification_options and i == len(ss.turns) - 1:
                bcols = st.columns(min(4, len(turn.clarification_options)))
                for j, opt in enumerate(turn.clarification_options):
                    if bcols[j % len(bcols)].button(opt, key=f"opt_{i}_{j}"):
                        ss.pending_message = opt.split(" (")[0]
                        st.rerun()
        elif turn.kind == "predict":
            st.markdown(turn.reply)
            from graphrag.prediction.features import FIELDS as _F

            pre = [f"{k} = {v}" for k, v in turn.entities.items()]
            pre += [f"grid = P{turn.prefill['grid']}"] if turn.prefill.get("grid") else []
            pre += [f"qualifying = P{turn.prefill['quali']}"] if turn.prefill.get("quali") else []
            pre += [f"{_F[f].label} = {v:g}" for f, v in (turn.prefill.get("features") or {}).items()]
            st.caption(f"Pre-filled from your message: {'; '.join(pre) or 'nothing'}")
            if st.button("Open the prediction view", key=f"pv_{i}"):
                ss.next_view = "Podium prediction"
                st.rerun()
        elif turn.kind == "empty":
            st.markdown(turn.reply)
            if turn.kg is not None:
                show_trace(turn)
        else:   # refuse / rephrase / kg_error: no retrieval trace
            st.markdown(turn.reply)


def chat_view():
    st.header("Ask about Formula 1 (1950–2024)")
    st.caption("Answers come only from the Milestone 2 knowledge graph. Try: “How many podiums did Leclerc get in "
               "2022?” → “And in 2020?” → “What about Norris?”, or “Predict "
               "Norris at the 2024 Miami Grand Prix from P2”.")
    for i, turn in enumerate(ss.turns):
        show_turn(i, turn)
    msg = st.chat_input("Ask a question about drivers, teams, races, circuits or seasons")
    if not msg and ss.get("pending_message"):
        msg = ss.pop("pending_message")
    if msg:
        models = [spec_by_id[model_a], spec_by_id[model_b]]
        with st.spinner("Retrieving from the graph and asking the language models ..."):
            turn = assistant().handle(msg, ss.session, models=models, fewshot=fewshot, task=task)
        ss.turns.append(turn)
        if turn.kind == "predict":
            ss.pred_prefill = turn.prefill
            ss.pop("pred_result", None)
            ss.next_view = "Podium prediction"
        st.rerun()


# ---------------------------------------------------------------------------
# prediction view
# ---------------------------------------------------------------------------
GROUPS = None


def prediction_view():
    from graphrag.prediction.explain import payload, pre_race_facts, prefill, template_explanation
    from graphrag.prediction.features import FIELDS, feature_table, validate
    from graphrag.viz import shap_figure

    model = podium_model()
    global GROUPS
    GROUPS = model.spec["feature_groups"]
    st.header("Podium prediction")
    st.caption(f"Milestone 1 model ({model.spec['final_model']}, {model.spec['config']}), loaded from "
               f"m1_artifacts/model.joblib. Decision threshold {model.threshold:.3f}. Inputs are pre-race only.")
    pf_req = ss.pred_prefill or {}
    ft = feature_table()

    # --- driver and race ------------------------------------------------------
    years = sorted(ft.year.unique())[::-1]
    req_race = pf_req.get("race")
    req_year = lex.races[req_race].year if req_race else 2024
    c1, c2, c3 = st.columns([1, 2, 2])
    year = c1.selectbox("Season", years, index=years.index(req_year) if req_year in years else 0, key="p_year")
    races = sorted({(int(r.raceId), int(r.round), r.name) for r in ft[ft.year == year].itertuples()}, key=lambda x: x[1])
    race_ids = [r[0] for r in races]
    race_idx = race_ids.index(req_race) if req_race in race_ids else 0
    race_id = c2.selectbox("Race", race_ids, index=race_idx, key=f"p_race_{year}",
                           format_func=lambda rid: f"Round {lex.races[rid].round}: {lex.races[rid].name}")
    entrants = ft[ft.raceId == race_id].sort_values("grid_pos")
    driver_ids = [int(d) for d in entrants.driverId]
    req_driver = pf_req.get("driver")
    if req_driver and req_driver not in driver_ids:
        driver_ids = [req_driver] + driver_ids
    driver_id = c3.selectbox("Driver", driver_ids, index=driver_ids.index(req_driver) if req_driver in driver_ids else 0,
                             key=f"p_driver_{race_id}", format_func=lambda d: lex.drivers[d].name)
    given = {}
    if pf_req and pf_req.get("driver") == driver_id and pf_req.get("race") == race_id:
        if pf_req.get("grid"):
            given["grid_pos"] = pf_req["grid"]
        if pf_req.get("quali"):
            given["quali_pos"] = pf_req["quali"]
        given.update(pf_req.get("features") or {})     # other pre-race facts stated in the message
    pf = prefill(model, lex, driver_id, race_id, given)
    for n in pf.notes:
        st.info(n)
    st.caption("Black labels = values from your message or edited by you. :gray[Gray labels] = defaults: computed "
               "from races before this one with the Milestone 1 rules, or the training median when not available "
               "(the model then imputes it, as in Milestone 1).")

    # --- the 28 inputs ------------------------------------------------------------
    key_base = f"f_{driver_id}_{race_id}_{given.get('grid_pos')}_{given.get('quali_pos')}"
    entered = {}
    with st.form(key=f"form_{key_base}"):
        for gname, feats in GROUPS.items():
            st.markdown(f"**{gname.replace('_', ' ').title()}**")
            cols = st.columns(4)
            for j, f in enumerate(feats):
                info = FIELDS[f]
                src = pf.sources[f]
                default = pf.values[f]
                gray = src in ("computed", "imputed", "default", "derived")
                tag = {"computed": "computed", "imputed": "median (imputed)", "default": "median",
                       "derived": "derived", "message": "from your message"}[src]
                label = f":gray[{info.label}]" if gray and src != "derived" else info.label
                step = 1.0 if info.kind in ("int", "binary") else 0.01
                wkey = f"{key_base}_{f}"
                if wkey not in ss:          # pre-filled, but the user may clear it (-> "missing value")
                    ss[wkey] = float(default)
                entered[f] = cols[j % 4].number_input(
                    f"{label} · {tag}", value=None, step=step, format="%.0f" if step == 1.0 else "%.3f",
                    key=wkey, help=f"{info.help} Allowed range {info.lo:g}–{info.hi:g}.")
        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if submitted:
        errors = validate(entered)
        if errors:
            ss.pop("pred_result", None)
            st.error("Cannot predict: " + " ".join(errors))
            return
        model_values = {}
        for f, v in entered.items():
            unchanged = abs(float(v) - float(pf.values[f])) < 1e-9
            model_values[f] = pf.model_values[f] if unchanged else float(v)
        pred = model.explain(model_values)
        facts, fact_retr = pre_race_facts(kg, lex, driver_id, race_id, pf.constructor_id)
        race_label = lex.races[race_id].label
        pl = payload(pred, lex.drivers[driver_id].name, race_label, entered, facts, model.global_findings())
        explanations = []
        for mid in dict.fromkeys([model_a, model_b]):
            r = chat(spec_by_id[mid], explanation_messages(pl), max_tokens=400)
            explanations.append((mid, r))
        ss.pred_result = dict(pred=pred, pl=pl, facts=facts, retr=fact_retr, explanations=explanations,
                              entered=entered, actual=pf.actual, race=race_label, driver=lex.drivers[driver_id].name)
        log_event({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "session": ss.session.id,
                   "kind": "prediction", "driver": pl["driver"], "race": race_label, "inputs": entered,
                   "probability": pred.probability, "predicted_class": pl["predicted_class"],
                   "contributions": pred.contributions, "graph_facts": facts,
                   "cypher": [{"template": r.template_id, "params": r.params, "rows": r.rows} for r in fact_retr],
                   "prompt": explanation_messages(pl),
                   "answers": [{"model": m, "ok": r.ok, "text": r.text, "error": r.error, "detail": r.detail,
                                "latency_s": r.latency_s, "input_tokens": r.input_tokens,
                                "output_tokens": r.output_tokens} for m, r in explanations]})

    res = ss.get("pred_result")
    if not res:
        return
    pred, pl = res["pred"], res["pl"]
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Podium probability", f"{pred.probability * 100:.1f}%")
    m2.metric("Predicted class", "Podium" if pred.predicted_podium else "No podium",
              help=f"Podium when the probability is at least the Milestone 1 threshold {pred.threshold:.3f}.")
    m3.metric("Model average (SHAP base)", f"{pred.base_value * 100:.1f}%")
    if res["actual"]:
        a = res["actual"]
        m4.metric("Actual result", f"P{a['position']}" if str(a["position"]).isdigit() else a["position"],
                  help=f"Status: {a['status']}. Shown after the prediction; never used as an input.")
    else:
        m4.metric("Actual result", "not in data")
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("**Local SHAP explanation** (contributions in probability units)")
        fig = shap_figure(pred, {f: FIELDS[f].label for f in FIELDS}, res["entered"])
        st.pyplot(fig, clear_figure=True)
        with st.expander("LIME explanation (Milestone 1 settings)"):
            with st.spinner("Running LIME (4,000 samples) ..."):
                lst, r2, _ = model.lime({f: res["entered"][f] for f in FIELDS})
            st.dataframe(pd.DataFrame(lst, columns=["condition", "weight"]), hide_index=True, width="stretch")
            st.caption(f"Local surrogate R² = {r2:.3f}")
    with right:
        for mid, r in res["explanations"]:
            st.markdown(f"**Explanation — {mid}**")
            if r.ok:
                st.markdown(r.text)
                st.caption(f"{r.latency_s:.1f} s · {r.input_tokens} in / {r.output_tokens} out tokens")
            else:
                st.warning(API_ERROR)
                st.markdown(template_explanation(pl))
        with st.expander("Pre-race graph facts used (races strictly before this one)"):
            for f in res["facts"]:
                st.markdown(f"- {f}")
            for r in res["retr"]:
                st.code(T[r.template_id].cypher.strip(), language="cypher")
                st.json(r.params, expanded=False)


if ss.view == "Chat":
    chat_view()
else:
    prediction_view()
