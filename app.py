import json

import pandas as pd
import streamlit as st

from advisor.config import key_from_env, load_local_keys
from advisor.evaluator import judge_architecture, scores_by_attribute, weighted_score
from advisor.experiments import (consistency_report, decision_diff, history_dataframe, model_label,
                                 requirements_from_example, run_summary_row, sensitivity_table)
from advisor.generator import generate_architecture, generate_baseline, numbered
from advisor.llm_client import list_models
from advisor.pipeline import StepError, run_once
from advisor.providers import PROVIDERS, REAL_PROVIDERS
from advisor.report import build_report
from advisor.schema import ATTRIBUTES
from advisor.storage import load_runs, save_experiment, save_run
from examples import EXAMPLES


st.set_page_config(
    page_title="Architecture Decision Support",
    page_icon="🏗️",
    layout="wide",
)

load_local_keys()  # NAME=value lines from `.env` / `keys` in the project folder


def parse_requirements(text: str) -> list[str]:
    """Convert newline-separated text into a clean list of requirements."""
    requirements = []
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        if cleaned.startswith(("-", "•")):
            cleaned = cleaned[1:].strip()
        if cleaned:
            requirements.append(cleaned)
    return requirements


def load_selected_example() -> None:
    """Copy the selected example into the form before Streamlit reruns."""
    example = EXAMPLES[st.session_state["selected_example_id"]]
    st.session_state["system_name_input"] = example["system_name"]
    st.session_state["description_input"] = example["description"]
    st.session_state["functional_input"] = "\n".join(
        example["functional_requirements"]
    )
    st.session_state["non_functional_input"] = "\n".join(
        example["non_functional_requirements"]
    )
    st.session_state["loaded_example_id"] = st.session_state["selected_example_id"]
    st.session_state.pop("requirements", None)
    st.session_state["load_notice"] = f"Loaded: {example['label']}"


def model_picker(prov: str, key: str) -> str:
    """Editable model name plus a button that lists the models the key can use."""
    if prov == "demo":
        return "demo"
    st.session_state.setdefault(key, PROVIDERS[prov]["default_model"])
    model_name = st.text_input("Model", key=key,
                               help="Model names change often; use 'List models' to check.")
    listed = st.session_state.get(f"models_list_{prov}")
    c1, c2 = st.columns([1, 1])
    if c1.button("List models", key=f"list_{key}"):
        try:
            listed = list_models(prov, st.session_state.get(f"key_{prov}") or None)
            st.session_state[f"models_list_{prov}"] = listed
        except Exception as exc:
            st.error(f"Could not list models: {exc}")
    if prov == "openrouter" and listed:
        free_only = c2.checkbox("only :free", value=True, key=f"free_{key}")
        if free_only:
            listed = [m for m in listed if m.endswith(":free")]
    if listed:
        def _use(k=key, pick_key=f"pick_{key}"):
            st.session_state[k] = st.session_state[pick_key]
        st.selectbox(f"Pick one of {len(listed)} models", listed, index=None,
                     key=f"pick_{key}", on_change=_use, placeholder="choose…")
    return model_name


# ----------------------------------------------------------------------------
# Sidebar: LLM settings and quality-attribute weights
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Generator")
    # Start on the first real provider whose key is configured, else on the demo.
    st.session_state.setdefault("provider", next(
        (p for p in REAL_PROVIDERS if PROVIDERS[p]["needs_key"]
         and key_from_env(PROVIDERS[p]["env_vars"])), "demo"))
    provider = st.selectbox("Provider", list(PROVIDERS),
                            format_func=lambda p: PROVIDERS[p]["label"], key="provider")
    st.caption(f"**{PROVIDERS[provider]['cost']}** · {PROVIDERS[provider]['note']}")
    model = model_picker(provider, f"model_{provider}")

    st.header("Judge")
    if provider == "demo":
        judge_provider, judge_model = "demo", "demo"
        st.caption("Demo mode uses a canned judge.")
    else:
        judge_choice = st.selectbox(
            "Provider", ["same"] + REAL_PROVIDERS, key="judge_provider_choice",
            format_func=lambda p: "Same as generator" if p == "same" else PROVIDERS[p]["label"],
            help="Using a different provider or model than the generator reduces self-preference bias.")
        judge_provider = provider if judge_choice == "same" else judge_choice
        judge_model = model_picker(judge_provider, f"judge_{judge_provider}_{judge_choice}")
        if (judge_provider, judge_model) == (provider, model):
            st.caption("The generator model also judges its own output, which can inflate scores. "
                       "For real experiments pick a different judge.")

    # One API key field per provider that needs one (generator and/or judge).
    api_keys = {}
    for p in dict.fromkeys([provider, judge_provider]):
        if PROVIDERS[p]["needs_key"]:
            env = " or ".join(PROVIDERS[p]["env_vars"])
            api_keys[p] = st.text_input(
                f"{PROVIDERS[p]['label']} key", type="password", key=f"key_{p}",
                help=f"Leave empty to use {env} (environment or the `keys` file). "
                     "The key is kept only in this browser session.")
            if not api_keys[p]:
                if key_from_env(PROVIDERS[p]["env_vars"]):
                    st.caption("✓ key found in the environment / `keys` file")
                else:
                    st.caption(f"⚠ no key yet: paste it here or add `{PROVIDERS[p]['env_vars'][0]}=...` "
                               "to the `keys` file")

    st.header("Generation")
    temperature = st.slider("Generation temperature", 0.0, 1.0, 0.7, 0.1,
                            help="Some newer models fix their sampling temperature; the app then uses the model default and records that in the run.")

    st.header("Quality-attribute weights")
    st.caption("How important is each attribute for this system? Scores are re-weighted live.")
    weights = {a: st.slider(a.capitalize(), 0, 5, 3, key=f"w_{a}") for a in ATTRIBUTES}

# Initialize form keys before their widgets are created. The load-example callback
# updates these values, and Streamlit then reruns the script to populate the form.
st.session_state.setdefault("selected_example_id", next(iter(EXAMPLES)))
st.session_state.setdefault("system_name_input", "")
st.session_state.setdefault("description_input", "")
st.session_state.setdefault("functional_input", "")
st.session_state.setdefault("non_functional_input", "")

st.title("Software Architecture Decision Support")
st.write(
    "Prepare functional and non-functional requirements, let an LLM propose "
    "alternative software architectures with a structured prompt, and evaluate "
    "and compare them against quality attributes."
)

with st.expander("Open a saved run (no API call)"):
    saved_runs = {r["run_id"]: r for r in load_runs() if r.get("schema_version") == 2}
    if not saved_runs:
        st.caption("No saved runs yet.")
    else:
        open_id = st.selectbox(
            "Saved run", list(saved_runs), index=None, key="open_run_id", placeholder="choose…",
            format_func=lambda rid: f"{rid} · {model_label(saved_runs[rid])} · "
                                    f"{saved_runs[rid]['architecture']['style']}")
        if st.button("Open run", disabled=open_id is None):
            st.session_state["run"] = saved_runs[open_id]
            st.session_state.pop("comparison", None)
            st.session_state.pop("consistency", None)

st.subheader("Start with a sample scenario")
st.caption(
    "Choose a template, then click **Load example** to copy it into the form. "
    "You can edit the requirements afterward."
)

selected_example_id = st.selectbox(
    "Available scenarios",
    options=list(EXAMPLES.keys()),
    format_func=lambda example_id: EXAMPLES[example_id]["label"],
    key="selected_example_id",
)
selected_example = EXAMPLES[selected_example_id]

with st.expander("About this scenario", expanded=False):
    st.write(f"**Complexity:** {selected_example['complexity_level']}")
    st.write(f"**Research focus:** {selected_example['research_focus']}")
    st.caption(selected_example["experiment_note"])

st.button(
    "Load example",
    type="primary",
    on_click=load_selected_example,
    help="Populate the form with the selected scenario.",
)

load_notice = st.session_state.pop("load_notice", None)
if load_notice:
    st.success(load_notice)

st.divider()
st.subheader("1. System requirements")

with st.form("requirements_form"):
    system_name = st.text_input(
        "System name",
        key="system_name_input",
        placeholder="Online Booking System",
    )

    description = st.text_area(
        "System description",
        key="description_input",
        placeholder="Describe what the system should do...",
    )

    col1, col2 = st.columns(2)
    with col1:
        functional_text = st.text_area(
            "Functional requirements",
            key="functional_input",
            placeholder=(
                "Users can create accounts.\n"
                "Users can search for available appointments.\n"
                "Users can book appointments."
            ),
            height=220,
            help="Describe what the system must do. Put one requirement on each line.",
        )

    with col2:
        quality_text = st.text_area(
            "Non-functional requirements",
            key="non_functional_input",
            placeholder=(
                "The system must support 1,000 concurrent users.\n"
                "Booking data must remain consistent.\n"
                "The system should be easy to maintain."
            ),
            height=220,
            help=(
                "Describe quality constraints such as performance, scalability, "
                "availability, security, and maintainability. One per line."
            ),
        )

    submitted = st.form_submit_button("Save requirements", type="primary")

if submitted:
    cleaned_name = system_name.strip()
    cleaned_description = description.strip()
    functional_requirements = parse_requirements(functional_text)
    non_functional_requirements = parse_requirements(quality_text)

    if not cleaned_name:
        st.error("Please enter a system name.")
    elif not cleaned_description:
        st.error("Please describe the system.")
    elif not functional_requirements and not non_functional_requirements:
        st.error("Please enter at least one requirement.")
    else:
        loaded_id = st.session_state.get("loaded_example_id")
        template = EXAMPLES.get(loaded_id) if loaded_id else None

        is_modified = False
        if template:
            is_modified = any(
                [
                    cleaned_name != template["system_name"],
                    cleaned_description != template["description"],
                    functional_requirements != template["functional_requirements"],
                    non_functional_requirements
                    != template["non_functional_requirements"],
                ]
            )

        saved_requirements = {
            "scenario_id": template["id"] if template else "manual_scenario",
            "scenario_label": template["label"] if template else "Manual scenario",
            "complexity_level": (
                template["complexity_level"] if template else "User-defined"
            ),
            "is_modified_from_template": is_modified,
            "system_name": cleaned_name,
            "description": cleaned_description,
            "functional_requirements": functional_requirements,
            "non_functional_requirements": non_functional_requirements,
        }
        st.session_state["requirements"] = saved_requirements
        st.session_state.pop("run", None)  # a new requirement set invalidates the old run
        st.session_state.pop("consistency", None)

requirements = st.session_state.get("requirements")

if requirements:
    st.caption(
        f"Scenario: {requirements['scenario_label']} · "
        f"Complexity: {requirements['complexity_level']}"
    )
    if requirements["is_modified_from_template"]:
        st.info(
            "These requirements were edited after loading the template. "
            "For research experiments, record the changes so the scenario remains reproducible."
        )

    with st.expander("Requirements preview", expanded=False):
        st.write(f"**System:** {requirements['system_name']}")
        st.write(requirements["description"])
        preview_col1, preview_col2 = st.columns(2)
        with preview_col1:
            st.markdown("**Functional requirements**")
            for index, requirement in enumerate(requirements["functional_requirements"], start=1):
                st.markdown(f"- **F{index}:** {requirement}")
        with preview_col2:
            st.markdown("**Non-functional requirements**")
            for index, requirement in enumerate(requirements["non_functional_requirements"], start=1):
                st.markdown(f"- **Q{index}:** {requirement}")
        with st.expander("View structured data (JSON)"):
            st.json(requirements)

    # ------------------------------------------------------------------------
    # 2. Generate and evaluate
    # ------------------------------------------------------------------------
    st.divider()
    st.subheader("2. Generate and evaluate the recommended architecture")
    if provider == "demo":
        st.warning("**Demo mode:** results are synthetic (canned) and not produced by an LLM. "
                   "Use it to explore the interface; choose a real provider for experiments.")


    def run_pipeline() -> None:
        progress = st.progress(0.0, text="Starting…")
        try:
            run = run_once(requirements, provider, model, judge_provider, judge_model,
                           temperature, api_keys,
                           progress=lambda f, text: progress.progress(f, text=text))
        except StepError as exc:  # show API/validation problems instead of crashing
            progress.empty()
            st.error(f"{exc.step} failed: {exc}")
            return
        progress.empty()
        st.session_state["run"] = run

    if st.button("Generate & evaluate architecture", type="primary"):
        run_pipeline()

run = st.session_state.get("run")

if run:
    arch = run["architecture"]
    ev = run["evaluation"]
    ids = numbered(run["requirements"])
    id_text = dict(ids["functional"] + ids["non_functional"])
    scores = scores_by_attribute(ev["judge"])
    s_run = run["settings"]

    st.success(f"Run `{run['run_id']}` · generator {s_run['provider']} / {s_run['model']} · "
               f"judge {s_run['judge_provider']} / {s_run['judge_model']}")
    if run["demo_mode"]:
        st.warning("DEMO MODE — synthetic output, not produced by an LLM.")

    if requirements and run["requirements"] != requirements:
        st.info("Showing a saved run whose requirements differ from the form above "
                f"(scenario: {run['requirements'].get('scenario_label', '')}).")
    stats = run.get("generation_stats")
    if stats:
        u = stats.get("usage") or {}
        st.caption(f"Generation took {stats['seconds']} s"
                   + (f" · tokens in/out: {u.get('prompt_tokens')}/{u.get('completion_tokens')}" if u else "")
                   + ("" if s_run.get("temperature_applied", True)
                      else " · the model ignored the temperature setting"))

    tab_arch, tab_eval, tab_cov, tab_exp, tab_hist, tab_export = st.tabs(
        ["Architecture", "Evaluation", "Requirement coverage", "Experiments",
         "History & sensitivity", "Export"])

    # --- Architecture -------------------------------------------------------
    with tab_arch:
        st.markdown(f"### {arch['name']}  ·  `{arch['style']}`")
        st.write(arch["summary"])
        st.markdown("**Components**")
        st.dataframe(pd.DataFrame(arch["components"]), hide_index=True, width="stretch")
        st.markdown("**Architectural decisions**")
        st.dataframe(pd.DataFrame([
            {"category": d["category"], "decision": d["choice"],
             "rationale": d["rationale"],
             "serves": ", ".join(d["requirements_addressed"]),
             "trade-offs": d["trade_offs"]} for d in arch["decisions"]]),
            hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Assumptions made by the model** (not in the requirements)")
            for a in arch["assumptions"] or ["None stated"]:
                st.markdown(f"- {a}")
        with c2:
            st.markdown("**Main risks**")
            for r in arch["main_risks"] or ["None stated"]:
                st.markdown(f"- {r}")
        if arch["rejected_options"]:
            st.markdown("**Options the model considered and rejected**")
            st.dataframe(pd.DataFrame(arch["rejected_options"]), hide_index=True, width="stretch")

    # --- Evaluation ---------------------------------------------------------
    with tab_eval:
        m1, m2, m3 = st.columns(3)
        m1.metric("Weighted score (1-5)", weighted_score(scores, weights))
        m2.metric("Requirement coverage", f"{ev['coverage']['percent']}%")
        m3.metric("Judge", f"{s_run['judge_provider']}/{s_run['judge_model']}")
        st.caption("The weighted score uses the weights in the sidebar; it is mainly useful for "
                   "comparing runs. Read the justifications below.")
        st.bar_chart(pd.Series(scores, name="score"))
        st.markdown("**Judge justifications (scenario-based)**")
        for sc_item in ev["judge"]["scores"]:
            with st.expander(f"{sc_item['attribute'].capitalize()} — {sc_item['score']}/5"):
                st.caption(f"Scenario: {sc_item['scenario']}")
                st.write(sc_item["justification"])
        st.caption("Scores come from an LLM judge and are preliminary; validate a sample "
                   "against expert ratings before drawing conclusions.")

    # --- Coverage -----------------------------------------------------------
    with tab_cov:
        st.caption("A requirement counts as covered when at least one decision cites its ID.")
        covered = set(ev["coverage"]["covered"])
        st.dataframe(pd.DataFrame(
            [{"requirement": f"{rid}: {id_text[rid]}", "covered": "✓" if rid in covered else "—"}
             for rid in ids["all_ids"]]), hide_index=True, width="stretch")
        if ev["coverage"]["unknown_refs"]:
            st.error("The architecture cites requirement IDs that do not exist: "
                     f"{', '.join(ev['coverage']['unknown_refs'])}")

    # --- Experiments --------------------------------------------------------
    with tab_exp:
        st.markdown("#### A. Consistency across repeated runs")
        st.caption("Asks the sidebar generator for the architecture several times with the same input "
                   "(coverage only, no judge calls) and checks how often the recommended style is the same. "
                   "The result is saved in `runs/experiments/`.")
        n_repeats = st.slider("Repeated runs", 2, 5, 3)
        if st.button("Run consistency experiment"):
            with st.spinner("Running repeated generations…"):
                try:
                    archs = [generate_architecture(run["requirements"], provider, model, temperature,
                                                   api_keys.get(provider) or None).model_dump()
                             for _ in range(n_repeats)]
                    cons_rep = consistency_report(archs, ids["all_ids"])
                    cons_rep.update(generator=f"{provider}/{model}", temperature=temperature,
                                    scenario=run["requirements"].get("scenario_id"))
                    st.session_state["consistency"] = cons_rep
                    save_experiment("consistency", {**cons_rep, "requirements": run["requirements"],
                                                    "architectures": archs})
                except Exception as exc:
                    st.error(f"Experiment failed: {exc}")
        cons = st.session_state.get("consistency")
        if cons:
            c1, c2 = st.columns(2)
            c1.metric("Style agreement between runs (1.0 = always the same)", cons["style_agreement"])
            c2.metric("Runs", cons["runs"])
            st.caption(f"Generator: {cons.get('generator', '?')} · temperature {cons.get('temperature', '?')}")
            st.dataframe(pd.DataFrame(cons["style_frequency"].items(),
                                      columns=["style", "share of runs"]),
                         hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame(cons["per_run"]), hide_index=True, width="stretch")
    
        st.markdown("#### B. Structured prompt vs unstructured baseline")
        st.caption("Asks the same model for an architecture with a plain prompt and scores it with "
                   "the same judge. Preliminary: one sample, and the judge sees a different format.")
        if st.button("Run unstructured baseline"):
            with st.spinner("Generating and judging baseline…"):
                try:
                    text = generate_baseline(run["requirements"], provider, model, temperature,
                                             api_keys.get(provider) or None)
                    judge = judge_architecture(run["requirements"], text, judge_provider, judge_model,
                                               api_key=api_keys.get(judge_provider) or None)
                    run["baseline"] = {"text": text, "judge": judge.model_dump()}
                    save_run(run)
                except Exception as exc:
                    st.error(f"Baseline failed: {exc}")
        if run.get("baseline"):
            comp = pd.DataFrame({"baseline (plain prompt)": scores_by_attribute(run["baseline"]["judge"]),
                                 "structured prompt": scores})
            st.dataframe(comp, width="stretch")
            st.bar_chart(comp)
            with st.expander("Baseline answer"):
                st.write(run["baseline"]["text"])
    
        st.markdown("#### C. Compare models on the same requirements")
        st.caption("Runs these requirements through every generator below and scores all of them with "
                   "the SAME judge (sidebar), so the results are comparable. Keys for providers other "
                   "than the sidebar ones are taken from the `keys` file / environment. Every run is "
                   "saved. Free tiers are rate-limited: keep the list short.")
        if provider == "demo":
            default_rows = [{"provider": "demo", "model": "demo"}]
        else:
            default_rows = [{"provider": provider, "model": model}]
            for p_name in REAL_PROVIDERS:
                if p_name != provider and PROVIDERS[p_name]["needs_key"] and                         key_from_env(PROVIDERS[p_name]["env_vars"]):
                    default_rows.append({"provider": p_name,
                                         "model": PROVIDERS[p_name]["default_model"]})
        models_df = st.data_editor(
            pd.DataFrame(default_rows), num_rows="dynamic", key="compare_models_editor",
            width="stretch",
            column_config={"provider": st.column_config.SelectboxColumn(
                "provider", options=list(PROVIDERS), required=True),
                "model": st.column_config.TextColumn("model", required=True)})
        if st.button("Run model comparison"):
            rows = [r for r in models_df.to_dict("records") if r.get("provider") and r.get("model")]
            bar = st.progress(0.0, text="Starting…")
            results, failures = [], []
            for n, r in enumerate(rows):
                bar.progress(n / max(len(rows), 1), text=f"Running {r['provider']} / {r['model']}…")
                j_prov, j_model = ("demo", "demo") if r["provider"] == "demo" else (judge_provider, judge_model)
                try:
                    results.append(run_once(run["requirements"], r["provider"], str(r["model"]).strip(),
                                            j_prov, j_model, temperature, api_keys))
                except StepError as exc:
                    failures.append(f"{r['provider']} / {r['model']}: {exc.step} failed: {exc}")
            bar.empty()
            st.session_state["comparison"] = {"runs": results, "failures": failures}
        comp_state = st.session_state.get("comparison")
        if comp_state:
            for f in comp_state["failures"]:
                st.error(f)
            if comp_state["runs"]:
                comp_df = pd.DataFrame([
                    {**run_summary_row(r, weights), "architecture": r["architecture"]["name"],
                     "seconds": (r.get("generation_stats") or {}).get("seconds")}
                    for r in comp_state["runs"]])
                st.dataframe(comp_df, hide_index=True, width="stretch")
                st.bar_chart(comp_df.set_index("model")[ATTRIBUTES])
                st.caption("Open any of these runs in full from the History tab.")

        st.markdown("#### D. Requirement changes: run several scenarios with this model")
        st.caption("Runs each selected scenario (generate + evaluate, one judge call each) with the "
                   "current generator and judge, and saves every run. Repeat with another model in the "
                   "sidebar, then compare models in the **History & sensitivity** tab. The first "
                   "scenario in the list is the baseline.")
        current_example = next((e for e in EXAMPLES.values() if e["id"] == run["requirements"]["scenario_id"]), None)
        family = current_example["family"] if current_example else "online_booking"
        scenario_keys = st.multiselect(
            "Scenarios to run", list(EXAMPLES), key="sens_scenarios",
            default=[k for k, e in EXAMPLES.items() if e["family"] == family],
            format_func=lambda k: EXAMPLES[k]["label"])
        if st.button("Run requirement-change experiment") and scenario_keys:
            bar = st.progress(0.0, text="Starting…")
            try:
                for n, key in enumerate(scenario_keys):
                    bar.progress(n / len(scenario_keys), text=f"Running: {EXAMPLES[key]['label']}")
                    run_once(requirements_from_example(EXAMPLES[key]), provider, model,
                             judge_provider, judge_model, temperature, api_keys)
                bar.empty()
                st.success(f"Saved {len(scenario_keys)} runs. See the History & sensitivity tab.")
            except StepError as exc:
                bar.empty()
                st.error(f"{exc.step} failed on '{EXAMPLES[key]['label']}': {exc}")

    # --- History ------------------------------------------------------------
    with tab_hist:
        all_runs = load_runs()
        history = history_dataframe(all_runs, weights)
        st.caption("All runs are saved in the `runs/` folder (runs from older versions of the "
                   "prototype are ignored).")
        if history.empty:
            st.info("No saved runs yet.")
        else:
            st.markdown("#### All runs")
            st.dataframe(history, hide_index=True, width="stretch")
    
            st.markdown("#### Sensitivity to requirement changes")
            st.caption("Latest run per model and scenario. Δ columns compare each scenario with "
                       "that model's baseline (first scenario). Booking Levels 1-3 change several "
                       "NFRs at once, so treat this as a complexity progression, not a causal result.")
            order = [e["id"] for e in EXAMPLES.values()]
            sens = sensitivity_table(all_runs, weights, order)
            st.dataframe(sens, hide_index=True, width="stretch")
            if not sens.empty:
                pivot = sens.pivot(index="scenario", columns="model", values="weighted score")
                st.bar_chart(pivot.reindex([o for o in order if o in pivot.index]))
    
            st.markdown("#### What changed in the decisions?")
            labels = history["run"].tolist()
            if len(labels) >= 2:
                d1, d2 = st.columns(2)
                a_id = d1.selectbox("Baseline run", labels, index=min(1, len(labels) - 1), key="diff_a")
                b_id = d2.selectbox("Run after the change", labels, index=0, key="diff_b")
                by_id = {r["run_id"]: r for r in all_runs if r.get("schema_version") == 2}
                ra, rb = by_id[a_id], by_id[b_id]
                st.write(f"Style: `{ra['architecture']['style']}` → `{rb['architecture']['style']}`")
                st.dataframe(decision_diff(ra["architecture"], rb["architecture"]),
                             hide_index=True, width="stretch")
                st.caption("'same wording' compares text only; read both columns before concluding "
                           "that a decision really changed.")
            st.caption("To show any of these runs in full, use **Open a saved run** at the top of the page.")
            if (history["model"] == "DEMO (synthetic)").any():
                st.caption("Rows marked DEMO are synthetic and must not be used as results.")

    # --- Export -------------------------------------------------------------
    with tab_export:
        st.download_button("Download run (JSON)", json.dumps(run, indent=2, ensure_ascii=False),
                           file_name=f"{run['run_id']}.json", mime="application/json")
        st.download_button("Download report (Markdown)", build_report(run, weights),
                           file_name=f"{run['run_id']}.md", mime="text/markdown")

st.divider()
# st.caption(
#     "Research note: the three booking profiles keep functional requirements fixed "
#     "while strengthening non-functional requirements. Because several constraints "
#     "change between levels, use them as an initial complexity progression. To "
#     "measure the effect of one specific constraint, create a separate variant "
#     "that changes only that constraint."
# )
