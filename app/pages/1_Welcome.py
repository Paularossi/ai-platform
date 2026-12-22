"""Setup page for Agent 0 mode.

Agent 0 designs the debate: the panel of agents, the instructions they get,
the criteria they are scored on, and the visibility rules. The person using
this page only supplies the topic, picks which model runs Agent 0, and sets
hard limits on how large or long the debate can run.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from core.llm.providers import (API_KEY_ENV_VARS, PROVIDER_MODELS, PROVIDERS,
                                effort_options, uses_default_temperature, reset_provider)


def init_state() -> None:
    defaults = {
        "az_topic": "",
        "az_brief_instructions": "",
        "az_provider": "Anthropic",
        "az_model": "claude-sonnet-5-6",
        "az_temperature": 0.0,
        "az_max_rounds": 10,
        "az_review_checks": True,
        "az_web_search": False,
        "az_setup_search": False,
        "az_max_agents": 6,
        "az_max_total_spawns": 8,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

st.title("Welcome to OMAS :nerd_face:")
st.caption(
    "Explore a question with a panel of AI agents guided by Agent 0. "
    "Add your topic and sources below, then describe the final output you want. "
    "To begin, describe your topic below, add any source documents you want the panel "
    "to use, and specify what the final output should cover."
)
st.divider()

with st.container(border=True):
    st.subheader("Topic")
    st.session_state.az_topic = st.text_area(
        "Topic",
        value=st.session_state.az_topic,
        placeholder="Should the city introduce congestion charges on its inner ring road?",
        height=100,
        label_visibility="collapsed",
        key="widget_topic",
    )

with st.container(border=True):
    st.subheader("Final brief instructions (optional)")
    st.caption(
        "How Agent 0 should structure, format, or shape the brief it writes once the debate ends "
        " - e.g. section order, length, language (only Agent 0 sees this). "
    )
    st.session_state.az_brief_instructions = st.text_area(
        "Final brief instructions",
        value=st.session_state.az_brief_instructions,
        placeholder="e.g. Open with a two-sentence introduction, then a dedicated section on X, then a conclusion.",
        height=80,
        label_visibility="collapsed",
        key="widget_brief_instructions",
    )

@st.cache_data(show_spinner=False)
def _extract_upload(name, data):
    from core.documents import extract_documents
    return extract_documents(name, data)


shared_documents = []
documents_ready = True
with st.container(border=True):
    st.subheader("Shared documents (optional)")
    st.caption("Selected text is supplied to Agent 0, every panel member and peer reviewer on each call. "
               "It is included in downloaded logs and transcripts and sent to the panel's providers. "
               "PDFs use extracted text only, without images or OCR. ZIP files are read locally, not uploaded to model APIs.")
    uploads = st.file_uploader("Upload source documents", type=["md", "txt", "tex", "bib", "py", "json", "csv", "yaml", "yml", "pdf", "zip"],
                               accept_multiple_files=True, key="shared_document_uploads")
    from core.documents import document_context, MAX_BYTES, MAX_CHARACTERS
    candidates = []
    if sum(upload.size for upload in uploads) > MAX_BYTES:
        st.error("Uploads exceed 20 MB in total. Remove some files.")
        documents_ready = False
    else:
        for upload in uploads:
            try:
                records, notices = _extract_upload(upload.name, upload.getvalue())
                candidates.extend(records)
                if notices:
                    with st.expander(f"Extraction notices: {upload.name}"):
                        st.text("\n".join(notices))
            except (ValueError, ImportError) as exc:
                st.error(str(exc))
                documents_ready = False
    if candidates:
        selected = st.multiselect("Sources to share", range(len(candidates)), default=list(range(len(candidates))),
                                  format_func=lambda i: candidates[i]["name"])
        shared_documents = [candidates[i] for i in selected]
        try:
            source_context = document_context(shared_documents)
            st.caption(f"{len(shared_documents)} sources, {len(source_context):,} characters. "
                       "Text is sent again with each relevant call and adds input-token costs. "
                       f"The {MAX_CHARACTERS:,}-character package limit is not a model context limit; documents, history and output must fit together.")
        except ValueError as exc:
            st.error(str(exc))
            documents_ready = False
        with st.expander("Preview selected extracted text"):
            for document in shared_documents:
                st.text(document["name"])
                st.code(document["text"], language=None)


with st.container(border=True):
    st.subheader("Moderator")
    st.caption(
        "Agent 0 runs the debate: it picks who takes part, decides what they are scored on, "
        "and calls the debate when it's done. Panel members can use OpenAI, Anthropic, and Google models. "
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.session_state.az_provider = st.selectbox(
            "Provider", PROVIDERS,
            index=PROVIDERS.index(st.session_state.az_provider),
            key="widget_provider",
        )
    with c2:
        model_options = PROVIDER_MODELS.get(st.session_state.az_provider, [])
        current_model = st.session_state.az_model if st.session_state.az_model in model_options else model_options[0]
        st.session_state.az_model = st.selectbox(
            "Model", model_options,
            index=model_options.index(current_model),
            key="widget_model",
        )
    with c3:
        provider, model = st.session_state.az_provider, st.session_state.az_model
        levels = effort_options(provider, model)
        effort = st.selectbox(
            "Reasoning effort", [None, *levels],
            format_func=lambda level: level.title() if level else "Platform default",
            key=f"az_effort_{model}",
            help="Applies to Agent 0 only. Higher effort can increase response time and cost.",
        )
        default_temperature = uses_default_temperature(provider, model, effort)
        if default_temperature:
            st.caption("Select None to adjust temperature." if "none" in levels
                       else "Temperature is managed by the provider.")
        else:
            st.session_state.az_temperature = st.slider(
                "Temperature", min_value=0.0, max_value=1.0,
                value=st.session_state.az_temperature, step=0.01, key="widget_temperature",
            )

st.session_state.az_review_checks = st.checkbox(
    "Include hallucination and risk peer assessments", value=st.session_state.az_review_checks,
    help="Collect suspected factual issues and risk-reasoning quality separately from ECU scores. These are peer judgments, not verified facts.",
    key="widget_review_checks",
)

st.session_state.az_web_search = st.toggle(
    "Enable web search for panel contributions", value=st.session_state.az_web_search,
    help="All panel agents may search, including agents added later. "
         "Search adds provider fees and token costs. ",
    key="widget_web_search",
)

st.session_state.az_setup_search = st.toggle(
    "Enable superagent web search during setup", value=st.session_state.az_setup_search,
    help="One additional research call before panel design. Its cited briefing is shared with all agents. "
         "Search and token fees apply. Later moderator decisions and final synthesis do not search.",
    key="widget_setup_search",
)

with st.expander("Limits"):
    st.caption(
        "These cap how long and how large the debate can grow, regardless of what "
        "Agent 0 decides."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.session_state.az_max_rounds = st.number_input(
            "Max rounds", min_value=1, max_value=50, value=st.session_state.az_max_rounds, step=1,
            key="widget_max_rounds",
        )
    with c2:
        st.session_state.az_max_agents = st.number_input(
            "Max panel size", min_value=1, max_value=10, value=st.session_state.az_max_agents, step=1,
            key="widget_max_agents",
        )
    with c3:
        st.session_state.az_max_total_spawns = st.number_input(
            "Max agents created", min_value=1, max_value=20, value=st.session_state.az_max_total_spawns, step=1,
            help="Counts the starting panel plus every agent added later.",
            key="widget_max_total_spawns",
        )

with st.container(border=True):
    st.subheader("API keys")
    st.caption("One key per provider covers all its models. Set all three so Agent 0 can choose across providers.")
    api_keys: dict[str, str] = {}
    for provider in PROVIDERS:
        env_var = API_KEY_ENV_VARS.get(provider, f"{provider.upper()}_API_KEY")
        if os.environ.get(env_var):
            st.success(f"{provider} key set", icon=":material/check_circle:")
            api_keys[provider] = ""
        else:
            api_keys[provider] = st.text_input(
                f"{provider} API key", type="password", key=f"az_api_key_{provider}",
            )

st.divider()

topic_ready = bool(st.session_state.az_topic.strip())
if not topic_ready:
    st.warning("Enter a topic to start.")

keys_ready = all(os.environ.get(API_KEY_ENV_VARS[p]) or api_keys.get(p) for p in PROVIDERS)
if not keys_ready:
    st.info("Set a key for each provider before starting.")

if st.button("Start debate", type="primary", disabled=not (topic_ready and keys_ready and documents_ready), width="stretch"):
    for provider, key in api_keys.items():
        if key:
            reset_provider(provider)
            os.environ[API_KEY_ENV_VARS.get(provider, f"{provider.upper()}_API_KEY")] = key

    st.session_state.experiment_config = {
        "mode": "agent_zero",
        "shared_documents": shared_documents,
        "web_search_enabled": bool(st.session_state.az_web_search),
        "task": {
            "description": st.session_state.az_topic.strip(),
            "brief_instructions": st.session_state.az_brief_instructions.strip(),
        },
        # "instructions" and "ecu" are left unset here on purpose: Agent 0
        # designs them in its initialization call (see core/agent_zero.py).
        "agent_zero": {
            "web_search_enabled": bool(st.session_state.az_setup_search),
            "provider": st.session_state.az_provider,
            "model": st.session_state.az_model,
            "effort": effort,
            "temperature": None if default_temperature else float(st.session_state.az_temperature),
            "review_checks_enabled": bool(st.session_state.az_review_checks),
            "max_rounds": int(st.session_state.az_max_rounds),
            "max_agents": int(st.session_state.az_max_agents),
            "max_total_spawns": int(st.session_state.az_max_total_spawns),
        },
    }
    st.session_state.pop("az_result", None)
    st.session_state.pop("az_pending_calls", None)
    st.session_state.pop("az_save_error", None)
    st.switch_page("pages/5_Run.py")
