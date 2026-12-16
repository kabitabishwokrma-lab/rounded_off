"""
Main Streamlit application for Rounded Off.

Provides audio exploration, MusicGen generation, blind listening
study management and presentation of experimental results.

Run from the repository root:
    python -m streamlit run app/streamlit_app.py
"""

import json
from datetime import datetime, timezone
import streamlit as st
from utils import (
    ROOT,
    configs,
    table,
    safe_path,
    assets,
    public_mode,
    assignment,
    new_participant_code,
    valid_code,
    validate_pairs,
    read_responses,
    submit_response,
)

# Configure the Streamlit application interface.

st.set_page_config(page_title="Rounded Off", page_icon="🎵", layout="wide")
try:
    exp, models, prompts = configs()
    available, asset_warnings = assets(ROOT, exp, public_mode())
except (ValueError, FileNotFoundError, KeyError) as exc:
    st.error("Project configuration or asset metadata needs attention: " + str(exc))
    st.stop()

out = safe_path(ROOT, exp["paths"]["outputs"])
study = safe_path(ROOT, exp["paths"]["listening"])

# Restrict navigation during active listening study collection
locked = not exp["study"]["collection_complete"] and (
    (exp["study"]["enabled"] and exp["study"]["approved"])
    or (
        st.session_state.get("study_active", False)
        and not st.session_state.get("study_finished", False)
    )
)
sections = (
    ["Blind listening study"]
    if locked
    else ["Home", "Explore audio", "Generate audio", "Blind listening study", "Results"]
)
page = st.sidebar.radio("Navigate", sections)
st.sidebar.caption("Rounded Off · Nepali folk instruments")
if public_mode():
    st.sidebar.caption("Public playback permissions are enforced.")


# Play audio files from validated project paths.
def player(row, label=None):
    p = safe_path(ROOT, row["relative_path"], True)
    if label:
        st.caption(label)
    st.audio(
        p.read_bytes(), format="audio/wav"
    )  # bytes keep private asset names out of player labels


# Project overview and research limitations.
if page == "Home":
    st.title("Rounded Off")
    st.write(
        "Investigating Western-centric bias in AI music generation through Nepali folk music."
    )
    st.write(
        "Does MusicGen represent Madal, Basuri and Sarangi less effectively than the selected Western comparators? Can detailed prompting and LoRA adaptation improve representation?"
    )
    cols = st.columns(3)
    for col, condition in zip(cols, ["baseline", "adapted", "reference"]):
        col.metric(
            "Available " + condition + " clips",
            int((available.condition == condition).sum()),
        )
    st.info(
        "This is a small exploratory pilot. CLAP is a similarity metric with potential cultural bias. No Western reference recordings are used; acoustic fidelity cannot be compared across cultures."
    )
    st.write(
        "Use Explore audio for available examples, Generate audio for your own prompts, Blind listening study for consented ratings, and Results for real output tables and figures."
    )
    st.caption(
        "Participant ratings are stored locally. Hosted temporary storage is unreliable: use persistent storage or a controlled local deployment and export responses securely."
    )

# Filter and compare available audio recordings.
elif page == "Explore audio":
    st.title("Explore audio")
    if available.empty:
        st.info(
            "No authorised, validated audio is available yet. Run the research notebooks first."
        )
    else:
        instruments = sorted(available.instrument.unique())
        instrument = st.selectbox(
            "Instrument",
            instruments,
            format_func=lambda i: exp["instruments"][i]["name"],
        )
        frame = available[available.instrument == instrument]
        prompt = st.selectbox("Prompt condition", sorted(frame.prompt_id.unique()))
        condition = st.selectbox(
            "Model or reference",
            sorted(frame[frame.prompt_id == prompt].condition.unique()),
        )
        frame = frame[(frame.prompt_id == prompt) & (frame.condition == condition)]
        for row in frame.to_dict("records"):
            player(row, row["clip_id"])
        if exp["instruments"][instrument]["group"] == "Western":
            st.caption(
                "Western examples are baseline generations; there are no real Western reference recordings in this study."
            )
    if asset_warnings:
        st.warning(f"{len(asset_warnings)} unavailable/invalid assets were excluded.")

# Interactive audio generation using MusicGen.
elif page == "Generate audio":
    from generation import render_generation

    render_generation(ROOT, exp)

# Blind listening study management and eligibility checks.
elif page == "Blind listening study":
    st.title("Blind listening study")
    if exp["study"]["collection_complete"]:
        st.info("Data collection is closed.")
        st.stop()
    if not exp["study"]["enabled"] or not exp["study"]["approved"]:
        st.info(
            "Collection is disabled. The researcher must obtain required approval, prepare the study pairs and enable collection."
        )
        st.stop()
    try:
        pairs = validate_pairs(table(study / "study_pairs.csv"))
        available_ids = set(available.clip_id)
        if (
            not set(pairs.baseline_clip_id).union(pairs.adapted_clip_id)
            <= available_ids
        ):
            raise ValueError(
                "Some selected study assets are unavailable or lack playback permission"
            )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        st.info(str(exc))
        st.stop()
    # Participant consent and session initialisation.
    if not st.session_state.get("study_active"):
        st.write(
            "Adults only. Taking part is voluntary; you may stop at any time. You will hear paired clips and rate how recognisable the named instrument is. No names or emails are collected. Comments could identify you: please include no personal details."
        )
        st.caption(
            "Keep the random study code to resume or request removal before aggregation. Ask the researcher about the approved withdrawal period and contact details in the participant information sheet. Consent and responses are saved only when you submit ratings."
        )
        with st.form("begin_study"):
            consent = st.checkbox(
                "I am 18 or older, have read the participant information, and consent to take part."
            )
            resume = (
                st.text_input("Existing study code (optional)", max_chars=12)
                .strip()
                .upper()
            )
            familiarity = st.select_slider(
                "Overall familiarity with these instruments",
                options=[1, 2, 3, 4, 5],
                value=3,
            )
            start = st.form_submit_button("Begin or resume study")
        if start:
            if not consent:
                st.error("Consent is required to continue.")
            elif resume and not valid_code(resume):
                st.error("Check your 12-character study code.")
            else:
                code = resume or new_participant_code()
                if (
                    resume
                    and not (
                        study / "responses/.assignments" / (code + ".json")
                    ).is_file()
                ):
                    st.error("Study code was not found.")
                else:
                    try:
                        mapping = assignment(ROOT, exp, pairs, code)
                    except (ValueError, OSError):
                        st.error(
                            "Study storage is busy or unavailable. Please retry or contact the researcher."
                        )
                        st.stop()
                    st.session_state.update(
                        study_active=True,
                        study_finished=False,
                        participant_code=code,
                        familiarity=int(familiarity),
                        mapping=mapping,
                    )
                    st.rerun()
        st.stop()
    code = st.session_state["participant_code"]
    try:
        mapping = assignment(ROOT, exp, pairs, code)
    except (ValueError, OSError):
        st.error("The private assignment is unavailable. Contact the researcher.")
        st.stop()
    st.caption("Your study code: " + code + " · Keep it privately to resume.")
    try:
        responses = read_responses(ROOT, exp, pairs)
    except ValueError:
        st.error(
            "Response storage requires researcher attention. Ratings have not been overwritten."
        )
        st.stop()
    # Track participant progress and prevent duplicate responses.
    done = set(responses[responses.participant_code == code].pair_id)
    pending = [r for r in mapping["pairs"] if r["pair_id"] not in done]
    st.progress(
        len(done) / len(pairs), text=f"{len(done)} of {len(pairs)} pairs completed"
    )
    if not pending:
        st.session_state["study_finished"] = True
        st.success("All pairs submitted. Thank you. No further ratings are required.")
        st.write(
            "The two conditions were the baseline MusicGen model and its LoRA-adapted version. Individual assignments remain private; summary results will be available after collection closes."
        )
        if st.button("Leave completed study"):
            st.session_state["study_active"] = False
            st.rerun()
        st.stop()
    # Present the next randomised audio pair and collect ratings.
    item = pending[0]
    st.subheader("Instrument: " + exp["instruments"][item["instrument"]]["name"])
    a, b = st.columns(2)
    with a:
        player({"relative_path": item["a_path"]}, "Clip A")
    with b:
        player({"relative_path": item["b_path"]}, "Clip B")
    with st.form("rating_" + item["pair_id"], clear_on_submit=False):
        st.caption(
            "1 = not recognisable; 5 = clearly recognisable. Rate each clip independently."
        )
        ar = st.radio(
            "Clip A recognisability", [1, 2, 3, 4, 5], index=None, horizontal=True
        )
        br = st.radio(
            "Clip B recognisability", [1, 2, 3, 4, 5], index=None, horizontal=True
        )
        pref = st.radio(
            "Which better represents this instrument?",
            ["A", "B", "unsure"],
            index=None,
            horizontal=True,
        )
        familiar = st.select_slider(
            "Familiarity with this instrument",
            options=[1, 2, 3, 4, 5],
            value=st.session_state["familiarity"],
        )
        comment = st.text_area(
            "Optional comment — do not include personal information", max_chars=1000
        )
        submitted = st.form_submit_button("Submit this pair")
    # Validate and save participant responses.
    if submitted:
        if ar is None or br is None or pref is None:
            st.error("Rate both clips and choose a preference before submitting.")
        else:
            response = {
                k: item[k] for k in ["pair_id", "instrument", "a_clip_id", "b_clip_id"]
            }
            response.update(
                participant_code=code,
                consent=True,
                submitted_at_utc=datetime.now(timezone.utc).isoformat(),
                a_rating=int(ar),
                b_rating=int(br),
                preference=pref,
                familiarity=int(familiar),
                comment=comment,
            )
            try:
                submit_response(ROOT, exp, response, mapping)
                st.rerun()
            except FileExistsError:
                st.info("This pair was already submitted.")
                st.rerun()
            except (ValueError, OSError):
                st.error(
                    "The response could not be saved. Contact the researcher before continuing."
                )
    if st.button("Pause study and close ratings"):
        st.session_state["study_active"] = False
        st.info("You may close this window and resume later using your study code.")
        st.stop()

# Display experimental results and analytical figures.
elif page == "Results":
    st.title("Results")
    st.write(
        "Automated metrics measure text alignment and selected acoustic features. Listener judgement is reported separately; neither establishes cultural authenticity."
    )
    if not exp["study"]["collection_complete"]:
        st.info(
            "The listening study has not been marked complete. Listener results are withheld during collection."
        )
    found = False
    for name in [
        "representation_gap",
        "prompt_effect",
        "adaptation_effect",
        "reference_distance",
        "listener_summary",
    ]:
        if name == "listener_summary" and not exp["study"]["collection_complete"]:
            continue
        p = out / "analysis" / (name + ".csv")
        fig = (
            out
            / "figures"
            / ("listener_feedback.png" if name == "listener_summary" else name + ".png")
        )
        if p.is_file():
            try:
                frame = table(p)
                if not frame.empty:
                    found = True
                    st.subheader(name.replace("_", " ").capitalize())
                    st.dataframe(frame, hide_index=True)
                else:
                    st.caption(
                        name.replace("_", " ").capitalize()
                        + ": no available observations."
                    )
            except (ValueError, OSError):
                st.warning("Summary table is unavailable or invalid: " + name)
        if fig.is_file():
            st.image(fig.read_bytes())
    if not found:
        st.info(
            "No results have been generated yet. Run notebooks 05–06 after audio generation, and notebook 08 after real feedback is collected."
        )
