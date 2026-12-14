import json
import os
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, Groq


REQUIRED_COLUMNS = {
    "place_id",
    "city",
    "attraction",
    "type",
    "entry_fee",
    "visit_hours",
    "open_days",
}
GROQ_MODEL = "llama-3.3-70b-versatile"


def load_csv(uploaded_file: Any) -> tuple[pd.DataFrame | None, str | None]:
    try:
        df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        return None, "The uploaded CSV is empty."
    except pd.errors.ParserError:
        return None, "The uploaded file is not a valid CSV."
    except UnicodeDecodeError:
        return None, "The uploaded CSV must use UTF-8 encoding."
    except ValueError as exc:
        return None, f"The uploaded file could not be read: {exc}"

    if df.empty:
        return None, "The uploaded CSV contains no attraction rows."

    df.columns = df.columns.str.strip()
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        return None, f"Missing required columns: {', '.join(missing)}"

    for column in ("city", "attraction", "type", "open_days"):
        if df[column].isna().any() or df[column].astype(str).str.strip().eq("").any():
            return None, f"Column '{column}' contains an empty value."

    for column in ("entry_fee", "visit_hours"):
        converted = pd.to_numeric(df[column], errors="coerce")
        if converted.isna().any():
            return None, f"Column '{column}' must contain only numeric values."
        df[column] = converted

    if (df["entry_fee"] < 0).any() or (df["visit_hours"] <= 0).any():
        return None, "Entry fees cannot be negative and visit hours must be positive."

    return df, None


def build_day_plan(df: pd.DataFrame, number_of_days: int) -> list[dict[str, Any]]:
    places = df.sort_values(
        ["visit_hours", "entry_fee"], ascending=[False, True]
    ).to_dict("records")
    day_groups: list[list[dict[str, Any]]] = [[] for _ in range(number_of_days)]
    day_hours = [0.0 for _ in range(number_of_days)]

    for place in places:
        day_index = min(range(number_of_days), key=lambda index: day_hours[index])
        day_groups[day_index].append(place)
        day_hours[day_index] += float(place["visit_hours"])

    plan = []
    for day_number, day_places in enumerate(day_groups, start=1):
        if not day_places:
            continue
        plan.append(
            {
                "day": day_number,
                "places": [
                    {
                        "place_id": place["place_id"],
                        "attraction": place["attraction"],
                        "type": place["type"],
                        "entry_fee": float(place["entry_fee"]),
                        "visit_hours": float(place["visit_hours"]),
                        "open_days": place["open_days"],
                    }
                    for place in day_places
                ],
                "notes": "",
            }
        )
    return plan


def fallback_notes(day: dict[str, Any]) -> str:
    names = [place["attraction"] for place in day["places"]]
    order = " -> ".join(names)
    return (
        f"Best order: {order}. "
        "Rest breaks: take a 15–20 minute break between visits and allow extra time "
        "for meals, travel, and queues."
    )


def fallback_summary(plan: list[dict[str, Any]], city: str) -> str:
    place_count = sum(len(day["places"]) for day in plan)
    total_cost = sum(
        float(place["entry_fee"])
        for day in plan
        for place in day["places"]
    )
    return (
        f"{city} trip: a {len(plan)}-day itinerary with {place_count} attractions "
        f"and an estimated total entry cost of {total_cost:.2f}."
    )


def generate_groq_content(
    plan: list[dict[str, Any]], city: str, interest: str, budget: float
) -> tuple[list[dict[str, Any]], str]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        st.warning(
            "GROQ_API_KEY is not set. Add it to the .env file to enable "
            "AI-generated tips and summary."
        )
        return apply_fallback_content(plan, city)

    prompt = (
        "Create practical, concise travel tips and a short shareable trip summary. "
        "Return only a JSON object with this shape: "
        '{"days":[{"day":1,"notes":"..."}],"summary":"..."}. '
        "For each day, notes must include a best visiting order and a rest-break "
        "suggestion. Keep the summary to two short sentences. "
        f"City: {city}. Interest: {interest}. Maximum entry fee: {budget}. "
        f"Itinerary JSON: {json.dumps(plan, ensure_ascii=False)}"
    )

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", GROQ_MODEL),
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise travel-planning assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Groq returned an empty response.")
        generated = json.loads(content)
        generated_days = generated.get("days")
        generated_summary = generated.get("summary")
        if not isinstance(generated_days, list) or not isinstance(
            generated_summary, str
        ):
            raise ValueError("Groq returned an unexpected JSON shape.")

        notes_by_day = {
            int(item["day"]): str(item["notes"])
            for item in generated_days
            if isinstance(item, dict) and item.get("notes")
        }
        for day in plan:
            day["notes"] = notes_by_day.get(day["day"], fallback_notes(day))
        return plan, generated_summary.strip()
    except (APIError, json.JSONDecodeError, ValueError, KeyError) as exc:
        st.warning(f"Groq enrichment failed ({exc}). Using practical fallback tips.")
        return apply_fallback_content(plan, city)


def apply_fallback_content(
    plan: list[dict[str, Any]], city: str
) -> tuple[list[dict[str, Any]], str]:
    for day in plan:
        day["notes"] = fallback_notes(day)
    return plan, fallback_summary(plan, city)


def format_itinerary(plan: list[dict[str, Any]], summary: str) -> str:
    lines = ["TRIP ITINERARY", "=" * 14, "", summary, ""]
    for day in plan:
        total_cost = sum(float(place["entry_fee"]) for place in day["places"])
        lines.append(f"DAY {day['day']} - Total entry cost: {total_cost:.2f}")
        for index, place in enumerate(day["places"], start=1):
            lines.append(
                f"{index}. {place['attraction']} "
                f"(Fee: {place['entry_fee']:.2f}, "
                f"Visit: {place['visit_hours']:.1f} hours)"
            )
        lines.append(f"Tips: {day['notes']}")
        lines.append("")
    return "\n".join(lines)


st.set_page_config(page_title="CSV Trip Planner", page_icon="🧳", layout="wide")
load_dotenv()

st.title("🧳 CSV Trip Planner")
st.write(
    "Upload an attraction CSV, filter the places, and create an AI-enhanced "
    "day-wise itinerary."
)

uploaded_file = st.file_uploader(
    "Upload attractions CSV", type=["csv"], accept_multiple_files=False
)

if uploaded_file is None:
    st.info("Upload a CSV file to begin.")
    st.stop()

df, error = load_csv(uploaded_file)
if error:
    st.error(error)
    st.stop()

assert df is not None
st.subheader("CSV preview")
st.dataframe(df, use_container_width=True)

st.subheader("Filter attractions")
city = st.selectbox("City", sorted(df["city"].unique()))
interest = st.selectbox(
    "Interest", ["All"] + sorted(df["type"].unique().tolist())
)
max_fee = float(df["entry_fee"].max())
budget = st.slider(
    "Maximum entry fee",
    min_value=0.0,
    max_value=max_fee,
    value=max_fee,
    step=5.0,
)
number_of_days = st.slider("Number of days", min_value=1, max_value=7, value=3)

filtered = df[df["city"] == city]
if interest != "All":
    filtered = filtered[filtered["type"] == interest]
filtered = filtered[filtered["entry_fee"] <= budget]

st.caption(f"{len(filtered)} attraction(s) match the selected filters.")
if filtered.empty:
    st.warning("No attractions match the selected city, interest, and budget.")
    st.stop()

st.dataframe(filtered, use_container_width=True)

if st.button("Generate itinerary", type="primary"):
    plan = build_day_plan(filtered, number_of_days)
    plan, summary = generate_groq_content(plan, city, interest, budget)
    st.session_state["itinerary"] = {
        "plan": plan,
        "summary": summary,
    }

if "itinerary" not in st.session_state:
    st.stop()

plan = st.session_state["itinerary"]["plan"]
summary = st.session_state["itinerary"]["summary"]

st.subheader("Trip summary")
st.write(summary)

st.subheader("Day-wise itinerary")
for day in plan:
    total_cost = sum(float(place["entry_fee"]) for place in day["places"])
    with st.container(border=True):
        st.markdown(f"### Day {day['day']}")
        st.metric("Total entry cost", f"{total_cost:.2f}")
        for place in day["places"]:
            st.write(
                f"**{place['attraction']}** — "
                f"{place['type']} · Fee: {place['entry_fee']:.2f} · "
                f"Visit: {place['visit_hours']:.1f} hours · "
                f"Open: {place['open_days']}"
            )
        st.write(day["notes"])

st.subheader("Itinerary JSON")
st.json(plan)

itinerary_text = format_itinerary(plan, summary)
st.download_button(
    "Download itinerary as text",
    data=itinerary_text,
    file_name="trip_itinerary.txt",
    mime="text/plain",
)
