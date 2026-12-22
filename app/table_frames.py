"""Typed display tables: keep unavailable values without mixed Arrow columns."""
import pandas as pd


def search_frame(rows):
    # Counts share cells with explicit unknown/disabled labels in this display.
    # Convert only the display copy; numeric provider metadata remains unchanged.
    columns = ["Agent", "Count", "Unit", "Page opens", "Find calls"]
    return pd.DataFrame([{k: str(row[k]) for k in columns} for row in rows],
                        columns=columns, dtype="string")


def score_frame(scores, earned):
    dimensions = sorted({d for values in scores.values() for d in values})
    rows = [{"Agent": agent, **{d: values.get(d) for d in dimensions},
             "ECU earned": earned.get(agent)} for agent, values in scores.items()]
    frame = pd.DataFrame(rows, columns=["Agent", *dimensions, "ECU earned"])
    for column in [*dimensions, "ECU earned"]:
        frame[column] = pd.array(frame[column], dtype="Float64")
    return frame
