"""Feature contract for the electricity market direction model.

One module owns the feature list, the target definition and the
column order, so training, monitoring and the drift engine can never
disagree about what the model consumes.

The dataset is the ELEC2 electricity market data (New South Wales,
1996-05-07 to 1998-12-05, one record per half hour). The target is
whether the NSW electricity price rose (UP) or fell (DOWN) relative
to a moving average.

The raw 'date' column is deliberately NOT a feature: it is the time
axis the monitoring replay runs on, and feeding it to the model
would let the model memorise the calendar instead of learning the
market, which would also hide exactly the drift this project exists
to detect.
"""

TARGET_COLUMN = "class"
POSITIVE_LABEL = "UP"

NUMERIC_FEATURES = [
    "period",  # half-hour period of the day, 0 to 1 in 1/48 steps
    "nswprice",  # NSW price, normalised
    "nswdemand",  # NSW demand, normalised
    "vicprice",  # Victoria price, normalised
    "vicdemand",  # Victoria demand, normalised
    "transfer",  # scheduled net power transfer between states
]

CATEGORICAL_FEATURES = [
    "day",  # day of week, '1' (Monday) to '7' (Sunday)
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TIME_COLUMN = "date"  # normalised position in the full period, 0 to 1
