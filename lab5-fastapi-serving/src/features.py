"""Feature contract shared by training and serving.

One definition of the model's inputs lives here so the training
pipeline and the API can never drift apart: column order, the mapping
from API field names to dataset columns, the category domains the API
accepts, and the numeric ranges taken from the training data.

Dataset: Adult (Census Income), OpenML dataset 'adult' version 2.
The two sampling/design columns of the raw file are not features:
'fnlwgt' is a survey weight and 'education-num' duplicates
'education', so both are dropped before training.
"""

import pandas as pd

TARGET_COLUMN = "class"
POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"

NUMERIC_FEATURES = ["age", "capital-gain", "capital-loss", "hours-per-week"]

CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Category domains observed in the training data. "Unknown" is the
# cleaned value for the rows whose workclass, occupation or
# native-country is missing in the raw file (marked '?' there).
CATEGORY_DOMAINS = {
    "workclass": [
        "Federal-gov",
        "Local-gov",
        "Never-worked",
        "Private",
        "Self-emp-inc",
        "Self-emp-not-inc",
        "State-gov",
        "Unknown",
        "Without-pay",
    ],
    "education": [
        "10th",
        "11th",
        "12th",
        "1st-4th",
        "5th-6th",
        "7th-8th",
        "9th",
        "Assoc-acdm",
        "Assoc-voc",
        "Bachelors",
        "Doctorate",
        "HS-grad",
        "Masters",
        "Preschool",
        "Prof-school",
        "Some-college",
    ],
    "marital-status": [
        "Divorced",
        "Married-AF-spouse",
        "Married-civ-spouse",
        "Married-spouse-absent",
        "Never-married",
        "Separated",
        "Widowed",
    ],
    "occupation": [
        "Adm-clerical",
        "Armed-Forces",
        "Craft-repair",
        "Exec-managerial",
        "Farming-fishing",
        "Handlers-cleaners",
        "Machine-op-inspct",
        "Other-service",
        "Priv-house-serv",
        "Prof-specialty",
        "Protective-serv",
        "Sales",
        "Tech-support",
        "Transport-moving",
        "Unknown",
    ],
    "relationship": [
        "Husband",
        "Not-in-family",
        "Other-relative",
        "Own-child",
        "Unmarried",
        "Wife",
    ],
    "race": [
        "Amer-Indian-Eskimo",
        "Asian-Pac-Islander",
        "Black",
        "Other",
        "White",
    ],
    "sex": ["Female", "Male"],
    "native-country": [
        "Cambodia",
        "Canada",
        "China",
        "Columbia",
        "Cuba",
        "Dominican-Republic",
        "Ecuador",
        "El-Salvador",
        "England",
        "France",
        "Germany",
        "Greece",
        "Guatemala",
        "Haiti",
        "Holand-Netherlands",
        "Honduras",
        "Hong",
        "Hungary",
        "India",
        "Iran",
        "Ireland",
        "Italy",
        "Jamaica",
        "Japan",
        "Laos",
        "Mexico",
        "Nicaragua",
        "Outlying-US(Guam-USVI-etc)",
        "Peru",
        "Philippines",
        "Poland",
        "Portugal",
        "Puerto-Rico",
        "Scotland",
        "South",
        "Taiwan",
        "Thailand",
        "Trinadad&Tobago",
        "United-States",
        "Unknown",
        "Vietnam",
        "Yugoslavia",
    ],
}

# Inclusive ranges observed in the training data; the API rejects
# values outside them with a 422 instead of scoring them silently.
NUMERIC_RANGES = {
    "age": (17, 90),
    "capital-gain": (0, 99999),
    "capital-loss": (0, 4356),
    "hours-per-week": (1, 99),
}

# API requests use snake_case JSON field names; the model was trained
# on the dataset's column names. This is the only translation point.
REQUEST_TO_COLUMN = {
    "age": "age",
    "workclass": "workclass",
    "education": "education",
    "marital_status": "marital-status",
    "occupation": "occupation",
    "relationship": "relationship",
    "race": "race",
    "sex": "sex",
    "capital_gain": "capital-gain",
    "capital_loss": "capital-loss",
    "hours_per_week": "hours-per-week",
    "native_country": "native-country",
}


def frame_from_records(records: list[dict]) -> pd.DataFrame:
    """Build a model-ready DataFrame from API-shaped request dicts.

    Columns come back in FEATURE_COLUMNS order with the dataset's
    dtypes: numeric columns as numbers, categorical columns as strings.
    """
    rows = [
        {REQUEST_TO_COLUMN[key]: value for key, value in record.items()}
        for record in records
    ]
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column])
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(str)
    return frame
