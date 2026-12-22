import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import FEATURES


def clinical_frame(data):
    """Select only approved features; unknown clinical values stay missing."""
    frame = pd.DataFrame(data).reindex(columns=FEATURES).copy()
    frame['age'] = pd.to_numeric(frame['age'], errors='coerce')
    if ((frame.age.dropna() < 0) | (frame.age.dropna() > 120)).any():
        raise ValueError('Age must be between 0 and 120 or missing.')
    for col in FEATURES[1:]:
        frame[col] = frame[col].map(lambda x: str(x).strip().lower() if pd.notna(x) else np.nan)
        frame[col] = frame[col].replace({'': np.nan, 'unknown': np.nan})
        frame[col] = frame[col].astype(object)
    return frame


def make_preprocessor():
    return ColumnTransformer([
        ('age', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True,
                                           add_indicator=True), StandardScaler()), ['age']),
        ('category', make_pipeline(SimpleImputer(strategy='constant', fill_value='missing', keep_empty_features=True),
                                  OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
         ['sex', 'localization']),
    ])
