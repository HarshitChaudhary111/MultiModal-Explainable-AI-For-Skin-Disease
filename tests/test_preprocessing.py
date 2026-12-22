import numpy as np
import pandas as pd
import pytest
from src.preprocessing import clinical_frame, make_preprocessor


def test_missing_unseen_and_no_target_leakage():
    train = pd.DataFrame({'age': [20, 60, np.nan], 'sex': ['male', 'female', None],
                          'localization': ['back', 'face', None], 'dx': ['nv', 'mel', 'bcc']})
    p = make_preprocessor().fit(clinical_frame(train))
    encoded = p.transform(clinical_frame([{'sex': 'unseen', 'localization': 'new'}]))
    assert np.isfinite(encoded).all()
    changed = train.assign(dx='df')
    np.testing.assert_equal(p.transform(clinical_frame(train)), p.transform(clinical_frame(changed)))
    assert not any('dx' in n for n in p.get_feature_names_out())


def test_all_missing_age():
    p = make_preprocessor().fit(clinical_frame([{}, {}]))
    assert np.isfinite(p.transform(clinical_frame([{}]))).all()
    with pytest.raises(ValueError):
        clinical_frame([{'age': -1}])
