import numpy as np
import pytest
from evaluate import calculate_metrics


def test_perfect_predictions():
    y = np.arange(7)
    result = calculate_metrics(y, np.eye(7))
    for key in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'macro_auc']:
        assert result[key] == pytest.approx(1.)
    assert result['brier_multiclass'] == 0
    assert result['ece_10_bins'] == 0
    assert sum(b['count'] for b in result['reliability']) == 7
