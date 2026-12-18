import numpy as np
import pandas as pd
import pytest

from fraud_detector.data import FEATURE_COLUMNS


@pytest.fixture
def transactions():
    generator = np.random.default_rng(12)
    rows = np.arange(960)
    labels = (rows % 53 == 9).astype(int)
    frame = pd.DataFrame(generator.normal(size=(len(rows), len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    frame["V1"] -= 2.5 * labels
    frame["V2"] += 1.3 * labels
    frame["Amount"] = generator.lognormal(mean=3, size=len(rows))
    frame["Time"] = rows // 7
    frame["Class"] = labels
    return frame.sample(frac=1, random_state=12).reset_index(drop=True)
