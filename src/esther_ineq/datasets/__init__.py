"""Built-in benchmark datasets and WHO/Segi/European standard populations."""

from esther_ineq.datasets.loader import (
    STANDARD_POPULATIONS,
    get_standard_population,
    load_district_mortality,
    load_survey_mch,
    load_who_disaggregated,
)

__all__ = [
    "STANDARD_POPULATIONS",
    "get_standard_population",
    "load_survey_mch",
    "load_who_disaggregated",
    "load_district_mortality",
]
