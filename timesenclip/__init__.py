"""TimeSenCLIP inference toolkit.

A self-contained, dependency-light re-packaging of the inference half of
https://github.com/pallavijain-pj/TimeSenCLIP  (Jain et al., ISPRS J. P&RS 2026).

The upstream repo ships training + evaluation code but its `zeroshot.py` does not
parse (stray quote) and its evaluation has several label-routing bugs.  This
package vendors the *model definition verbatim* and reimplements the data and
zero-shot paths correctly.  The nine upstream defects are recorded in git history.
"""

from .encoder import TimeSenCLIPEncoder, load_encoder
from .preprocess import (
    BAND_NAMES, SEN4MAP_SENTINEL_MEAN, SEN4MAP_SENTINEL_STD,
    normalize, monthly_composite,
)
from .taxonomy import TAXONOMIES, class_list, lc1_to_index, lu1_to_index, crop_to_index

__all__ = [
    "TimeSenCLIPEncoder", "load_encoder",
    "BAND_NAMES", "SEN4MAP_SENTINEL_MEAN", "SEN4MAP_SENTINEL_STD",
    "normalize", "monthly_composite",
    "TAXONOMIES", "class_list", "lc1_to_index", "lu1_to_index", "crop_to_index",
]
__version__ = "1.0.0"
