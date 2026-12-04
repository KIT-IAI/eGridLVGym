"""Week split and price years, defined in one place for training, validation and test.

The simulator uses 51 weeks of the profile year (start days 3, 10, ..., 353). Every fifth week from index 4 is a
test week and every fifth week from index 2 is a validation week; the remaining 31 weeks are training weeks:

    test        = week index 4, 9, ..., 49   (10 weeks)
    validation  = week index 2, 7, ..., 47   (10 weeks)
    training    = the other 31 weeks

Each week is combined with the three price years 2023, 2024 and 2025 of the joint price file, which gives
93 / 30 / 30 episodes. A price is read by its row index within its year: row = offset(year) + t, with t = start day
* 96 + step as for the profile year, so every year is read by its own day of the year (29 February 2024 stays in the
file; the simulator only uses days 3 to 359, so the row never leaves its year).
"""

WEEK_START_DAYS = list(range(3, 356, 7))                     # 51 weeks
N_WEEKS = len(WEEK_START_DAYS)
TEST_WEEKS = list(range(4, N_WEEKS, 5))                       # 4, 9, ..., 49
VALIDATION_WEEKS = list(range(2, N_WEEKS, 5))                 # 2, 7, ..., 47
TRAIN_WEEKS = [w for w in range(N_WEEKS) if w not in TEST_WEEKS and w not in VALIDATION_WEEKS]

PRICE_FILE = "spotmarket_reduced_quarters_2023_2024_2025.csv"
PRICE_YEARS = (2023, 2024, 2025)
PRICE_YEAR_OFFSETS = {2023: 0, 2024: 35040, 2025: 70176}      # first row of each year in PRICE_FILE

SPLITS = {"train": TRAIN_WEEKS, "validation": VALIDATION_WEEKS, "test": TEST_WEEKS}


def episodes(split):
    """(week index, price year) of every episode of a split, week-major: episode e = week e // 3, year e % 3."""
    return [(w, y) for w in SPLITS[split] for y in PRICE_YEARS]


def episode_seed(split, episode, base=58):
    """Fixed seed of validation / test episode `episode` (0 ... 29): base + episode, one seed per (week, year).

    The same seed is used for every policy, the rule-based controllers and the MPC, so that all of them see the same
    vehicle draws and noise in a given episode. Validation episodes use base + 1000 + episode.
    """
    return base + (1000 if split == "validation" else 0) + episode


assert len(TRAIN_WEEKS) == 31 and len(VALIDATION_WEEKS) == 10 and len(TEST_WEEKS) == 10
