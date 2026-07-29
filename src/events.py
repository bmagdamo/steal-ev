SUCCESS_EVENTS = frozenset({"stolen_base_2b", "stolen_base_3b", "stolen_base_home"})
FAILURE_EVENTS = frozenset(
    {"caught_stealing_2b", "caught_stealing_3b", "caught_stealing_home"}
)
STEAL_EVENTS = SUCCESS_EVENTS | FAILURE_EVENTS

# Counted as attempts: the runner did break for the next base, and MLB charges
# him a caught stealing, so every published SB% includes him. Excluding them
# puts the sample at 83.9%/82.9% for 2023/2024 against a league rate near 80%;
# including them gives 81.3%/80.4%. Dropping a class of failures would also bias
# one way, every attempt would look better judged than it was.
PICKOFF_CAUGHT_STEALING = frozenset(
    {
        "pickoff_caught_stealing_2b",
        "pickoff_caught_stealing_3b",
        "pickoff_caught_stealing_home",
    }
)

CAPTURED_EVENTS = STEAL_EVENTS | PICKOFF_CAUGHT_STEALING
