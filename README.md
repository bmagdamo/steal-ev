# steal-ev

Scores whether stolen base attempts were the right call, using MLB play-by-play
and Statcast for 2023–2024.

A steal is worth attempting when the chance of making it clears the break-even
rate implied by the base-out state. This project estimates that chance for every
attempt with an out-of-fold model, compares it to the break-even in both run and
win expectancy, and reports the result as one dashboard.

## Running it

```sh
uv sync
python main.py
```

The first run downloads two seasons of Statcast (~2 min) and the play-by-play
for ~5,300 games (~5 min at 12 workers), then caches both to `data/` as parquet.
Fitting takes about three minutes on top of that, and is itself cached — keyed
on the arguments below, so a restart serves in about ten seconds. The cache
holds fitted estimators and is not keyed on the source, so pass `--refit` after
changing a model. Either way the app comes up on <http://127.0.0.1:8050>.

Two figures are live. The leaderboard has a minimum-attempts slider, which
changes the pool the shrinkage pulls toward and so moves the bars as well as the
roster. The decision scatter can be redrawn at any assumed selection strength,
which is the one assumption the data cannot test.

```sh
python main.py --years 2024              # one season
python main.py --bootstrap 0             # skip per-attempt uncertainty
python main.py --skip-selection          # skip the propensity model (drops the rho slider)
python main.py --refit                   # ignore the cached fit
python main.py --port 8060               # serve somewhere else
```

### macOS: xgboost and libomp

xgboost needs an OpenMP runtime that is not part of macOS. On Intel Macs running
Ventura, `brew install libomp` has no bottle and silently falls back to compiling
LLVM from source, which takes a very long time. The current formula only ships
Intel bottles for Sonoma and newer; libomp 21.1.1 is the newest with a Ventura
build.

## Where the data comes from

**Statcast has no stolen base events.** Its `events` column carries
plate-appearance outcomes only — `single`, `strikeout`, `field_out` — because it
is pitch-level and a steal between pitches is not a pitch. Filtering it for
`stolen_base_2b` returns nothing at all.

Inferring steals from base-state changes between consecutive pitches does not
work either: a wild pitch, a passed ball, a balk and defensive indifference all
move a runner up a base identically, `des` describes the plate appearance rather
than the advance, and caught stealing is indistinguishable from a pickoff.

So outcomes come from MLB's StatsAPI play-by-play, which names every event
explicitly, and each attempt is anchored to the last pitch thrown before it in
the same plate appearance. That pitch's Statcast row supplies the state the
runner actually decided in — the bases, the catcher, the pitcher, the score.
Count and outs come from the play event, because the anchor pitch's count was
recorded before it was thrown.

About 1.4% of attempts have no pitch before them in their plate appearance. Their
pre-steal base state is not recoverable from Statcast, so they are dropped rather
than anchored to a state that already includes the steal.

## Layout

| Module | Responsibility |
|---|---|
| `data_loader` | Statcast pulls and play-by-play caches, one parquet per season |
| `statsapi` | Steal events from MLB play-by-play, anchored to their pitch |
| `events` | The steal event vocabulary |
| `features` | Labelling, game context, leaderboard joins |
| `encoders` | Empirical-Bayes target encoding, leak-free expanding rates |
| `run_expectancy` | RE24, steal transitions, break-even rates |
| `win_expectancy` | The same thing in win probability |
| `model` | Candidate models, three validation splits, per-attempt uncertainty |
| `calibration` | Reliability, ECE/MCE, Cox slope, Murphy decomposition |
| `selection` | Attempt propensity and sensitivity to unobserved selection |
| `analysis` | Decision quality and shrunk leaderboards |
| `pipeline` | Runs every stage above once, and caches the result |
| `visualization` | Figures, returned rather than written |
| `content` | The page: prose written from the numbers the run produced |
| `dashboard` | The Dash app: layout, sliders, callbacks |

## What the numbers assume

- **Predictions are nested out-of-fold.** No attempt is scored by a model that
  saw its outcome, and none by a model *selected* with its outcome on the table
  either — the choice among candidates is made inside each training fold. The
  gap against flat selection is reported as `selection_optimism`.
  `pitcher_sb_pct` was once a group mean including each row's own result; it is
  now a leak-free expanding rate.
- **A pickoff-caught-stealing is an attempt.** The runner broke for the next
  base and MLB charges him a caught stealing. Excluding them puts the sample at
  83.9%/82.9% for 2023/2024 against a league rate near 80%; including them gives
  81.3%/80.4%.
- **A steal into an occupied base is a double steal.** With 1st and 2nd occupied
  the runner ahead has to go too, so the whole stack advances and the break-even
  drops to the low 50s. Ignoring this produced a break-even of 186%.
- **The headline is conditional on selection.** The success model is fit only on
  attempts that happened, so it estimates P(success | someone chose to go). The
  dashboard reports how far the conclusion moves as that assumption is varied,
  and names the point at which it reverses.
- **Lead distance is a season average, not per attempt.** Savant publishes mean
  primary and secondary lead per runner-season, which is the closest public
  stand-in for the jump MLB's own model uses; 91.5% of attempts match one. The
  `_sbx` variants of those columns average over stolen base attempts only, so
  they are conditioned on the decision being modelled and are not used.

### The lead distance leaderboard

Not wrapped by pybaseball, and the season is selected by **`season_start` and
`season_end` only**. `year`, `season`, `start_year` and the rest are accepted and
silently ignored — the request succeeds and returns the *current* season under
whatever year was asked for, which is the failure mode worth knowing about. The
loader asserts the returned `start_year` matches what it requested.

```
https://baseballsavant.mlb.com/leaderboard/basestealing-run-value
  ?season_start=2023&season_end=2023&csv=true
```

## Tests

```sh
python -m pytest
```
