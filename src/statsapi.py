from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.events import CAPTURED_EVENTS

# Destination base, so a double steal can be measured correctly.
_DESTINATION = {"2b": 2, "3b": 3, "home": 4}

PLAY_BY_PLAY_URL = "https://statsapi.mlb.com/api/v1/game/{game_pk}/playByPlay"

MAX_WORKERS = 12
TIMEOUT = 60

_PLAY_COLUMNS = [
    "game_pk",
    "at_bat_number",
    "anchor_pitch_number",
    "play_index",
    "events",
    "statsapi_runner_id",
    "runners_moving",
    "balls",
    "strikes",
    "outs_when_up",
]


def _destination(event: str) -> int:
    return _DESTINATION[event.rsplit("_", 1)[-1]]


def _session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)
    )
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=MAX_WORKERS))
    return session


def extract_steals(payload: dict, game_pk: int) -> list[dict]:
    """Every steal attempt in one game, as rows keyed to their anchor pitch.
    """
    rows: dict[tuple[int, int], dict] = {}
    for play in payload.get("allPlays", []):
        events = play.get("playEvents", [])
        at_bat = play.get("about", {}).get("atBatIndex")
        if at_bat is None:
            continue

        for runner in play.get("runners", []):
            details = runner.get("details") or {}
            event = details.get("eventType")
            if event not in CAPTURED_EVENTS:
                continue

            index = details.get("playIndex")
            if index is None:
                continue

            # The pitch he left after. Without one, the pre steal base state is
            # not recoverable from Statcast so the attempt is dropped
            preceding = [
                event_
                for position, event_ in enumerate(events)
                if position < index and event_.get("isPitch")
            ]
            if not preceding:
                continue

            count = events[index].get("count") or {}
            key = (at_bat, index)
            existing = rows.get(key)
            if existing is not None:
                existing["runners_moving"] += 1
                # keep the trailing runner
                if _destination(event) >= _destination(existing["events"]):
                    continue

            rows[key] = {
                "game_pk": game_pk,
                # StatsAPI counts plate appearances from zero, but Statcast from one.
                "at_bat_number": at_bat + 1,
                "anchor_pitch_number": preceding[-1].get("pitchNumber"),
                "play_index": index,
                "events": event,
                "statsapi_runner_id": (details.get("runner") or {}).get("id"),
                "runners_moving": existing["runners_moving"] if existing else 1,
                "balls": count.get("balls"),
                "strikes": count.get("strikes"),
                "outs_when_up": count.get("outs"),
            }
    return list(rows.values())


def fetch_game(game_pk: int, session: requests.Session) -> list[dict]:
    response = session.get(PLAY_BY_PLAY_URL.format(game_pk=game_pk), timeout=TIMEOUT)
    response.raise_for_status()
    return extract_steals(response.json(), game_pk)


def fetch_steal_plays(game_pks) -> pd.DataFrame:
    """Steal attempts for a set of games, fetched concurrently."""
    game_pks = [int(pk) for pk in pd.unique(pd.Series(list(game_pks)))]
    session = _session()

    def grab(game_pk: int) -> list[dict]:
        return fetch_game(game_pk, session)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        batches = pool.map(grab, game_pks)
        rows = [row for batch in batches for row in batch]

    if not rows:
        return pd.DataFrame(columns=_PLAY_COLUMNS)
    return pd.DataFrame(rows)[_PLAY_COLUMNS]
