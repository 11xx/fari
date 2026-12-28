"""The render window keeps the player fed, in simulated time and in the pipeline."""

from __future__ import annotations

import copy
import importlib.util
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from test_request_estimate import CountingAdapter

from fari import adapters, catalog, config, packing, pipeline

ROUTE = "gemini:gemini-3.8-flash-lite-tts"
SOURCE = Path(__file__).resolve().parents[1] / "benchmarks" / "request_schedule.py"
_spec = importlib.util.spec_from_file_location("request_schedule", SOURCE)
schedule = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = schedule
_spec.loader.exec_module(schedule)


def _outcome(**given):
    policy = packing.resolve(catalog.load_catalog()[ROUTE], config.DEFAULTS, prepared=True)
    chunks = schedule.requests_for(schedule.reading(16000), policy.ramp, policy)
    return schedule.simulate(chunks, schedule.Conditions(**given))


@pytest.mark.parametrize("speed", [1.0, 1.5, 2.0])
def test_the_ramp_plays_without_silence_under_typical_latency(speed):
    outcome = _outcome(speed=speed)
    assert outcome.underruns == 0 and outcome.headroom > 0
    assert outcome == _outcome(speed=speed)


def test_the_model_reports_starvation():
    # Audio slower than playback cannot be hidden by any schedule.
    outcome = _outcome(rate=(0.8,), speed=1.0, in_flight=1)
    assert outcome.underruns and outcome.silence > 0


def test_a_request_longer_than_the_horizon_is_sent_before_the_player_runs_dry(monkeypatch):
    second_sent = threading.Event()

    class Player:
        stopped = False
        playhead = 0.0

        def write(self, data):
            pass

        def playhead_seconds(self):
            return self.playhead

        def close(self):
            pass

        def wait(self):
            return 0

    class Adapter(CountingAdapter):
        @contextmanager
        def frames(self, request, cancel=None):
            if len(self.requests) == 1:
                second_sent.set()
            with super().frames(request, cancel) as stream:
                yield stream

    player = Player()
    spec = replace(catalog.load_catalog()[ROUTE], first_chunk_chars=30, chunk_chars=600)
    monkeypatch.setattr(adapters, "resolve", lambda *a, **k: Adapter(spec))
    monkeypatch.setattr(pipeline.audio, "Player", lambda **kwargs: player)
    cfg = copy.deepcopy(config.DEFAULTS)
    cfg["speech"].update(route=ROUTE, play=True, horizon_seconds=20.0)
    cfg["library"]["keep"] = "nothing"
    long = "The pond fills slowly and the wheel waits for the ebb. " * 9
    in_time = []

    def release():
        in_time.append(second_sent.wait(5))
        player.playhead = 1e6

    watcher = threading.Thread(target=release)
    watcher.start()
    pipeline.speak(f"A short start to the day.\n\n{long}", cfg, route_catalog={ROUTE: spec})
    watcher.join()
    assert in_time == [True]
