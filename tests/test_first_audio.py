"""Speech starts on the first prepared chunk and stops cleanly at any moment."""

from __future__ import annotations

import copy
import threading
import time
from contextlib import contextmanager

import pytest
from test_request_estimate import CountingAdapter, _fake_prep

from fari import adapters, catalog, config, estimate, pipeline, policy, prep
from fari.adapters.contract import CancelToken

ROUTE = "gemini:gemini-3.8-flash-lite-tts"
PASSAGE = "The pond fills slowly and the wheel waits for the ebb tide. " * 5
TEXT = "\n\n".join(f"Passage {n:02d} begins here. {PASSAGE}".strip() for n in range(1, 22))
WAIT = 5.0


class Player:
    def __init__(self):
        self.stopped = False
        self.playhead = 1e6
        self.heard = threading.Event()
        self.bytes = 0

    def write(self, data):
        self.bytes += len(data)
        self.heard.set()

    def playhead_seconds(self):
        return self.playhead

    def close(self):
        pass

    def wait(self):
        return 0


class Bench:
    """One reading on a fake route, with a hook before each preparation and request."""

    def __init__(self, monkeypatch):
        self.player = Player()
        self.adapters, self.guards, self.prepared = [], [], []
        self.on_prep = self.on_request = lambda number: None
        self.cancel = CancelToken()
        bench = self

        class Adapter(CountingAdapter):
            @contextmanager
            def frames(self, request, cancel=None):
                with super().frames(request, cancel) as stream:

                    def speak():
                        bench.hold(lambda: bench.on_request(len(self.requests)), cancel)
                        yield from stream

                    yield speak()

        class Guard(policy.CostGuard):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                bench.guards.append(self)

        def corrector(text, model, timeout, instruction=None):
            self.prepared.append(text)
            number = len(self.prepared)
            self.hold(lambda: self.on_prep(number), prep._ACTIVE_CANCEL.get())
            return _fake_prep(text, model, timeout)

        def resolve(route, *args, **kwargs):
            self.adapters.append(Adapter(catalog.load_catalog()[ROUTE]))
            return self.adapters[-1]

        monkeypatch.setattr(adapters, "resolve", resolve)
        monkeypatch.setattr(pipeline.policy, "CostGuard", Guard)
        monkeypatch.setattr(pipeline.audio, "Player", lambda **kwargs: self.player)
        monkeypatch.setitem(prep.CORRECTORS, "openrouter", corrector)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        self.cfg = copy.deepcopy(config.DEFAULTS)
        self.cfg["speech"].update(route=ROUTE, play=True)
        self.cfg["library"]["keep"] = "nothing"
        self.cfg["cache"]["enabled"] = False
        self.cfg["routing"]["max_cost_usd"] = 50.0
        self.cfg["prep"].update(enabled=True, backend="openrouter")

    @staticmethod
    def hold(gate, cancel):
        """Wait on the event ``gate`` returns, as a cancellable network call would."""
        event = gate()
        deadline = time.monotonic() + WAIT
        while event is not None and not event.wait(0.01):
            if cancel is not None and cancel.is_cancelled:
                raise InterruptedError("cancelled")
            assert time.monotonic() < deadline, "held too long"

    @property
    def requests(self):
        return [request for adapter in self.adapters for request in adapter.requests]

    def speak(self):
        return pipeline.speak(TEXT, self.cfg, cancel=self.cancel)

    def assert_nothing_left(self):
        deadline = time.monotonic() + 2.0
        while (left := [t.name for t in threading.enumerate() if t.name.startswith("fari-")]) and (
            time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert left == []
        reserved = [usd for g in self.guards for usd in (g.reserved_prep_usd, g.reserved_synth_usd)]
        assert reserved == pytest.approx([0.0] * len(reserved), abs=1e-12)
        sent = len(self.requests), len(self.prepared)
        time.sleep(0.05)
        assert sent == (len(self.requests), len(self.prepared))


@pytest.fixture
def bench(monkeypatch):
    return Bench(monkeypatch)


def test_the_first_chunk_is_heard_before_the_second_is_prepared(bench):
    bench.on_prep = lambda number: bench.player.heard if number > 1 else None
    result = bench.speak()
    assert all(part.accepted for part in result.preparations)
    assert [s.text.split(" begins")[0] for s in result.segments] == [f"Passage {n:02d}" for n in range(1, 22)]
    # Each chunk after the first still sees the cast settled before it.
    assert all("Tomas" in text for text in bench.prepared[1:])
    # Nothing is cut smaller for having started early.
    predicted = estimate.estimate_text(TEXT, bench.cfg, declared_tier="paid")
    assert len(bench.requests) == predicted["requests"]
    bench.assert_nothing_left()


@pytest.mark.parametrize("phase", ["opening prep", "second prep", "synthesis", "horizon"])
@pytest.mark.parametrize("how", ["cancel", "player"])
def test_stopping_leaves_nothing_behind(bench, phase, how):
    never = threading.Event()
    reached = threading.Event()

    def at(number, wanted):
        if number == wanted:
            reached.set()
            return never
        return None

    if phase == "opening prep":
        bench.on_prep = lambda number: at(number, 1)
    elif phase == "second prep":
        bench.on_prep = lambda number: at(number, 2)
    elif phase == "synthesis":
        bench.on_request = lambda number: at(number, 1)
    else:
        bench.player.playhead = 0.0
        bench.cfg["speech"]["horizon_seconds"] = 1.0
        bench.on_prep = lambda number: reached.set() if number == 3 else None

    def stop():
        assert reached.wait(WAIT)
        time.sleep(0.05)
        if how == "cancel":
            bench.cancel.cancel()
        else:
            bench.player.stopped = True

    stopper = threading.Thread(target=stop, name="stopper")
    stopper.start()
    started = time.monotonic()
    bench.speak()
    stopper.join()
    assert time.monotonic() - started < WAIT
    bench.assert_nothing_left()


def test_a_failed_second_chunk_is_read_plainly_in_its_place(bench):
    def fail(number):
        if number == 2:
            raise TimeoutError("no answer")

    bench.on_prep = fail
    result = bench.speak()
    assert not result.preparations[1].accepted
    spoken = " ".join(s.text for s in result.segments)
    positions = [spoken.index(f"Passage {n:02d}") for n in range(1, 22)]
    assert positions == sorted(positions)
    bench.assert_nothing_left()


def test_a_source_error_surfaces_after_the_text_before_it_is_spoken(bench, monkeypatch):
    real = pipeline._prepared

    def broken(configuration, parts, **options):
        def source():
            yield next(iter(parts))
            raise OSError("source lost")

        return real(configuration, source(), **options)

    monkeypatch.setattr(pipeline, "_prepared", broken)
    release = threading.Event()
    bench.on_request = lambda number: release
    threading.Timer(0.3, release.set).start()
    with pytest.raises(OSError, match="source lost"):
        bench.speak()
    (request,) = bench.requests
    assert bench.player.bytes == 2 * int(len(request.text) / 15 * 24000)
    bench.assert_nothing_left()
