"""One made-up clock for the chat and for the product's own background workers.

Only one thread runs at a time. A thread that waits (for a time of day, for a model's answer, or for work) lets
the thread go on whose time comes first, and the clock jumps there. So a month takes seconds, and every run is the same.
"""

import datetime as datetime_module
import itertools
import threading
import time

NEVER = float("inf")


class Clock:
    def __init__(self, start):
        self.now = start
        self.gate, self.order = threading.Condition(), itertools.count()
        self.waiting, self.turn = {}, threading.get_ident()

    def _hand_on(self):
        name = min(self.waiting, key=self.waiting.get)
        when, _ = self.waiting.pop(name)
        if when == NEVER:
            raise RuntimeError("every thread waits for another one: the made-up clock can't go on")
        self.now, self.turn = max(self.now, when), name
        self.gate.notify_all()

    def _wait_for_turn(self, name):
        while self.turn != name:
            self.gate.wait()

    def sleep_until(self, when):
        me = threading.get_ident()
        with self.gate:
            if self.turn != me:
                raise RuntimeError(f"the thread {threading.current_thread().name} doesn't know the made-up clock")
            self.waiting[me] = max(when, self.now), next(self.order)
            self._hand_on()
            self._wait_for_turn(me)

    def sleep(self, seconds):
        self.sleep_until(self.now + max(0.0, seconds))

    def wake(self, name):
        with self.gate:
            if self.waiting.get(name, (0,))[0] > self.now:
                self.waiting[name] = self.now, next(self.order)

    def thread(self, *args, target, **options):
        """In place of ``threading.Thread`` for a worker of the product that lives by this clock."""
        def run():
            me = threading.get_ident()
            with self.gate:
                self.waiting[me] = self.now, next(self.order)
                known.set()
                self._wait_for_turn(me)
            try:
                target()
            finally:
                with self.gate:
                    self._hand_on()
        known = threading.Event()
        worker = threading.Thread(*args, target=run, **options)
        start = worker.start
        worker.start = lambda: (start(), known.wait())
        return worker

    def install(self):
        """Give this clock to every module that is imported from now on (and to ``time`` itself)."""
        real, clock = datetime_module.datetime, self

        class Kind(type):
            def __instancecheck__(cls, value):
                return isinstance(value, real)

        class datetime(real, metaclass=Kind):
            @classmethod
            def now(cls, tz=None):
                return cls.fromtimestamp(clock.now, tz)

            @classmethod
            def utcnow(cls):
                return cls.fromtimestamp(clock.now, datetime_module.timezone.utc).replace(tzinfo=None)

        datetime_module.datetime = datetime
        time.time = time.monotonic = lambda: clock.now
        real_sleep = time.sleep
        time.sleep = lambda seconds: clock.sleep(seconds) if threading.get_ident() == clock.turn else real_sleep(seconds)


class ClockCondition:
    """A ``threading.Condition`` whose waits are waits on the made-up clock."""

    def __init__(self, clock):
        self.clock, self.lock, self.sleepers = clock, threading.RLock(), []
        self.acquire, self.release = self.lock.acquire, self.lock.release

    def __enter__(self):
        return self.lock.__enter__()

    def __exit__(self, *error):
        return self.lock.__exit__(*error)

    def wait(self, timeout=None):
        me, held = threading.get_ident(), self.lock._release_save()
        self.sleepers.append(me)
        try:
            self.clock.sleep_until(NEVER if timeout is None else self.clock.now + timeout)
        finally:
            self.lock._acquire_restore(held)
        if me not in self.sleepers:
            return True
        self.sleepers.remove(me)
        return False

    def notify(self, count=1):
        for name in self.sleepers[:count]:
            self.clock.wake(name)
        del self.sleepers[:count]

    def notify_all(self):
        self.notify(len(self.sleepers))
