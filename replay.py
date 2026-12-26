"""Free-running six-turn evaluations against the training policy. Build with make first."""

import random

from demo import rank
from train import teacher


def response(state):
    ids = [16 + 12 * i + v for i, v in enumerate(state)]
    return next(a for a in rank(ids, 17) if a >= 11)


def replay(seed=20261226, count=1024):
    rng = random.Random(seed)
    exact = turns = 0
    for _ in range(count):
        actual = ideal = (6, 6)
        vow = rng.randint(1, 2)
        broken = exposed = False
        good = True
        for stage, voice in enumerate(rng.sample([1, 3, 3, 1, 0, 2], 6)):
            head = (rng.randrange(7, 11), rng.randrange(5), voice, min(stage, 3))
            tail = (
                1 + int(broken),
                int(exposed),
                int(stage > 0),
                min(3, stage // 2 + rng.randrange(2)),
                rng.randrange(2),
                rng.randrange(6),
            )
            expected = teacher((*head, *ideal, *tail))
            answer = response((*head, *actual, *tail))
            actual, ideal = (answer - 11, actual[0]), (expected - 11, ideal[0])
            good &= answer == expected
            turns += answer == expected
            signature = rng.randint(1, 2)
            broken |= signature != vow
            exposed |= signature == 2
        exact += good
    print(f"Exact interviews {exact}/{count}, correct turns {turns}/{6 * count}")
    if exact / count < 0.99:
        raise SystemExit(1)


if __name__ == "__main__":
    replay()
