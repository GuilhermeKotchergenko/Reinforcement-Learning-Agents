import shutil

import pytest
from gymnasium.envs.toy_text.blackjack import sum_hand

from blackjack.envs import ENVS
from blackjack.watch import fmt, make_video, pick_hands


def test_pick_hands_gives_the_three_kinds_of_hand():
    env = ENVS["original"]()
    sums_and_dealers = []
    for seed in pick_hands(env):
        env.reset(seed=seed)
        sums_and_dealers.append((sum_hand(env.unwrapped.player), env.unwrapped.dealer[0]))
    (s1, d1), (s2, d2), (s3, _) = sums_and_dealers
    assert 12 <= s1 <= 16 and 2 <= d1 <= 6
    assert 12 <= s2 <= 16 and (d2 >= 7 or d2 == 1)
    assert s3 <= 11


def test_fmt_uses_portuguese_decimal_comma():
    assert fmt(-0.0431) == "−0,043"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_make_video_writes_an_mp4(tmp_path):
    out = tmp_path / "v.mp4"
    make_video(out, seed=0, stages=(0, 2048), eval_episodes=200)
    assert out.stat().st_size > 10_000
