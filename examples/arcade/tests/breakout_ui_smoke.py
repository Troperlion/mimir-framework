#!/usr/bin/env python3
"""Exercise the Breakout window; keep every checkpoint and screenshot temporary."""
from x11_helpers import *


def breakout(arguments, actions):
    result = launch_board_window(arguments, actions)
    assert result["game"] == "BREAKOUT", result
    return result["breakout"]


try:
    with tempfile.TemporaryDirectory(prefix="mimir-breakout-ui-") as directory:
        profiles = Path(directory) / "players"
        image = Path(directory) / "breakout.png"
        latest = profiles / "breakout-live/latest.json"
        base = ["--game", "breakout", "--player-profile", str(profiles)]

        fresh = breakout([*base, "--frames", "45"], lambda window: None)
        assert fresh["paused"] and not fresh["human"] and not fresh["loaded"], fresh
        assert fresh["steps"] == fresh["updates"] == 0, fresh
        assert fresh["fingerprint"] == fresh["initial_fingerprint"], fresh
        assert fresh["lives"] == 3 and fresh["remaining"] == 50, fresh
        assert not latest.exists(), "Opening a paused game created learned weights"

        def learn(window):
            for _ in range(4):
                key(window, ord("="))
            key(window, 0x20)
            time.sleep(3)
            click(window, 750, 510)  # Pause through an independent input path.

        learned = breakout(
            [*base, "--frames", "450", "--screenshot", str(image)], learn)
        assert learned["steps"] >= 64 and learned["updates"] > 0, learned
        assert learned["paused"] and not learned["human"], learned
        assert learned["fingerprint"] != learned["initial_fingerprint"], learned
        assert learned["human_choices"] == 0, learned
        assert latest.is_file() and image.is_file()

        resumed = breakout(
            [*base, "--resume-player", "--frames", "45"], lambda window: None)
        assert resumed["loaded"] and resumed["paused"], resumed
        assert resumed["steps"] == learned["steps"], resumed
        assert resumed["updates"] == learned["updates"], resumed
        assert resumed["fingerprint"] == learned["fingerprint"], resumed
        assert resumed["world"] == learned["world"], "Resume advanced or changed the saved game"

        retry = breakout(
            [*base, "--resume-player", "--frames", "75"],
            lambda window: key(window, ord("r")))
        assert retry["attempts"] == resumed["attempts"] + 1, retry
        assert retry["steps"] == resumed["steps"] and retry["updates"] == resumed["updates"], retry
        assert retry["fingerprint"] == resumed["fingerprint"], "Retry discarded the learned policy"
        assert retry["paused"] and retry["lives"] == 3 and retry["remaining"] == 50, retry

        # A saved profile is ignored until the player explicitly opts into resume.
        new_session = breakout([*base, "--frames", "45"], lambda window: None)
        assert not new_session["loaded"] and new_session["steps"] == 0, new_session
        assert new_session["fingerprint"] == new_session["initial_fingerprint"], new_session

        def manual_right(window):
            key(window, 0xff09)  # Tab: the player controls the paddle.
            key(window, 0xff53)
            key(window, ord("s"))

        human = breakout([*base, "--frames", "90"], manual_right)
        assert human["human"] and human["paused"] and human["steps"] == 1, human
        assert human["human_choices"] == 1 and human["last_action"] == 2, human
        assert human["world"]["paddle"] > 0.5, human

        def manual_left(window):
            key(window, 0xff09)
            key(window, ord("a"))
            key(window, ord("s"))

        left = breakout([*base, "--frames", "90"], manual_left)
        assert left["human"] and left["paused"] and left["steps"] == 1, left
        assert left["human_choices"] == 1 and left["last_action"] == 0, left
        assert left["world"]["paddle"] < 0.5, left

        def manual_mouse(window):
            key(window, 0xff09)
            click(window, 526, 600)
            key(window, ord("s"))

        mouse = breakout([*base, "--frames", "90"], manual_mouse)
        assert mouse["human"] and mouse["paused"] and mouse["steps"] == 1, mouse
        assert mouse["human_choices"] == 1 and mouse["last_action"] == 2, mouse
        assert mouse["world"]["paddle"] > 0.5, mouse

        def switch(window):
            key(window, 0xffc6)  # F9: enter the new game in the existing window.
            key(window, 0xff09)
            key(window, 0xff53)
            key(window, ord("s"))
            key(window, 0xffbe)  # F1: leave the paused Breakout game untouched.
            time.sleep(0.3)
            click(window, 420 + 8 * 82 + 40, 55)  # Select F9 with the mouse.

        switched = launch_board_window(
            ["--game", "catch", "--player-profile", str(profiles), "--frames", "180"], switch)
        assert switched["game"] == "BREAKOUT" and switched["switches"] == 3, switched
        assert switched["breakout"]["steps"] == 1 and switched["breakout"]["paused"], switched
        assert switched["breakout"]["world"]["paddle"] == human["world"]["paddle"], switched

        sentinel = profiles / "untouched-profile/sentinel.txt"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_text("keep this unrelated profile")
        reset = breakout(
            [*base, "--resume-player", "--frames", "90"],
            lambda window: key(window, ord("n")))
        assert reset["steps"] == reset["updates"] == 0 and reset["paused"], reset
        assert reset["fingerprint"] == reset["initial_fingerprint"], reset
        assert reset["lives"] == 3 and reset["remaining"] == 50, reset
        assert sentinel.read_text() == "keep this unrelated profile"

    print("BREAKOUT_UI_OK F9_and_mouse live_gradients manual_paddle retries_keep_weights "
          "opt_in_exact_resume reset state_preserved temporary_profiles_and_screenshot")
finally:
    lib.XCloseDisplay(display)
