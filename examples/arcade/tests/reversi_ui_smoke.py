#!/usr/bin/env python3
"""Reversi selector, human placement, native learning and exact UI resume."""
from x11_helpers import *


def state(result):
    return next(b for b in result["board_sessions"] if b["game"] == "REVERSI")


try:
    with tempfile.TemporaryDirectory(prefix="mimir-reversi-ui-") as directory:
        profiles = Path(directory) / "players"
        base = ["--game", "reversi", "--player-profile", str(profiles)]
        fresh = state(launch_board_window([*base, "--frames", "45"], lambda window: None))
        assert fresh["paused"] and fresh["moves"] == 0 and not fresh["pretrained"], fresh
        assert fresh["board"]["n"] == 8 and fresh["board"]["cells"].count(1) == 2, fresh

        def two_turns(window):
            key(window, ord('s'))
            key(window, ord('s'))
        learned_result = launch_board_window([*base, "--frames", "90"], two_turns)
        learned = state(learned_result)
        assert learned["moves"] == 2 and learned["updates"] >= 2, learned
        assert all(a["updates"] and a["current_fingerprint"] == learned_result["shared_model"]["fingerprint"] for a in learned["agents"]), learned
        assert learned_result["shared_model"]["updates"] >= 2, learned_result
        assert (profiles / "shared-v1/games/reversi-live/latest.json").is_file()
        loaded = state(launch_board_window([*base, "--resume-player", "--frames", "45"], lambda window: None))
        assert loaded["checkpoint_loaded"] and loaded["board"] == learned["board"] and loaded["agents"] == learned["agents"], loaded

        switched = state(launch_board_window(["--game", "catch", "--player-profile", str(profiles), "--frames", "90"],
            lambda window: (key(window, 0xffc7), key(window, ord('s')))))
        assert switched["moves"] == 1, switched
        clicked = state(launch_board_window(["--game", "catch", "--player-profile", str(profiles), "--frames", "90"],
            lambda window: click(window, 1195, 58)))
        assert clicked["moves"] == 0 and clicked["paused"], clicked

        def human_move(window):
            # Keep the opponent's timer below its next turn so the assertions
            # inspect the human flip, before a legal reply may flip it back.
            key(window, ord('-')); key(window, ord('-'))
            key(window, 0x20)
            click(window, 276, 302)  # d6: legal black opening, flips d5.
            key(window, 0x20)
        human = state(launch_board_window([*base, "--manual", "--frames", "90"], human_move))
        assert human["human"] and human["style_observations"] == 1 and human["moves"] >= 1, human
        assert human["board"]["cells"][19] == 1 and human["board"]["cells"][27] == 1, human
    print("REVERSI_UI_OK F10 mouse_selector human_flip two_roles_one_native_model real_gradients exact_resume")
finally:
    lib.XCloseDisplay(display)
