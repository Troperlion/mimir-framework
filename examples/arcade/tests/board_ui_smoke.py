#!/usr/bin/env python3
"""Observe live board gradients using temporary profiles and screenshots."""
from x11_helpers import *

launch=launch_board_window

captures=tempfile.TemporaryDirectory(prefix="mimir-boards-live-captures-")
try:
    screenshot=Path(captures.name)/"boards-live.png"
    def live(window):
        key(window,ord('s'));key(window,ord('s'))
        key(window,0xffc1)  # F4: Go, fresh and paused
        time.sleep(1)  # Wait for the larger common network to evaluate the opening.
        key(window,ord('s'));key(window,ord('s'))
        key(window,0xffc2)  # F5: draughts
        key(window,ord('s'))  # One explicit turn; all inactive boards stay paused.
        key(window,0xffc0)  # F3: return to chess; its board survives with the current common weights
        key(window,ord('s'))
    result=launch(["--game","chess","--frames","600","--screenshot",str(screenshot)],live)
    states=result["board_sessions"]
    assert len(states)==3 and result["live_training"] is True
    for state in states:
        assert not state["pretrained"] and not state["checkpoint_loaded"]
        assert state["updates"]>0 and state["moves"]>0
        assert state["current_fingerprint"] == result["shared_model"]["fingerprint"]
        assert all(agent["current_fingerprint"] == result["shared_model"]["fingerprint"] for agent in state["agents"])
        assert state["paused"] is True
        assert len(state["agents"])==2 and state["two_ai_selfplay"],state
    assert states[0]["moves"]==3 and states[1]["moves"]==2,states
    def reset_model(window):
        key(window,ord('s'));key(window,ord('n'))
    reset=launch(["--game","chess","--frames","90"],reset_model)
    fresh=reset["board_sessions"][0]
    assert fresh["updates"] >= 1 and fresh["moves"] == 1 and fresh["paused"]
    assert reset["shared_model"]["updates"] == reset["shared_model"]["optimizer_step"] == 0
    assert fresh["current_fingerprint"] == reset["shared_model"]["fingerprint"] == reset["shared_model"]["initial_fingerprint"]
    def human(window):
        key(window,0xff09);key(window,0x20)
        click(window,339,552);click(window,339,427)  # e2-e4
        click(window,750,510)
    manual=launch(["--game","chess","--frames","120"],human)["board_sessions"][0]
    assert manual["human"] and manual["moves"]>=1 and manual["updates"]>=1
    assert manual["style_observations"] == 1 and manual["board"]["cells"][36] == 1, manual
    assert screenshot.is_file()
    for game in ("go","draughts"):
        image=Path(captures.name)/f"{game}-fresh.png"
        initial=launch(["--game",game,"--frames","45","--screenshot",str(image)],lambda window:None)["board_sessions"][0]
        assert initial["updates"]==0 and initial["current_fingerprint"]==initial["initial_fingerprint"]
        assert image.is_file()
    print("BOARD_UI_OK ten_game_window shared_native_model common_optimizer visible_gradients all_three_games pause_preserved N_global_reset_keeps_game human_e2e4 temporary_profiles_and_screenshots")
finally:
    captures.cleanup()
    lib.XCloseDisplay(display)
