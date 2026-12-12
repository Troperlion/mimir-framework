#!/usr/bin/env python3
"""One native model/Adam across real Arcade windows, games and checkpoints."""
from x11_helpers import *


def board(result, name):
    return next(s for s in result["board_sessions"] if s["game"] == name)


def common(result):
    value = result["shared_model"]
    assert value["input_dim"] == 1221 and value["output_dim"] == 123, value
    assert value["optimizer_step"] == value["updates"], value
    assert sum(value["per_game_updates"].values()) == value["updates"], value
    return value


def launch(profiles, game, actions=lambda window: None, *, resume=False, frames=60):
    args = ["--game", game, "--player-profile", str(profiles), "--frames", str(frames)]
    if resume:
        args.append("--resume-player")
    return launch_board_window(args, actions)


try:
    with tempfile.TemporaryDirectory(prefix="mimir-shared-model-ui-") as directory:
        profiles = Path(directory) / "players"
        trained = launch(profiles, "chess", lambda window: (key(window, ord('s')), key(window, ord('s'))), frames=90)
        first = common(trained)
        chess = board(trained, "ÉCHECS")
        assert first["updates"] >= 2 and first["per_game_updates"]["chess-live"] >= 2, trained
        assert first["fingerprint"] != first["initial_fingerprint"] and chess["moves"] == 2, trained

        # Loading the common model is automatic; loading a game's own state is
        # explicit. R starts another board without discarding common learning.
        idle = launch(profiles, "reversi", lambda window: key(window, ord('r')))
        loaded = common(idle)
        assert loaded["loaded"] and loaded["fingerprint"] == first["fingerprint"] and loaded["updates"] == first["updates"], idle
        assert board(idle, "REVERSI")["moves"] == 0, idle

        changed = launch(profiles, "reversi", lambda window: key(window, ord('s')))
        second = common(changed)
        assert second["loaded"] and second["updates"] > first["updates"] and second["fingerprint"] != first["fingerprint"], changed
        assert second["per_game_updates"]["reversi-live"] > 0, changed

        restored = launch(profiles, "chess", resume=True)
        latest = common(restored)
        assert latest["fingerprint"] == second["fingerprint"] and latest["updates"] == second["updates"], restored
        resumed_chess = board(restored, "ÉCHECS")
        assert resumed_chess["checkpoint_loaded"] and resumed_chess["board"] == chess["board"], restored
        assert all(a["current_fingerprint"] == latest["fingerprint"] for a in resumed_chess["agents"]), restored

        # Instantiate every game in one window and prove that the two demo
        # games also contribute to the common optimizer.
        def mixed_games(window):
            for symbol in (0xffbe, 0xffbf):  # Catch / Rally demo now learn too.
                key(window, symbol)
                time.sleep(1.7)
            for symbol in (0xffc0, 0xffc1, 0xffc2, 0xffc7):
                key(window, symbol)
                key(window, ord('s'))
            for symbol in (0xffc3, 0xffc4, 0xffc5, 0xffc6):
                key(window, symbol)
            key(window, 0xffc0)
        mixed = launch(profiles, "chess", mixed_games, frames=480)
        contributions = common(mixed)["per_game_updates"]
        assert contributions["neon-catch-v2"] > 0 and contributions["neon-rally-v1"] > 0, mixed
        assert all(contributions[name] > 0 for name in ("chess-live", "go-live", "draughts-live", "reversi-live")), mixed

        # Reset from one game after visiting every session. All users of the
        # model must see the reset immediately and remain paused.
        def reset_all(window):
            for symbol in range(0xffbe, 0xffc8):
                key(window, symbol)
            key(window, 0xffc0)
            key(window, ord('n'))
        reset = launch(profiles, "chess", reset_all, resume=True, frames=240)
        empty = common(reset)
        assert empty["updates"] == 0 and not any(empty["per_game_updates"].values()), reset
        assert empty["fingerprint"] == empty["initial_fingerprint"], reset
        assert len(reset["board_sessions"]) == 4, reset
        for session in reset["board_sessions"]:
            assert session["paused"], session
            assert all(a["current_fingerprint"] == empty["fingerprint"] for a in session["agents"]), session
        for name in ("snake", "breakout"):
            session = reset.get(name)
            assert session and session["paused"] and session["fingerprint"] == empty["fingerprint"], (name, session)
        assert all(session["paused"] for session in reset["sessions"]), reset

        # A new window sees the reset common checkpoint, even when resuming an
        # older game's state: no game can restore private stale weights.
        after_reset = launch(profiles, "reversi", resume=True)
        final = common(after_reset)
        assert final["loaded"] and final["updates"] == 0 and final["fingerprint"] == empty["fingerprint"], after_reset
    print("SHARED_MODEL_UI_OK automatic_common_load cross_game_learning latest_weights_on_game_resume F1_F10 global_reset shared_fingerprints")
finally:
    lib.XCloseDisplay(display)
