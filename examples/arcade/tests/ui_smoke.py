#!/usr/bin/env python3
"""Check arcade controls and same-window switching through X11."""
from x11_helpers import *

try:
    with tempfile.TemporaryDirectory(prefix="mimir-arcade-ui-") as directory:
        log = Path(directory)/"ui.log"
        screenshot = Path(directory)/"controls-two-games.png"
        environment = {**os.environ,"OMP_NUM_THREADS":"1","MIMIR_RUNTIME_AUTOTUNE":"0"}
        with log.open("w") as out:
            process = subprocess.Popen([str(BINARY),"--frames","180","--screenshot",str(screenshot),"--player-profile",str(Path(directory)/"player")],
                cwd=ROOT,env=environment,stdout=out,stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic()+10
                window = None
                while time.monotonic()<deadline and process.poll() is None:
                    window = owned(root,process.pid)
                    if window:
                        break
                    time.sleep(.05)
                assert window, "Arcade window not found"
                time.sleep(.3)
                key(window,0x20)    # Pause Catch; it must remain paused when returning.
                key(window,0xffbf)  # F2: Rally, same window.
                time.sleep(.3)
                key(window,0x20)    # Pause Rally independently.
                key(window,0xffbe)  # F1: Catch remains paused.
                click(window,542,55)  # Mouse selector: Rally.
                click(window,460,55)   # Mouse selector: Catch.
                assert owned(root,process.pid)==window, "Selector replaced the window"
                key(window,0xff09)  # Tab: manual
                key(window,ord("r"))
                assert process.wait(timeout=20)==0, log.read_text()[-3000:]
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=5)
        line = next(x for x in log.read_text().splitlines() if x.startswith("ARCADE_PLAY_COMPLETE "))
        result = json.loads(line.split(" ",1)[1])
        assert result["ai"] is False and result["paused"] is True, result
        assert result["game_seed"]==7320 and result["weights_frozen"] is False, result
        assert result["game"]=="NEON CATCH" and result["switches"]==4, result
        assert [s["game"] for s in result["sessions"]]==["NEON CATCH","NEON RALLY"]
        assert all(not s["weights_frozen"] and s["paused"] for s in result["sessions"])
        assert result["sessions"][0]["ticks"]==0 and result["sessions"][1]["ticks"]>0
        common = result["shared_model"]
        assert all(s["policy_fingerprint"] == common["fingerprint"] for s in result["sessions"]), result
        assert common["updates"] == common["optimizer_step"], common
        reflection = result["reflection"]
        assert reflection["depth"]==4 and reflection["nodes"]==120
        assert reflection["future_spawns_visible"] is False
        assert len(reflection["raw_q"])==3
        rows = reflection["candidates"]
        assert rows[reflection["chosen"]]["score"]==max(row["score"] for row in rows)
        for action,row in enumerate(rows):
            assert len(row["path"])==4 and row["path"][0]==action
            assert abs(row["score"]-row["visible_return"]-row["neural_tail"])<1e-5
        assert screenshot.is_file()
        print("ARCADE_UI_OK same_window F1_F2_and_mouse state_preserved Tab_manual Space_pause R_reset common_model reflection_120nodes score_decomposition screenshot")
finally:
    lib.XCloseDisplay(display)
