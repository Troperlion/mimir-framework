#!/usr/bin/env python3
"""Only the model drives the skeleton; UI keys merely supervise training."""
from x11_helpers import *
try:
    with tempfile.TemporaryDirectory(prefix="mimir-articulated-ui-") as directory:
        profiles=Path(directory)/"players"
        morphs=(("biped",2),("quadruped",4),("apode",0),("hexapod",6),("octopod",8),("decapod",10),("myriapod",20))
        selected=os.environ.get("MIMIR_LOCOMOTION_ONLY")
        # Enter through the game selector too: a missing default skeleton used
        # to terminate the entire arcade as soon as F8 was pressed.
        switched=launch_board_window(["--game","catch","--player-profile",str(profiles),"--frames","120"],
            lambda window:key(window,0xffc5))["locomotion"]
        assert switched["source_annotor"] and switched["physical_nodes"]==20 and switched["steps"]>0,switched
        for morph,legs in morphs:
            if selected and morph!=selected:continue
            base=["--morph",morph,"--player-profile",str(profiles)]
            image=Path(os.environ.get("MIMIR_LOCOMOTION_SCREENSHOTS",directory))/f"articulated-{morph}.png"
            fresh=launch_board_window([*base,"--frames","90","--screenshot",str(image)],lambda window:key(window,0x20))["locomotion"]
            assert fresh["agent_only"] and fresh["legs"]==legs and fresh["steps"]>0 and fresh["paused"],fresh
            assert fresh["joints"]==(18 if morph=="biped" else 7 if not legs else legs*2) and image.is_file(),fresh
            if morph=="biped":assert fresh["source_annotor"] and fresh["physical_nodes"]==20 and fresh["motor_count"]==15,fresh
            resumed=launch_board_window([*base,"--resume-player","--frames","30"],lambda window:None)["locomotion"]
            assert resumed["loaded"] and resumed["world"]==fresh["world"] and resumed["fingerprint"]==fresh["fingerprint"],resumed
            def ignored(window):
                for symbol in (ord('q'),ord('w'),ord('e'),ord('a'),ord('u'),ord('i'),ord('j'),ord('o'),0xff51,0xff53,0xff09):key(window,symbol)
            observed=launch_board_window([*base,"--resume-player","--frames","150"],ignored)["locomotion"]
            assert observed["world"]==fresh["world"] and observed["fingerprint"]==fresh["fingerprint"] and observed["agent_only"],observed
        if not selected:
            def learn(window):
                for _ in range(3):key(window,ord('='))
                time.sleep(3);key(window,0x20)
            base=["--morph","hexapod","--player-profile",str(profiles)]
            learned=launch_board_window([*base,"--frames","300"],learn)["locomotion"]
            assert learned["steps"]>=32 and learned["updates"]>0 and learned["paused"] and learned["agent_only"],learned
            assert learned["fingerprint"]!=learned["initial_fingerprint"]
            resumed=launch_board_window([*base,"--resume-player","--frames","30"],lambda window:None)["locomotion"]
            assert resumed["world"]==learned["world"] and resumed["fingerprint"]==learned["fingerprint"]
            def cycle(window):
                key(window,0x20)
                for _ in range(7):key(window,ord('m'))
            cycled=launch_board_window(["--morph","biped","--player-profile",str(profiles),"--frames","300"],cycle)["locomotion"]
            assert cycled["morphology"]=="biped" and cycled["paused"] and cycled["agent_only"],cycled
            def select_apode(window):click(window,469,284);key(window,0x20)
            clicked=launch_board_window(["--morph","biped","--player-profile",str(profiles),"--frames","90"],select_apode)["locomotion"]
            assert clicked["morphology"]=="apode" and clicked["agent_only"],clicked
        p=subprocess.run([str(BINARY),"--morph","biped","--manual"],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=10)
        assert p.returncode!=0 and "autonome" in p.stdout,p.stdout
    print("ARTICULATED_UI_OK autonomous_models seven_skeletons player_motor_keys_ignored manual_mode_refused exact_resume real_gradients morphology_controls")
finally:
    lib.XCloseDisplay(display)
