#!/usr/bin/env python3
"""Inject keys only into our own arcade window; verify controls and frozen weights."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
BINARY = Path(os.environ.get("MIMIR_ARCADE_BUILD_DIR", ROOT / "build-evolution")) / "bin/mimir_arcade"
lib = C.CDLL("libX11.so.6")
D, W = C.c_void_p, C.c_ulong
lib.XOpenDisplay.argtypes = [C.c_char_p]
lib.XOpenDisplay.restype = D
lib.XDefaultRootWindow.argtypes = [D]
lib.XDefaultRootWindow.restype = W
lib.XQueryTree.argtypes = [D, W, C.POINTER(W), C.POINTER(W), C.POINTER(C.POINTER(W)), C.POINTER(C.c_uint)]
lib.XInternAtom.argtypes = [D, C.c_char_p, C.c_int]
lib.XInternAtom.restype = C.c_ulong
lib.XGetWindowProperty.argtypes = [D, W, C.c_ulong, C.c_long, C.c_long, C.c_int, C.c_ulong,
    C.POINTER(C.c_ulong), C.POINTER(C.c_int), C.POINTER(C.c_ulong), C.POINTER(C.c_ulong), C.POINTER(C.POINTER(C.c_ubyte))]
lib.XFree.argtypes = [C.c_void_p]
lib.XKeysymToKeycode.argtypes = [D, C.c_ulong]
lib.XKeysymToKeycode.restype = C.c_uint
lib.XSendEvent.argtypes = [D, W, C.c_int, C.c_long, C.c_void_p]
lib.XFlush.argtypes = [D]
lib.XCloseDisplay.argtypes = [D]

class Input(C.Structure):
    _fields_ = [("type",C.c_int),("serial",C.c_ulong),("send_event",C.c_int),("display",D),
        ("window",W),("root",W),("subwindow",W),("time",C.c_ulong),("x",C.c_int),("y",C.c_int),
        ("x_root",C.c_int),("y_root",C.c_int),("state",C.c_uint),("detail",C.c_uint),("same_screen",C.c_int)]

class Event(C.Union):
    _fields_ = [("input",Input),("pad",C.c_long*24)]

display = lib.XOpenDisplay(None)
if not display:
    raise SystemExit("X11 unavailable; run this UI test from a desktop session")
root = lib.XDefaultRootWindow(display)
pid_atom = lib.XInternAtom(display,b"_NET_WM_PID",0)

def owned(window,pid):
    actual,fmt,count,left = C.c_ulong(),C.c_int(),C.c_ulong(),C.c_ulong()
    data = C.POINTER(C.c_ubyte)()
    lib.XGetWindowProperty(display,window,pid_atom,0,1,0,0,C.byref(actual),C.byref(fmt),C.byref(count),C.byref(left),C.byref(data))
    owner = C.cast(data,C.POINTER(C.c_ulong))[0] if data and count.value else 0
    if data:
        lib.XFree(data)
    if owner == pid:
        return window
    parent,tree_root,n = W(),W(),C.c_uint()
    children = C.POINTER(W)()
    if lib.XQueryTree(display,window,C.byref(tree_root),C.byref(parent),C.byref(children),C.byref(n)):
        handles = list(children[:n.value])
        if children:
            lib.XFree(children)
        for child in handles:
            found = owned(child,pid)
            if found:
                return found
    return None

def key(window,symbol):
    code = lib.XKeysymToKeycode(display,symbol)
    assert code, "Unmapped key"
    for kind,mask in ((2,1),(3,2)):
        event = Event()
        # Distinct timestamps prevent SFML from mistaking two queued synthetic
        # presses for an X11 autorepeat release/press pair during long searches.
        stamp = int(time.monotonic() * 1000) & 0xffffffff
        event.input = Input(kind,0,1,display,window,root,0,stamp,10,10,10,10,0,code,1)
        assert lib.XSendEvent(display,window,0,mask,C.byref(event))
    lib.XFlush(display)
    time.sleep(.12)

def click(window,x,y):
    for kind,mask in ((4,4),(5,8)):
        event = Event()
        event.input = Input(kind,0,1,display,window,root,0,0,x,y,x,y,0,1,1)
        assert lib.XSendEvent(display,window,0,mask,C.byref(event))
    lib.XFlush(display)
    time.sleep(.12)


def launch_board_window(arguments,actions):
    with tempfile.TemporaryDirectory(prefix="mimir-board-ui-") as directory:
        log=Path(directory)/"window.log"
        with log.open("w") as output:
            arguments=list(arguments)
            if "--player-profile" not in arguments:arguments.extend(["--player-profile",str(Path(directory)/"player")])
            process=subprocess.Popen([str(BINARY),*arguments],cwd=ROOT,
                env={**os.environ,"OMP_NUM_THREADS":"1","MIMIR_RUNTIME_AUTOTUNE":"0"},
                stdout=output,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+10
                window=None
                while time.monotonic()<deadline and process.poll() is None:
                    window=owned(root,process.pid)
                    if window:break
                    time.sleep(.05)
                assert window,"Board window not found"
                time.sleep(.25)
                actions(window)
                assert process.wait(timeout=60)==0,log.read_text()[-4000:]
            finally:
                if process.poll() is None:process.terminate();process.wait(timeout=5)
        line=next(x for x in log.read_text().splitlines() if x.startswith("ARCADE_PLAY_COMPLETE "))
        return json.loads(line.split(" ",1)[1])

