# gui_run: run rig commands with precise timers

On the rig, processes started over SSH get heavy macOS timer coalescing (measured
2026-10-29: `usleep` 5/20/50 ms overshot by 45/149/150 ms, Python and Swift alike;
`taskpolicy -l 0` and user-interactive QoS did not help). The same binary started with
`open` in the desktop session overshot by 1-2 ms. Live play loops must run this way.

    D=/Users/training-server/trueskate-ai-runtime/staging/gui_run
    mkdir -p $D/gui_run.app/Contents/MacOS && cp gui_run.sh $D/gui_run.app/Contents/MacOS/gui_run
    chmod +x $D/gui_run.app/Contents/MacOS/gui_run
    # Info.plist: CFBundleIdentifier ai.trueskate.guirun, CFBundleExecutable gui_run, LSUIElement true
    codesign --force -s - $D/gui_run.app
    open -W -n $D/gui_run.app --stdout /tmp/out.txt --stderr /tmp/err.txt --args /abs/python script.py ...

The launcher sources the runtime `.env`, so scripts see the same keys as before.

**Launch order matters.** A gui_run process keeps precise timers only if it is launched
*after* the 60 fps capture app; a process that launches the capture itself fell back to
~145 ms overshoot (2026-10-29). Start the capture first, then the player. The bridge is
I/O-driven and was fine either way.
