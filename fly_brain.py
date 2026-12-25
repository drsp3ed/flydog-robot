"""The fly brain with our settings: which neurons we drive and which we read.

Setting A from tools/pi_tune.py in the engine repo. The cell lists in cells.json
are sorted from most to least useful, so always take the FIRST n of them.
"""
import json
import os
import sys
import time
from pathlib import Path

CELLS = {"LC10a": 10, "LC16": 60, "LC4": 10}   # neurons driven on the side of the thing
READ = {"LC4": "DNp04"}             # where we listen; DNa02 for everything else
INPUT_HZ = 100.0
FRAME_MS = 100.0                    # brain time per camera picture


class FlyBrain:
    def __init__(self, engine_dir, seed=1):
        engine_dir = Path(engine_dir).expanduser()
        sys.path.insert(0, os.environ.get("FLYBRAIN_DIR", str(engine_dir / "python")))
        import flybrain
        lists = json.loads((Path(__file__).resolve().parent / "cells.json").read_text())
        self.inputs = {(kind, side): lists["%s_%s" % (kind, side)][:n]
                       for kind, n in CELLS.items() for side in ("left", "right")}
        self.outputs = {name: [lists[name + "_left"], lists[name + "_right"]]
                        for name in ("DNa02", "DNp04")}
        self.brain = flybrain.Brain(str(engine_dir / "data" / "v630.bin"), seed=seed)
        self.brain.set_record(False)
        self.warm_up()

    def warm_up(self):
        """The first run is slower, so do it before the robot depends on us."""
        for stimulus in self.inputs:
            self.run(stimulus)
        self.restart()

    def restart(self):
        self.brain.clear_inputs()
        self.brain.reset_state()
        self.brain.spike_counts()

    def run(self, stimulus):
        """Run one frame. stimulus = (cell type, side), or None for no input.

        Returns (left Hz, right Hz) of the neuron pair that answers this stimulus,
        and the time it took in ms. The brain is not reset between frames: like a
        real one, it just keeps going.
        """
        start = time.perf_counter()
        self.brain.clear_inputs()
        if stimulus is not None:
            self.brain.set_input_rates(self.inputs[stimulus], INPUT_HZ)
        self.brain.run(FRAME_MS)
        spikes = {name: self.brain.spike_counts(pair) for name, pair in self.outputs.items()}
        left, right = spikes[READ.get(stimulus[0], "DNa02") if stimulus else "DNa02"]
        to_hz = 1000.0 / FRAME_MS
        return left * to_hz, right * to_hz, (time.perf_counter() - start) * 1000.0
