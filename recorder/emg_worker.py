import time
import multiprocessing as mp
from pyomyo import Myo, emg_mode


def myo_worker(q: mp.Queue):
    try:
        m = Myo(mode=emg_mode.RAW)
        m.connect()
    except ValueError as e:
        q.put(None)  # sentinel: dongle not found
        return

    def on_emg(emg, movement):
        q.put((time.perf_counter_ns(), list(emg)))

    m.add_emg_handler(on_emg)
    m.set_leds([128, 128, 0], [128, 128, 0])
    m.vibrate(1)

    while True:
        m.run()
