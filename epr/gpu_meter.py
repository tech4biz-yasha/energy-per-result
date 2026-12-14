"""GPU board power and temperature, read by a process of its own and written to a file with a wall clock time.

The shot-drawing runner starts this script as a separate process, so the meter does not share a Python interpreter
with the work it is measuring. Each line holds one reading:

    time_s      wall clock time of the reading, seconds since the epoch
    usage_w     nvmlDeviceGetPowerUsage, the reading the first rows of this project were taken with
    instant_w   the NVML field "power instant"
    average_w   the NVML field "power average"
    temp_c      GPU temperature in degrees Celsius
    field_us    the time the driver attaches to the instant reading, in microseconds, when it gives one

NVIDIA's nvidia-smi documentation describes the instantaneous draw as the last measured power draw for the entire
board, and the average draw as the average for the last second. A reading the driver does not support is left
empty. Nothing is estimated here.

    python epr/gpu_meter.py --out meter.csv --interval 0.02
"""
import argparse, os, signal, time

FIELDS = ["time_s", "usage_w", "instant_w", "average_w", "temp_c", "field_us"]


def field_number(nv, value):
    """The number inside an NVML field value, read according to the type the driver says it has."""
    names = {getattr(nv, "NVML_VALUE_TYPE_DOUBLE", 0): "dVal", getattr(nv, "NVML_VALUE_TYPE_UNSIGNED_INT", 1): "uiVal",
             getattr(nv, "NVML_VALUE_TYPE_UNSIGNED_LONG", 2): "ulVal",
             getattr(nv, "NVML_VALUE_TYPE_UNSIGNED_LONG_LONG", 3): "ullVal",
             getattr(nv, "NVML_VALUE_TYPE_SIGNED_LONG_LONG", 4): "sllVal",
             getattr(nv, "NVML_VALUE_TYPE_SIGNED_INT", 5): "siVal"}
    return getattr(value.value, names[value.valueType])


def read_fields(nv, handle, ids):
    """Milliwatts for each field id, or None where the driver does not give that field. Also the driver's own time
    for the first field."""
    out, stamp = [None] * len(ids), None
    wanted = [(i, fid) for i, fid in enumerate(ids) if fid is not None]
    if not wanted:
        return out, stamp
    try:
        values = nv.nvmlDeviceGetFieldValues(handle, [fid for _, fid in wanted])
    except Exception:
        return out, stamp
    for (i, _), v in zip(wanted, values):
        try:
            if v.nvmlReturn == getattr(nv, "NVML_SUCCESS", 0):
                out[i] = field_number(nv, v)
                if stamp is None and getattr(v, "timestamp", 0):
                    stamp = int(v.timestamp)
        except Exception:                                       # a value of a type this script does not know
            out[i] = None
    return out, stamp


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write timestamped GPU power and temperature readings to a file.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=0.02, help="seconds between readings")
    ap.add_argument("--index", type=int, default=0, help="GPU index")
    a = ap.parse_args(argv)

    import pynvml as nv
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(a.index)
    name = nv.nvmlDeviceGetName(handle)
    name = name.decode() if isinstance(name, bytes) else name
    ids = [getattr(nv, "NVML_FI_DEV_POWER_INSTANT", None), getattr(nv, "NVML_FI_DEV_POWER_AVERAGE", None)]

    stop, parent = [], os.getppid()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.append(1))

    cell = lambda v, scale=1.0: "" if v is None else repr(round(v / scale, 3))
    with open(a.out, "w", buffering=1) as f:                    # line buffered: every reading reaches the file at once
        f.write("# gpu=" + name.replace("\n", " ") + "\n")
        f.write(",".join(FIELDS) + "\n")
        while not stop and os.getppid() == parent:              # also stop if the runner is gone
            now = time.time()
            try:
                usage = nv.nvmlDeviceGetPowerUsage(handle)
            except Exception:
                usage = None
            (instant, average), stamp = read_fields(nv, handle, ids)
            try:
                temp = nv.nvmlDeviceGetTemperature(handle, getattr(nv, "NVML_TEMPERATURE_GPU", 0))
            except Exception:
                temp = None
            f.write(",".join([f"{now:.4f}", cell(usage, 1000.0), cell(instant, 1000.0), cell(average, 1000.0),
                              cell(temp), "" if stamp is None else str(stamp)]) + "\n")
            time.sleep(max(0.0, a.interval - (time.time() - now)))


if __name__ == "__main__":
    main()
