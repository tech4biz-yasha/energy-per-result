"""A stand-in for the NVML bindings, so the meter code can be tested on a machine with no NVIDIA GPU.
It reports fixed readings taken from the environment. It is used by the tests only."""
import os, time

NVML_FI_DEV_POWER_AVERAGE = 185
NVML_FI_DEV_POWER_INSTANT = 186
NVML_TEMPERATURE_GPU = 0
NVML_SUCCESS = 0
NVML_VALUE_TYPE_UNSIGNED_INT = 1


class _Value:
    def __init__(self, milliwatts):
        self.uiVal = milliwatts


class _Field:
    def __init__(self, milliwatts):
        self.nvmlReturn, self.valueType, self.value, self.timestamp = NVML_SUCCESS, NVML_VALUE_TYPE_UNSIGNED_INT, _Value(milliwatts), 1234567


def _mw(name, default):
    return int(float(os.environ.get(name, default)) * 1000)


def nvmlInit():
    pass


def nvmlDeviceGetHandleByIndex(index):
    return index


def nvmlDeviceGetName(handle):
    return "Stand-in GPU"


def nvmlDeviceGetPowerUsage(handle):
    time.sleep(float(os.environ.get("FAKE_NVML_DELAY_S", "0")))    # a driver that answers slowly
    return _mw("FAKE_NVML_USAGE_W", "60")


def nvmlDeviceGetFieldValues(handle, ids):
    if os.environ.get("FAKE_NVML_NO_FIELDS"):
        raise RuntimeError("field values are not supported")
    instant = _mw("FAKE_NVML_INSTANT_W", "80")
    if os.environ.get("FAKE_NVML_INSTANT_FILE"):                   # a power the test changes while the meter runs
        try:
            with open(os.environ["FAKE_NVML_INSTANT_FILE"]) as f:
                instant = int(float(f.read()) * 1000)
        except (OSError, ValueError):
            pass
    watts = {NVML_FI_DEV_POWER_INSTANT: instant,
             NVML_FI_DEV_POWER_AVERAGE: _mw("FAKE_NVML_AVERAGE_W", "70")}
    return [_Field(watts[i]) for i in ids]


def nvmlDeviceGetTemperature(handle, sensor):
    return int(os.environ.get("FAKE_NVML_TEMP_C", "41"))
