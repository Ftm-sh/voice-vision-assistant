# -*- coding: utf-8 -*-
# authors : fateme, amir shamani
"""gesture_controller/utils/volume.py — کنترل صدای ویندوز با pycaw."""

from __future__ import annotations
import numpy as np
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


def init_volume() -> tuple:
    device = AudioUtilities.GetSpeakers()
    if hasattr(device, "EndpointVolume") and device.EndpointVolume is not None:
        vol = device.EndpointVolume
        if not hasattr(vol, "GetVolumeRange"):
            vol = vol.QueryInterface(IAudioEndpointVolume)
        vmin, vmax = vol.GetVolumeRange()[:2]
        return vol, vmin, vmax
    if hasattr(device, "Activate"):
        from comtypes import CLSCTX_ALL
        interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        vol = interface.QueryInterface(IAudioEndpointVolume)
        vmin, vmax = vol.GetVolumeRange()[:2]
        return vol, vmin, vmax
    raise RuntimeError("کنترل صدا در دسترس نیست. pycaw را بروز کنید.")


def set_volume_level(vol_iface, vmin: float, vmax: float, level: float) -> int:
    level = float(np.clip(level, vmin, vmax))
    vol_iface.SetMasterVolumeLevel(level, None)
    return int(np.interp(level, [vmin, vmax], [0, 100]))


def change_volume(vol_iface, vmin: float, vmax: float, delta: float) -> int:
    current = vol_iface.GetMasterVolumeLevel() or vmin
    return set_volume_level(vol_iface, vmin, vmax, float(current)+delta)


def toggle_mute(vol_iface) -> bool:
    muted = vol_iface.GetMute()
    vol_iface.SetMute(not muted, None)
    return not muted
