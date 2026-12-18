"""Explicit Blender --background entry point. Only a new copy can be saved."""
import sys
import time
import uuid
from pathlib import Path

import bpy
import addon_utils
import screenshot_pose as addon


def save_copy():
    source = Path(bpy.data.filepath)
    dest = source.with_name(source.stem + '_Studio_' + time.strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:6] + '.blend')
    if dest.exists() or bpy.ops.wm.save_as_mainfile(filepath=str(dest),copy=True,check_existing=True) != {'FINISHED'}:
        raise OSError('无法写入工程副本')
    return str(dest)


if __name__ == '__main__':
    assert bpy.app.background and bpy.data.filepath
    if not addon.preferences():
        addon_utils.disable('screenshot_pose',default_set=True)
        addon_utils.enable('screenshot_pose',default_set=True)
    b = addon.studio_bridge
    b.save_copy = save_copy
    ticket = uuid.UUID(sys.argv[-1]).hex
    lease = b.ROOT / (ticket+'.lease')
    try:
        while lease.exists() and time.time()-lease.stat().st_mtime < 180:
            b.poll()
            time.sleep(.32)
    finally:
        b.stop()
