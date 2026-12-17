"""Create or repair the per-user MLCL Windows shortcut."""
import os
from pathlib import Path
import struct
import subprocess
import sys

from project import ROOT


def icon(path):
    """Draw the three strokes of the MLCL logo as a Windows icon."""
    n = 64
    colors = (0x75E0C0, 0x86BAFF, 0xB6A2FF)
    pixels = bytearray()
    for y in range(n):
        for x in range(n):
            color = 0x10151E
            for i, stroke in enumerate(colors):
                if 14 <= y < 50 and 0 <= x - 6 - i * 15 - (y-14) * 0.32 < 11:
                    color = stroke
            pixels.extend(struct.pack("<I", 0xff000000 | color))
    bmp = struct.pack("<IiiHHIIiiII", 40, n, 2*n, 1, 32, 0, len(pixels), 0, 0, 0, 0)
    data = bmp + pixels + bytes(n*n//8)
    path.write_bytes(struct.pack("<HHHBBBBHHII", 0, 1, 1, n, n, 0, 0, 1, 32, len(data), 22) + data)


def create_shortcut(root=ROOT, python=sys.executable):
    gui = Path(python).with_name("pythonw.exe")
    if not gui.is_file():
        gui = Path(python)
    root = Path(root).resolve()
    assets = root / "local"
    assets.mkdir(exist_ok=True)
    icon(assets / "mlcl.ico")
    script = r"""
$ErrorActionPreference = 'Stop'
$desktop = [Environment]::GetFolderPath('DesktopDirectory', 'Create')
if (!$desktop) { throw 'Desktop folder not found' }
$path = Join-Path $desktop 'MLCL.lnk'
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($path)
$link.TargetPath = $env:MLCL_PYTHON
$link.Arguments = '-X utf8 "' + (Join-Path $env:MLCL_ROOT 'app.py') + '"'
$link.WorkingDirectory = $env:MLCL_ROOT
$link.IconLocation = (Join-Path $env:MLCL_ROOT 'local\mlcl.ico') + ',0'
$link.Description = 'MLCL - LoRA Studio'
$link.Save()
if (!(Test-Path -LiteralPath $path)) { throw 'Shortcut not created' }
Write-Host "Desktop shortcut: $path"
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                   env=dict(os.environ, MLCL_ROOT=str(root), MLCL_PYTHON=str(gui)), check=True)


if __name__ == "__main__":
    create_shortcut()
