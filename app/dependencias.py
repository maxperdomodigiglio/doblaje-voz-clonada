"""Antes de abrir la interfaz: instala solo los paquetes que falten (los que se sumaron despues de instalar).

Si ya estan todos, no hace nada y no toca internet. Si falta alguno y no hay conexion, avisa y deja seguir:
la interfaz abre igual y solo falla la funcion que necesite ese paquete.
"""
import importlib.util
import shutil
import subprocess
import sys

# modulo que se importa -> paquete que se instala
NECESARIOS = {
    "num2words": "num2words",
    "pyworld": "pyworld",
    "sounddevice": "sounddevice",
    "soxr": "soxr",
}


def faltantes():
    return [paq for mod, paq in NECESARIOS.items() if importlib.util.find_spec(mod) is None]


def main():
    faltan = faltantes()
    if not faltan:
        print("[dependencias] todo instalado", flush=True)
        return 0
    print(f"[dependencias] faltan: {', '.join(faltan)} - instalando...", flush=True)
    uv = shutil.which("uv")
    cmd = [uv, "pip", "install", "--python", sys.executable, *faltan] if uv else \
        [sys.executable, "-m", "pip", "install", *faltan]
    try:
        r = subprocess.run(cmd, timeout=600)
        ok = r.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[dependencias] no se pudo correr el instalador: {e}", flush=True)
        ok = False
    importlib.invalidate_caches()
    siguen = faltantes()
    if siguen:
        print(f"[dependencias] AVISO: no se pudieron instalar {', '.join(siguen)} (¿sin internet?). "
              "La interfaz abre igual; se reintenta en el proximo inicio.", flush=True)
    elif ok:
        print("[dependencias] listo", flush=True)
    return 0  # nunca frena el inicio


if __name__ == "__main__":
    sys.exit(main())
