"""Traduccion en vivo, castellano <-> ingles, con la voz clonada de quien habla.

  python en_vivo.py --config=<sesion.json> [--simular] [--entrada=<audio>] [--sin-audio]

Lo lanza la interfaz (pestaña En vivo) y se comunica asi:
  - stdout: una linea '@@V {json}' por novedad (estado, frase, nivel del microfono, muestra de voz, pistas...);
    lo demas es el registro, como en los otros pasos.
  - stdin: una linea JSON por orden: {"op": "pausa" | "seguir" | "detener" | "silenciar" | "repetir" |
    "muestra_reset", ...}.

Como trabaja: escucha el microfono, corta cada frase cuando hay una pausa, la transcribe con Whisper, la traduce con
el traductor elegido (con los mismos terminos de la carpeta, para que se traduzca siempre igual) y la dice con
Qwen3-TTS imitando la voz de quien hablo. La muestra de voz de cada persona sale de la misma charla (sus primeros
segundos de habla clara) o de un archivo. Con "silenciar mientras suena" el microfono no escucha la traduccion.
Al terminar arma las pistas MP3 sincronizadas en <carpeta>/salida/en-vivo/<fecha>/.

Modos:
  - practica: una persona; habla en un idioma y se escucha en el otro con su propia voz (direccion fija).
  - conversacion: dos personas; el idioma dice quien habla: castellano = persona A (sale en ingles con su voz),
    ingles = persona B (sale en castellano con su voz).
Pruebas sin placa: --simular (sin modelos: tonos y textos marcados), --entrada=<audio> (en vez del microfono) y
--sin-audio (no reproduce, espera lo que dura cada clip).
"""
import datetime
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from comun import (APP_DIR, Log, cargar_config, carpeta_proceso, escribir_json, ffmpeg, log, log_error,
                   normalizar_palabras)
import paso2_traducir as p2
import paso3_doblar as p3
from regulador import Regulador

SIMULAR = "--simular" in sys.argv
SIN_AUDIO = "--sin-audio" in sys.argv
ENTRADA = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--entrada=")), None)
SR_MIC = 16000          # lo que escucha Whisper
SR_OUT = 24000          # la voz de Qwen3-TTS y las pistas
FRAME = 480             # 30 ms a 16 kHz
TTS = {"1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-Base"}
NOMBRE = {"es": "Spanish", "en": "English"}
ALUCINACIONES = ("amara.org", "subtítulos realizados", "subtitulos realizados", "suscríbete", "suscribete",
                 "gracias por ver", "thanks for watching", "thank you for watching", "subtitles by", "¡gracias!")

_salida = threading.Lock()


def evento(tipo, **datos):
    """Una novedad para la interfaz."""
    with _salida:
        try:
            print("@@V " + json.dumps({"t": tipo, **datos}, ensure_ascii=False), flush=True)
        except Exception:
            pass


def _db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)) if len(x) else -120.0


# ---------------------------------------------------------------- estado compartido
class Control:
    def __init__(self, cfg):
        self.fin = threading.Event()
        self.pausado = False
        self.silenciar = bool(cfg.get("silenciar_mic", True))
        self.sonando = False
        self.fin_sonido = 0.0
        self.t0 = None                      # reloj (monotonic) del primer bloque del microfono
        self.cola_frases = queue.Queue()
        self.cola_sonar = queue.Queue()
        self.ultimo_idioma = None

    def mic_mudo(self):
        """True mientras suena la traduccion (y un instante despues), si esta activado silenciar."""
        return self.silenciar and (self.sonando or time.monotonic() - self.fin_sonido < 0.35)

    def ahora(self):
        return time.monotonic() - self.t0 if self.t0 is not None else 0.0


class Frase:
    def __init__(self, n, t0, t1, audio):
        self.n, self.t0, self.t1, self.audio = n, t0, t1, audio
        self.fin_mono = time.monotonic()


# ---------------------------------------------------------------- microfono (o archivo)
class Captura:
    """Bloques de 30 ms, mono, 16 kHz, en una cola. Abre el dispositivo a su frecuencia y la convierte (soxr)."""

    def __init__(self, cfg, ctl):
        self.cfg, self.ctl = cfg, ctl
        self.cola = queue.Queue()
        self.stream = None
        self.hilo = None

    def iniciar(self):
        if ENTRADA:
            self.hilo = threading.Thread(target=self._desde_archivo, daemon=True, name="entrada")
            self.hilo.start()
            return
        import sounddevice as sd
        dev = self.cfg.get("entrada")
        dev = None if dev in (None, "", "auto") else dev
        info = sd.query_devices(dev, "input")
        sr_dev = int(info.get("default_samplerate") or 48000)
        try:
            import soxr
            rs = soxr.ResampleStream(sr_dev, SR_MIC, 1, dtype="float32") if sr_dev != SR_MIC else None
        except Exception:
            rs, sr_dev = None, SR_MIC  # sin soxr: se le pide 16 kHz al dispositivo
        resto = [np.zeros(0, np.float32)]

        def cb(indata, frames, tinfo, status):
            x = np.asarray(indata[:, 0], dtype=np.float32).copy()
            if rs is not None:
                x = rs.resample_chunk(x)
            x = np.concatenate([resto[0], x])
            n = len(x) // FRAME
            for k in range(n):
                self.cola.put(x[k * FRAME:(k + 1) * FRAME])
            resto[0] = x[n * FRAME:]

        self.stream = sd.InputStream(samplerate=sr_dev, channels=1, dtype="float32", device=dev, callback=cb,
                                     blocksize=int(sr_dev * 0.03))
        self.stream.start()
        log(f"Micrófono: {info.get('name', 'predeterminado')} ({sr_dev} Hz)")

    def _desde_archivo(self):
        import soundfile as sf
        y = _leer_16k(ENTRADA)
        log(f"Entrada de prueba: {Path(ENTRADA).name} ({len(y) / SR_MIC:.1f} s)")
        t = time.monotonic()
        for k in range(len(y) // FRAME):
            if self.ctl.fin.is_set():
                break
            self.cola.put(y[k * FRAME:(k + 1) * FRAME])
            t += FRAME / SR_MIC
            espera = t - time.monotonic()
            if espera > 0:
                time.sleep(espera)
        for _ in range(int(2.0 * SR_MIC / FRAME)):  # un poco de silencio al final, para cerrar la ultima frase
            self.cola.put(np.zeros(FRAME, np.float32))
            time.sleep(FRAME / SR_MIC)
        self.cola.put(None)
        del sf

    def cerrar(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass


def _leer_16k(ruta):
    """Cualquier audio o video -> mono 16 kHz float32 (via ffmpeg)."""
    import tempfile

    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        w = Path(td) / "a.wav"
        ffmpeg("-i", ruta, "-vn", "-ac", "1", "-ar", str(SR_MIC), "-c:a", "pcm_s16le", w)
        y, _ = sf.read(str(w), dtype="float32")
    return y if y.ndim == 1 else y.mean(1)


def _a_24k(y16):
    try:
        import soxr
        return soxr.resample(np.asarray(y16, np.float32), SR_MIC, SR_OUT).astype(np.float32)
    except Exception:
        import librosa
        return librosa.resample(np.asarray(y16, np.float32), orig_sr=SR_MIC, target_sr=SR_OUT).astype(np.float32)


# ---------------------------------------------------------------- frases (deteccion de voz por energia)
class Segmentador:
    """Corta el microfono en frases: empieza cuando la energia supera el ruido de fondo y termina tras una pausa.
    Escribe todo lo que entra en mic.wav (la pista original) y manda el nivel a la interfaz."""

    def __init__(self, cfg, ctl, captura, sesion):
        import soundfile as sf
        self.cfg, self.ctl, self.cap = cfg, ctl, captura
        self.pausa_fin = float(cfg.get("pausa_fin", 0.7))
        self.sens = float(cfg.get("sensibilidad", 10.0))
        self.max_frase = float(cfg.get("max_frase", 14.0))
        self.mic = sf.SoundFile(str(sesion / "mic.wav"), mode="w", samplerate=SR_MIC, channels=1, subtype="PCM_16")
        self.n = 0                      # muestras escritas (reloj de la sesion)
        self.ruido = []                 # dB de los ultimos cuadros sin voz
        self.previo = []                # 0,3 s antes del comienzo
        self.frase = None               # cuadros de la frase en curso
        self.inicio = 0
        self.silencio = 0
        self.arranque = 0
        self.cuenta = 0
        self.t_nivel = 0.0
        self.niveles = []
        self.hablando = False

    def umbral(self):
        piso = float(np.percentile(self.ruido, 20)) if len(self.ruido) >= 10 else -60.0
        return max(piso + self.sens, -52.0)

    def bucle(self):
        while not self.ctl.fin.is_set():
            try:
                x = self.cap.cola.get(timeout=0.2)
            except queue.Empty:
                continue
            if x is None:
                break
            if self.ctl.t0 is None:
                self.ctl.t0 = time.monotonic() - len(x) / SR_MIC
            self.mic.write(x)
            self.n += len(x)
            self.cuadro(x)
        self.cerrar_frase(forzada=True)
        self.mic.close()

    def cuadro(self, x):
        db = _db(x)
        self.niveles.append(db)
        ahora = time.monotonic()
        if ahora - self.t_nivel >= 0.2:
            evento("nivel", db=round(max(self.niveles), 1), mudo=self.ctl.mic_mudo(), habla=self.hablando)
            self.niveles, self.t_nivel = [], ahora
        mudo = self.ctl.pausado or self.ctl.mic_mudo()
        if mudo:
            if self.frase is not None:
                self.cerrar_frase(forzada=True)  # empezo a sonar la traduccion: lo dicho hasta aca es la frase
            self.previo = []
            self.arranque = 0
            return
        alto = self.umbral()
        if self.frase is None:
            self.previo = (self.previo + [x])[-10:]
            if db > alto:
                self.arranque += 1
            else:
                self.arranque = 0
                self.ruido = (self.ruido + [db])[-120:]
            if self.arranque >= 3:  # 90 ms seguidos de voz
                self.frase = list(self.previo)
                self.inicio = self.n - len(self.frase) * FRAME
                self.silencio = 0
                self.hablando = True
                evento("habla", activa=True)
            return
        self.frase.append(x)
        if db < alto - 4:
            self.silencio += 1
        else:
            self.silencio = 0
        dur = len(self.frase) * FRAME / SR_MIC
        if self.silencio * FRAME / SR_MIC >= self.pausa_fin:
            self.cerrar_frase()
        elif dur >= self.max_frase:
            self.cortar_largo()

    def cortar_largo(self):
        """Frase muy larga sin pausas: se corta en el momento mas callado del ultimo segundo y medio."""
        k = len(self.frase)
        ult = int(1.5 * SR_MIC / FRAME)
        energias = [_db(f) for f in self.frase[k - ult:]]
        corte = k - ult + int(np.argmin(energias)) + 1
        resto = self.frase[corte:]
        self.frase = self.frase[:corte]
        self.cerrar_frase(forzada=True, seguir=True)
        self.frase = resto
        self.inicio = self.n - len(resto) * FRAME
        self.silencio = 0

    def cerrar_frase(self, forzada=False, seguir=False):
        if self.frase is None:
            return
        cuadros = self.frase
        if not forzada:  # se saca el silencio del final (queda 0,15 s)
            cuadros = cuadros[:max(1, len(cuadros) - self.silencio + 5)]
        y = np.concatenate(cuadros) if cuadros else np.zeros(0, np.float32)
        t0 = self.inicio / SR_MIC
        self.frase = None
        self.hablando = seguir
        if not seguir:
            evento("habla", activa=False)
        voz = sum(1 for c in cuadros if _db(c) > self.umbral() - 4) * FRAME / SR_MIC
        if voz < 0.35 or len(y) < 0.4 * SR_MIC:
            return
        self.cuenta += 1
        self.ctl.cola_frases.put(Frase(self.cuenta, t0, t0 + len(y) / SR_MIC, y))


# ---------------------------------------------------------------- la voz de cada persona
class Voz:
    """La muestra de voz de una persona: sale de sus primeras frases claras (o de un archivo) y, una vez completa,
    queda fija para toda la sesion (asi la voz no cambia)."""

    def __init__(self, quien, idioma, sesion, cfg):
        self.quien, self.idioma, self.sesion = quien, idioma, sesion
        self.minimo = float(cfg.get("muestra_min", 1.6))    # con esto ya se puede imitar (provisoria)
        self.completa = float(cfg.get("muestra_seg", 6.0))  # con esto queda fija
        self.reset()

    def reset(self):
        self.partes = []
        self.seg = 0.0
        self.fija = False
        self.prompt = None
        self.ref_wav = None
        self.ref_txt = ""
        self.version = 0
        self.origen = "charla"

    def info(self):
        return {"quien": self.quien, "idioma": self.idioma, "seg": round(self.seg, 1), "lista": self.fija,
                "provisoria": self.prompt is not None and not self.fija, "archivo": str(self.ref_wav or ""),
                "origen": self.origen}

    def agregar(self, y16, texto, conf):
        """Suma una frase a la muestra. Devuelve True si la muestra cambio."""
        if self.fija or conf < 0.45 or len(y16) < 0.8 * SR_MIC or len(texto.split()) < 2:
            return False
        if self.seg >= 12.0:
            return False
        self.partes.append((np.asarray(y16, np.float32), texto))
        self.seg += len(y16) / SR_MIC
        return True

    def armar(self, motor):
        """Arma ref.wav + texto con lo juntado (hasta 12 s) y el pedido de clonado."""
        import soundfile as sf
        if not self.partes:
            return
        trozos, textos, total = [], [], 0.0
        gap = np.zeros(int(0.12 * SR_OUT), np.float32)
        for y16, txt in self.partes:
            y = _a_24k(y16)
            trozos += [y, gap]
            textos.append(txt)
            total += len(y16) / SR_MIC
            if total >= 12.0:
                break
        y = np.concatenate(trozos[:-1])
        f = min(int(0.02 * SR_OUT), len(y) // 4)
        if f > 0:
            y[:f] *= np.linspace(0, 1, f)
            y[-f:] *= np.linspace(1, 0, f)
        pico = float(np.max(np.abs(y))) or 1.0
        y = (y / pico * 0.89).astype(np.float32)
        self.version += 1
        self.ref_wav = self.sesion / f"muestra_{self.quien}_{self.version}.wav"
        sf.write(str(self.ref_wav), y, SR_OUT)
        self.ref_txt = " ".join(textos)
        self.fija = total >= self.completa
        self.prompt = motor.prompt_voz(self.ref_wav, self.ref_txt)
        log(f"Voz {self.quien}: muestra {'completa' if self.fija else 'provisoria'} de {total:.1f} s")
        evento("muestra", **self.info())

    def desde_archivo(self, ruta, motor):
        """Muestra guardada (audio o video): hasta 12 s de habla, transcripta, y queda fija."""
        y = _leer_16k(ruta)
        frames = [y[k * FRAME:(k + 1) * FRAME] for k in range(len(y) // FRAME)]
        dbs = np.array([_db(f) for f in frames]) if frames else np.zeros(0)
        if not len(dbs):
            raise RuntimeError("la muestra está vacía")
        umbral = max(float(np.percentile(dbs, 20)) + 10, -50)
        voz = [f for f, d in zip(frames, dbs) if d > umbral - 6][:int(12 * SR_MIC / FRAME)]
        if len(voz) * FRAME < 2 * SR_MIC:
            raise RuntimeError("la muestra tiene menos de 2 s de habla")
        y = np.concatenate(voz)
        texto, _, conf, _ = motor.transcribir(y, self.idioma)
        if not texto:
            raise RuntimeError("no se entiende lo que dice la muestra")
        self.reset()
        self.partes = [(y, texto)]
        self.seg = len(y) / SR_MIC
        self.completa = min(self.completa, self.seg)
        self.origen = "archivo"
        self.armar(motor)
        self.fija = True
        evento("muestra", **self.info())

    def desde_carpeta(self, d, motor):
        """La muestra ya preparada en la carpeta (Doblar videos -> muestra de voz propia)."""
        import shutil
        self.reset()
        self.version = 1
        self.ref_wav = self.sesion / f"muestra_{self.quien}_1.wav"
        shutil.copyfile(d / "ref.wav", self.ref_wav)
        self.ref_txt = (d / "ref.txt").read_text(encoding="utf-8").strip()
        self.seg = self.completa
        self.fija = True
        self.origen = "carpeta"
        self.prompt = motor.prompt_voz(self.ref_wav, self.ref_txt)
        log(f"Voz {self.quien}: muestra de la carpeta")
        evento("muestra", **self.info())


# ---------------------------------------------------------------- modelos
class Motores:
    def __init__(self, cfg):
        self.cfg = cfg
        self.asr = None
        self.dev = "cpu"
        self.vram = 0.0
        self.tts = None
        self.llm = None
        self.glos = p2.cargar_glosario(cfg) if cfg.get("carpeta_videos") else {}

    def cargar(self):
        if not SIMULAR:
            import torch
            if torch.cuda.is_available():
                self.dev = "cuda"
                self.vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        # 1) Whisper
        evento("estado", fase="cargando", det="Whisper (para escuchar)")
        if not SIMULAR:
            import whisper
            nombre = self.cfg.get("whisper_vivo", self.cfg.get("whisper_control", "turbo"))
            self.asr = whisper.load_model(nombre, device=self.dev, download_root=str(APP_DIR / "modelos" / "whisper"))
        # 2) traductor
        clave = p2.clave_traductor(self.cfg)
        evento("estado", fase="cargando", det=f"el traductor ({clave})")
        if clave == "qwen3-4b":
            if p2.python_traductor() is not None and self.cfg.get("vivo_4bits", True) and self.vram < 22:
                self.llm = p2.LLMAparte(self.cfg, p2.QWEN4B, None)   # en 4 bits: deja lugar para la voz
            else:
                self.llm = p2.LLM(self.cfg)
            if isinstance(self.llm, p2.LLM) and 0 < self.vram < 14:
                evento("aviso", msg="Con esta placa conviene instalar los traductores (Pinokio: 'Instalar "
                                    "traductores'): así Qwen3-4B corre en 4 bits y entra todo junto en la memoria.")
        elif clave == "hy-mt2-7b":
            self.llm = p2.LLMAparte(self.cfg, p2.QWEN4B, "tencent/Hy-MT2-7B")
        else:
            self.llm = p2.LLMAparte(self.cfg, "Qwen/Qwen3.5-9B", None)
        if not SIMULAR:
            if isinstance(self.llm, p2.LLMAparte):
                self.llm._pedir({"op": "cargar", "modelo": self.llm.traduce or self.llm.general})
            else:
                self.llm.cargar()
        # 3) voz
        tam = str(self.cfg.get("tts_vivo", "auto")).lower()
        if tam not in TTS:
            tam = "1.7b" if (self.vram >= 15 or SIMULAR) else "0.6b"
        cfg_tts = dict(self.cfg, tts_modelo=TTS[tam], control_whisper=False)
        if tam != "1.7b":
            cfg_tts["tts_modelo_local"] = None
        evento("estado", fase="cargando", det=f"la voz (Qwen3-TTS {tam.upper()})")
        self.tts = p3.Motor(cfg_tts)
        self.tts.cargar_tts()
        log(f"Modelos listos: Whisper, {clave}, Qwen3-TTS {tam.upper()}"
            + (f" (placa de {self.vram:.0f} GB)" if self.vram else ""))

    # ------------------------------------------------ escuchar
    def transcribir(self, y, idioma=None, previo=None):
        """(texto, idioma, confianza 0-1, prob. de que no haya habla). idioma None: decide entre es y en."""
        if SIMULAR:
            dur = len(y) / SR_MIC
            idioma = idioma or ("es" if int(dur * 10) % 2 == 0 else "en")
            txt = {"es": "Esta es una frase de prueba de {:.1f} segundos.", "en": "This is a test sentence of {:.1f} "
                   "seconds."}[idioma].format(dur)
            return txt, idioma, 0.9, 0.0
        import torch
        import whisper
        fp16 = self.dev == "cuda"
        if idioma is None:
            audio = whisper.pad_or_trim(np.asarray(y, np.float32))
            mel = whisper.log_mel_spectrogram(audio, n_mels=self.asr.dims.n_mels).to(self.asr.device)
            _, probs = self.asr.detect_language(mel)
            pes, pen = float(probs.get("es", 0.0)), float(probs.get("en", 0.0))
            if abs(pes - pen) < 0.25 * max(pes + pen, 1e-6) and previo in ("es", "en"):
                idioma = "en" if previo == "es" else "es"  # dudoso: en una charla se habla de a turnos
            else:
                idioma = "es" if pes >= pen else "en"
        r = self.asr.transcribe(np.asarray(y, np.float32), language=idioma, task="transcribe", fp16=fp16,
                                condition_on_previous_text=False, temperature=(0.0, 0.2, 0.4),
                                initial_prompt=self.prompt_whisper(idioma), verbose=None)
        segs = r.get("segments") or []
        texto = " ".join((r.get("text") or "").split())
        if not segs:
            return texto, idioma, 0.0, 1.0
        alp = float(np.mean([s.get("avg_logprob", -1.0) for s in segs]))
        nsp = float(np.mean([s.get("no_speech_prob", 0.0) for s in segs]))
        del torch
        return texto, idioma, float(np.exp(alp)), nsp

    def prompt_whisper(self, idioma):
        """Los nombres conocidos, para que Whisper los escriba bien."""
        nombres = list(self.glos.get("nombres", []))[:30] if self.glos else []
        return ("Nombres: " + ", ".join(nombres) + ".") if (nombres and idioma == "es") else None

    # ------------------------------------------------ traducir
    def traducir(self, texto, src, dst, historia, terms, contexto):
        L, S = NOMBRE[dst], NOMBRE[src]
        cfg_d = dict(self.cfg, idioma_codigo=dst, idioma_destino=L)
        tb = p2.terminos_de(texto, terms)
        if getattr(self.llm, "especialista", False):
            fondo = [f"Live interpretation of a conversation. About it: {contexto or 'a spoken conversation'}."]
            if tb:
                fondo.append(p2.bloque_terminos(tb, L).strip())
            if historia:
                fondo.append("What was said just before:\n" + "\n".join(f"{h['quien']}: {h['orig']} / {h['trad']}"
                                                                          for h in historia))
            pedido = ("*[Background Information]*\n" + "\n\n".join(fondo) + "\n\n"
                      f"Please translate the following text into {L}, taking the provided background information into "
                      f"consideration. Note that the translation style must strictly conform to [ **natural spoken "
                      f"{L}, concise, first person, as the speaker would say it** ]. Only output the translated result "
                      f"without any additional explanation.\n*[Source Text]*\n{texto}")
            return p2._limpiar(self.llm.traducir(pedido, max_new_tokens=60 + 2 * len(texto)), cfg_d)
        extra = " Use neutral Latin American Spanish." if dst == "es" else ""
        sis = (f"You are a live interpreter. Translate what the speaker just said from {S} into natural, fluent "
               f"spoken {L}, the way they would say it.{extra} Translate everything, faithfully and concisely; keep "
               f"names as usually written in {L}; keep the same terms and form of address as before. No "
               f"explanations, no notes, no quotation marks. Output only the {L} translation.\n"
               f"About the conversation (written in Spanish): {contexto or 'una conversación hablada'}")
        hist = "".join(f"{h['quien']} ({NOMBRE[h['idioma']]}): {h['orig']}\n  -> {h['trad']}\n" for h in historia)
        usuario = ((f"Conversation so far (context only, already translated):\n{hist}\n" if hist else "")
                   + p2.bloque_terminos(tb, L)
                   + f"Translate into {L}:\n<<<FRAGMENTO>>>\n{texto}")
        tr = ""
        for temp in (0.0, 0.3):
            tr = p2._limpiar(self.llm.chat(sis, usuario, max_new_tokens=60 + 2 * len(texto), temperatura=temp), cfg_d)
            if SIMULAR or not p2._problema_traduccion(texto, tr, dst, src):
                break
        return tr

    # ------------------------------------------------ hablar
    def prompt_voz(self, ref_wav, ref_txt):
        return self.tts.prompt(ref_wav, ref_txt) if not SIMULAR else "simulado"

    def hablar(self, texto, idioma, voz, semilla):
        """La traduccion dicha con la voz de la muestra. (audio 24 kHz, parecido o None)."""
        motor = self.tts
        para_voz = p2.texto_para_voz(texto, idioma, self.glos) if self.glos else texto
        h, umbral, _ = motor.voz_ref(voz.ref_wav) if not SIMULAR else (None, None, None)
        mejor = None
        est = p3.estimar_duracion(para_voz)
        for intento in range(int(self.cfg.get("intentos_vivo", 2))):
            y, sr = motor.generar(para_voz, voz.prompt, semilla + intento, idioma=NOMBRE[idioma])
            y = p3.recortar_silencios(np.asarray(y, np.float32), sr) if len(y) else y
            if sr != SR_OUT and len(y):
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=SR_OUT).astype(np.float32)
            dur = len(y) / SR_OUT
            par = motor.parecido(motor.huella(y, SR_OUT), h)
            malo = dur < est * 0.4 or dur > est * 2.3 + 1.0 or (par is not None and umbral is not None and par < umbral)
            score = (2.0 if malo else 0.0) - (par or 0.0)
            if mejor is None or score < mejor[0]:
                mejor = (score, y, par)
            if not malo:
                break
        return mejor[1], mejor[2]


# ---------------------------------------------------------------- la sesion
class Sesion:
    def __init__(self, cfg):
        self.cfg = cfg
        self.modo = "conversacion" if cfg.get("modo") == "conversacion" else "practica"
        self.dir = Path(cfg.get("sesion_dir") or (Path(cfg["carpeta_videos"]) / "salida" / "en-vivo" /
                                                   datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")))
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "clips").mkdir(exist_ok=True)
        self.ctl = Control(cfg)
        self.motores = Motores(cfg)
        self.reg = Regulador()
        self.frases = {}        # n -> dict (lo que se muestra y lo que va a las pistas)
        self.historia = []
        if self.modo == "practica":
            src, dst = (cfg.get("direccion") or "es-en").split("-")
            self.direccion = (src, dst)
            self.voces = {"V": Voz("V", src, self.dir, cfg)}
        else:
            self.direccion = None
            self.voces = {"A": Voz("A", "es", self.dir, cfg), "B": Voz("B", "en", self.dir, cfg)}
        self.terms = {}
        self.captura = None
        self.seg = None

    # ------------------------------------------------ terminos de la carpeta (los mismos que el doblaje)
    def cargar_terminos(self):
        if not self.cfg.get("carpeta_videos"):
            return
        glos = self.motores.glos
        es_en = p2.cargar_terminos(self.cfg, "en", glos)
        en_es = {v["tr"]: {"tr": k, "nombre": v.get("nombre"), "fijo": v.get("fijo")} for k, v in es_en.items()}
        en_es.update(p2.cargar_terminos(self.cfg, "es", glos))
        self.terms = {("es", "en"): es_en, ("en", "es"): en_es}
        n = len(es_en)
        if n:
            log(f"{n} término(s) de la carpeta para traducir siempre igual")

    def preparar_voces(self):
        muestras = self.cfg.get("muestras") or {}
        for q, voz in self.voces.items():
            ruta = muestras.get(q)
            try:
                if ruta and Path(ruta).exists():
                    evento("estado", fase="cargando", det=f"la muestra de voz {q}")
                    voz.desde_archivo(ruta, self.motores)
                elif q == "V" and self.cfg.get("muestra_carpeta"):
                    d = Path(self.cfg["muestra_carpeta"])
                    if (d / "ref.wav").exists() and (d / "ref.txt").exists():
                        voz.desde_carpeta(d, self.motores)
            except Exception as e:
                log_error(f"muestra de voz {q}")
                evento("aviso", msg=f"No pude usar la muestra de voz {q} ({e}): la tomo de la charla")
            evento("muestra", **voz.info())

    # ------------------------------------------------ hilos
    def ordenes(self):
        for linea in sys.stdin:
            try:
                o = json.loads(linea)
            except Exception:
                continue
            op = o.get("op")
            if op == "pausa":
                self.ctl.pausado = True
                evento("estado", fase="pausa", det="")
            elif op == "seguir":
                self.ctl.pausado = False
                evento("estado", fase="escuchando", det="")
            elif op == "silenciar":
                self.ctl.silenciar = bool(o.get("valor", True))
                log("Micrófono " + ("en silencio mientras suena la traducción" if self.ctl.silenciar
                                    else "siempre abierto (usá auriculares)"))
            elif op == "repetir":
                f = self.frases.get(int(o.get("id", 0)))
                if f and f.get("clip"):
                    log(f"Repito la frase {f['n']}" + (" más lento" if o.get("lento") else ""))
                    self.ctl.cola_sonar.put({"repetir": True, "clip": f["clip"], "lento": bool(o.get("lento")),
                                             "n": f["n"]})
            elif op == "muestra_reset":
                v = self.voces.get(o.get("quien"))
                if v:
                    v.reset()
                    evento("muestra", **v.info())
                    log(f"Voz {v.quien}: se vuelve a tomar la muestra con lo próximo que diga")
            elif op == "detener":
                self.ctl.fin.set()
                break
        else:
            self.ctl.fin.set()  # la interfaz se cerro

    def sonar(self):
        """Reproduce las traducciones en orden. Mientras suena, el microfono no escucha (si esta activado)."""
        sd = None
        if not SIN_AUDIO:
            try:
                import sounddevice as sd
            except Exception:
                sd = None
                evento("aviso", msg="Falta sounddevice: no puedo reproducir (reiniciá la app desde Pinokio)")
        salida = self.cfg.get("salida")
        salida = None if salida in (None, "", "auto") else salida
        while True:
            try:
                item = self.ctl.cola_sonar.get(timeout=0.2)
            except queue.Empty:
                if self.ctl.fin.is_set() and self.trabajo_listo.is_set():
                    break
                continue
            if item is None:
                break
            y = item["clip_y"] if "clip_y" in item else _leer_wav(item["clip"])
            if item.get("lento"):
                y = _mas_lento(y)
            self.ctl.sonando = True
            if not item.get("repetir"):
                t_sonar = self.ctl.ahora()
                f = self.frases.get(item["n"])
                if f is not None:
                    f["t_sonar"] = round(t_sonar, 3)
                    f["demora"] = round(time.monotonic() - item["fin_mono"], 2)
                    evento("sonando", id=item["n"], demora=f["demora"])
            try:
                if sd is not None:
                    try:
                        sd.play(y, SR_OUT, device=salida)
                    except Exception:
                        # algunos dispositivos no aceptan 24 kHz: se convierte a su frecuencia
                        sr_dev = int(sd.query_devices(salida, "output").get("default_samplerate") or 48000)
                        import soxr
                        sd.play(soxr.resample(y, SR_OUT, sr_dev).astype(np.float32), sr_dev, device=salida)
                    sd.wait()
                else:
                    time.sleep(len(y) / SR_OUT)
            except Exception as e:
                evento("aviso", msg=f"No pude reproducir el audio: {e}")
                time.sleep(len(y) / SR_OUT)
            self.ctl.fin_sonido = time.monotonic()
            self.ctl.sonando = False

    def trabajar(self):
        """Por cada frase: escuchar, traducir, decir. De a una, en orden."""
        t_reg = 0.0
        while True:
            try:
                fr = self.ctl.cola_frases.get(timeout=0.2)
            except queue.Empty:
                if self.ctl.fin.is_set() and self.seg_listo.is_set():
                    break
                continue
            self.reg.paso()
            if time.monotonic() - t_reg > 2:
                evento("regulador", texto=self.reg.texto(), ciclo=round(self.reg.ciclo, 2))
                t_reg = time.monotonic()
            try:
                self.procesar(fr)
            except Exception as e:
                log_error(f"frase {fr.n}")
                evento("aviso", msg=f"Una frase no se pudo traducir: {e}")
            if not self.ctl.pausado and not self.ctl.fin.is_set():
                evento("estado", fase="escuchando", det="")
        self.trabajo_listo.set()

    def procesar(self, fr):
        evento("estado", fase="escuchando_frase", det="")
        if self.modo == "practica":
            src, dst = self.direccion
            texto, idioma, conf, nsp = self.motores.transcribir(fr.audio, src)
        else:
            texto, idioma, conf, nsp = self.motores.transcribir(fr.audio, None, self.ctl.ultimo_idioma)
            src = idioma
            dst = "en" if src == "es" else "es"
        bajo = texto.lower().strip(" .¡!¿?")
        ruido = (not texto or len(normalizar_palabras(texto)) == 0
                 or any(a in texto.lower() for a in ALUCINACIONES)
                 or (nsp > 0.6 and conf < 0.5)
                 or (bajo in ("gracias", "thank you", "thanks", "you") and nsp > 0.3))  # lo que Whisper "oye" en el ruido
        if ruido:
            log(f"(descarto un ruido: \"{texto}\")")
            return
        self.ctl.ultimo_idioma = src
        quien = "V" if self.modo == "practica" else ("A" if src == "es" else "B")
        voz = self.voces[quien]
        if voz.agregar(fr.audio, texto, conf):
            if voz.prompt is None and voz.seg >= voz.minimo or voz.seg >= voz.completa:
                evento("estado", fase="muestra", det=f"armando la muestra de voz {quien}")
                voz.armar(self.motores)
            else:
                evento("muestra", **voz.info())
        evento("estado", fase="traduciendo", det=quien)
        terms = self.terms.get((src, dst), {})
        tr = self.motores.traducir(texto, src, dst, self.historia[-4:], terms, self.cfg.get("contexto", ""))
        hora = time.strftime("%H:%M:%S")
        f = {"n": fr.n, "quien": quien, "idioma": src, "destino": dst, "orig": texto, "trad": tr, "t0": round(fr.t0, 3),
             "t1": round(fr.t1, 3), "hora": hora, "clip": None, "t_sonar": None, "demora": None, "parecido": None,
             "sin_voz": False}
        self.frases[fr.n] = f
        self.historia.append({"quien": quien, "idioma": src, "orig": texto, "trad": tr})
        evento("frase", **{k: f[k] for k in ("n", "quien", "idioma", "destino", "orig", "trad", "hora")})
        self.transcripcion(f)
        if voz.prompt is None:
            f["sin_voz"] = True
            evento("frase_voz", id=fr.n, sin_voz=True, motivo="todavía no hay muestra de su voz")
            return
        evento("estado", fase="hablando", det=quien)
        y, par = self.motores.hablar(tr, dst, voz, int(self.cfg.get("semilla", 1234)) + fr.n * 10)
        if y is None or not len(y):
            f["sin_voz"] = True
            evento("frase_voz", id=fr.n, sin_voz=True, motivo="no salió la voz")
            return
        import soundfile as sf
        clip = self.dir / "clips" / f"f{fr.n:04d}.wav"
        sf.write(str(clip), y, SR_OUT, subtype="PCM_16")
        f["clip"], f["parecido"] = str(clip), (None if par is None else round(par, 3))
        evento("frase_voz", id=fr.n, sin_voz=False, parecido=f["parecido"], dur=round(len(y) / SR_OUT, 2))
        self.ctl.cola_sonar.put({"n": fr.n, "clip": str(clip), "clip_y": y, "fin_mono": fr.fin_mono})

    def transcripcion(self, f):
        nombre = {"A": "Persona A", "B": "Persona B", "V": "Vos"}[f["quien"]]
        with open(self.dir / "transcripcion.txt", "a", encoding="utf-8") as fh:
            fh.write(f"[{f['hora']}] {nombre} ({f['idioma'].upper()}): {f['orig']}\n"
                     f"           → ({f['destino'].upper()}): {f['trad']}\n\n")

    # ------------------------------------------------ correr
    def correr(self):
        evento("estado", fase="cargando", det="los modelos")
        self.motores.cargar()
        self.cargar_terminos()
        self.preparar_voces()
        self.trabajo_listo = threading.Event()
        self.seg_listo = threading.Event()
        threading.Thread(target=self.ordenes, daemon=True, name="ordenes").start()
        hs = threading.Thread(target=self.sonar, daemon=True, name="sonar")
        ht = threading.Thread(target=self.trabajar, daemon=True, name="trabajo")
        hs.start()
        ht.start()
        self.captura = Captura(self.cfg, self.ctl)
        self.captura.iniciar()
        self.seg = Segmentador(self.cfg, self.ctl, self.captura, self.dir)
        evento("estado", fase="escuchando", det="", sesion=str(self.dir))
        log(f"Escuchando ({'práctica' if self.modo == 'practica' else 'conversación'}). Sesión: {self.dir}")
        try:
            self.seg.bucle()
        finally:
            self.captura.cerrar()
            self.seg_listo.set()
        self.ctl.fin.set()
        evento("estado", fase="terminando", det="terminando las frases que faltan")
        ht.join(timeout=120)
        self.ctl.cola_sonar.put(None)
        hs.join(timeout=60)
        if self.cfg.get("grabar", True):
            evento("estado", fase="guardando", det="armando las pistas MP3")
            try:
                pistas = armar_pistas(self, self.cfg.get("pistas"))
                evento("pistas", archivos=[str(p) for p in pistas], carpeta=str(self.dir))
            except Exception:
                log_error("armar las pistas")
                evento("aviso", msg="No pude armar las pistas (el detalle está en el registro)")
        escribir_json(self.dir / "sesion.json", {"modo": self.modo, "frases": list(self.frases.values()),
                                                 "muestras": {q: v.info() for q, v in self.voces.items()}})
        evento("estado", fase="listo", det="", sesion=str(self.dir))
        log(f"Sesión terminada: {self.dir}")


# ---------------------------------------------------------------- pistas
def _leer_wav(p):
    import soundfile as sf
    y, sr = sf.read(str(p), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR_OUT:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_OUT).astype(np.float32)
    return y


def _mas_lento(y, factor=0.8):
    import tempfile

    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a.wav", Path(td) / "b.wav"
        sf.write(str(a), y, SR_OUT)
        ffmpeg("-i", a, "-filter:a", f"atempo={factor}", b)
        z, _ = sf.read(str(b), dtype="float32")
    return z


def pistas_de(modo, sel=None, direccion=("es", "en")):
    """Las pistas posibles de cada modo: id -> (nombre de archivo, descripcion)."""
    if modo == "practica":
        dst = direccion[1].upper()
        todas = {"orig_V": ("original.mp3", "Tu voz original"),
                 "trad_V": (f"traduccion_{dst}.mp3", f"Traducción ({dst}) con tu voz"),
                 "mezcla": ("ensayo_completo.mp3", "Todo junto")}
    else:
        todas = {"orig_A": ("original_A.mp3", "Original · Persona A"),
                 "orig_B": ("original_B.mp3", "Original · Persona B"),
                 "trad_A": ("traduccion_EN_voz_A.mp3", "Traducción al inglés · voz de A"),
                 "trad_B": ("traduccion_ES_voz_B.mp3", "Traducción al castellano · voz de B"),
                 "mezcla": ("charla_completa.mp3", "Charla completa")}
    if sel:
        todas = {k: v for k, v in todas.items() if k in sel}
    return todas


def armar_pistas(ses, sel=None):
    """Una pista por persona y por idioma, todas del mismo largo y sincronizadas (24 kHz -> MP3)."""
    import soundfile as sf
    try:
        import soxr
    except Exception:
        soxr = None
    pistas = pistas_de(ses.modo, sel, ses.direccion or ("es", "en"))
    if not pistas:
        return []
    mic_p = ses.dir / "mic.wav"
    info = sf.info(str(mic_p))
    dur_mic = info.frames / info.samplerate
    frases = [f for f in ses.frases.values()]
    clips = [(f, _leer_wav(f["clip"])) for f in frases if f.get("clip") and f.get("t_sonar") is not None]
    dur = max([dur_mic] + [f["t_sonar"] + len(y) / SR_OUT for f, y in clips]) + 0.5
    n_total = int(dur * SR_OUT)
    hechas = []
    paso = 10 * SR_OUT
    for pid, (nombre, _) in pistas.items():
        tipo, quien = (pid.split("_") + [None])[:2]
        wav = ses.dir / (Path(nombre).stem + ".wav")
        intervalos = [(f["t0"] - 0.15, f["t1"] + 0.15) for f in frases if tipo == "orig" and f["quien"] == quien]
        mis_clips = [(f, y) for f, y in clips if tipo == "mezcla" or (tipo == "trad" and f["quien"] == quien)]
        rs = soxr.ResampleStream(SR_MIC, SR_OUT, 1, dtype="float32") if soxr else None
        with sf.SoundFile(str(mic_p)) as mic, sf.SoundFile(str(wav), mode="w", samplerate=SR_OUT, channels=1,
                                                             subtype="PCM_16") as out:
            pend = np.zeros(0, np.float32)
            eof = False
            i0 = 0
            while i0 < n_total:
                n = min(paso, n_total - i0)
                buf = np.zeros(n, np.float32)
                if tipo in ("orig", "mezcla"):
                    # mic a 24 kHz, en orden (sin cortes entre tramos)
                    while len(pend) < n:
                        x = np.zeros(0, np.float32) if eof else mic.read(SR_MIC, dtype="float32")
                        if len(x) == 0:
                            if rs is not None and not eof:
                                pend = np.concatenate([pend, rs.resample_chunk(np.zeros(0, np.float32), last=True)
                                                       .astype(np.float32)])
                            eof = True
                            if len(pend) < n:
                                pend = np.concatenate([pend, np.zeros(n - len(pend), np.float32)])
                            break
                        if x.ndim > 1:
                            x = x.mean(1)
                        z = rs.resample_chunk(x) if rs is not None else np.interp(
                            np.arange(int(len(x) * SR_OUT / SR_MIC)) * SR_MIC / SR_OUT, np.arange(len(x)), x)
                        pend = np.concatenate([pend, z.astype(np.float32)])
                    m = pend[:n]
                    pend = pend[n:]
                    if tipo == "orig":
                        t = (i0 + np.arange(n)) / SR_OUT
                        mask = np.zeros(n, np.float32)
                        for a, b in intervalos:
                            mask[(t >= a) & (t < b)] = 1.0
                        m = m * mask
                    buf += m
                for f, y in mis_clips:
                    a = int(round(f["t_sonar"] * SR_OUT))
                    b = a + len(y)
                    if b <= i0 or a >= i0 + n:
                        continue
                    s0, s1 = max(a, i0), min(b, i0 + n)
                    buf[s0 - i0:s1 - i0] += y[s0 - a:s1 - a]
                pico = float(np.max(np.abs(buf))) if len(buf) else 0.0
                if pico > 0.99:
                    buf *= 0.99 / pico
                out.write(buf)
                i0 += n
        mp3 = ses.dir / nombre
        try:
            ffmpeg("-i", wav, "-c:a", "libmp3lame", "-b:a", "192k", "-metadata", f"title={Path(nombre).stem}", mp3)
        except RuntimeError:
            mp3 = mp3.with_suffix(".m4a")
            ffmpeg("-i", wav, "-c:a", "aac", "-b:a", "192k", mp3)
        wav.unlink(missing_ok=True)
        hechas.append(mp3)
        log(f"  Pista: {mp3.name}")
    return hechas


# ---------------------------------------------------------------- principal
def main():
    cfg = cargar_config()
    if cfg.get("carpeta_videos"):
        Log.iniciar(carpeta_proceso(cfg) / "log_en_vivo.txt")
    log("=" * 70)
    log("TRADUCCION EN VIVO")
    try:
        Sesion(cfg).correr()
    except Exception as e:
        log_error("traduccion en vivo")
        evento("error", msg=str(e))
        evento("estado", fase="error", det=str(e))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
