"""Interfaz del Traductor de videos (Pinokio), con el estilo de Retimorph. Tres pestañas:

- Doblar videos: carpeta, idioma y voz; corre los pasos 1 -> 2 -> 3 sin API key, con progreso por video, pausa y
  reanudacion.
- Texto a voz: lo que escribas o cargues, dicho con tu voz clonada.
- En vivo: traduccion castellano <-> ingles en el momento (en_vivo.py), en modo practica o conversacion.

Se sirve en castellano en / y en ingles en /en/ (el selector ES / EN de arriba): son dos interfaces iguales que
comparten el mismo estado (un trabajo empezado en una se ve en la otra).
"""
import html
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import gradio as gr

from canto import motor_instalado
from comun import APP_DIR, EXT_AUDIO, EXT_MEDIOS, IDIOMAS, archivo_traduccion, slug_de
from regulador import Supervisor, placa

AJUSTES_UI = APP_DIR / "ui_ajustes.json"
VOZ_VIDEO, VOZ_MUESTRA = "La voz original de cada video o audio", "Una muestra de voz propia"
ORIGENES = [("Detectar automáticamente", "auto"), ("Español", "es"), ("Inglés", "en"), ("Alemán", "de"),
            ("Ruso", "ru"), ("Francés", "fr"), ("Italiano", "it"), ("Portugués", "pt")]
IDIOMAS_TEXTO = [("Detectar solo", "auto")] + ORIGENES[1:]
TRADUCTORES = [("Qwen3-4B: rápido, el de siempre", "qwen3-4b"),
               ("Qwen3.5-9B: más inteligente (corrige, traduce y adapta letras)", "qwen3.5-9b"),
               ("Hy-MT2-7B: especialista en traducir", "hy-mt2-7b")]
TRADUCTORES_VIVO = [("Qwen3-4B: rápido (recomendado en vivo)", "qwen3-4b"),
                    ("Hy-MT2-7B: especialista en traducir", "hy-mt2-7b"),
                    ("Qwen3.5-9B: más inteligente", "qwen3.5-9b")]
PISTA_TRAD = {"qwen3-4b": "El más rápido: es el que menos demora suma. Es el mismo que usa Doblar videos por defecto.",
              "hy-mt2-7b": "Hecho solo para traducir: más fiel, pero suma algo de demora en cada frase.",
              "qwen3.5-9b": "Entiende mejor el contexto, pero es el más lento: la demora puede pasar los 3 segundos."}
EXTS_TXT = ".mp4, .mov, .mkv, .mp3, .wav, .m4a…"
PASOS = {
    1: ("paso1_preparar.py", "Preparar", "separa la voz y transcribe"),
    2: ("paso2_traducir.py", "Traducir", "corrige y traduce con el modelo local"),
    3: ("paso3_doblar.py", "Doblar", "voz clonada, mezcla y video final"),
}
PESO = {1: 0.3, 2: 0.2, 3: 0.5}

_proc = None
_ocupado = threading.Lock()
_candado = threading.Lock()  # pausas del regulador y del boton Pausar, de a una
RUN = {"activo": False, "pausado": False, "detener": False, "pasos": [], "inicio": 0.0, "pausa_acum": 0.0,
       "pausa_desde": None, "prog": {}, "estado": "", "paso": None, "carpeta": "", "cod": "en", "msg": None}

# ---------------------------------------------------------------- idioma de la interfaz
EN = {
    # cabecera y pestañas
    "Traductor de videos": "Video Translator",
    "Doblar videos": "Dub videos", "Texto a voz": "Text to voice", "En vivo": "Live", "NUEVO": "NEW",
    "Idioma de la interfaz": "Interface language", "Cerrar la app": "Close the app",
    # doblar
    "Doblar videos y audios": "Dub videos and audio",
    "Traducí y doblá al inglés, alemán, ruso o castellano con la voz de quien habla. Todo corre en tu compu, sin "
    "cuentas ni API key.": "Translate and dub into English, German, Russian or Spanish with the speaker's own voice. "
                           "Everything runs on your computer, no accounts or API keys.",
    "Carpeta con los videos o audios": "Folder with the videos or audio files", "Elegir…": "Choose…",
    "Idioma del doblaje": "Dubbing language", "Voz": "Voice",
    "Inglés": "English", "Alemán": "German", "Ruso": "Russian", "Castellano": "Spanish", "Español": "Spanish",
    "Francés": "French", "Italiano": "Italian", "Portugués": "Portuguese",
    "Detectar automáticamente": "Detect automatically", "Detectar solo": "Detect automatically",
    VOZ_VIDEO: "The original voice of each video or audio", VOZ_MUESTRA: "A voice sample of your own",
    "Muestra de voz": "Voice sample",
    "Cantar las canciones: detecta las partes cantadas y las canta en el idioma del doblaje, con la misma melodía":
        "Sing the songs: finds the sung parts and sings them in the dubbing language, to the same melody",
    "Para usarlo, en Pinokio tocá 'Instalar canto' (una sola vez).":
        "To use it, click 'Install singing' in Pinokio (once).",
    "Opciones avanzadas": "Advanced options",
    "Idioma en que hablan los videos o audios originales": "Language spoken in the original videos or audio",
    "De qué trata (ayuda a traducir mejor: quién habla y de qué)": "What it is about (helps the translation: who "
                                                                    "speaks and about what)",
    "Ej.: una cocinera cuenta en primera persona las recetas de su pueblo. Se guarda para esta carpeta.":
        "E.g.: a cook tells the recipes of her village in the first person. Saved for this folder.",
    "Afinar el canto con autotune (solo si falta el conversor de voz cantada)":
        "Tune the singing with autotune (only if the singing voice converter is missing)",
    "Traductor": "Translator",
    "Los dos nuevos se instalan una vez desde Pinokio ('Instalar traductores'). Al cambiar de traductor se rehacen "
    "las traducciones automáticas; las revisadas no se tocan.":
        "The two new ones are installed once from Pinokio ('Install translators'). Changing the translator redoes the "
        "automatic translations; reviewed ones are kept.",
    "Rehacer las traducciones automáticas (las revisadas no se tocan)":
        "Redo the automatic translations (reviewed ones are kept)",
    "Los nombres y términos de cada carpeta se guardan en _proceso/terminos_XX.json y se traducen siempre igual "
    "(también en vivo). Podés corregirlos ahí.":
        "Each folder's names and terms are saved in _proceso/terminos_XX.json and always translated the same way "
        "(live too). You can fix them there.",
    "▶  Hacer todo": "▶  Do everything", "Solo preparar": "Prepare only", "Solo traducir": "Translate only",
    "Solo doblar": "Dub only", "⏸ Pausar": "⏸ Pause", "▶ Continuar": "▶ Resume", "⏹ Detener": "⏹ Stop",
    "Abrir la carpeta de resultados": "Open the results folder", "Progreso": "Progress",
    "Actualizar el progreso": "Refresh progress", "Detalle técnico": "Technical details",
    # textos del progreso
    "Elegí la carpeta donde están los videos o audios para empezar.":
        "Choose the folder with the videos or audio files to start.",
    "No hay videos ni audios en esta carpeta": "There are no videos or audio files in this folder",
    "Trabajando": "Working", "En pausa": "Paused", "Terminado": "Finished", "Detenido": "Stopped",
    "Con errores": "With errors", "{h} de {n} listos": "{h} of {n} done", "faltan ~{t}": "~{t} left",
    "Preparar": "Prepare", "Traducir": "Translate", "Doblar": "Dub", "(a revisar)": "(to review)",
    "audio": "audio", "video": "video", "En pausa: ": "Paused: ", "Partes cantadas que encontró": "Sung parts found",
    "Regulador de intensidad: frena un poco si la placa o el procesador se acercan al límite, para que la PC no se "
    "apague": "Intensity regulator: slows down a little when the GPU or CPU get close to their limit, so the PC "
              "does not shut down",
    "Preparando la muestra de voz…": "Preparing the voice sample…",
    "Paso {p} de 3, {n}: {d}": "Step {p} of 3, {n}: {d}",
    "separa la voz y transcribe": "separates the voice and transcribes",
    "corrige y traduce con el modelo local": "corrects and translates with the local model",
    "voz clonada, mezcla y video final": "cloned voice, mix and final video",
    "Detenido. Tocá 'Hacer todo' para seguir desde donde quedó.": "Stopped. Click 'Do everything' to continue "
                                                                  "where it left off.",
    "El paso «{t}» terminó con errores. El detalle está abajo y en _proceso/log.txt.":
        "The step «{t}» finished with errors. Details below and in _proceso/log.txt.",
    "¡Listo! Los resultados están en la carpeta 'salida'.": "Done! The results are in the 'salida' folder.",
    "Listo.": "Done.", "Muestra de voz": "Voice sample",
    # errores y avisos
    "Elegí primero la carpeta donde están los videos o audios.": "First choose the folder with the videos or audio.",
    "En esa carpeta no hay videos ni audios ({x}).": "That folder has no videos or audio files ({x}).",
    "Elegiste usar una muestra de voz propia: subí un audio o video con la voz (10-30 s).":
        "You chose your own voice sample: upload an audio or video with the voice (10-30 s).",
    "Para usar {t}, en Pinokio tocá 'Instalar traductores' (una sola vez), o elegí Qwen3-4B en Opciones avanzadas.":
        "To use {t}, click 'Install translators' in Pinokio (once), or choose Qwen3-4B in Advanced options.",
    "Ya hay un proceso corriendo. Esperá a que termine, o tocá Detener.":
        "Something is already running. Wait for it to finish, or click Stop.",
    "La traducción en vivo está funcionando: detenela antes de doblar.":
        "Live translation is running: stop it before dubbing.",
    "No hay nada corriendo para pausar.": "There is nothing running to pause.",
    "En pausa: la placa de video y el procesador quedan libres. La memoria sigue reservada; si necesitás liberarla "
    "toda, usá Detener (después 'Hacer todo' sigue donde quedó).":
        "Paused: the GPU and CPU are free. Memory stays reserved; to free it all use Stop (then 'Do everything' "
        "continues where it left off).",
    "No pude abrir el selector de carpetas: pegá la ruta en el cuadro.":
        "I could not open the folder picker: paste the path in the box.",
    "Todavía no hay nada terminado (la carpeta 'salida' se crea al doblar).":
        "Nothing is finished yet (the 'salida' folder is created when dubbing).",
    # texto a voz
    "Texto para tu voz": "Text for your voice",
    "Escribí, pegá o cargá un texto y lo dice tu voz clonada. Sale un MP3 en la carpeta salida/textos.":
        "Write, paste or load a text and your cloned voice says it. An MP3 is saved in the salida/textos folder.",
    "Texto": "Text",
    "Escribí acá lo que querés que diga tu voz. Dejá una línea en blanco entre párrafos para que haga una pausa más "
    "larga.": "Write here what you want your voice to say. Leave a blank line between paragraphs for a longer pause.",
    "O cargá un archivo (.txt, .docx, .md, .srt)": "Or load a file (.txt, .docx, .md, .srt)",
    "Idioma en que está escrito": "Language it is written in",
    "Usa la muestra de voz de la carpeta elegida en Doblar videos (punto 3).":
        "Uses the voice sample of the folder chosen in Dub videos (step 3).",
    "Generar audio con mi voz": "Generate audio with my voice", "Resultado": "Result",
    "Escribí, pegá o cargá el texto que querés que diga tu voz.": "Write, paste or load the text for your voice.",
    "Elegí primero una carpeta: ahí se guarda tu muestra de voz y el audio que sale.":
        "First choose a folder: your voice sample and the resulting audio are saved there.",
    "Falta tu muestra de voz: en Doblar videos, punto 3 (Voz), elegí 'Una muestra de voz propia' y subí 10-30 s de "
    "vos hablando.": "Your voice sample is missing: in Dub videos, step 3 (Voice), choose 'A voice sample of your "
                     "own' and upload 10-30 s of you speaking.",
    "Preparando tu muestra de voz": "Preparing your voice sample", "Diciendo el texto con tu voz": "Saying the text "
                                                                                                   "with your voice",
    "Detenido.": "Stopped.",
    "Terminó con errores: el detalle está en 'Detalle técnico' y en _proceso/log.txt.":
        "Finished with errors: details in 'Technical details' and in _proceso/log.txt.",
    "Listo: **{f}**, en salida/textos.": "Done: **{f}**, in salida/textos.",
    " Ojo: {n} frase(s) no salieron del todo claras: escuchalas; si alguna está mal, cambiale algo y generá de nuevo "
    "(solo se rehacen las que cambian).": " Note: {n} sentence(s) did not come out fully clear: listen to them; if "
                                         "one is wrong, change something and generate again (only the changed ones "
                                         "are redone).",
    "No pude leer el archivo: {e}": "I could not read the file: {e}",
    # en vivo
    "Traducción en vivo": "Live translation",
    "Castellano ↔ inglés, de ida y vuelta, con la voz de cada persona. Todo corre en tu compu, sin cuentas ni API "
    "key.": "Spanish ↔ English, both ways, with each person's own voice. Everything runs on your computer, no "
            "accounts or API keys.",
    "Carpeta de trabajo": "Working folder",
    "Ahí se guardan las grabaciones (salida/en-vivo) y de ahí salen los términos fijos y el glosario.":
        "Recordings are saved there (salida/en-vivo), and its fixed terms and glossary are used.",
    "Modo": "Mode", "Práctica · 1 persona": "Practice · 1 person", "Conversación · 2 personas": "Conversation · 2 "
                                                                                                "people",
    "Hablás en un idioma y escuchás la traducción con tu propia voz. Sirve para ensayar un discurso y oír cómo se "
    "pronuncia.": "You speak in one language and hear the translation in your own voice. Good for rehearsing a "
                  "speech and hearing how it is pronounced.",
    "El idioma dice quién habla: lo que se dice en castellano sale en inglés con la voz de A, y lo que se dice en "
    "inglés sale en castellano con la voz de B. Hablen de a turnos.":
        "The language tells who is speaking: what is said in Spanish comes out in English with A's voice, and what is "
        "said in English comes out in Spanish with B's voice. Take turns.",
    "Dirección": "Direction", "Castellano → Inglés": "Spanish → English", "Inglés → Castellano": "English → Spanish",
    "Traductor IA": "AI translator", "corre en tu compu": "runs on your computer", "Modelo": "Model",
    "Qwen3-4B: rápido (recomendado en vivo)": "Qwen3-4B: fast (recommended live)",
    "Hy-MT2-7B: especialista en traducir": "Hy-MT2-7B: translation specialist",
    "Qwen3.5-9B: más inteligente": "Qwen3.5-9B: smartest",
    "Qwen3-4B: rápido, el de siempre": "Qwen3-4B: fast, the usual one",
    "Qwen3.5-9B: más inteligente (corrige, traduce y adapta letras)":
        "Qwen3.5-9B: smartest (corrects, translates and adapts lyrics)",
    PISTA_TRAD["qwen3-4b"]: "The fastest: it adds the least delay. It is the same one Dub videos uses by default.",
    PISTA_TRAD["hy-mt2-7b"]: "Made only for translating: more faithful, but adds some delay to each sentence.",
    PISTA_TRAD["qwen3.5-9b"]: "Understands context best, but it is the slowest: the delay can go over 3 seconds.",
    "De qué trata (opcional, ayuda con nombres y términos)": "What it is about (optional, helps with names and terms)",
    "Ej.: reunión con un cliente sobre el plano y los plazos de una obra":
        "E.g.: meeting with a client about the plans and schedule of a building project",
    "Voces clonadas": "Cloned voices", "tomadas de la misma charla": "taken from the same conversation",
    "Volver a tomar A": "Retake A", "Volver a tomar B": "Retake B", "Volver a tomar la muestra": "Retake the sample",
    "Usar muestras guardadas": "Use saved samples",
    "Muestra de la persona A (o la tuya, en práctica)": "Sample of person A (or yours, in practice)",
    "Muestra de la persona B": "Sample of person B",
    "Usar la muestra de voz de la carpeta (práctica)": "Use the folder's voice sample (practice)",
    "Si no cargás nada, toma los primeros segundos limpios de cada persona. Avisale a la otra persona que su voz se "
    "clona.": "If you load nothing, it takes the first clean seconds of each person. Tell the other person their "
              "voice is being cloned.",
    "Micrófono": "Microphone", "Entrada de audio": "Audio input", "Salida de audio": "Audio output",
    "Predeterminado del sistema": "System default",
    "Silenciar el micrófono mientras suena la traducción": "Mute the microphone while the translation plays",
    "Activado: evita el loop si usás parlantes, pero mientras suena la traducción nadie puede interrumpir. "
    "Desactivado: micrófono siempre abierto, usalo solo con auriculares.":
        "On: avoids the loop when using speakers, but nobody can interrupt while the translation plays. Off: "
        "microphone always open, use it only with headphones.",
    "Grabación en pistas MP3": "Recording in MP3 tracks", "Grabar la charla": "Record the conversation",
    "Pistas": "Tracks", "Cada pista sale como un MP3 aparte, todas sincronizadas.":
        "Each track is a separate MP3, all in sync.",
    "Original · Persona A": "Original · Person A", "Original · Persona B": "Original · Person B",
    "Traducción al inglés · voz de A": "English translation · A's voice",
    "Traducción al castellano · voz de B": "Spanish translation · B's voice",
    "Charla completa": "Whole conversation", "Tu voz original": "Your original voice",
    "Traducción con tu voz": "Translation in your voice", "Todo junto": "Everything together",
    "Voz en vivo": "Live voice", "Automática (según la placa)": "Automatic (depends on the GPU)",
    "Mejor parecido (Qwen3-TTS 1.7B)": "Closest match (Qwen3-TTS 1.7B)", "Más rápida (Qwen3-TTS 0.6B)":
        "Faster (Qwen3-TTS 0.6B)",
    "Pausa que cierra una frase (segundos)": "Pause that ends a sentence (seconds)",
    "Sensibilidad del micrófono (dB sobre el ruido)": "Microphone sensitivity (dB above the noise)",
    "Empezar": "Start", "Pausar": "Pause", "Continuar": "Resume", "Detener": "Stop",
    "Conversación": "Conversation", "Tu ensayo": "Your rehearsal", "Abrir la carpeta": "Open the folder",
    "Pistas de la sesión": "Session tracks", "Registro": "Log",
    "Tocá Empezar y hablá. Cada frase aparece acá con su traducción.":
        "Click Start and speak. Each sentence shows up here with its translation.",
    "Al terminar se arman acá las pistas MP3 de la sesión.": "When you stop, the session's MP3 tracks appear here.",
    "Se guardan en {d}": "Saved in {d}", "Repetir": "Repeat", "Más lento": "Slower",
    "sin voz todavía: falta la muestra": "no voice yet: the sample is missing",
    "está hablando…": "is speaking…", "Esperando el final de la frase para traducir…":
        "Waiting for the end of the sentence to translate…",
    "1 · Escuchar": "1 · Listen", "2 · Traducir": "2 · Translate", "3 · Hablar": "3 · Speak",
    "Micrófono en silencio": "Microphone muted", "Micrófono abierto": "Microphone open",
    "Cargando {d}…": "Loading {d}…", "Escuchando": "Listening", "Traduciendo": "Translating", "Hablando": "Speaking",
    "Armando la muestra de voz": "Building the voice sample", "Terminando": "Finishing",
    "Guardando las pistas": "Saving the tracks", "Listo": "Done", "Error": "Error", "Parado": "Stopped",
    "Grabando {t}": "Recording {t}", "Demora de la última frase: {d} s": "Last sentence delay: {d} s",
    "Persona A": "Person A", "Persona B": "Person B", "Vos": "You", "habla castellano": "speaks Spanish",
    "habla inglés": "speaks English", "Tu voz": "Your voice",
    "Muestra fija · {s} s": "Fixed sample · {s} s", "Provisoria · {s} s (se completa con {c} s)":
        "Provisional · {s} s (complete at {c} s)", "Esperando que hable…": "Waiting for them to speak…",
    "Juntando la muestra · {s} s": "Collecting the sample · {s} s",
    "de la charla": "from the conversation", "de un archivo": "from a file", "de la carpeta": "from the folder",
    "Escuchar la muestra": "Listen to the sample",
    "10 a 30 s de una sola persona hablando, sin música.": "10 to 30 s of a single person speaking, no music.",
    "La traducción en vivo ya está funcionando.": "Live translation is already running.",
    "Hay un doblaje corriendo: esperá a que termine o detenelo.": "A dubbing job is running: wait or stop it.",
    "Para usar {t} en vivo, en Pinokio tocá 'Instalar traductores' (una sola vez), o elegí Qwen3-4B.":
        "To use {t} live, click 'Install translators' in Pinokio (once), or choose Qwen3-4B.",
    "Falta sounddevice (para el micrófono): cerrá la app y tocá Iniciar de nuevo en Pinokio, que se instala sola.":
        "sounddevice (for the microphone) is missing: close the app and click Start again in Pinokio, it installs "
        "itself.",
    "Elegí la carpeta de trabajo (ahí se guardan las grabaciones).": "Choose the working folder (recordings are "
                                                                     "saved there).",
    "Todavía no hay grabaciones.": "There are no recordings yet.",
    "regulador OK": "regulator OK", "regulador frenando al {c} %": "regulator slowing to {c} %",
    "sin datos de la placa": "no GPU data", "Regulador de intensidad: frena antes de 80 °C o del 95 % de uso para que "
    "la PC no se apague": "Intensity regulator: slows down before 80 °C or 95 % use so the PC does not shut down",
}


def num(x, lang="es", dec=1):
    """Numero con la coma o el punto decimal de cada idioma."""
    t = f"{float(x):.{dec}f}"
    return t.replace(".", ",") if lang == "es" else t


def T(texto, lang="es", **kw):
    """Texto de la interfaz en el idioma elegido (las claves son el texto en castellano)."""
    t = EN.get(texto, texto) if lang == "en" else texto
    return t.format(**kw) if kw else t


def opciones(pares, lang):
    """[(etiqueta, valor)] con la etiqueta traducida."""
    return [(T(a, lang), b) for a, b in pares]


# ---------------------------------------------------------------- ajustes
def _cod_idioma(v):
    """Codigo del idioma del doblaje, tambien para lo guardado por versiones anteriores ('🇬🇧 Inglés', 'Inglés')."""
    if v in IDIOMAS:
        return v
    for k, d in IDIOMAS.items():
        if v and d[3] in str(v):
            return k
    return "en"


def cargar_ajustes():
    base = {}
    try:
        base = json.loads((APP_DIR / "config.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    aj = {"carpeta": os.path.expandvars(base.get("carpeta_videos", "")), "idioma": "en", "voz": VOZ_VIDEO,
          "contexto": "", "origen": "auto", "texto_idioma": "auto", "traductor": "qwen3-4b"}
    try:
        aj.update(json.loads(AJUSTES_UI.read_text(encoding="utf-8")))
    except Exception:
        pass
    aj["idioma"] = _cod_idioma(aj.get("idioma"))
    if aj["voz"] not in (VOZ_VIDEO, VOZ_MUESTRA):
        aj["voz"] = VOZ_MUESTRA if "muestra" in str(aj["voz"]).lower() else VOZ_VIDEO
    cods_origen = [c for _, c in ORIGENES]
    if aj.get("origen") not in cods_origen:
        aj["origen"] = dict(ORIGENES).get(aj.get("origen"), "auto")
    if aj.get("texto_idioma") not in cods_origen:
        aj["texto_idioma"] = dict(IDIOMAS_TEXTO).get(aj.get("texto_idioma"), "auto")
    cods_tr = [c for _, c in TRADUCTORES]
    if aj.get("traductor") not in cods_tr:
        aj["traductor"] = dict(TRADUCTORES).get(aj.get("traductor"), "qwen3-4b")
    # lo propio de cada carpeta (de que trata y el idioma original) se guarda en <carpeta>/_proceso
    pc = ajustes_carpeta(aj["carpeta"])
    aj["contexto"] = pc.get("contexto", "")
    if pc.get("idioma_origen") in cods_origen:
        aj["origen"] = pc["idioma_origen"]
    if "cantar" in pc:
        aj["cantar"] = bool(pc["cantar"])
    return aj


def ajustes_carpeta(carpeta):
    try:
        return json.loads((Path(carpeta or "") / "_proceso" / "ajustes_ui.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def guardar_ajustes(**kw):
    aj = cargar_ajustes()
    aj.update(kw)
    AJUSTES_UI.write_text(json.dumps(aj, ensure_ascii=False, indent=2), encoding="utf-8")


def muestra_lista(carpeta):
    d = Path(carpeta or "") / "_proceso" / "voz_muestra"
    if (d / "ref.wav").exists() and (d / "info.json").exists():
        try:
            return json.loads((d / "info.json").read_text(encoding="utf-8")).get("archivo", "muestra")
        except Exception:
            return "muestra"
    return None


# ---------------------------------------------------------------- estado de la carpeta
def videos_de(carpeta, cod):
    """Lista de videos con lo que ya esta hecho en disco: [{nombre, slug, hecho:{1,2,3: bool}, auto}]."""
    base = Path(carpeta or "")
    if not carpeta or not base.is_dir():
        return None
    proc, sal = base / "_proceso", base / "salida"
    por_video = {}
    if proc.is_dir():
        for d in proc.iterdir():
            try:
                por_video[json.loads((d / "es.json").read_text(encoding="utf-8"))["video"]] = d
            except Exception:
                pass
    suf = IDIOMAS[cod][2]
    out = []
    for v in sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in EXT_MEDIOS):
        d = por_video.get(v.name, proc / slug_de(v.name))
        t = archivo_traduccion(d, {"idioma_codigo": cod})
        audio = v.suffix.lower() in EXT_AUDIO
        finales = [sal / f"{v.stem} [{suf}].{x}" for x in (("mp3", "m4a") if audio else ("mp4",))]
        auto = None
        if t.exists():
            try:
                data = json.loads(t.read_text(encoding="utf-8"))
                auto = bool(data.get("auto") and not data.get("curado"))
            except Exception:
                pass
        canciones = 0
        if (d / "canto.json").exists():
            try:
                canciones = len(json.loads((d / "canto.json").read_text(encoding="utf-8")).get("tramos", []))
            except Exception:
                pass
        out.append({"nombre": v.stem, "slug": d.name, "audio": audio, "canciones": canciones,
                    "hecho": {1: (d / "es.json").exists(), 2: t.exists(), 3: any(f.exists() for f in finales)},
                    "auto": auto})
    return out


def _fmt_t(seg):
    seg = int(max(0, seg))
    h, m, s = seg // 3600, seg % 3600 // 60, seg % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _avance_video(v, pasos):
    """% de un video para los pasos de esta corrida, y el paso/detalle en curso."""
    tot, peso_t, actual = 0.0, 0.0, None
    for p in pasos:
        pct, det = RUN["prog"].get((v["slug"], p), (None, ""))
        if pct is None:
            pct = 100.0 if v["hecho"][p] else 0.0
        tot += PESO[p] * pct
        peso_t += PESO[p]
        if 0 < pct < 100 and actual is None:
            actual = (p, pct, det)
    return (tot / peso_t if peso_t else 0.0), actual


def _msg(lang):
    m = RUN.get("msg")
    if not m:
        return ""
    clave, datos = m
    datos = {k: T(v, lang) if isinstance(v, str) else v for k, v in datos.items()}
    return T(clave, lang, **datos)


def panel(carpeta, cod, lang="es"):
    cod = _cod_idioma(cod)
    vids = videos_de(carpeta, cod)
    if vids is None:
        return f'<div class="vacio">{T("Elegí la carpeta donde están los videos o audios para empezar.", lang)}</div>'
    if not vids:
        return f'<div class="vacio">{T("No hay videos ni audios en esta carpeta", lang)} ({EXTS_TXT}).</div>'

    corriendo = RUN["estado"] in ("corriendo", "pausa") and RUN["carpeta"] == carpeta and RUN["cod"] == cod
    pasos = RUN["pasos"] if corriendo or (RUN["estado"] and RUN["carpeta"] == carpeta) else [1, 2, 3]
    partes = []

    # resumen de la corrida
    if RUN["estado"] and RUN["carpeta"] == carpeta and RUN["cod"] == cod:
        avs = [_avance_video(v, pasos)[0] for v in vids]
        total = sum(avs) / len(avs) if avs else 0
        if RUN["estado"] == "listo":
            total = 100.0
        activo = time.time() - RUN["inicio"] - RUN["pausa_acum"] - (
            time.time() - RUN["pausa_desde"] if RUN["pausado"] and RUN["pausa_desde"] else 0)
        tiempo = _fmt_t(activo)
        if RUN["estado"] == "corriendo" and 2 <= total < 100:
            tiempo += ", " + T("faltan ~{t}", lang, t=_fmt_t(activo * (100 - total) / total))
        cls, etq = {"corriendo": ("run", "Trabajando"), "pausa": ("pausa", "En pausa"),
                    "listo": ("ok", "Terminado"), "detenido": ("pausa", "Detenido"),
                    "error": ("err", "Con errores")}.get(RUN["estado"], ("run", ""))
        hecho_n = sum(1 for a in avs if a >= 99.9)
        msg = _msg(lang)
        msg = f'<div class="msg">{html.escape(msg)}</div>' if msg else ""
        reg = REGULADOR.texto() if RUN["estado"] == "corriendo" else ""
        if reg:
            tit = T("Regulador de intensidad: frena un poco si la placa o el procesador se acercan al límite, para que "
                    "la PC no se apague", lang)
            msg += f'<div class="msg regulador" title="{html.escape(tit)}">{html.escape(reg)}</div>'
        partes.append(
            f'<div class="resumen {cls}"><div class="fila"><span class="estado">{T(etq, lang)}</span>'
            f'<span class="total">{total:.0f}%</span>'
            f'<span class="cuenta">{T("{h} de {n} listos", lang, h=hecho_n, n=len(vids))}</span>'
            f'<span class="tiempo">{tiempo}</span></div>'
            f'<div class="barra grande"><div class="relleno" style="width:{total:.1f}%"></div></div>{msg}</div>')

    # una fila por video o audio
    for v in vids:
        pct, actual = _avance_video(v, pasos)
        pasos_html = []
        for p in (1, 2, 3):
            pp, _ = RUN["prog"].get((v["slug"], p), (None, ""))
            if pp is None:
                pp = 100.0 if v["hecho"][p] else 0.0
            nombre = T(PASOS[p][1], lang)
            if p == 2 and v["auto"] and pp >= 99.9:
                nombre += " " + T("(a revisar)", lang)
            c = "ok" if pp >= 99.9 else ("run" if pp > 0 else "pend")
            txt = "✓" if pp >= 99.9 else (f"{pp:.0f} %" if pp > 0 else "—")
            pasos_html.append(
                f'<div class="paso {c}"><div class="paso-tit"><span>{nombre}</span><span>{txt}</span></div>'
                f'<div class="mini"><div class="relleno" style="width:{min(100.0, pp):.0f}%"></div></div></div>')
        trabajando = bool(actual and corriendo)
        listo = all(v["hecho"].values()) and not actual
        estado = "run" if trabajando and not RUN["pausado"] else ("pausa" if trabajando else ("ok" if listo else "pend"))
        det = ""
        if trabajando:
            det = (f'<div class="detalle">{T("En pausa: ", lang) if RUN["pausado"] else ""}'
                   f'{html.escape(actual[2] or "")}</div>')
        cancion = (f'<span class="musica" title="{T("Partes cantadas que encontró", lang)}">♪ {v["canciones"]}</span>'
                   if v.get("canciones") else "")
        partes.append(
            f'<div class="video {estado}"><div class="fila">'
            f'<span class="nombre" title="{html.escape(v["nombre"])}">{html.escape(v["nombre"])}</span>'
            f'<span class="tipo">{T("audio" if v.get("audio") else "video", lang)}</span>{cancion}'
            f'<span class="pct">{pct:.0f}%</span></div>'
            f'<div class="pasos">{"".join(pasos_html)}</div>{det}</div>')
    return "".join(partes)


# ---------------------------------------------------------------- acciones
def elegir_carpeta(actual, lang="es"):
    codigo = ("import tkinter as tk\nfrom tkinter import filedialog\nr = tk.Tk(); r.withdraw()\n"
              "r.attributes('-topmost', True)\n"
              f"p = filedialog.askdirectory(title='Elegí la carpeta', initialdir={actual!r})\n"
              "print(p or '')")
    try:
        r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=900)
        p = r.stdout.strip()
        if p:
            return os.path.normpath(p)
        if r.returncode != 0:
            gr.Warning(T("No pude abrir el selector de carpetas: pegá la ruta en el cuadro.", lang))
    except Exception:
        gr.Warning(T("No pude abrir el selector de carpetas: pegá la ruta en el cuadro.", lang))
    return actual


def abrir_carpeta(p):
    p = Path(p)
    if not p.is_dir():
        return False
    try:
        os.startfile(str(p))  # Windows
    except AttributeError:
        subprocess.Popen(["xdg-open", str(p)])
    return True


def abrir_salida(carpeta, lang="es"):
    if not abrir_carpeta(Path(carpeta or "") / "salida"):
        gr.Warning(T("Todavía no hay nada terminado (la carpeta 'salida' se crea al doblar).", lang))


def _suspender(pid, pausar):
    try:
        import psutil
        procs = [psutil.Process(pid)]
        procs += procs[0].children(recursive=True)
        for q in procs:
            try:
                q.suspend() if pausar else q.resume()
            except Exception:
                pass
        return
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x0800, False, pid)  # PROCESS_SUSPEND_RESUME
        (ctypes.windll.ntdll.NtSuspendProcess if pausar else ctypes.windll.ntdll.NtResumeProcess)(h)
        ctypes.windll.kernel32.CloseHandle(h)
    else:
        os.kill(pid, signal.SIGSTOP if pausar else signal.SIGCONT)


def pausar_continuar(lang="es"):
    p = _proc
    if not RUN["activo"] or p is None or p.poll() is not None:
        gr.Info(T("No hay nada corriendo para pausar.", lang))
        return gr.update(value=T("⏸ Pausar", lang))
    if not RUN["pausado"]:
        with _candado:
            _suspender(p.pid, True)
            RUN.update(pausado=True)
        RUN.update(pausa_desde=time.time(), estado="pausa")
        gr.Info(T("En pausa: la placa de video y el procesador quedan libres. La memoria sigue reservada; si "
                  "necesitás liberarla toda, usá Detener (después 'Hacer todo' sigue donde quedó).", lang))
        return gr.update(value=T("▶ Continuar", lang), variant="primary")
    with _candado:
        _suspender(p.pid, False)
        RUN.update(pausado=False)
    RUN["pausa_acum"] += time.time() - (RUN["pausa_desde"] or time.time())
    RUN.update(pausado=False, pausa_desde=None, estado="corriendo")
    return gr.update(value=T("⏸ Pausar", lang), variant="secondary")


def _pid_trabajo():
    p = _proc
    return p.pid if (p is not None and p.poll() is None) else None


# Regulador de intensidad: si la placa o el procesador se acercan al límite, pausa el paso en curso por instantes
# (para que la PC no se apague de golpe) y mientras trabaja no deja que Windows la suspenda. La traduccion en vivo
# no se pausa desde afuera (cortaria el sonido): regula adentro, entre frase y frase.
REGULADOR = Supervisor(_pid_trabajo, lambda: RUN["pausado"], _suspender, _candado)


def detener(lang="es"):
    RUN["detener"] = True
    p = _proc
    if p and p.poll() is None:
        with _candado:  # que el regulador no lo pause justo ahora
            _suspender(p.pid, False)  # por si estaba en pausa (tuya o del regulador)
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            else:
                p.terminate()
    return gr.update(value=T("⏸ Pausar", lang), variant="secondary")


def _correr(script, args, salida):
    """Corre un paso en un proceso aparte (al terminar se libera toda la memoria de la placa)."""
    global _proc
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    _proc = subprocess.Popen([sys.executable, script, *args], cwd=str(APP_DIR), env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)

    def linea_lista(txt, por_cr):
        if txt.startswith("@@P "):
            try:
                ev = json.loads(txt[4:])
                RUN["prog"][(ev["cap"], ev["paso"])] = (float(ev["pct"]), ev.get("det", ""))
            except Exception:
                pass
            return
        if por_cr and salida and salida[-1].startswith("~"):
            salida[-1] = "~" + txt  # barras de progreso de descargas: piso la linea anterior
        else:
            salida.append(("~" + txt) if por_cr else txt)

    def leer():
        buf = b""
        while True:
            ch = _proc.stdout.read(1)
            if not ch:
                break
            if ch in (b"\n", b"\r"):
                txt = buf.decode("utf-8", "replace").rstrip()
                buf = b""
                if txt:
                    linea_lista(txt, ch == b"\r")
            else:
                buf += ch
        if buf:
            linea_lista(buf.decode("utf-8", "replace").rstrip(), False)

    t = threading.Thread(target=leer, daemon=True)
    t.start()
    return t


def _registro(salida):
    return "\n".join(l.lstrip("~") for l in salida)


def traductores_instalados():
    env = APP_DIR / "env_traductor"
    return (env / "Scripts" / "python.exe").exists() or (env / "bin" / "python").exists()


def ejecutar(pasos, carpeta, cod, voz, archivo_voz, contexto, forzar, origen="auto", cantar=False,
             afinar=True, traductor="qwen3-4b", lang="es"):
    carpeta = (carpeta or "").strip().strip('"')
    if not carpeta or not Path(carpeta).is_dir():
        raise gr.Error(T("Elegí primero la carpeta donde están los videos o audios.", lang))
    if not any(p.suffix.lower() in EXT_MEDIOS for p in Path(carpeta).iterdir() if p.is_file()):
        raise gr.Error(T("En esa carpeta no hay videos ni audios ({x}).", lang, x=EXTS_TXT))
    if VIVO["activo"]:
        raise gr.Error(T("La traducción en vivo está funcionando: detenela antes de doblar.", lang))
    cod = _cod_idioma(cod)
    lista = list(pasos)
    if voz == VOZ_MUESTRA and 3 in lista and not archivo_voz and not muestra_lista(carpeta):
        raise gr.Error(T("Elegiste usar una muestra de voz propia: subí un audio o video con la voz (10-30 s).", lang))
    if 2 in lista and traductor != "qwen3-4b" and not traductores_instalados():
        nombre = dict((b, a) for a, b in TRADUCTORES).get(traductor, traductor).split(":")[0]
        raise gr.Error(T("Para usar {t}, en Pinokio tocá 'Instalar traductores' (una sola vez), o elegí Qwen3-4B en "
                         "Opciones avanzadas.", lang, t=nombre))
    if not _ocupado.acquire(blocking=False):
        raise gr.Error(T("Ya hay un proceso corriendo. Esperá a que termine, o tocá Detener.", lang))
    salida = deque(maxlen=500)
    try:
        guardar_ajustes(carpeta=carpeta, idioma=cod, voz=voz, origen=origen, cantar=bool(cantar),
                        afinar=bool(afinar), traductor=traductor)
        proc = Path(carpeta) / "_proceso"
        proc.mkdir(parents=True, exist_ok=True)
        ajustes = {"carpeta_videos": carpeta, "idioma_codigo": cod, "idioma_origen": origen or "auto",
                   "cantar": bool(cantar and motor_instalado()), "canto_afinar": bool(afinar), "traductor": traductor}
        if (contexto or "").strip():
            ajustes["contexto"] = contexto.strip()
        if voz == VOZ_MUESTRA and 3 in lista:
            if archivo_voz:
                lista.insert(lista.index(3), "voz")
            ajustes["voz_muestra"] = str(proc / "voz_muestra")
        aj_path = proc / "ajustes_ui.json"
        aj_path.write_text(json.dumps(ajustes, ensure_ascii=False, indent=2), encoding="utf-8")

        RUN.update(activo=True, pausado=False, detener=False, pasos=[p for p in lista if p != "voz"],
                   inicio=time.time(), pausa_acum=0.0, pausa_desde=None, prog={}, estado="corriendo",
                   carpeta=carpeta, cod=cod, msg=None)
        for paso in lista:
            if RUN["detener"]:
                break
            if paso == "voz":
                script, titulo, extra = "voz_muestra.py", "Muestra de voz", [f"--archivo={archivo_voz}"]
                RUN["msg"] = ("Preparando la muestra de voz…", {})
            else:
                script, titulo, _ = PASOS[paso]
                extra = ["--forzar"] if (forzar and paso == 2) else []
                RUN["msg"] = ("Paso {p} de 3, {n}: {d}", {"p": paso, "n": PASOS[paso][1].lower(), "d": PASOS[paso][2]})
            if os.environ.get("DOBLAJE_SIMULAR"):
                extra.append("--simular")  # solo para pruebas
            RUN["paso"] = paso
            salida.append("")
            salida.append(f"=== {_msg('es')} ===")
            hilo = _correr(script, [f"--config={aj_path}", *extra], salida)
            while hilo.is_alive() or _proc.poll() is None:
                yield panel(carpeta, cod, lang), _registro(salida), gr.update()
                time.sleep(1.0)
            hilo.join(timeout=2)
            codigo = _proc.returncode
            if RUN["detener"]:
                RUN.update(estado="detenido", msg=("Detenido. Tocá 'Hacer todo' para seguir desde donde quedó.", {}))
                salida.append("=== Detenido ===")
                break
            if codigo != 0:
                RUN.update(estado="error", msg=("El paso «{t}» terminó con errores. El detalle está abajo y en "
                                                "_proceso/log.txt.", {"t": titulo}))
                salida.append(f"=== {titulo}: terminó con errores (código {codigo}) ===")
                break
        else:
            RUN.update(estado="listo", msg=("¡Listo! Los resultados están en la carpeta 'salida'." if 3 in lista
                                            else "Listo.", {}))
            salida.append("=== Listo ===")
        RUN.update(activo=False, pausado=False)
        yield panel(carpeta, cod, lang), _registro(salida), gr.update(value=T("⏸ Pausar", lang), variant="secondary")
    finally:
        RUN["activo"] = False
        _ocupado.release()


# ---------------------------------------------------------------- texto para tu voz
def leer_texto_archivo(archivo, lang="es"):
    """El texto de un .txt / .md / .srt / .docx cargado, para el cuadro de texto."""
    if not archivo:
        return gr.update()
    p = Path(archivo)
    try:
        if p.suffix.lower() == ".docx":
            import zipfile
            xml = zipfile.ZipFile(p).read("word/document.xml").decode("utf-8")
            pars = ["".join(re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", par, re.S))
                    for par in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)]
            texto = "\n\n".join(html.unescape(x).strip() for x in pars if x.strip())
        else:
            crudo = p.read_bytes()
            texto = None
            for enc in ("utf-8-sig", "cp1252", "latin-1"):
                try:
                    texto = crudo.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            if p.suffix.lower() == ".srt":  # solo lo que se dice, sin numeros ni tiempos
                texto = " ".join(l.strip() for l in texto.splitlines()
                                 if l.strip() and not l.strip().isdigit() and "-->" not in l)
    except Exception as e:
        raise gr.Error(T("No pude leer el archivo: {e}", lang, e=e))
    return gr.update(value=(texto or "").strip())


def decir_texto(carpeta, voz, archivo_voz, texto, idioma_txt, lang="es"):
    """Texto -> mp3 con la voz clonada de la muestra (decir.py, en un proceso aparte)."""
    carpeta = (carpeta or "").strip().strip('"')
    texto = (texto or "").strip()
    if not texto:
        raise gr.Error(T("Escribí, pegá o cargá el texto que querés que diga tu voz.", lang))
    if not carpeta or not Path(carpeta).is_dir():
        raise gr.Error(T("Elegí primero una carpeta: ahí se guarda tu muestra de voz y el audio que sale.", lang))
    nueva = archivo_voz if (voz == VOZ_MUESTRA and archivo_voz) else None
    if not nueva and not muestra_lista(carpeta):
        raise gr.Error(T("Falta tu muestra de voz: en Doblar videos, punto 3 (Voz), elegí 'Una muestra de voz propia' "
                         "y subí 10-30 s de vos hablando.", lang))
    if VIVO["activo"]:
        raise gr.Error(T("La traducción en vivo está funcionando: detenela antes de doblar.", lang))
    if not _ocupado.acquire(blocking=False):
        raise gr.Error(T("Ya hay un proceso corriendo. Esperá a que termine, o tocá Detener.", lang))
    salida = deque(maxlen=500)
    try:
        guardar_ajustes(carpeta=carpeta, texto_idioma=idioma_txt)
        proc = Path(carpeta) / "_proceso"
        tdir = proc / "textos"
        tdir.mkdir(parents=True, exist_ok=True)
        tx = tdir / "texto.txt"
        tx.write_text(texto + "\n", encoding="utf-8")
        cod = idioma_txt or "auto"
        aj_path = tdir / "ajustes_texto.json"
        aj_path.write_text(json.dumps({"carpeta_videos": carpeta, "idioma_codigo": cod if cod in IDIOMAS else "en",
                                       "voz_muestra": str(proc / "voz_muestra"), "texto_archivo": str(tx),
                                       "texto_idioma": cod}, ensure_ascii=False, indent=2), encoding="utf-8")
        RUN["detener"] = False
        for k in (("voz", "voz"), ("texto", "decir")):
            RUN["prog"].pop(k, None)
        pasos = [("voz_muestra.py", [f"--archivo={nueva}"], "Preparando tu muestra de voz", ("voz", "voz"))] \
            if nueva else []
        pasos.append(("decir.py", [], "Diciendo el texto con tu voz", ("texto", "decir")))
        for script, extra, msg, clave in pasos:
            if os.environ.get("DOBLAJE_SIMULAR"):
                extra = extra + ["--simular"]  # solo para pruebas
            salida.append("")
            salida.append(f"=== {msg} ===")
            hilo = _correr(script, [f"--config={aj_path}", *extra], salida)
            while hilo.is_alive() or _proc.poll() is None:
                pct, det = RUN["prog"].get(clave, (None, ""))
                yield (f"{T(msg, lang)}…" + (f" {det} ({pct:.0f}%)" if pct is not None else "")), \
                    _registro(salida), gr.update()
                time.sleep(1.0)
            hilo.join(timeout=2)
            if RUN["detener"]:
                yield T("Detenido.", lang), _registro(salida), gr.update()
                return
            if _proc.returncode != 0:
                yield T("Terminó con errores: el detalle está en 'Detalle técnico' y en _proceso/log.txt.", lang), \
                    _registro(salida), gr.update()
                return
        info = json.loads((tdir / "ultimo.json").read_text(encoding="utf-8"))
        final = Path(info["archivo"])
        copia = Path(tempfile.mkdtemp(prefix="texto_")) / final.name  # gradio solo sirve archivos de su carpeta
        shutil.copyfile(final, copia)
        flojas = info.get("flojas") or []
        nota = T(" Ojo: {n} frase(s) no salieron del todo claras: escuchalas; si alguna está mal, cambiale algo y "
                 "generá de nuevo (solo se rehacen las que cambian).", lang, n=len(flojas)) if flojas else ""
        yield (T("Listo: **{f}**, en salida/textos.", lang, f=final.name) + nota, _registro(salida),
               gr.update(value=str(copia), visible=True))
    finally:
        _ocupado.release()


# ---------------------------------------------------------------- en vivo
VIVO = {"proc": None, "activo": False, "fase": "parado", "det": "", "frases": {}, "orden": [], "muestras": {},
        "nivel": -90.0, "mudo": False, "habla": False, "pistas": [], "dir": "", "log": deque(maxlen=400),
        "inicio": None, "modo": "conversacion", "pausado": False, "regulador": "", "ciclo": 1.0, "demora": None,
        "error": "", "grabar": True, "carpeta": "",
        "v": {"estado": 0, "conv": 0, "voces": 0, "nivel": 0, "pistas": 0, "log": 0, "botones": 0}}


def _toca(*partes):
    for p in partes:
        VIVO["v"][p] += 1


def _evento_vivo(ev):
    t = ev.get("t")
    if t == "estado":
        VIVO["fase"], VIVO["det"] = ev.get("fase", ""), ev.get("det", "")
        if ev.get("sesion"):
            VIVO["dir"] = ev["sesion"]
        if VIVO["fase"] == "escuchando" and VIVO["inicio"] is None:
            VIVO["inicio"] = time.time()
        _toca("estado", "conv")
    elif t == "nivel":
        VIVO.update(nivel=ev.get("db", -90.0), mudo=bool(ev.get("mudo")), habla=bool(ev.get("habla")))
        _toca("nivel")
    elif t == "habla":
        VIVO["habla"] = bool(ev.get("activa"))
        _toca("conv")
    elif t == "frase":
        n = ev["n"]
        VIVO["frases"][n] = dict(ev, sin_voz=False, demora=None, parecido=None)
        VIVO["orden"].append(n)
        _toca("conv")
    elif t == "frase_voz":
        f = VIVO["frases"].get(ev.get("id"))
        if f:
            f.update(sin_voz=bool(ev.get("sin_voz")), parecido=ev.get("parecido"))
            _toca("conv")
    elif t == "sonando":
        f = VIVO["frases"].get(ev.get("id"))
        if f:
            f["demora"] = ev.get("demora")
        VIVO["demora"] = ev.get("demora")
        _toca("conv", "estado")
    elif t == "muestra":
        VIVO["muestras"][ev.get("quien")] = ev
        _toca("voces")
    elif t == "pistas":
        VIVO["pistas"] = ev.get("archivos", [])
        VIVO["dir"] = ev.get("carpeta") or VIVO["dir"]
        _toca("pistas")
    elif t == "regulador":
        VIVO["regulador"], VIVO["ciclo"] = ev.get("texto", ""), float(ev.get("ciclo", 1.0))
    elif t in ("aviso", "error"):
        VIVO["log"].append(("ERROR: " if t == "error" else "AVISO: ") + ev.get("msg", ""))
        if t == "error":
            VIVO["error"] = ev.get("msg", "")
        _toca("log", "estado")


def _leer_vivo(p):
    for linea in p.stdout:
        linea = linea.rstrip("\r\n")
        if linea.startswith("@@V "):
            try:
                _evento_vivo(json.loads(linea[4:]))
            except Exception:
                pass
        elif linea.strip():
            VIVO["log"].append(linea)
            _toca("log")
    p.wait()
    if VIVO["fase"] not in ("listo", "error"):
        VIVO["fase"] = "listo" if p.returncode == 0 else "error"
    VIVO.update(activo=False, pausado=False, proc=None)
    _toca("estado", "botones", "conv", "pistas")


def _orden_vivo(**o):
    p = VIVO["proc"]
    if p is None or p.poll() is not None:
        return False
    try:
        p.stdin.write(json.dumps(o) + "\n")
        p.stdin.flush()
        return True
    except Exception:
        return False


def dispositivos(tipo, lang="es"):
    """[(nombre, indice)] de entrada ('input') o salida ('output') del sistema de audio predeterminado."""
    out = [(T("Predeterminado del sistema", lang), "auto")]
    try:
        import sounddevice as sd
        api = sd.default.hostapi
        for i, d in enumerate(sd.query_devices()):
            canales = d.get("max_input_channels" if tipo == "input" else "max_output_channels", 0)
            if canales > 0 and d.get("hostapi") == api:
                out.append((d["name"], str(i)))
    except Exception:
        pass
    return out


def pistas_vivo(modo, lang="es", direccion="es-en"):
    if modo == "practica":
        dst = (direccion or "es-en").split("-")[1].upper()
        return [(T("Tu voz original", lang), "orig_V"), (T("Traducción con tu voz", lang) + f" ({dst})", "trad_V"),
                (T("Todo junto", lang), "mezcla")]
    return [(T("Original · Persona A", lang), "orig_A"), (T("Original · Persona B", lang), "orig_B"),
            (T("Traducción al inglés · voz de A", lang), "trad_A"),
            (T("Traducción al castellano · voz de B", lang), "trad_B"), (T("Charla completa", lang), "mezcla")]


def vivo_empezar(carpeta, modo, direccion, traductor, contexto, entrada, salida, mudo, grabar, pistas, tts, pausa,
                 sens, muestra_a, muestra_b, usar_carpeta, lang="es"):
    carpeta = (carpeta or "").strip().strip('"')
    if VIVO["activo"]:
        raise gr.Error(T("La traducción en vivo ya está funcionando.", lang))
    if _ocupado.locked():
        raise gr.Error(T("Hay un doblaje corriendo: esperá a que termine o detenelo.", lang))
    if not carpeta or not Path(carpeta).is_dir():
        raise gr.Error(T("Elegí la carpeta de trabajo (ahí se guardan las grabaciones).", lang))
    if traductor != "qwen3-4b" and not traductores_instalados():
        nombre = dict((b, a) for a, b in TRADUCTORES_VIVO).get(traductor, traductor).split(":")[0]
        raise gr.Error(T("Para usar {t} en vivo, en Pinokio tocá 'Instalar traductores' (una sola vez), o elegí "
                         "Qwen3-4B.", lang, t=nombre))
    simular = bool(os.environ.get("DOBLAJE_SIMULAR"))
    if not simular:
        try:
            import sounddevice  # noqa: F401
        except Exception:
            raise gr.Error(T("Falta sounddevice (para el micrófono): cerrá la app y tocá Iniciar de nuevo en Pinokio, "
                             "que se instala sola.", lang))
    guardar_ajustes(vivo_carpeta=carpeta, vivo_modo=modo, vivo_direccion=direccion, vivo_traductor=traductor,
                    vivo_contexto=contexto or "", vivo_mudo=bool(mudo), vivo_grabar=bool(grabar),
                    vivo_tts=tts, vivo_pausa=float(pausa), vivo_sens=float(sens), vivo_entrada=entrada,
                    vivo_salida=salida)
    sesion = Path(carpeta) / "salida" / "en-vivo" / time.strftime("%Y-%m-%d_%H-%M-%S")
    sesion.mkdir(parents=True, exist_ok=True)
    proc_dir = Path(carpeta) / "_proceso" / "en_vivo"
    proc_dir.mkdir(parents=True, exist_ok=True)
    dev = lambda v: None if v in (None, "", "auto") else int(v)  # noqa: E731
    cfg = {"carpeta_videos": carpeta, "modo": modo, "direccion": direccion, "traductor": traductor,
           "contexto": (contexto or "").strip(), "entrada": dev(entrada), "salida": dev(salida),
           "silenciar_mic": bool(mudo), "grabar": bool(grabar), "pistas": list(pistas or []), "tts_vivo": tts,
           "pausa_fin": float(pausa), "sensibilidad": float(sens), "sesion_dir": str(sesion),
           "muestras": {"A" if modo == "conversacion" else "V": muestra_a or None, "B": muestra_b or None}}
    if modo == "practica" and usar_carpeta and muestra_lista(carpeta):
        cfg["muestra_carpeta"] = str(Path(carpeta) / "_proceso" / "voz_muestra")
    cfg_p = proc_dir / "sesion.json"
    cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    args = [sys.executable, "-u", "en_vivo.py", f"--config={cfg_p}"]
    if simular:
        args += ["--simular", "--sin-audio"]
        if os.environ.get("DOBLAJE_ENTRADA"):
            args.append(f"--entrada={os.environ['DOBLAJE_ENTRADA']}")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    p = subprocess.Popen(args, cwd=str(APP_DIR), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
    VIVO.update(proc=p, activo=True, fase="cargando", det="", frases={}, orden=[], muestras={}, pistas=[],
                dir=str(sesion), inicio=None, modo=modo, pausado=False, demora=None, error="", grabar=bool(grabar),
                carpeta=carpeta, habla=False, nivel=-90.0)
    VIVO["log"].clear()
    _toca("estado", "conv", "voces", "pistas", "log", "botones")
    threading.Thread(target=_leer_vivo, args=(p,), daemon=True).start()
    return _botones_vivo(lang)


def _botones_vivo(lang):
    a = VIVO["activo"]
    return (gr.update(interactive=not a),
            gr.update(interactive=a, value=T("Continuar" if VIVO["pausado"] else "Pausar", lang)),
            gr.update(interactive=a))


def vivo_pausar(lang="es"):
    if VIVO["activo"]:
        VIVO["pausado"] = not VIVO["pausado"]
        _orden_vivo(op="pausa" if VIVO["pausado"] else "seguir")
        _toca("estado", "botones")
    return _botones_vivo(lang)[1]


def vivo_detener(lang="es"):
    if VIVO["activo"]:
        _orden_vivo(op="detener")
        VIVO["fase"] = "terminando"
        _toca("estado")
    return gr.update()


def vivo_mudo(valor):
    if VIVO["activo"]:
        _orden_vivo(op="silenciar", valor=bool(valor))


def vivo_comando(cmd, lang="es"):
    """Botones dentro de la charla y de las voces (data-cmd en el HTML): repetir, mas lento, retomar, escuchar."""
    accion, _, arg = (cmd or "").split("|")[0].partition(":")
    if accion in ("repetir", "lento") and arg.isdigit():
        _orden_vivo(op="repetir", id=int(arg), lento=accion == "lento")
    elif accion == "oir":
        m = VIVO["muestras"].get(arg) or {}
        ruta = m.get("archivo")
        if ruta and Path(ruta).exists():
            copia = Path(tempfile.mkdtemp(prefix="muestra_")) / Path(ruta).name
            shutil.copyfile(ruta, copia)
            return gr.update(value=str(copia), visible=True, label=T("Escuchar la muestra", lang) + f" · {arg}")
    return gr.update()


def vivo_retomar(quien):
    if VIVO["activo"]:
        _orden_vivo(op="muestra_reset", quien=quien)


# ------------------------------------------------ dibujo de la pestaña en vivo
FASES = {"cargando": "Cargando {d}…", "escuchando": "Escuchando", "escuchando_frase": "Escuchando",
         "traduciendo": "Traduciendo", "hablando": "Hablando", "muestra": "Armando la muestra de voz",
         "pausa": "En pausa", "terminando": "Terminando", "guardando": "Guardando las pistas", "listo": "Listo",
         "error": "Error", "parado": "Parado"}
NOMBRES = {"A": ("Persona A", "habla castellano", "#3ddc97"), "B": ("Persona B", "habla inglés", "#45c8ff"),
           "V": ("Vos", "", "#3ddc97")}


def _html_estado(lang):
    fase = VIVO["fase"]
    clase = {"error": "mal", "listo": "ok", "pausa": "amarillo", "parado": ""}.get(fase, "ok")
    det = VIVO["det"] if fase == "cargando" else ""
    chips = [f'<span class="chip {clase}"><i class="punto"></i>{html.escape(T(FASES.get(fase, fase), lang, d=det))}'
             f'</span>']
    if VIVO["activo"] and VIVO["grabar"] and VIVO["inicio"]:
        chips.append(f'<span class="chip rec"><i class="punto"></i>'
                     f'{T("Grabando {t}", lang, t=_fmt_t(time.time() - VIVO["inicio"]))}</span>')
    if VIVO["demora"] is not None:
        d = num(VIVO["demora"], lang)
        chips.append(f'<span class="chip">{T("Demora de la última frase: {d} s", lang, d=d)}</span>')
    if VIVO["error"]:
        chips.append(f'<span class="chip mal">{html.escape(VIVO["error"][:140])}</span>')
    return f'<div class="vivo-estado">{"".join(chips)}</div>'


def _html_nivel():
    db = VIVO["nivel"] if VIVO["activo"] else -90.0
    lit = int(max(0, min(24, (db + 60) / 50 * 24)))
    barras = "".join(f'<i class="{"on" if k < lit else ""}{" alto" if k >= 17 else ""}"></i>' for k in range(24))
    return f'<div class="nivel{" mudo" if VIVO["mudo"] else ""}" role="img" aria-label="nivel">{barras}</div>'


def _html_voces(modo, lang):
    quienes = ["V"] if modo == "practica" else ["A", "B"]
    filas = []
    for q in quienes:
        m = VIVO["muestras"].get(q) or {}
        nombre, sub, color = NOMBRES[q]
        nombre = T(nombre, lang) if q != "V" else T("Tu voz", lang)
        seg = m.get("seg", 0.0)
        origen = {"charla": "de la charla", "archivo": "de un archivo", "carpeta": "de la carpeta"}.get(
            m.get("origen", "charla"), "de la charla")
        if m.get("lista"):
            estado = T("Muestra fija · {s} s", lang, s=num(seg, lang)) + f" · {T(origen, lang)}"
        elif m.get("provisoria"):
            estado = T("Provisoria · {s} s (se completa con {c} s)", lang, s=num(seg, lang), c=6)
        elif seg > 0:
            estado = T("Juntando la muestra · {s} s", lang, s=num(seg, lang))
        else:
            estado = T("Esperando que hable…", lang)
        oir = (f'<button class="mini-btn" data-cmd="oir:{q}" title="{T("Escuchar la muestra", lang)}" '
               f'aria-label="{T("Escuchar la muestra", lang)}">▶</button>') if m.get("archivo") else ""
        letra = q if q != "V" else ("Vos" if lang == "es" else "You")
        filas.append(
            f'<div class="voz"><span class="avatar" style="color:{color};border-color:{color}">{letra}</span>'
            f'<div class="voz-txt"><b>{nombre}</b>{" · " + T(sub, lang) if sub else ""}'
            f'<div class="voz-estado" style="color:{color if (m.get("lista") or m.get("provisoria")) else "#9aa3b2"}">'
            f'{estado}</div></div>{oir}</div>')
    return "".join(filas)


def _html_conv(modo, lang):
    frases = [VIVO["frases"][n] for n in VIVO["orden"][-40:]]
    if not frases and not VIVO["habla"]:
        cuerpo = f'<div class="vacio">{T("Tocá Empezar y hablá. Cada frase aparece acá con su traducción.", lang)}</div>'
    else:
        items = []
        for f in frases:
            q = f["quien"]
            nombre, _, color = NOMBRES[q]
            nombre = T(nombre, lang)
            lado = "der" if q == "B" else "izq"
            meta = [f'<b style="color:{color}">{q if q != "V" else nombre}</b>', f'<span>{f.get("hora", "")}</span>']
            if f.get("demora") is not None:
                meta.append(f'<span>· {num(f["demora"], lang)} s</span>')
            botones = ""
            if not f.get("sin_voz"):
                botones = f'<button class="mini-btn" data-cmd="repetir:{f["n"]}">▶ {T("Repetir", lang)}</button>'
                if modo == "practica":
                    botones += f'<button class="mini-btn" data-cmd="lento:{f["n"]}">{T("Más lento", lang)}</button>'
            aviso = (f'<div class="sinvoz">{T("sin voz todavía: falta la muestra", lang)}</div>'
                     if f.get("sin_voz") else "")
            items.append(
                f'<div class="burbuja {lado} q{q}"><div class="meta">{"".join(meta)}<span class="esp"></span>'
                f'{botones}</div><div class="orig">{html.escape(f["orig"])}</div>'
                f'<div class="trad">{html.escape(f["trad"])}</div>{aviso}</div>')
        if VIVO["habla"] and VIVO["activo"]:
            items.append(f'<div class="burbuja parcial"><div class="meta">…{T("está hablando…", lang)}</div>'
                         f'<div class="espera">{T("Esperando el final de la frase para traducir…", lang)}</div></div>')
        cuerpo = '<div class="lista">' + "".join(items) + '</div>'
    fase = VIVO["fase"]
    paso = 1 if fase in ("escuchando", "escuchando_frase") else (2 if fase in ("traduciendo", "muestra") else
                                                                  (3 if fase == "hablando" else 0))
    pasos = "".join(f'<span class="chip{" activo" if paso == k else ""}">{T(t, lang)}</span>'
                    + ('<span class="flecha">→</span>' if k < 3 else "")
                    for k, t in ((1, "1 · Escuchar"), (2, "2 · Traducir"), (3, "3 · Hablar")))
    mic = T("Micrófono en silencio" if VIVO["mudo"] else "Micrófono abierto", lang) if VIVO["activo"] else ""
    return f'<div class="conv">{cuerpo}<div class="tuberia">{pasos}<span class="esp"></span>{mic}</div></div>'


def _html_pistas(lang):
    if VIVO["pistas"]:
        filas = "".join(f'<div class="pista"><span class="nota">♪</span><span>{html.escape(Path(p).name)}</span>'
                        f'</div>' for p in VIVO["pistas"])
        return f'<div class="pistas">{filas}<div class="sub">{T("Se guardan en {d}", lang, d=html.escape(VIVO["dir"]))}</div></div>'
    if VIVO["activo"] and VIVO["dir"]:
        return f'<div class="sub">{T("Se guardan en {d}", lang, d=html.escape(VIVO["dir"]))}</div>'
    return f'<div class="sub">{T("Al terminar se arman acá las pistas MP3 de la sesión.", lang)}</div>'


def chip_gpu(lang="es"):
    """El chip de la barra de arriba: temperatura de la placa y si el regulador esta frenando."""
    d = None
    try:
        pl = placa()
        d = pl.leer() if pl.hay else None
    except Exception:
        d = None
    ciclo = 1.0
    if VIVO["activo"]:
        ciclo = VIVO["ciclo"]
    elif REGULADOR.c is not None and _pid_trabajo():
        ciclo = REGULADOR.c.ciclo
    partes = []
    if d and d.get("temp") is not None:
        partes.append(f"GPU {d['temp']:.0f} °C")
    if ciclo < 0.99:
        partes.append(T("regulador frenando al {c} %", lang, c=round(ciclo * 100)))
        clase = "amarillo"
    elif d:
        partes.append(T("regulador OK", lang))
        clase = "ok"
    else:
        partes.append(T("sin datos de la placa", lang))
        clase = ""
    tit = T("Regulador de intensidad: frena antes de 80 °C o del 95 % de uso para que la PC no se apague", lang)
    return f'<span class="chip {clase}" title="{html.escape(tit)}"><i class="punto"></i>{" · ".join(partes)}</span>'


# ---------------------------------------------------------------- estilo (el de Retimorph)
C = {"bg": "#0f1115", "bg2": "#161a21", "bg3": "#1e232c", "borde": "#2a303b", "borde2": "#3a4250", "txt": "#e8eaee",
     "sub": "#9aa3b2", "acento": "#3ddc97", "acento2": "#2bb57b", "cian": "#45c8ff", "peligro": "#ff6b6b",
     "amarillo": "#ffd166", "sobre": "#06110c"}

HEAD = """
<script>
document.addEventListener('click', function (e) {
  var b = e.target.closest('[data-cmd]');
  if (!b) return;
  e.preventDefault();
  var caja = document.querySelector('#vivo-cmd textarea, #vivo-cmd input');
  if (!caja) return;
  var proto = Object.getPrototypeOf(caja);
  var set = Object.getOwnPropertyDescriptor(proto, 'value').set;
  set.call(caja, b.getAttribute('data-cmd') + '|' + Date.now());
  caja.dispatchEvent(new Event('input', {bubbles: true}));
});
</script>
"""

CSS = ":root, .dark {" + "".join(f"--r-{k}: {v}; " for k, v in C.items()) + "}\n" + """
body, .gradio-container {background: var(--r-bg) !important; color: var(--r-txt);}
.gradio-container {width: 100% !important;}
.gradio-container {max-width: 1400px !important; margin: 0 auto !important; padding: 0 18px 28px !important;}
footer {display: none !important;}
#barra {display: flex; align-items: center; gap: 12px; flex-wrap: wrap; padding: 10px 16px; margin: 0 0 4px;
        border-radius: 0 0 10px 10px;
        background: var(--r-bg2); border-bottom: 1px solid var(--r-borde);}
#barra .marca {display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; letter-spacing: .2px;}
#barra .logo {width: 14px; height: 22px; border: 2px solid var(--r-acento); border-radius: 3px;
              box-shadow: 6px 0 0 -2px var(--r-cian); box-sizing: border-box; display: inline-block;}
#barra .espacio {flex: 1;}
#barra .seg {display: inline-flex; border: 1px solid var(--r-borde); border-radius: 8px; overflow: hidden;}
#barra .seg a {padding: 0 12px; min-height: 34px; display: grid; place-items: center; font-size: 12px; font-weight: 700;
               text-decoration: none; color: var(--r-txt); background: var(--r-bg3);}
#barra .seg a + a {border-left: 1px solid var(--r-borde);}
#barra .seg a.on {background: var(--r-acento); color: var(--r-sobre);}
.chip {font-size: 12px; padding: 4px 10px; border-radius: 99px; background: var(--r-bg3); border: 1px solid var(--r-borde);
       color: var(--r-sub); display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;}
.chip .punto {width: 7px; height: 7px; border-radius: 50%; background: currentColor; display: inline-block;}
.chip.ok {color: var(--r-acento); border-color: #24553f;}
.chip.amarillo {color: var(--r-amarillo); border-color: #5c4a1f;}
.chip.mal {color: #ffb3b3; border-color: #5a2a2a;}
.chip.rec {color: #ffb3b3; border-color: #5a2a2a;}
.chip.rec .punto {background: var(--r-peligro);}
.chip.activo {background: var(--r-cian); color: var(--r-sobre); border-color: var(--r-cian); font-weight: 600;}

/* pestañas */
.tabs > .tab-wrapper, .tab-wrapper {border-bottom: 1px solid var(--r-borde) !important; margin-bottom: 14px;}
button[role="tab"] {color: var(--r-sub) !important; font-weight: 500 !important; border-radius: 8px 8px 0 0 !important;
                    padding: 8px 14px !important; font-size: 14px !important;}
button[role="tab"].selected, button[role="tab"][aria-selected="true"] {color: var(--r-acento) !important;
                    border-bottom: 2px solid var(--r-acento) !important; font-weight: 600 !important;}

/* titulos y bloques */
.titulo h1 {margin: 4px 0 0; font-size: 22px; font-weight: 700; color: var(--r-txt);}
.titulo p {margin: 4px 0 6px; color: var(--r-sub); font-size: 13.5px;}
.blq {background: var(--r-bg2) !important; border: 1px solid var(--r-borde) !important; border-radius: 10px !important;
      padding: 14px !important; gap: 10px !important;}
.lado {gap: 12px !important;}
.seccion {display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 14px; color: var(--r-txt); margin: 0;}
.seccion .num {width: 22px; height: 22px; border-radius: 50%; background: #13261e; border: 1px solid var(--r-acento);
               color: var(--r-acento); display: inline-grid; place-items: center; font-size: 12px; font-weight: 700;}
.seccion .dim {font-weight: 400; font-size: 12px; color: var(--r-sub);}
.nota, .nota p {font-size: 13px !important; line-height: 1.5 !important; color: var(--r-sub) !important; margin: 0 !important;}
.nota.amarillo p {color: var(--r-amarillo) !important;}
.sub {color: var(--r-sub); font-size: 13px;}

/* radios como botones segmentados */
.seg-radio .wrap {display: grid !important; grid-template-columns: repeat(auto-fit, minmax(0, 1fr)); gap: 0 !important;
                  border: 1px solid var(--r-borde); border-radius: 8px; overflow: hidden;}
.seg-radio label {border-radius: 0 !important; border: 0 !important; justify-content: center !important;
                  background: var(--r-bg3) !important; min-height: 40px; box-shadow: none !important; margin: 0 !important;}
.seg-radio label + label {border-left: 1px solid var(--r-borde) !important;}
.seg-radio label.selected {background: var(--r-acento) !important; color: var(--r-sobre) !important; font-weight: 600;}
.seg-radio label.selected span {color: var(--r-sobre) !important;}
.seg-radio input[type="radio"] {display: none !important;}
.tarjetas .wrap {grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 8px !important; border: 0;}
.tarjetas label {border: 1px solid var(--r-borde) !important; border-radius: 8px !important; min-height: 58px;
                 justify-content: flex-start !important; padding: 10px 12px !important;}
.tarjetas label + label {border-left: 1px solid var(--r-borde) !important;}
.tarjetas label.selected {background: #13261e !important; border-color: var(--r-acento) !important;}
.tarjetas label.selected span {color: var(--r-acento) !important;}
.lista-radio label {justify-content: flex-start !important;}

/* interruptores */
.switch input[type="checkbox"] {appearance: none; -webkit-appearance: none; width: 42px !important; height: 24px !important;
        border-radius: 99px !important; background: var(--r-borde2) !important; position: relative; cursor: pointer;
        border: 0 !important; flex: none; transition: background .15s;}
.switch input[type="checkbox"]::after {content: ""; position: absolute; top: 3px; left: 3px; width: 18px; height: 18px;
        border-radius: 50%; background: #f2f4f7; transition: transform .15s;}
.switch input[type="checkbox"]:checked {background: var(--r-acento) !important;}
.switch input[type="checkbox"]:checked::after {transform: translateX(18px);}

/* botones */
#btn-todo, .btn-grande {font-size: 16px !important; font-weight: 700 !important; min-height: 50px;}
.btn-peligro {border-color: #5a2a2a !important; color: #ffb3b3 !important;}
#btn-ref {max-width: 44px !important; min-width: 44px !important;}
.mini-btn {background: var(--r-bg3); border: 1px solid var(--r-borde); border-radius: 8px; color: var(--r-txt);
           font: inherit; font-size: 12px; padding: 3px 9px; min-height: 28px; cursor: pointer; margin-left: 4px;}
.mini-btn:hover {border-color: var(--r-borde2);}
.subir {border: 2px dashed var(--r-borde) !important; border-radius: 10px !important; background: transparent !important;}
.subir:hover {border-color: var(--r-acento) !important;}

/* progreso del doblaje */
#panel {max-height: 720px; overflow-y: auto; padding-right: 4px;}
.vacio {padding: 48px 20px; text-align: center; color: var(--r-sub); font-size: 14px; line-height: 1.6;}
.fila {display: flex; align-items: center; gap: 10px; flex-wrap: wrap;}
.resumen {padding: 14px 16px 12px; border-radius: 10px; margin-bottom: 12px; background: var(--r-bg3);}
.resumen .estado {font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 99px; background: #13261e;
                  color: var(--r-acento);}
.resumen.run .estado {background: #12303e; color: var(--r-cian);}
.resumen.pausa .estado {background: #3a2f12; color: var(--r-amarillo);}
.resumen.err .estado {background: #3a1f24; color: #ffb3b3;}
.resumen .total {font-size: 24px; font-weight: 700; font-variant-numeric: tabular-nums;}
.resumen .cuenta, .resumen .tiempo {font-size: 13px; color: var(--r-sub);}
.resumen .tiempo {margin-left: auto; font-variant-numeric: tabular-nums;}
.resumen .msg {margin-top: 8px; font-size: 13px; color: var(--r-sub);}
.resumen .msg.regulador {color: var(--r-amarillo); font-size: 12px;}
.barra {height: 8px; border-radius: 99px; background: var(--r-bg); overflow: hidden; margin-top: 8px;}
.relleno {height: 100%; border-radius: 99px; background: var(--r-acento); transition: width .8s ease;}
.run .barra .relleno {background: var(--r-cian);}
.pausa .barra .relleno {background: var(--r-amarillo);}
.err .barra .relleno {background: var(--r-peligro);}
.video {padding: 10px 12px; margin-bottom: 8px; border-radius: 10px; background: #1b2028; border: 1px solid var(--r-borde);}
.video.run {border-color: #1f4a5e;}
.video .nombre {flex: 1; min-width: 0; font-weight: 600; font-size: 13.5px; overflow: hidden; text-overflow: ellipsis;
                white-space: nowrap;}
.video .tipo {font-size: 12px; color: var(--r-sub);}
.musica {font-size: 12px; font-weight: 600; color: var(--r-amarillo); border: 1px solid #5c4a1f; border-radius: 99px; padding: 0 8px;}
.video .pct {min-width: 3em; text-align: right; font-weight: 600; font-size: 13px; color: var(--r-sub);
             font-variant-numeric: tabular-nums;}
.video.ok .pct {color: var(--r-acento);}
.video.run .pct {color: var(--r-cian);}
.pasos {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 8px;}
.paso-tit {display: flex; justify-content: space-between; font-size: 11px; color: var(--r-sub);}
.paso .mini {height: 6px; border-radius: 99px; background: var(--r-bg); overflow: hidden; margin-top: 3px;}
.paso.run .relleno {background: var(--r-cian);}
.detalle {margin-top: 8px; font-size: 12.5px; color: var(--r-sub);}

/* en vivo */
.vivo-estado {display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end;}
.nivel {display: flex; gap: 3px; height: 10px;}
.nivel i {flex: 1; border-radius: 2px; background: var(--r-borde);}
.nivel i.on {background: var(--r-acento);}
.nivel i.on.alto {background: var(--r-amarillo);}
.nivel.mudo i.on {background: var(--r-sub);}
.voz {display: flex; align-items: center; gap: 10px; background: var(--r-bg3); border-radius: 8px; padding: 8px 10px;
      margin-bottom: 6px;}
.voz .avatar {width: 34px; height: 34px; flex: none; border-radius: 50%; border: 2px solid; display: grid;
              place-items: center; font-weight: 700; font-size: 12px;}
.voz-txt {flex: 1; min-width: 0; font-size: 13px;}
.voz-estado {font-size: 12px;}
.conv {background: var(--r-bg2); border: 1px solid var(--r-borde); border-radius: 10px; overflow: hidden;}
.conv .lista {display: flex; flex-direction: column; gap: 12px; padding: 16px 14px; max-height: 620px; overflow-y: auto;}
.burbuja {max-width: 78%; border-radius: 10px; padding: 10px 12px; display: flex; flex-direction: column; gap: 4px;
          align-self: flex-start; background: #141f1b; border: 1px solid #24553f;}
.burbuja.der {align-self: flex-end; background: #13202a; border-color: #1f4a5e;}
.burbuja.parcial {background: transparent; border: 1px dashed var(--r-borde2);}
.burbuja .meta {display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--r-sub);}
.burbuja .esp, .tuberia .esp {flex: 1;}
.burbuja .orig {font-size: 13px; color: var(--r-sub);}
.burbuja .trad {font-size: 16px; line-height: 1.4;}
.burbuja .espera {font-size: 13px; color: var(--r-cian);}
.burbuja .sinvoz {font-size: 12px; color: var(--r-amarillo);}
.tuberia {display: flex; align-items: center; gap: 8px; flex-wrap: wrap; padding: 12px 14px; border-top: 1px solid var(--r-borde);
          background: #12161c; font-size: 13px; color: var(--r-sub);}
.tuberia .flecha {color: var(--r-borde2);}
.pistas .pista {display: flex; gap: 8px; align-items: center; font-size: 13px; padding: 4px 0;}
.pistas .nota {color: var(--r-acento);}
#vivo-cmd {display: none !important;}
@media (max-width: 900px) {.pasos {grid-template-columns: 1fr;} .burbuja {max-width: 100%;}}
"""


def crear_tema():
    tema = gr.themes.Base(font=["system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
                          font_mono=["Cascadia Mono", "Consolas", "ui-monospace", "monospace"],
                          radius_size=gr.themes.sizes.radius_md, text_size=gr.themes.sizes.text_md)
    c = C
    valores = {
        "body_background_fill": c["bg"], "body_text_color": c["txt"], "body_text_color_subdued": c["sub"],
        "background_fill_primary": c["bg2"], "background_fill_secondary": c["bg3"],
        "border_color_primary": c["borde"], "border_color_accent": c["acento"], "border_color_accent_subdued": "#24553f",
        "color_accent": c["acento"], "color_accent_soft": "#13261e",
        "link_text_color": c["cian"], "link_text_color_hover": "#8fdcff", "link_text_color_visited": c["cian"],
        "block_background_fill": c["bg2"], "block_border_color": c["borde"], "block_title_text_color": c["txt"],
        "block_label_text_color": c["sub"], "block_info_text_color": c["sub"], "block_label_background_fill": "transparent",
        "input_background_fill": c["bg3"], "input_background_fill_focus": c["bg3"], "input_border_color": c["borde"],
        "input_border_color_focus": c["cian"], "input_border_color_hover": c["borde2"], "input_placeholder_color": "#6b7383",
        "checkbox_label_background_fill": c["bg3"], "checkbox_label_background_fill_hover": c["bg3"],
        "checkbox_label_background_fill_selected": "#13261e", "checkbox_label_border_color": c["borde"],
        "checkbox_label_border_color_hover": c["borde2"], "checkbox_label_border_color_selected": c["acento"],
        "checkbox_label_text_color": c["txt"], "checkbox_label_text_color_selected": c["acento"],
        "checkbox_background_color": c["bg3"], "checkbox_background_color_selected": c["acento"],
        "checkbox_border_color": "#4a5260", "checkbox_border_color_selected": c["acento"],
        "checkbox_border_color_focus": c["cian"],
        "button_primary_background_fill": c["acento"], "button_primary_background_fill_hover": c["acento2"],
        "button_primary_border_color": c["acento"], "button_primary_border_color_hover": c["acento2"],
        "button_primary_text_color": c["sobre"], "button_primary_text_color_hover": c["sobre"],
        "button_secondary_background_fill": c["bg3"], "button_secondary_background_fill_hover": c["bg3"],
        "button_secondary_border_color": c["borde"], "button_secondary_border_color_hover": c["borde2"],
        "button_secondary_text_color": c["txt"], "button_secondary_text_color_hover": c["txt"],
        "button_cancel_background_fill": c["bg3"], "button_cancel_background_fill_hover": "#3a1f24",
        "button_cancel_border_color": "#5a2a2a", "button_cancel_border_color_hover": c["peligro"],
        "button_cancel_text_color": "#ffb3b3", "button_cancel_text_color_hover": "#ffb3b3",
        "loader_color": c["cian"], "slider_color": c["acento"], "accordion_text_color": c["txt"],
        "panel_background_fill": c["bg2"], "panel_border_color": c["borde"],
        "table_even_background_fill": c["bg2"], "table_odd_background_fill": c["bg3"],
    }
    import inspect
    validos = set(inspect.signature(gr.themes.Base.set).parameters)  # cambian un poco entre versiones de gradio
    ajustes = {}
    for k, v in valores.items():  # oscuro siempre, como Retimorph
        ajustes[k] = v
        ajustes[k + "_dark"] = v
    ajustes.update(
        body_text_size="14px", block_border_width="0px", block_shadow="none", block_padding="4px 0",
        block_label_border_width="0px", block_label_text_size="13px", block_label_text_weight="500",
        block_title_text_size="13.5px", block_title_text_weight="500", block_info_text_size="12.5px",
        input_radius="8px", input_border_width="1px", input_shadow="none", input_shadow_focus="none",
        input_text_size="14px", checkbox_label_shadow="none", checkbox_label_padding="8px 12px",
        checkbox_label_text_size="13.5px", checkbox_label_border_width="1px", checkbox_shadow="none",
        button_border_width="1px", button_transform_hover="none", button_transform_active="scale(.98)",
        button_large_radius="8px", button_medium_radius="8px", button_small_radius="8px",
        button_large_text_size="15px", button_large_text_weight="600", button_medium_text_weight="500",
        button_small_text_weight="500", button_primary_shadow="none", button_primary_shadow_hover="none",
        button_secondary_shadow="none", button_secondary_shadow_hover="none", button_cancel_shadow="none",
        button_cancel_shadow_hover="none", layout_gap="12px", panel_border_width="0px",
        shadow_drop="none", shadow_drop_lg="none", shadow_spread="0px", container_radius="10px", embed_radius="10px",
    )
    return tema.set(**{k: v for k, v in ajustes.items() if k in validos})


# ---------------------------------------------------------------- interfaz
def _seccion(texto, num=None, dim=None):
    marca = f'<span class="num">{num}</span>' if num else ""
    extra = f'<span class="dim">{dim}</span>' if dim else ""
    return gr.HTML(f'<div class="seccion">{marca}{texto}{extra}</div>')


def _barra(lang):
    """La barra de arriba (se redibuja cada 3 s por el chip de la placa)."""
    es_on, en_on = ("on", "") if lang == "es" else ("", "on")
    return (f'<header id="barra"><div class="marca" translate="no"><span class="logo" aria-hidden="true"></span>'
            f'{T("Traductor de videos", lang)}</div><div class="espacio"></div>'
            f'<nav class="seg" aria-label="{T("Idioma de la interfaz", lang)}" translate="no">'
            f'<a class="{es_on}" href="/">ES</a><a class="{en_on}" href="/en/">EN</a></nav>{chip_gpu(lang)}</header>')


def _titulo(h1, sub):
    return gr.HTML(f'<div class="titulo"><h1>{h1}</h1><p>{sub}</p></div>')


def armar(lang="es"):
    aj = cargar_ajustes()
    t = lambda s, **kw: T(s, lang, **kw)  # noqa: E731
    hay_canto = motor_instalado()
    with gr.Blocks(title=t("Traductor de videos")) as demo:
        barra = gr.HTML(_barra(lang))
        with gr.Tabs():
            # ======================================================== DOBLAR VIDEOS
            with gr.Tab(t("Doblar videos"), id="doblar"):
                _titulo(t("Doblar videos y audios"), t("Traducí y doblá al inglés, alemán, ruso o castellano con la voz "
                                                       "de quien habla. Todo corre en tu compu, sin cuentas ni API key."))
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=340, elem_classes="lado"):
                        with gr.Column(elem_classes="blq"):
                            _seccion(t("Carpeta con los videos o audios"), 1)
                            with gr.Row():
                                carpeta = gr.Textbox(value=aj["carpeta"], show_label=False, scale=5,
                                                     placeholder="C:\\Users\\...\\Desktop\\mis videos")
                                b_elegir = gr.Button(t("Elegir…"), scale=1, min_width=90)
                            gr.HTML(f'<div class="sub">{EXTS_TXT}</div>')
                        ultima = gr.State(aj["carpeta"])
                        with gr.Column(elem_classes="blq"):
                            _seccion(t("Idioma del doblaje"), 2)
                            idioma = gr.Radio([(t(IDIOMAS[k][3] if k != "es" else "Castellano"), k) for k in IDIOMAS],
                                              value=aj["idioma"], show_label=False, elem_classes="seg-radio")
                        with gr.Column(elem_classes="blq"):
                            _seccion(t("Voz"), 3)
                            voz = gr.Radio([(t(VOZ_VIDEO), VOZ_VIDEO), (t(VOZ_MUESTRA), VOZ_MUESTRA)],
                                           value=aj["voz"], show_label=False, elem_classes="lista-radio")
                            archivo_voz = gr.File(label=t("Muestra de voz"), file_types=["audio", "video"],
                                                  type="filepath", height=130, visible=aj["voz"] == VOZ_MUESTRA,
                                                  elem_classes="subir")
                            info_voz = gr.Markdown(visible=aj["voz"] == VOZ_MUESTRA, elem_classes="nota")
                            cantar = gr.Checkbox(
                                label=t("Cantar las canciones: detecta las partes cantadas y las canta en el idioma "
                                        "del doblaje, con la misma melodía"),
                                value=bool(aj.get("cantar", True)) and hay_canto, interactive=hay_canto,
                                info=None if hay_canto else t("Para usarlo, en Pinokio tocá 'Instalar canto' (una "
                                                              "sola vez)."))
                        with gr.Accordion(t("Opciones avanzadas"), open=False, elem_classes="blq"):
                            origen = gr.Dropdown(opciones(ORIGENES, lang), value=aj["origen"],
                                                 label=t("Idioma en que hablan los videos o audios originales"))
                            contexto = gr.Textbox(label=t("De qué trata (ayuda a traducir mejor: quién habla y de qué)"),
                                                  value=aj.get("contexto", ""), lines=2,
                                                  placeholder=t("Ej.: una cocinera cuenta en primera persona las "
                                                                "recetas de su pueblo. Se guarda para esta carpeta."))
                            traductor = gr.Dropdown(opciones(TRADUCTORES, lang), value=aj["traductor"],
                                                    label=t("Traductor"),
                                                    info=t("Los dos nuevos se instalan una vez desde Pinokio ('Instalar "
                                                           "traductores'). Al cambiar de traductor se rehacen las "
                                                           "traducciones automáticas; las revisadas no se tocan."))
                            gr.Markdown(t("Los nombres y términos de cada carpeta se guardan en "
                                          "_proceso/terminos_XX.json y se traducen siempre igual (también en vivo). "
                                          "Podés corregirlos ahí."), elem_classes="nota")
                            afinar = gr.Checkbox(label=t("Afinar el canto con autotune (solo si falta el conversor de "
                                                         "voz cantada)"), value=bool(aj.get("afinar", True)),
                                                 interactive=hay_canto)
                            forzar = gr.Checkbox(label=t("Rehacer las traducciones automáticas (las revisadas no se "
                                                         "tocan)"), value=False)
                        b_todo = gr.Button(t("▶  Hacer todo"), variant="primary", elem_id="btn-todo")
                        with gr.Row():
                            b1 = gr.Button(t("Solo preparar"), size="sm", min_width=60)
                            b2 = gr.Button(t("Solo traducir"), size="sm", min_width=60)
                            b3 = gr.Button(t("Solo doblar"), size="sm", min_width=60)
                        with gr.Row():
                            b_pausa = gr.Button(t("⏸ Pausar"), variant="secondary")
                            b_stop = gr.Button(t("⏹ Detener"), variant="stop")
                        b_salida = gr.Button(t("Abrir la carpeta de resultados"), variant="secondary")
                    with gr.Column(scale=8, elem_classes="blq"):
                        with gr.Row(equal_height=True):
                            _seccion(t("Progreso"))
                            b_ref = gr.Button("↻", size="sm", min_width=44, scale=0, elem_id="btn-ref")
                        tablero = gr.HTML(panel(aj["carpeta"], aj["idioma"], lang), elem_id="panel")
                        with gr.Accordion(t("Detalle técnico"), open=False):
                            registro = gr.Textbox(show_label=False, lines=16, max_lines=16, autoscroll=True,
                                                  interactive=False)

            # ======================================================== TEXTO A VOZ
            with gr.Tab(t("Texto a voz"), id="texto"):
                _titulo(t("Texto para tu voz"), t("Escribí, pegá o cargá un texto y lo dice tu voz clonada. Sale un MP3 "
                                                  "en la carpeta salida/textos."))
                with gr.Column(elem_classes="blq"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=7):
                            texto = gr.Textbox(label=t("Texto"), lines=12, max_lines=40, elem_id="texto-voz",
                                               placeholder=t("Escribí acá lo que querés que diga tu voz. Dejá una "
                                                             "línea en blanco entre párrafos para que haga una pausa "
                                                             "más larga."))
                        with gr.Column(scale=3, min_width=260):
                            archivo_txt = gr.File(label=t("O cargá un archivo (.txt, .docx, .md, .srt)"),
                                                  file_types=[".txt", ".docx", ".md", ".srt"], type="filepath",
                                                  height=130, elem_classes="subir")
                            idioma_txt = gr.Dropdown(opciones(IDIOMAS_TEXTO, lang), value=aj["texto_idioma"],
                                                     label=t("Idioma en que está escrito"))
                            gr.Markdown(t("Usa la muestra de voz de la carpeta elegida en Doblar videos (punto 3)."),
                                        elem_classes="nota")
                            b_decir = gr.Button(t("Generar audio con mi voz"), variant="primary",
                                                elem_classes="btn-grande")
                            b_decir_stop = gr.Button(t("⏹ Detener"), variant="stop", size="sm")
                    estado_txt = gr.Markdown("")
                    audio_txt = gr.Audio(label=t("Resultado"), type="filepath", interactive=False, visible=False)

            # ======================================================== EN VIVO
            with gr.Tab(t("En vivo") + " · " + t("NUEVO"), id="vivo"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6):
                        _titulo(t("Traducción en vivo"), t("Castellano ↔ inglés, de ida y vuelta, con la voz de cada "
                                                           "persona. Todo corre en tu compu, sin cuentas ni API key."))
                    with gr.Column(scale=6):
                        v_estado = gr.HTML(_html_estado(lang))
                modo0 = aj.get("vivo_modo", "conversacion")
                dir0 = aj.get("vivo_direccion", "es-en")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=340, elem_classes="lado"):
                        with gr.Column(elem_classes="blq"):
                            _seccion(t("Carpeta de trabajo"))
                            with gr.Row():
                                v_carpeta = gr.Textbox(value=aj.get("vivo_carpeta") or aj["carpeta"],
                                                       show_label=False, scale=5)
                                v_elegir = gr.Button(t("Elegir…"), scale=1, min_width=90)
                            gr.Markdown(t("Ahí se guardan las grabaciones (salida/en-vivo) y de ahí salen los términos "
                                          "fijos y el glosario."), elem_classes="nota")
                        with gr.Column(elem_classes="blq"):
                            _seccion(t("Modo"))
                            v_modo = gr.Radio([(t("Práctica · 1 persona"), "practica"),
                                               (t("Conversación · 2 personas"), "conversacion")],
                                              value=modo0, show_label=False, elem_classes=["seg-radio", "tarjetas"])
                            v_modo_info = gr.Markdown(_info_modo(modo0, lang), elem_classes="nota")
                            v_dir = gr.Radio([(t("Castellano → Inglés"), "es-en"), (t("Inglés → Castellano"), "en-es")],
                                             value=dir0, show_label=False, elem_classes="seg-radio",
                                             visible=modo0 == "practica")
                        with gr.Column(elem_classes="blq"):
                            _seccion(t("Traductor IA"), dim=t("corre en tu compu"))
                            tr0 = aj.get("vivo_traductor", "qwen3-4b")
                            v_trad = gr.Dropdown(opciones(TRADUCTORES_VIVO, lang), value=tr0, label=t("Modelo"))
                            v_trad_info = gr.Markdown(t(PISTA_TRAD.get(tr0, "")),
                                                      elem_classes="nota" + (" amarillo" if tr0 == "qwen3.5-9b" else ""))
                            v_contexto = gr.Textbox(label=t("De qué trata (opcional, ayuda con nombres y términos)"),
                                                    value=aj.get("vivo_contexto", ""),
                                                    placeholder=t("Ej.: reunión con un cliente sobre el plano y los "
                                                                  "plazos de una obra"))
                        with gr.Column(elem_classes="blq"):
                            _seccion(t("Voces clonadas"), dim=t("tomadas de la misma charla"))
                            v_voces = gr.HTML(_html_voces(modo0, lang))
                            with gr.Row():
                                v_ret_a = gr.Button(t("Volver a tomar A") if modo0 == "conversacion"
                                                    else t("Volver a tomar la muestra"), size="sm")
                                v_ret_b = gr.Button(t("Volver a tomar B"), size="sm", visible=modo0 == "conversacion")
                            v_oir = gr.Audio(type="filepath", interactive=False, visible=False)
                            with gr.Accordion(t("Usar muestras guardadas"), open=False):
                                v_mA = gr.File(label=t("Muestra de la persona A (o la tuya, en práctica)"),
                                               file_types=["audio", "video"], type="filepath", height=110,
                                               elem_classes="subir")
                                v_mB = gr.File(label=t("Muestra de la persona B"), file_types=["audio", "video"],
                                               type="filepath", height=110, elem_classes="subir")
                                v_mcarp = gr.Checkbox(label=t("Usar la muestra de voz de la carpeta (práctica)"),
                                                      value=False)
                            gr.Markdown(t("Si no cargás nada, toma los primeros segundos limpios de cada persona. "
                                          "Avisale a la otra persona que su voz se clona."), elem_classes="nota")
                        with gr.Column(elem_classes="blq"):
                            _seccion(t("Micrófono"))
                            ent = dispositivos("input", lang)
                            sal = dispositivos("output", lang)
                            v_in = gr.Dropdown(ent, value=aj.get("vivo_entrada") if aj.get("vivo_entrada") in
                                               [v for _, v in ent] else "auto", label=t("Entrada de audio"))
                            v_out = gr.Dropdown(sal, value=aj.get("vivo_salida") if aj.get("vivo_salida") in
                                                [v for _, v in sal] else "auto", label=t("Salida de audio"))
                            v_nivel = gr.HTML(_html_nivel())
                            v_mudo = gr.Checkbox(label=t("Silenciar el micrófono mientras suena la traducción"),
                                                 value=bool(aj.get("vivo_mudo", True)), elem_classes="switch")
                            gr.Markdown(t("Activado: evita el loop si usás parlantes, pero mientras suena la traducción "
                                          "nadie puede interrumpir. Desactivado: micrófono siempre abierto, usalo solo "
                                          "con auriculares."), elem_classes="nota")
                        with gr.Column(elem_classes="blq"):
                            _seccion(t("Grabación en pistas MP3"))
                            v_grabar = gr.Checkbox(label=t("Grabar la charla"), value=bool(aj.get("vivo_grabar", True)),
                                                   elem_classes="switch")
                            ch = pistas_vivo(modo0, lang, dir0)
                            v_pistas = gr.CheckboxGroup(ch, value=[v for _, v in ch if v != "mezcla"],
                                                        label=t("Pistas"),
                                                        info=t("Cada pista sale como un MP3 aparte, todas sincronizadas."))
                        with gr.Accordion(t("Opciones avanzadas"), open=False, elem_classes="blq"):
                            v_tts = gr.Radio([(t("Automática (según la placa)"), "auto"),
                                              (t("Mejor parecido (Qwen3-TTS 1.7B)"), "1.7b"),
                                              (t("Más rápida (Qwen3-TTS 0.6B)"), "0.6b")],
                                             value=aj.get("vivo_tts", "auto"), label=t("Voz en vivo"),
                                             elem_classes="lista-radio")
                            v_pausa = gr.Slider(0.4, 1.5, value=float(aj.get("vivo_pausa", 0.7)), step=0.05,
                                                label=t("Pausa que cierra una frase (segundos)"))
                            v_sens = gr.Slider(4, 20, value=float(aj.get("vivo_sens", 10)), step=1,
                                               label=t("Sensibilidad del micrófono (dB sobre el ruido)"))
                    with gr.Column(scale=8):
                        with gr.Row(elem_classes="controles"):
                            v_empezar = gr.Button(t("Empezar"), variant="primary", elem_classes="btn-grande", scale=2)
                            v_pausar = gr.Button(t("Pausar"), interactive=False, scale=1)
                            v_detener = gr.Button(t("Detener"), variant="stop", interactive=False, scale=1)
                        with gr.Column(elem_classes="blq"):
                            with gr.Row(equal_height=True):
                                v_tit_conv = _seccion(t("Conversación") if modo0 == "conversacion" else t("Tu ensayo"))
                            v_conv = gr.HTML(_html_conv(modo0, lang))
                        with gr.Column(elem_classes="blq"):
                            with gr.Row(equal_height=True):
                                _seccion(t("Pistas de la sesión"))
                                v_abrir = gr.Button(t("Abrir la carpeta"), size="sm", scale=0, min_width=140)
                            v_pistas_html = gr.HTML(_html_pistas(lang))
                        with gr.Accordion(t("Registro"), open=False):
                            v_log = gr.Textbox(show_label=False, lines=12, max_lines=12, autoscroll=True,
                                               interactive=False)
                v_cmd = gr.Textbox(elem_id="vivo-cmd", visible="hidden", show_label=False)
                v_vistos = gr.State({})
                v_timer = gr.Timer(0.7)
        timer_gpu = gr.Timer(3)

        # ------------------------------------------------ eventos: doblar
        def ver_voz(v, c):
            m = muestra_lista(c)
            txt = (t("10 a 30 s de una sola persona hablando, sin música.") + " "
                   + ((f"Ya hay una preparada en esta carpeta: **{m}** (subí otra para cambiarla)." if lang == "es" else
                       f"There is already one in this folder: **{m}** (upload another to replace it).")
                      if m else ("Todavía no hay ninguna en esta carpeta." if lang == "es" else
                                 "There is none in this folder yet.")))
            return gr.update(visible=v == VOZ_MUESTRA), gr.update(visible=v == VOZ_MUESTRA, value=txt)

        def cambio_carpeta(c, ult):
            # al pasar a otra carpeta se cargan su tema, su idioma original y si se cantan las canciones
            if (c or "") == (ult or ""):
                return gr.update(), gr.update(), gr.update(), ult
            pc = ajustes_carpeta(c)
            org = pc.get("idioma_origen") if pc.get("idioma_origen") in [x for _, x in ORIGENES] else "auto"
            can = gr.update(value=bool(pc["cantar"])) if ("cantar" in pc and hay_canto) else gr.update()
            return gr.update(value=pc.get("contexto", "")), gr.update(value=org), can, c

        def pan(c, i):
            return panel(c, i, lang)

        voz.change(ver_voz, [voz, carpeta], [archivo_voz, info_voz])
        b_elegir.click(lambda c: elegir_carpeta(c, lang), carpeta, carpeta).then(pan, [carpeta, idioma], tablero) \
            .then(ver_voz, [voz, carpeta], [archivo_voz, info_voz]) \
            .then(cambio_carpeta, [carpeta, ultima], [contexto, origen, cantar, ultima])
        carpeta.submit(pan, [carpeta, idioma], tablero).then(cambio_carpeta, [carpeta, ultima],
                                                             [contexto, origen, cantar, ultima])
        carpeta.blur(pan, [carpeta, idioma], tablero).then(cambio_carpeta, [carpeta, ultima],
                                                           [contexto, origen, cantar, ultima])
        idioma.change(pan, [carpeta, idioma], tablero)
        b_ref.click(pan, [carpeta, idioma], tablero)
        def al_cargar():
            """Al abrir (o recargar) la pagina: los ultimos ajustes guardados, no los de cuando arranco la app."""
            a = cargar_ajustes()
            return [a["carpeta"], a["idioma"], a["voz"], a.get("contexto", ""), a["origen"], a["traductor"],
                    gr.update(value=bool(a.get("cantar", True)) and hay_canto), a["texto_idioma"],
                    panel(a["carpeta"], a["idioma"], lang), a["carpeta"],
                    a.get("vivo_carpeta") or a["carpeta"], a.get("vivo_modo", "conversacion"),
                    a.get("vivo_direccion", "es-en"), a.get("vivo_traductor", "qwen3-4b"), a.get("vivo_contexto", ""),
                    bool(a.get("vivo_mudo", True)), bool(a.get("vivo_grabar", True)), a.get("vivo_tts", "auto"),
                    float(a.get("vivo_pausa", 0.7)), float(a.get("vivo_sens", 10))]

        demo.load(al_cargar, None, [carpeta, idioma, voz, contexto, origen, traductor, cantar, idioma_txt, tablero,
                                    ultima, v_carpeta, v_modo, v_dir, v_trad, v_contexto, v_mudo, v_grabar, v_tts,
                                    v_pausa, v_sens]).then(ver_voz, [voz, carpeta], [archivo_voz, info_voz])

        def hacer(pasos):
            def correr_pasos(carpeta_, idioma_, voz_, archivo_, contexto_, forzar_, origen_, cantar_, afinar_,
                             traductor_):
                yield from ejecutar(pasos, carpeta_, idioma_, voz_, archivo_, contexto_, forzar_, origen_, cantar_,
                                    afinar_, traductor_, lang)
            return correr_pasos

        entradas = [carpeta, idioma, voz, archivo_voz, contexto, forzar, origen, cantar, afinar, traductor]
        for boton, pasos in ((b_todo, (1, 2, 3)), (b1, (1,)), (b2, (2,)), (b3, (3,))):
            boton.click(hacer(pasos), entradas, [tablero, registro, b_pausa])
        b_pausa.click(lambda: pausar_continuar(lang), None, b_pausa, concurrency_limit=None, queue=False)
        b_stop.click(lambda: detener(lang), None, b_pausa, concurrency_limit=None, queue=False)
        b_salida.click(lambda c: abrir_salida(c, lang), carpeta, None, queue=False)

        # ------------------------------------------------ eventos: texto a voz
        archivo_txt.upload(lambda a: leer_texto_archivo(a, lang), archivo_txt, texto)

        def decir(c, v, a, tx, it):
            yield from decir_texto(c, v, a, tx, it, lang)

        b_decir.click(decir, [carpeta, voz, archivo_voz, texto, idioma_txt], [estado_txt, registro, audio_txt])
        b_decir_stop.click(lambda: detener(lang), None, b_pausa, concurrency_limit=None, queue=False)

        # ------------------------------------------------ eventos: en vivo
        def cambio_modo(m, d):
            ch_ = pistas_vivo(m, lang, d)
            return (gr.update(value=_info_modo(m, lang)), gr.update(visible=m == "practica"),
                    gr.update(choices=ch_, value=[v for _, v in ch_ if v != "mezcla"]),
                    gr.update(value=t("Volver a tomar A") if m == "conversacion" else t("Volver a tomar la muestra")),
                    gr.update(visible=m == "conversacion"), _html_voces(m, lang),
                    gr.update(value=f'<div class="seccion">{t("Conversación") if m == "conversacion" else t("Tu ensayo")}'
                                    f'</div>'))

        v_modo.change(cambio_modo, [v_modo, v_dir], [v_modo_info, v_dir, v_pistas, v_ret_a, v_ret_b, v_voces, v_tit_conv])
        v_dir.change(lambda m, d: gr.update(choices=pistas_vivo(m, lang, d)), [v_modo, v_dir], v_pistas)
        v_trad.change(lambda k: gr.update(value=t(PISTA_TRAD.get(k, "")),
                                          elem_classes="nota" + (" amarillo" if k == "qwen3.5-9b" else "")),
                      v_trad, v_trad_info)
        v_elegir.click(lambda c: elegir_carpeta(c, lang), v_carpeta, v_carpeta)
        v_empezar.click(lambda *a: vivo_empezar(*a, lang=lang),
                        [v_carpeta, v_modo, v_dir, v_trad, v_contexto, v_in, v_out, v_mudo, v_grabar, v_pistas, v_tts,
                         v_pausa, v_sens, v_mA, v_mB, v_mcarp],
                        [v_empezar, v_pausar, v_detener])
        v_pausar.click(lambda: vivo_pausar(lang), None, v_pausar, queue=False)
        v_detener.click(lambda: vivo_detener(lang), None, None, queue=False)
        v_mudo.change(vivo_mudo, v_mudo, None, queue=False)
        v_ret_a.click(lambda m: vivo_retomar("A" if m == "conversacion" else "V"), v_modo, None, queue=False)
        v_ret_b.click(lambda: vivo_retomar("B"), None, None, queue=False)
        v_cmd.change(lambda c: vivo_comando(c, lang), v_cmd, v_oir, queue=False)
        v_abrir.click(lambda c: abrir_carpeta(VIVO["dir"]) or abrir_carpeta(Path(c or "") / "salida" / "en-vivo")
                      or gr.Warning(t("Todavía no hay grabaciones.")), v_carpeta, None, queue=False)

        def refrescar(vistos, m):
            vistos = dict(vistos or {})
            v = VIVO["v"]
            out = []
            for clave, fn in (("estado", lambda: _html_estado(lang)), ("conv", lambda: _html_conv(m, lang)),
                              ("voces", lambda: _html_voces(m, lang)), ("nivel", _html_nivel),
                              ("pistas", lambda: _html_pistas(lang)),
                              ("log", lambda: "\n".join(VIVO["log"]))):
                # el reloj de "Grabando" avanza solo: el estado se redibuja cada vuelta mientras graba
                if vistos.get(clave) != v[clave] or (clave == "estado" and VIVO["activo"]):
                    vistos[clave] = v[clave]
                    out.append(fn())
                else:
                    out.append(gr.skip())
            if vistos.get("botones") != v["botones"]:
                vistos["botones"] = v["botones"]
                out += list(_botones_vivo(lang))
            else:
                out += [gr.skip(), gr.skip(), gr.skip()]
            return [*out, vistos]

        v_timer.tick(refrescar, [v_vistos, v_modo],
                     [v_estado, v_conv, v_voces, v_nivel, v_pistas_html, v_log, v_empezar, v_pausar, v_detener,
                      v_vistos], queue=False, show_progress="hidden")
        timer_gpu.tick(lambda: _barra(lang), None, barra, queue=False, show_progress="hidden")
    return demo


def _info_modo(m, lang):
    if m == "practica":
        return T("Hablás en un idioma y escuchás la traducción con tu propia voz. Sirve para ensayar un discurso y oír "
                 "cómo se pronuncia.", lang)
    return T("El idioma dice quién habla: lo que se dice en castellano sale en inglés con la voz de A, y lo que se dice "
             "en inglés sale en castellano con la voz de B. Hablen de a turnos.", lang)


# ---------------------------------------------------------------- arranque
def puerto_libre(desde=7860):
    for p in range(desde, desde + 200):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("No hay puertos libres")


def lanzar():
    import uvicorn
    from fastapi import FastAPI

    REGULADOR.start()
    tema = crear_tema()
    app = FastAPI()
    demos = {"en": armar("en"), "es": armar("es")}
    for d in demos.values():
        d.queue(default_concurrency_limit=4)
    comunes = dict(theme=tema, css=CSS, head=HEAD, allowed_paths=[tempfile.gettempdir()])
    app = gr.mount_gradio_app(app, demos["en"], path="/en", **comunes)  # antes que "/" (si no, "/" se lo come)
    app = gr.mount_gradio_app(app, demos["es"], path="", **comunes)
    puerto = int(os.environ.get("GRADIO_SERVER_PORT") or puerto_libre())
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=puerto, log_level="warning"))

    def avisar():
        while not server.started:
            time.sleep(0.2)
        print(f"* Running on local URL:  http://127.0.0.1:{puerto}", flush=True)  # Pinokio abre esta direccion

    threading.Thread(target=avisar, daemon=True).start()
    server.run()


if __name__ == "__main__":
    lanzar()
