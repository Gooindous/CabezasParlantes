import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import ast
import glob
import re
import tempfile
import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.interpolate import interp1d
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen-Audio-Chat"
LORA_DIR = "./qwen_audio_auhead_lora"
AUDIO_FOLDER = r"C:\Users\Guido\Downloads\audios\Segmento de audios"

SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = 3200  # 5 fps a 16 kHz
FRAMES_PER_CLIP = 45      # 9 segundos * 5 fps
CLIP_SAMPLES = SAMPLES_PER_FRAME * FRAMES_PER_CLIP  # 144,000 muestras
NUM_AUS = 17

AU_NAMES = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10",
    "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU25", "AU26", "AU45"
]

PROMPT_TEMPLATE = (
    "For each 16kHz audio, split the waveform into frames of 3200 samples (5 fps). "
    "Each frame produces a 17-dimensional AU vector, with components 0 to 16 representing "
    "facial muscle activations in this fixed order: 0 inner brow raiser (AU01); 1 outer brow raiser (AU02); "
    "2 brow lowerer (AU04); 3 upper lid raiser (AU05); 4 cheek raiser (AU06); 5 lid tightener (AU07); "
    "6 nose wrinkler (AU09); 7 upper lip raiser (AU10); 8 lip corner puller (AU12); 9 dimpler (AU14); "
    "10 lip corner depressor (AU15); 11 chin raiser (AU17); 12 lip stretcher (AU20); 13 lip tightener (AU23); "
    "14 lips part (AU25); 15 jaw drop (AU26); and 16 blink (AU45). Each AU value is between 0 and 1 "
    "and must be formatted to two decimal places. For each audio segment, record only the AUs that are "
    "activated along with their values; for example, [[0, 0.12], [8, 0.45]] means only index 0 (AU01) is 0.12 "
    "and index 8 (AU12) is 0.45 while the others remain untriggered. "
    "What is the emotion of the current audio? What is the AU sequence of the current audio?"
)


def load_trained_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        device_map="auto",
        quantization_config=bnb_config,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, LORA_DIR)
    model.eval()
    return model, tokenizer


def parse_sparse_response(response_text, expected_frames):
    dense_matrix = np.zeros((expected_frames, NUM_AUS), dtype=np.float32)

    if "," not in response_text:
        print(f"[Advertencia] Sin coma separadora en salida:\n{response_text[:300]}")
        return "desconocida", dense_matrix

    emotion_part, list_part = response_text.split(",", 1)
    emotion = emotion_part.strip()
    raw_list_str = list_part.strip()

    # 1. Intentar parseo estándar completo o truncado hasta ']]'
    sparse_frames = []
    try:
        sparse_frames = ast.literal_eval(raw_list_str)
    except (SyntaxError, ValueError):
        last_close = raw_list_str.rfind("]]")
        if last_close != -1:
            try:
                sparse_frames = ast.literal_eval(raw_list_str[: last_close + 2] + "]")
            except (SyntaxError, ValueError):
                pass

    # 2. Plan B: Si sigue vacío (ej. el modelo generó un solo frame muy largo o sin cerrar ']]'),
    # extraer frame por frame buscando bloques [[...]] o pares [idx, val]
    if not sparse_frames:
        print(f"[Debug] Salida cruda del modelo (primeros 300 chars): {raw_list_str[:300]}")
        # Buscar bloques de frame: [ [0, 0.12], [1, 0.05] ]
        frame_blocks = re.findall(r"\[\s*(?:\[\s*\d+\s*,\s*[\d.]+\s*\]\s*,?\s*)+\]", raw_list_str)
        for block in frame_blocks:
            pairs = re.findall(r"\[\s*(\d+)\s*,\s*([\d.]+)\s*\]", block)
            sparse_frames.append([[int(i), float(v)] for i, v in pairs])

    for frame_idx, frame_aus in enumerate(sparse_frames[:expected_frames]):
        if not isinstance(frame_aus, list):
            continue
        for pair in frame_aus:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                au_idx, val = int(pair[0]), float(pair[1])
                if 0 <= au_idx < NUM_AUS:
                    dense_matrix[frame_idx, au_idx] = np.clip(val, 0.0, 1.0)

    return emotion, dense_matrix


def recreate_aus_from_audio(audio_path, model, tokenizer, scale_openface=False):
    wav, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    
    # 1. Normalizar amplitud para evitar que audios con volumen bajo se interpreten como silencio
    peak = np.max(np.abs(wav))
    if peak > 0:
        wav = (wav / peak) * 0.9

    total_samples = len(wav)
    total_frames = int(np.ceil(total_samples / SAMPLES_PER_FRAME))

    all_dense_frames = []
    emotions_per_clip = []

    for start_sample in range(0, total_samples, CLIP_SAMPLES):
        chunk = wav[start_sample : start_sample + CLIP_SAMPLES]
        chunk_frames = int(np.ceil(len(chunk) / SAMPLES_PER_FRAME))

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            sf.write(tmp_wav.name, chunk, SAMPLE_RATE)
            tmp_path = tmp_wav.name

        try:
            query = tokenizer.from_list_format([
                {"audio": tmp_path},
                {"text": PROMPT_TEMPLATE},
            ])
            with torch.no_grad():
                response, _ = model.chat(
                    tokenizer,
                    query=query,
                    history=None,
                    do_sample=False,
                    no_repeat_ngram_size=6,
                    max_new_tokens=1500,
                )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        emotion, dense_chunk = parse_sparse_response(response, expected_frames=chunk_frames)
        emotions_per_clip.append(emotion)
        all_dense_frames.append(dense_chunk)

    full_au_sequence = np.vstack(all_dense_frames)[:total_frames]
    if scale_openface:
        full_au_sequence = full_au_sequence * 5.0

    return emotions_per_clip, full_au_sequence


def interpolate_aus_to_fps(au_matrix_5fps, target_fps=25, source_fps=5, method="cubic", max_val=1.0):
    n_source = len(au_matrix_5fps)
    if n_source < 2:
        factor = int(round(target_fps / source_fps))
        return np.repeat(au_matrix_5fps, factor, axis=0)

    t_source = np.arange(n_source) / float(source_fps)
    n_target = int(round(n_source * (target_fps / float(source_fps))))
    t_target = np.arange(n_target) / float(target_fps)

    effective_method = method if n_source >= 4 else "linear"

    interpolator = interp1d(
        t_source,
        au_matrix_5fps,
        kind=effective_method,
        axis=0,
        bounds_error=False,
        fill_value=(au_matrix_5fps[0], au_matrix_5fps[-1]),
    )
    return np.clip(interpolator(t_target), 0.0, max_val).astype(np.float32)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        nuevo_audio = sys.argv[1]
    else:
        wav_files = sorted(glob.glob(os.path.join(AUDIO_FOLDER, "*.wav")))
        if not wav_files:
            raise FileNotFoundError(f"No se encontraron archivos .wav en {AUDIO_FOLDER}")
        nuevo_audio = wav_files[0]

    print(f"Probando con el audio: {nuevo_audio}")

    model, tokenizer = load_trained_model()

    usar_escala_openface = False  # True -> [0, 5] | False -> [0, 1]
    TARGET_FPS = 25

    emociones, matriz_aus_5fps = recreate_aus_from_audio(
        nuevo_audio,
        model,
        tokenizer,
        scale_openface=usar_escala_openface,
    )

    matriz_aus_25fps = interpolate_aus_to_fps(
        matriz_aus_5fps,
        target_fps=TARGET_FPS,
        source_fps=5,
        method="cubic",
        max_val=5.0 if usar_escala_openface else 1.0,
    )

    print("Emociones predichas por segmento (9s):", emociones)
    print("Matriz original (5 fps):", matriz_aus_5fps.shape)
    print("Matriz interpolada (25 fps):", matriz_aus_25fps.shape)

    print("\nVista previa (primeros 5 frames a 25 fps):")
    for f_idx in range(min(5, len(matriz_aus_25fps))):
        activas = {AU_NAMES[i]: round(float(v), 3) for i, v in enumerate(matriz_aus_25fps[f_idx]) if v > 0.01}
        print(f"  Frame {f_idx} ({f_idx * 0.04:.2f}s): {activas}")

    header = "frame,timestamp_sec," + ",".join(AU_NAMES)
    timestamps_25 = np.arange(len(matriz_aus_25fps)) / float(TARGET_FPS)
    frames_col_25 = np.arange(len(matriz_aus_25fps))
    export_25 = np.column_stack([frames_col_25, timestamps_25, matriz_aus_25fps])

    np.savetxt(
        "aus_recreadas_25fps.csv",
        export_25,
        delimiter=",",
        header=header,
        comments="",
        fmt=["%d", "%.3f"] + ["%.4f"] * NUM_AUS,
    )
    print("\nSecuencia completa guardada en 'aus_recreadas_25fps.csv'")