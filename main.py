import time
import os
import soundfile as sf
import wave
import contextlib
from preprocessing import TextNormalizer
from synthesizers import TraditionalTTS, DeepLearningTTS

def get_audio_duration(file_path):
    if not os.path.exists(file_path):
        return 0.0
    try:
        with contextlib.closing(wave.open(file_path, 'r')) as f:
            frames = f.getnframes()
            rate = f.getframerate()
            duration = frames / float(rate)
            return duration
    except Exception as e:
        # Fallback if pyttsx3 saves something not readable by wave
        info = sf.info(file_path)
        return info.frames / info.samplerate

def main():
    print("--- Text to Speech System ---")
    
    # 1. Initialize components
    print("Initializing components (this may take a bit for deep learning models)...")
    normalizer = TextNormalizer()
    
    try:
        traditional_tts = TraditionalTTS()
        dl_tts = DeepLearningTTS()
    except Exception as e:
        print(f"Error initializing TTS models: {e}")
        return

    # 2. Input
    print("\n--- Input ---")
    original_text = "The TTS system will generate 25 examples for demonstration."
    print(f"Text: {original_text}")

    # 3. Preprocessing
    print("\n--- Preprocessing ---")
    norm_start = time.time()
    normalized_text = normalizer.normalize(original_text)
    norm_time = time.time() - norm_start
    print(f"Normalized Text: {normalized_text}")
    print(f"Normalization Time: {norm_time:.4f} seconds")

    # 4. Synthesis and Evaluation
    print("\n--- Synthesis Comparison ---")
    
    # A. Traditional
    trad_output = "output_traditional.wav"
    print("1. Traditional/Concatenative Synthesis (pyttsx3)")
    trad_start = time.time()
    traditional_tts.synthesize(normalized_text, trad_output)
    trad_time = time.time() - trad_start
    
    trad_duration = get_audio_duration(trad_output) if os.path.exists(trad_output) else 1.0 # fallback
    trad_rtf = trad_time / trad_duration if trad_duration > 0 else 0
    print(f"   -> Generation Time: {trad_time:.4f} seconds")
    print(f"   -> Audio Duration:  {trad_duration:.4f} seconds")
    print(f"   -> Real-Time Factor (RTF): {trad_rtf:.4f} (lower is faster)")
    print(f"   -> Saved to: {trad_output}")

    # B. Deep Learning
    dl_output = "output_deep_learning.wav"
    print("\n2. Deep Learning Synthesis (SpeechT5)")
    dl_start = time.time()
    dl_tts.synthesize(normalized_text, dl_output)
    dl_time = time.time() - dl_start
    
    dl_duration = get_audio_duration(dl_output) if os.path.exists(dl_output) else 1.0
    dl_rtf = dl_time / dl_duration if dl_duration > 0 else 0
    print(f"   -> Generation Time: {dl_time:.4f} seconds")
    print(f"   -> Audio Duration:  {dl_duration:.4f} seconds")
    print(f"   -> Real-Time Factor (RTF): {dl_rtf:.4f} (lower is faster)")
    print(f"   -> Saved to: {dl_output}")

    print("\n--- Evaluation Summary ---")
    ratio = dl_time / trad_time if trad_time > 0 else float('inf')
    print(f"Traditional TTS was {ratio:.2f}x faster than Deep Learning TTS.")
    print("However, Deep Learning TTS (SpeechT5) generally produces significantly more natural-sounding speech with better intonation, rhythm, and less robotic characteristics when subjectively evaluated.")

if __name__ == "__main__":
    main()
