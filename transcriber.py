import whisper
from short_terms import SHORT_TERMS
import numpy as np
from pydub import AudioSegment

def detect_short_terms(text):
    words = text.upper().split()
    found = {}
    for word in words:
        clean = word.strip(",.!?\"'()")
        if clean in SHORT_TERMS:
            found[clean] = SHORT_TERMS[clean]
    return found

# Custom audio loader to replace ffmpeg dependency
def load_audio_without_ffmpeg(audio_path):
    # Load audio using pydub
    audio = AudioSegment.from_file(audio_path)
    # Convert to mono and 16kHz
    audio = audio.set_channels(1).set_frame_rate(16000)
    # Export to raw data
    samples = np.array(audio.get_array_of_samples()).astype(np.float32) / 32768.0
    return samples

def transcribe_and_expand(audio_path):
    model = whisper.load_model("base")
    
    # Use the custom audio loader
    audio = load_audio_without_ffmpeg(audio_path)
    result = model.transcribe(audio)

    transcript = result["text"]
    found_terms = detect_short_terms(transcript)
    
    return {
        "transcript": transcript,
        "found_terms": found_terms
    }
