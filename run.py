import sys
from transcriber import transcribe_and_expand

def main():
    if len(sys.argv) < 2:
        print("❗Usage: python run.py <audio_filename>")
        return
    audio_file = sys.argv[1]
    transcribe_and_expand(audio_file)

if __name__ == "__main__":
    main()
