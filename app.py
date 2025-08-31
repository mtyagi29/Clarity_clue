import os
import tempfile
import base64
import io
import logging
import time
import socket
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
from werkzeug.utils import secure_filename
from transcriber import transcribe_and_expand, load_audio_without_ffmpeg
from flask_socketio import SocketIO, emit
import whisper
import librosa
import numpy as np
import warnings

# Suppress audio processing warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="FP16 is not supported on CPU; using FP32 instead")

# Suppress logging for cleaner output
logging.getLogger('eventlet').setLevel(logging.ERROR)
logging.getLogger('engineio').setLevel(logging.ERROR)
logging.getLogger('socketio').setLevel(logging.ERROR)
logging.getLogger('flask_socketio').setLevel(logging.ERROR)

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-key-change-in-production')

# Initialize Flask-SocketIO
socketio = SocketIO(app, cors_allowed_origins="*")

# Configure upload settings
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'mp4', 'm4a', 'flac', 'ogg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load Whisper model once at startup (instead of for each request)
logging.info('Loading Whisper model...')
model = whisper.load_model("base")
logging.info('Whisper model loaded successfully')

# Store last uploaded file for each socket
last_uploaded_files = {}

# Microphone audio buffers - store as numpy arrays for better performance
mic_audio_buffers = {}
mic_sample_rate = 16000

@socketio.on('mic_audio')
def handle_mic_audio(data):
    sid = request.sid
    
    try:
        # Decode base64 audio data
        audio_bytes = base64.b64decode(data['audio'])
        
        # Convert bytes to numpy array (assuming 16-bit PCM, mono, 16kHz)
        audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        
        # Initialize buffer if needed
        if sid not in mic_audio_buffers:
            mic_audio_buffers[sid] = np.array([])
        
        # Append new audio data
        mic_audio_buffers[sid] = np.concatenate([mic_audio_buffers[sid], audio_array])
        
        # Process when we have enough audio (1.5 seconds instead of 3 for more responsive live transcription)
        min_samples = int(mic_sample_rate * 1.5)  # 1.5 seconds
        
        if len(mic_audio_buffers[sid]) >= min_samples:
            # Take the audio segment for transcription
            audio_segment = mic_audio_buffers[sid][:min_samples]
            
            # Keep some overlap for better continuity (0.5 seconds)
            overlap_samples = int(mic_sample_rate * 0.5)
            mic_audio_buffers[sid] = mic_audio_buffers[sid][min_samples - overlap_samples:]
            
            # Transcribe the audio segment
            result = model.transcribe(audio_segment)
            transcript = result["text"].strip()
            
            # Only emit if we have meaningful content
            if transcript and len(transcript) > 1:
                # Detect acronyms
                from short_terms import SHORT_TERMS
                def detect_short_terms(text):
                    words = text.upper().split()
                    found = {}
                    for word in words:
                        clean = word.strip('.,!?;:"()[]{}')
                        if clean in SHORT_TERMS:
                            found[clean] = SHORT_TERMS[clean]
                    return found
                
                found_terms = detect_short_terms(transcript)
                
                # Emit live transcript update
                emit('live_transcript', {
                    'transcript': transcript,
                    'found_terms': found_terms,
                    'timestamp': time.time()
                }, to=sid)
    
    except Exception as e:
        logging.error(f"Microphone transcription error: {e}")
        emit('mic_error', {'error': str(e)}, to=sid)

@socketio.on('stop_mic')
def handle_stop_mic():
    sid = request.sid
    # Clear the buffer when stopping
    if sid in mic_audio_buffers:
        del mic_audio_buffers[sid]
    emit('mic_stopped', {}, to=sid)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_local_ip():
    try:
        # Connect to a remote server to determine local IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        return local_ip
    except Exception:
        return "127.0.0.1"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    logging.info('Received upload request')
    if 'audio_file' not in request.files:
        logging.error('No file part in request')
        return jsonify({'error': 'No file selected'}), 400
    
    file = request.files['audio_file']
    socket_id = request.form.get('socket_id')
    logging.info(f'File received: {file.filename}')
    logging.info(f'Socket ID: {socket_id}')
    
    if file.filename == '':
        logging.error('No file selected (empty filename)')
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            logging.info(f'File saved to {filepath}')
            
            # Store the last uploaded file for this socket
            if socket_id:
                last_uploaded_files[socket_id] = filepath
            
            def process_audio(socket_id, filepath):
                try:
                    logging.info('Starting audio processing')
                    socketio.emit('log_update', {'log': 'Starting audio processing...'}, to=socket_id, namespace='/')
                    
                    # Use global model instead of loading it each time
                    logging.info('Audio loading and preprocessing')
                    socketio.emit('log_update', {'log': 'Loading and preprocessing audio...'}, to=socket_id, namespace='/')
                    audio = load_audio_without_ffmpeg(filepath)
                    logging.info('Audio loaded and preprocessed')
                    
                    socketio.emit('log_update', {'log': 'Transcribing audio...'}, to=socket_id, namespace='/')
                    result = model.transcribe(audio)
                    logging.info('Transcription complete')
                    
                    transcript = result["text"]
                    
                    # Import and use the acronym detection
                    from short_terms import SHORT_TERMS
                    def detect_short_terms(text):
                        words = text.upper().split()
                        found = {}
                        for word in words:
                            clean = word.strip('.,!?;:"()[]{}')
                            if clean in SHORT_TERMS:
                                found[clean] = SHORT_TERMS[clean]
                        return found
                    
                    found_terms = detect_short_terms(transcript)
                    
                    socketio.emit('log_update', {'log': 'Processing complete!'}, to=socket_id, namespace='/')
                    socketio.emit('final_result', {
                        'transcript': transcript,
                        'found_terms': found_terms
                    }, to=socket_id, namespace='/')
                    
                except Exception as e:
                    logging.error(f'Error in process_audio: {e}', exc_info=True)
                    socketio.emit('log_update', {'log': f'Error: {str(e)}'}, to=socket_id, namespace='/')
                finally:
                    # Do not delete the file after processing
                    logging.info(f'File {filepath} was NOT deleted after processing (per user request)')

            socketio.start_background_task(process_audio, socket_id, filepath)
            
            return jsonify({'success': True})
            
        except Exception as e:
            logging.error(f'Error in upload_file: {e}', exc_info=True)
            if 'filepath' in locals() and os.path.exists(filepath):
                try:
                    os.remove(filepath)
                    logging.info(f'File {filepath} deleted after error')
                except Exception as cleanup_err:
                    logging.error(f'Error deleting file after error: {cleanup_err}', exc_info=True)
            return jsonify({'error': f'Error processing audio: {str(e)}'}), 500
    
    logging.error('Invalid file type')
    return jsonify({'error': 'Invalid file type. Please upload an audio file.'}), 400

@app.route('/process_last', methods=['POST'])
def process_last_file():
    socket_id = request.form.get('socket_id')
    logging.info(f'Process last file request from socket: {socket_id}')
    
    if not socket_id or socket_id not in last_uploaded_files:
        return jsonify({'error': 'No previous file found for this session'}), 400
    
    filepath = last_uploaded_files[socket_id]
    
    if not os.path.exists(filepath):
        return jsonify({'error': 'Previous file no longer exists on server'}), 400
    
    def process_audio(socket_id, filepath):
        try:
            logging.info('Starting audio processing (reprocess)')
            socketio.emit('log_update', {'log': 'Starting audio reprocessing...'}, to=socket_id, namespace='/')
            
            logging.info('Audio loading and preprocessing')
            socketio.emit('log_update', {'log': 'Loading and preprocessing audio...'}, to=socket_id, namespace='/')
            audio = load_audio_without_ffmpeg(filepath)
            logging.info('Audio loaded and preprocessed')
            
            socketio.emit('log_update', {'log': 'Transcribing audio...'}, to=socket_id, namespace='/')
            result = model.transcribe(audio)
            logging.info('Transcription complete')
            
            transcript = result["text"]
            
            # Import and use the acronym detection
            from short_terms import SHORT_TERMS
            def detect_short_terms(text):
                words = text.upper().split()
                found = {}
                for word in words:
                    clean = word.strip('.,!?;:"()[]{}')
                    if clean in SHORT_TERMS:
                        found[clean] = SHORT_TERMS[clean]
                return found
            
            found_terms = detect_short_terms(transcript)
            
            socketio.emit('log_update', {'log': 'Reprocessing complete!'}, to=socket_id, namespace='/')
            socketio.emit('final_result', {
                'transcript': transcript,
                'found_terms': found_terms
            }, to=socket_id, namespace='/')
            
        except Exception as e:
            logging.error(f'Error in reprocess_audio: {e}', exc_info=True)
            socketio.emit('log_update', {'log': f'Error: {str(e)}'}, to=socket_id, namespace='/')

    socketio.start_background_task(process_audio, socket_id, filepath)
    
    return jsonify({'success': True})

if __name__ == '__main__':
    local_ip = get_local_ip()
    print(f'🌐 Access the application at: http://{local_ip}:5000')
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)
