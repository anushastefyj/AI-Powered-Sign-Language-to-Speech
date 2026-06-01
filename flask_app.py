import os
import sys
import time
import base64
import threading
import numpy as np
import cv2
import pyttsx3
from flask import Flask, render_template, request, jsonify

# Import detector and global variables from Phase 1 code
from detector import HandDetector
from model import CLASSES, NUM_CLASSES

# Graceful TensorFlow imports for Python 3.13 compatibility
TENSORFLOW_AVAILABLE = False
tf = None

try:
    print("[DIAGNOSTICS] Attempting to import TensorFlow...")
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
    print("[DIAGNOSTICS] TensorFlow imported successfully.")
except Exception as e:
    print(f"[DIAGNOSTICS] WARNING: TensorFlow import failed ({e}). Running in Simulation Mode.")

class SimulatedModel:
    """
    Fallback class when TensorFlow/model fails to load.
    Generates mock predictions.
    """
    def __init__(self):
        self.counter = 0

    def predict(self, input_tensor, verbose=0):
        probs = np.zeros((1, NUM_CLASSES))
        active_idx = (self.counter // 15) % 3
        self.counter += 1
        probs[0, active_idx] = 0.92
        return probs

app = Flask(__name__)

# Global state variables
accumulated_text = ""
current_prediction = "None"
prediction_confidence = 0.0
speaking_flag = False

# Timing variables for hold-to-confirm gesture logic
last_predicted_char = ""
char_held_start_time = None
confirm_duration = 1.0  # seconds
cooldown_time = 0.5  # seconds
last_confirmed_time = 0

# Initialize MediaPipe Detector
detector = HandDetector(max_hands=1, detection_con=0.7, track_con=0.7)

# Load the trained CNN model
model_path = 'asl_model.h5'
model = None
simulation_mode = False

if not TENSORFLOW_AVAILABLE:
    print("[DIAGNOSTICS] TensorFlow is not available. Loading Simulated Predictor.")
    model = SimulatedModel()
    simulation_mode = True
else:
    try:
        if os.path.exists(model_path):
            print(f"Loading Keras CNN model from '{model_path}'...")
            model = tf.keras.models.load_model(model_path)
            print("Model loaded successfully.")
        else:
            print(f"WARNING: '{model_path}' not found. Loading Simulated Predictor.")
            model = SimulatedModel()
            simulation_mode = True
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load model: {e}")
        print("Loading Simulated Predictor fallback...")
        model = SimulatedModel()
        simulation_mode = True

# Initialize pyttsx3 Text-To-Speech engine
def init_tts():
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        engine.setProperty('volume', 1.0)
        return engine
    except Exception as e:
        print(f"Failed to initialize TTS Engine: {e}")
        return None

tts_engine = init_tts()

def speak_in_background(text):
    """
    Runs TTS output inside a thread to prevent blocking Flask request-response cycle.
    """
    global speaking_flag
    if tts_engine and text.strip():
        speaking_flag = True
        try:
            # We must initialize/re-initialize engine or run inside sub-thread properly
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"TTS Thread execution error: {e}")
        finally:
            speaking_flag = False

@app.route('/')
def index():
    """
    Renders the main web interface page.
    """
    return render_template('index.html')

prediction_lock = threading.Lock()

@app.route('/predict', methods=['POST'])
def predict():
    """
    Main API endpoint. Accepts base64 encoded image frame or hotkey event from client,
    updates inference and hold logic, overlays drawing elements, and returns the response.
    """
    global accumulated_text, current_prediction, prediction_confidence
    global last_predicted_char, char_held_start_time, last_confirmed_time
    global detector
    
    data = request.get_json()
    if not data:
        return jsonify({'status': 'error', 'message': 'Invalid request content'}), 400

    # 1. Handle Hotkey trigger events (Space, Backspace)
    if 'hotkey' in data:
        action = data['hotkey']
        if action == 'space':
            accumulated_text += " "
        elif action == 'backspace':
            accumulated_text = accumulated_text[:-1]
        return jsonify({
            'status': 'success',
            'accumulated_text': accumulated_text
        })

    # 2. Extract image data
    image_data_b64 = data.get('image')
    if not image_data_b64:
        return jsonify({'status': 'error', 'message': 'Missing image parameter'}), 400

    # Clean the base64 prefix if present
    if ',' in image_data_b64:
        image_data_b64 = image_data_b64.split(',')[1]

    try:
        # Decode base64 image data back to NumPy array
        img_bytes = base64.b64decode(image_data_b64)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        # Mirror flip horizontal matching desktop app setup
        img = cv2.flip(img, 1)
        h, w, c = img.shape
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Image decoding failed: {e}'}), 400

    hold_progress = 0.0

    # Execute MediaPipe detection and neural network inference within the thread lock
    with prediction_lock:
        try:
            # 3. MediaPipe Hand landmarks detection & processing
            img = detector.find_hands(img, draw=True)
            lm_list, bbox = detector.get_hand_bbox(img)

            if bbox and model:
                # Draw green bounding box on image
                cv2.rectangle(img, (bbox[0] - 15, bbox[1] - 15), (bbox[2] + 15, bbox[3] + 15), (0, 255, 0), 2)
                
                # Extract hand crop
                crop = detector.get_hand_crop(img, bbox)
                if crop is not None:
                    # Normalize crop & feed into model
                    input_tensor = np.expand_dims(crop / 255.0, axis=0)
                    predictions = model.predict(input_tensor, verbose=0)
                    pred_idx = np.argmax(predictions[0])
                    confidence = float(predictions[0][pred_idx])

                    if confidence > 0.5:
                        current_prediction = CLASSES[pred_idx]
                        prediction_confidence = confidence

                        # Hold to confirm logic
                        if current_prediction == last_predicted_char:
                            if char_held_start_time is None:
                                char_held_start_time = time.time()
                            else:
                                elapsed = time.time() - char_held_start_time
                                hold_progress = min(1.0, elapsed / confirm_duration)
                                
                                if elapsed >= confirm_duration:
                                    # Confirm character
                                    if time.time() - last_confirmed_time >= cooldown_time:
                                        accumulated_text += current_prediction
                                        last_confirmed_time = time.time()
                                        char_held_start_time = None
                        else:
                            last_predicted_char = current_prediction
                            char_held_start_time = time.time()
                    else:
                        current_prediction = "None"
                        prediction_confidence = 0.0
                        char_held_start_time = None
            else:
                current_prediction = "None"
                prediction_confidence = 0.0
                char_held_start_time = None
                last_predicted_char = ""

        except Exception as mp_err:
            print(f"[ERROR] MediaPipe or Model processing failed: {mp_err}")
            print("[INFO] Reinitializing HandDetector to clear internal MediaPipe graph state...")
            try:
                detector = HandDetector(max_hands=1, detection_con=0.7, track_con=0.7)
            except Exception as reinit_err:
                print(f"[CRITICAL] HandDetector reinitialization failed: {reinit_err}")
            
            # Return safe response instead of crashing
            return jsonify({
                'status': 'error',
                'message': f'Processing error: {str(mp_err)}',
                'prediction': 'None',
                'confidence': 0.0,
                'accumulated_text': accumulated_text,
                'hold_progress': 0.0,
                'speaking': speaking_flag,
                'simulation_mode': simulation_mode
            })

    # 4. Return processed frame image as base64 jpeg
    try:
        _, buffer = cv2.imencode('.jpg', img)
        processed_b64 = base64.b64encode(buffer).decode('utf-8')
        processed_src = f"data:image/jpeg;base64,{processed_b64}"
    except Exception as e:
        processed_src = ""

    return jsonify({
        'status': 'success',
        'prediction': current_prediction,
        'confidence': prediction_confidence,
        'accumulated_text': accumulated_text,
        'hold_progress': hold_progress,
        'processed_image': processed_src,
        'speaking': speaking_flag,
        'simulation_mode': simulation_mode
    })

@app.route('/speak', methods=['POST'])
def speak():
    """
    Triggers Text-To-Speech background playback.
    """
    global accumulated_text
    if accumulated_text.strip():
        threading.Thread(target=speak_in_background, args=(accumulated_text,), daemon=True).start()
        return jsonify({'status': 'success', 'speaking': True})
    return jsonify({'status': 'ignored', 'message': 'Text is empty'})

@app.route('/clear', methods=['POST'])
def clear():
    """
    Resets the accumulated phrase sequence.
    """
    global accumulated_text
    accumulated_text = ""
    return jsonify({'status': 'success', 'accumulated_text': accumulated_text})

if __name__ == '__main__':
    # Start local Flask application server
    try:
        print("[DIAGNOSTICS] Attempting to run Flask with HTTPS (adhoc SSL context)...")
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=False,
            ssl_context='adhoc'
        )
    except Exception as e:
        print(f"[DIAGNOSTICS] HTTPS startup failed: {e}")
        print("[DIAGNOSTICS] To run over HTTPS, install pyopenssl/cryptography: pip install pyopenssl cryptography")
        print("[DIAGNOSTICS] Falling back to standard HTTP...")
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=False
        )
