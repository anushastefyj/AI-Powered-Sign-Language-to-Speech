import cv2
import numpy as np
import pyttsx3
import os
import sys
import time

# Import detector and global variables from other files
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
    Generates mock predictions based on basic heuristics or cycles classes.
    """
    def __init__(self):
        self.counter = 0

    def predict(self, input_tensor, verbose=0):
        # Generate dummy probabilities vector
        probs = np.zeros((1, NUM_CLASSES))
        # Cycle through 'A', 'B', 'C' to simulate predictions
        active_idx = (self.counter // 15) % 3
        self.counter += 1
        probs[0, active_idx] = 0.92
        return probs

def initialize_tts():
    """
    Initializes the pyttsx3 offline text-to-speech engine.
    """
    try:
        engine = pyttsx3.init()
        # Set speed rate (usually defaults to 200, 150 is more readable)
        engine.setProperty('rate', 150)
        # Set volume
        engine.setProperty('volume', 1.0)
        return engine
    except Exception as e:
        print(f"Error initializing TTS Engine: {e}")
        return None

def speak_text(engine, text):
    """
    Speaks the given text using the offline TTS engine.
    """
    if engine and text.strip():
        print(f"Speaking: '{text}'")
        engine.say(text)
        engine.runAndWait()

def main():
    print("====================================================")
    print(" AI-Powered Sign Language to Speech Converter (Desktop)")
    print("====================================================")
    print(f"[DIAGNOSTICS] Python Version: {sys.version}")
    print(f"[DIAGNOSTICS] OpenCV Version: {cv2.__version__}")
    print(f"[DIAGNOSTICS] TensorFlow Available: {TENSORFLOW_AVAILABLE}")
    
    # 1. Load the CNN Model
    model_path = 'asl_model.h5'
    model = None
    simulation_mode = False

    if not TENSORFLOW_AVAILABLE:
        print("[DIAGNOSTICS] TensorFlow is not available. Loading Simulated Predictor.")
        model = SimulatedModel()
        simulation_mode = True
    else:
        if not os.path.exists(model_path):
            print(f"[DIAGNOSTICS] WARNING: Model file '{model_path}' not found!")
            print("Please train the model first by running:")
            print("  python model.py --mock   (for a synthetic test model)")
            print("Loading Simulated Predictor fallback for GUI demo...")
            model = SimulatedModel()
            simulation_mode = True
        else:
            try:
                print(f"[DIAGNOSTICS] Loading Keras CNN model from '{model_path}'...")
                model = tf.keras.models.load_model(model_path)
                print("[DIAGNOSTICS] Model loaded successfully.")
            except Exception as e:
                print(f"[DIAGNOSTICS] ERROR: Failed to load model '{model_path}': {e}")
                print("Loading Simulated Predictor fallback...")
                model = SimulatedModel()
                simulation_mode = True

    # 2. Initialize MediaPipe Detector
    detector = HandDetector(max_hands=1, detection_con=0.7, track_con=0.7)

    # 3. Initialize TTS Engine
    tts_engine = initialize_tts()

    # 4. Open Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Camera/Webcam not found or could not be accessed.")
        sys.exit(1)

    # UI variables
    accumulated_text = ""
    current_prediction = ""
    prediction_confidence = 0.0
    
    # Timing variables for hold-to-confirm gesture logic
    last_predicted_char = ""
    char_held_start_time = None
    confirm_duration = 1.0 # hold gesture for 1.0 second to confirm
    cooldown_time = 0.5 # cooldown between letters
    last_confirmed_time = 0

    print("\nControls:")
    print("  - Hold a gesture for 1 second to register the letter")
    print("  - Spacebar: Add a space ' ' to the text")
    print("  - Backspace: Remove last character")
    print("  - 's' key: Speak the full text out loud")
    print("  - 'c' key: Clear the current sentence")
    print("  - 'q' key: Quit the application\n")

    while True:
        success, frame = cap.read()
        if not success:
            print("ERROR: Failed to grab frame from camera.")
            break

        # Flip the frame horizontally for mirror view
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        # Process frame with detector
        frame = detector.find_hands(frame, draw=True)
        lm_list, bbox = detector.get_hand_bbox(frame)

        if bbox:
            # Draw bounding box on frame
            cv2.rectangle(frame, (bbox[0] - 20, bbox[1] - 20), (bbox[2] + 20, bbox[3] + 20), (0, 255, 0), 2)
            
            # Crop and preprocess hand crop
            crop = detector.get_hand_crop(frame, bbox)
            if crop is not None:
                # Normalize and prepare batch dimension
                input_tensor = np.expand_dims(crop / 255.0, axis=0)

                # Classify gesture using CNN
                predictions = model.predict(input_tensor, verbose=0)
                pred_idx = np.argmax(predictions[0])
                prediction_confidence = predictions[0][pred_idx]
                
                # Minimum confidence threshold (e.g. 50%) to consider gesture valid
                if prediction_confidence > 0.5:
                    current_prediction = CLASSES[pred_idx]
                    
                    # Logic to confirm gesture over time
                    if current_prediction == last_predicted_char:
                        if char_held_start_time is None:
                            char_held_start_time = time.time()
                        elif time.time() - char_held_start_time >= confirm_duration:
                            # Verify if cooldown has elapsed
                            if time.time() - last_confirmed_time >= cooldown_time:
                                accumulated_text += current_prediction
                                print(f"Confirmed character: {current_prediction}")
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

        # Draw UI overlay
        # Upper panel for Predictions
        cv2.rectangle(frame, (0, 0), (w, 80), (30, 30, 30), cv2.FILLED)
        pred_text = f"Prediction: {current_prediction} ({prediction_confidence:.2f})"
        if simulation_mode:
            pred_text += " [SIMULATION]"
        cv2.putText(frame, pred_text, (15, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if not simulation_mode else (0, 165, 255), 2)
        
        # Display progression meter
        if char_held_start_time is not None and current_prediction != "None":
            held_elapsed = time.time() - char_held_start_time
            progress = min(1.0, held_elapsed / confirm_duration)
            cv2.rectangle(frame, (15, 50), (15 + int(progress * 200), 65), (255, 255, 0), cv2.FILLED)
            cv2.putText(frame, f"Confirming... {int(progress * 100)}%", (230, 62), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        # Lower panel for Sentence / Text display
        cv2.rectangle(frame, (0, h - 80), (w, h), (40, 40, 40), cv2.FILLED)
        cv2.putText(frame, f"Text: {accumulated_text}", (15, h - 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Display instructions subtext
        cv2.putText(frame, "Space: Add Space | Backspace: Delete | 's': Speak | 'c': Clear | 'q': Quit", 
                    (15, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Render OpenCV window
        cv2.imshow("Sign Language to Speech Converter", frame)

        # Keyboard Interventions
        key = cv2.waitKey(1) & 0xFF
        
        # Spacebar to add a space
        if key == 32:
            accumulated_text += " "
            print("Added space")
            
        # Backspace to remove last character
        elif key == 8:
            accumulated_text = accumulated_text[:-1]
            print("Deleted last character")
            
        # 's' to trigger Text-to-Speech
        elif key == ord('s'):
            speak_text(tts_engine, accumulated_text)
            
        # 'c' to clear accumulated text
        elif key == ord('c'):
            accumulated_text = ""
            print("Cleared text")
            
        # 'q' to quit
        elif key == ord('q'):
            print("Quitting app...")
            break

    # Clean up resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
