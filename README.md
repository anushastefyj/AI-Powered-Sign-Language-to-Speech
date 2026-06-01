# AI-Powered Sign Language to Speech Converter (Desktop Version)

A real-time desktop application built with Python, OpenCV, MediaPipe, TensorFlow/Keras, and pyttsx3. The application detects hand gestures using a webcam, classifies ASL letters/numbers (A-Z, 0-9), translates them to text in real-time, and reads the text aloud using offline text-to-speech.

## Features
- **Real-Time Hand Tracking**: Uses Google MediaPipe Hands to locate and extract hand regions.
- **CNN Gesture Classifier**: Custom 3-layer Convolutional Neural Network trained to classify 36 classes (letters A-Z and digits 0-9).
- **Hold-to-Confirm System**: Avoids flickering predictions by requiring a gesture to be held for 1 second before registering.
- **Offline Text-to-Speech**: Synthesizes the generated text using the lightweight `pyttsx3` offline library.
- **Interactive Keyboard Controls**:
  - `Spacebar`: Insert a space character.
  - `Backspace`: Delete the last character.
  - `s` key: Speak the accumulated sentence.
  - `c` key: Clear the accumulated text.
  - `q` key: Quit the application safely.

---

## Setup Instructions

### 1. Clone or Copy Repository Files
Ensure the following files are in the same folder:
- [requirements.txt](file:///c:/Users/anush/Desktop/anuprojects/AI-Powered%20Sign%20Language%20to%20Speech%20Converter/requirements.txt)
- [detector.py](file:///c:/Users/anush/Desktop/anuprojects/AI-Powered%20Sign%20Language%20to%20Speech%20Converter/detector.py)
- [model.py](file:///c:/Users/anush/Desktop/anuprojects/AI-Powered%20Sign%20Language%20to%20Speech%20Converter/model.py)
- [app.py](file:///c:/Users/anush/Desktop/anuprojects/AI-Powered%20Sign%20Language%20to%20Speech%20Converter/app.py)

### 2. Install Dependencies
Run the command below in your terminal/command prompt:
```bash
pip install -r requirements.txt
```

### 3. Model Training Options
You have two choices to obtain the model `asl_model.h5`:

#### Option A: Quick Demonstration / Verification (Recommended for initial tests)
Generate a synthetic/mock dataset to quickly train a model for checking functionality:
```bash
python model.py --mock --epochs 3
```
*This will create a valid `asl_model.h5` in seconds.*

#### Option B: Train on Real ASL Dataset
1. Download the **ASL Alphabet Dataset** from Kaggle:
   - [ASL Alphabet Dataset Link](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
2. Extract the dataset folder.
3. Organize the directories under a common dataset folder so that subdirectory names correspond to A-Z and 0-9.
4. Train the model:
   ```bash
   python model.py --dataset_dir "/path/to/extracted/asl_alphabet_train" --epochs 10
   ```

### 4. Run the Desktop Application (Phase 1)
Ensure the `asl_model.h5` file is in the project directory, then start the application:
```bash
python app.py
```
Use the webcam to present hand shapes. Press `q` in the OpenCV window to exit.

### 5. Run the Flask Web Application (Phase 2)
To run the browser-based web interface:
1. Start the Flask server:
   ```bash
   python flask_app.py
   ```
2. Open your web browser and navigate to:
   [http://localhost:5000](http://localhost:5000)
3. Grant camera access permission when prompted.
4. Click **Start Camera** to begin live gesture translation.
5. Use the buttons or physical hotkeys:
   - `Space`: Add space
   - `Backspace`: Delete last character
   - `s` or `S`: Speak phrase
   - `c` or `C`: Clear text

