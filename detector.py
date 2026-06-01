import cv2
import mediapipe as mp
import numpy as np

hands = mp.solutions.hands
drawing_utils = mp.solutions.drawing_utils

class HandDetector:
    """
    A class to detect hand landmarks using MediaPipe, draw them on frames,
    and extract bounding boxes and hand crops for gesture classification.
    """
    def __init__(self, mode=False, max_hands=2, detection_con=0.5, track_con=0.5):
        self.mode = mode
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con

        # Initialize MediaPipe Hands solution
        self.mp_hands = hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_con,
            min_tracking_confidence=self.track_con
        )
        self.mp_draw = drawing_utils
        self.results = None

    def find_hands(self, img, draw=True):
        """
        Processes the image to detect hands. Optionally draws landmarks on the frame.
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks:
            for hand_lms in self.results.multi_hand_landmarks:
                if draw:
                    self.mp_draw.draw_landmarks(
                        img, hand_lms, self.mp_hands.HAND_CONNECTIONS
                    )
        return img

    def get_hand_bbox(self, img, hand_no=0):
        """
        Returns the bounding box [xmin, ymin, xmax, ymax] of the specified hand.
        Also returns a list of landmarks for further processing.
        """
        h, w, c = img.shape
        lm_list = []
        x_list = []
        y_list = []
        bbox = []

        if self.results and self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                my_hand = self.results.multi_hand_landmarks[hand_no]
                for id, lm in enumerate(my_hand.landmark):
                    px, py = int(lm.x * w), int(lm.y * h)
                    lm_list.append([id, px, py])
                    x_list.append(px)
                    y_list.append(py)

                xmin, xmax = min(x_list), max(x_list)
                ymin, ymax = min(y_list), max(y_list)
                bbox = [xmin, ymin, xmax, ymax]

        return lm_list, bbox

    def get_hand_crop(self, img, bbox, pad=20, target_size=(224, 224)):
        """
        Crops the hand bounding box from the frame, pads it, and resizes it.
        Returns the processed hand image (BGR) or None if crop is invalid.
        """
        h, w, c = img.shape
        if not bbox:
            return None

        xmin, ymin, xmax, ymax = bbox
        
        # Add padding to bounding box
        xmin = max(0, xmin - pad)
        ymin = max(0, ymin - pad)
        xmax = min(w, xmax + pad)
        ymax = min(h, ymax + pad)

        # Check if the bounding box has a valid size
        if (xmax - xmin) <= 0 or (ymax - ymin) <= 0:
            return None

        # Crop the hand region
        hand_crop = img[ymin:ymax, xmin:xmax]

        # Resize to target size for CNN input
        try:
            resized_crop = cv2.resize(hand_crop, target_size, interpolation=cv2.INTER_AREA)
            return resized_crop
        except Exception as e:
            print(f"Error during resizing hand crop: {e}")
            return None

# Simple driver code for self-testing/standalone usage
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    detector = HandDetector(max_hands=1)
    print("Press 'q' to quit standalone detector test.")
    
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read from camera. Exiting...")
            break
            
        img = detector.find_hands(img)
        lm_list, bbox = detector.get_hand_bbox(img)
        
        if bbox:
            cv2.rectangle(img, (bbox[0] - 20, bbox[1] - 20), (bbox[2] + 20, bbox[3] + 20), (0, 255, 0), 2)
            crop = detector.get_hand_crop(img, bbox)
            if crop is not None:
                cv2.imshow("Hand Crop", crop)
                
        cv2.imshow("Webcam feed (Detector)", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
